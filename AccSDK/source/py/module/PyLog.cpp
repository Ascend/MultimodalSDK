/*
* -------------------------------------------------------------------------
*  This file is part of the MultimodalSDK project.
* Copyright (c) 2025 Huawei Technologies Co.,Ltd.
*
* MultimodalSDK is licensed under Mulan PSL v2.
* You can use this software according to the terms and conditions of the Mulan PSL v2.
* You may obtain a copy of Mulan PSL v2 at:
*
*           http://license.coscl.org.cn/MulanPSL2
*
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
* EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
* MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
* See the Mulan PSL v2 for more details.
* -------------------------------------------------------------------------
 * Description: log file for python.
 * Author: ACC SDK
 * Create: 2025
 * History: NA
 */
// clang-format off
// Python.h must be included before any system header.
#include <Python.h>

#include "PyLog.h"

#include <atomic>
#include <mutex>
// clang-format on
namespace PyAcc {
namespace {
std::atomic<const LogCallBacker*> g_logCb{nullptr};
std::mutex g_cbMutex;

/// Set once the interpreter has started finalizing. Py_IsFinalizing() answers
/// the same question on Python >= 3.13 only; this flag gives older interpreters
/// an equivalent shutdown predicate so LogHook returns instead of blocking
/// forever inside PyGILState_Ensure().
std::atomic<bool> g_interpreterFinalizing{false};

void MarkInterpreterFinalizing() { g_interpreterFinalizing.store(true, std::memory_order_release); }

/// Python-callable hook registered through the `atexit` module. Unlike C-level
/// Py_AtExit (which CPython runs at the very end of Py_FinalizeEx, from
/// call_ll_exitfuncs), `atexit` callbacks run near the start of finalization,
/// before modules and threads are torn down — i.e. before a native thread can
/// start blocking in PyGILState_Ensure().
PyObject* OnInterpreterExit(PyObject* /*self*/, PyObject* /*args*/) {
    MarkInterpreterFinalizing();
    Py_RETURN_NONE;
}

PyMethodDef kInterpreterExitDef = {"_acc_mark_interpreter_finalizing", OnInterpreterExit, METH_NOARGS,
                                   "Mark that the Python interpreter has started finalizing."};

/// Best-effort late hook, used only when the `atexit` module is unavailable.
void OnLateInterpreterExit() { MarkInterpreterFinalizing(); }

/// Register the early shutdown hook for the current interpreter. Returns false
/// when `atexit` cannot be imported/used; the caller then falls back to
/// Py_AtExit.
bool RegisterInterpreterExitHook() {
    PyObject* atexit = PyImport_ImportModule("atexit");
    if (atexit == nullptr) {
        PyErr_Clear();
        return false;
    }
    PyObject* callback = PyCFunction_New(&kInterpreterExitDef, nullptr);
    if (callback == nullptr) {
        Py_DECREF(atexit);
        PyErr_Clear();
        return false;
    }
    PyObject* result = PyObject_CallMethod(atexit, "register", "O", callback);
    Py_DECREF(callback);
    Py_DECREF(atexit);
    if (result == nullptr) {
        PyErr_Clear();
        return false;
    }
    Py_DECREF(result);
    return true;
}

void LogHook(Acc::LogLevel level, const char* message, const char* file, int line, const char* function) {
    // AccSDK emits log records from arbitrary native threads: the VDEC
    // hardware callback thread, thread-local engine destructors at thread
    // exit, and other worker threads. None of them own a Python thread state
    // or the GIL. Invoking a Python log callback (the SWIG director created by
    // mm.register_log_conf) from such a thread constructs Python objects
    // without the GIL and corrupts the interpreter heap (observed as
    // "corrupted size vs. prev_size" / "malloc(): invalid size" and SIGSEGV
    // inside PyObject_Malloc). Take the GIL around the callback, and skip it
    // once the interpreter is shutting down.
    const LogCallBacker* callbacker = g_logCb.load(std::memory_order_acquire);
    if (callbacker == nullptr) {
        return;
    }
    if (!Py_IsInitialized()) {
        return;
    }
    if (g_interpreterFinalizing.load(std::memory_order_acquire)) {
        return;
    }
#if PY_VERSION_HEX >= 0x030D0000
    if (Py_IsFinalizing()) {
        return;
    }
#endif
    if (PyGILState_Check()) {
        // A Python thread that still holds the GIL: call directly.
        callbacker->log(level, message, file, line, function);
        return;
    }
    // A native thread (VDEC callback / collector / thread-local destructor at
    // thread exit) with no GIL: acquire it for the duration of the callback.
    PyGILState_STATE gil_state = PyGILState_Ensure();
    callbacker->log(level, message, file, line, function);
    PyGILState_Release(gil_state);
}
}  // namespace
void LogCallBacker::register_log_conf(Acc::LogLevel min_level, const LogCallBacker* callbacker) {
    std::lock_guard<std::mutex> lock(g_cbMutex);
    // A registration means the interpreter is alive again (embedded users can
    // call Py_FinalizeEx and later Py_Initialize): re-arm the shutdown flag.
    g_interpreterFinalizing.store(false, std::memory_order_release);
    // The hook belongs to one interpreter state, so track which one it was
    // registered for: after a finalize/initialize cycle the new interpreter
    // needs its own atexit callback.
    static PyInterpreterState* exitHookInterp = nullptr;
    PyThreadState* tstate = PyThreadState_Get();
    PyInterpreterState* interp = (tstate != nullptr) ? PyThreadState_GetInterpreter(tstate) : nullptr;
    if (interp != nullptr && exitHookInterp != interp) {
        exitHookInterp = nullptr;
        if (RegisterInterpreterExitHook()) {
            exitHookInterp = interp;
        } else if (Py_AtExit(&OnLateInterpreterExit) == 0) {
            exitHookInterp = interp;
        }
    }
    g_logCb.store(callbacker, std::memory_order_release);
    if (callbacker) {
        RegisterLogConf(min_level, &LogHook);
    } else {
        RegisterLogConf(min_level, nullptr);
    }
}
}  // namespace PyAcc
