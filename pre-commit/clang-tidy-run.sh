#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# MultimodalSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# Run clang-tidy with include paths required by AccSDK and acc_data.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ACC_SDK="${ROOT}/AccSDK"
ACC_DATA_CPP="${ACC_SDK}/acc_data/src/cpp"

CLANG_TIDY="${CLANG_TIDY:-clang-tidy}"
if ! command -v "${CLANG_TIDY}" >/dev/null 2>&1 && [ -x /opt/llvm/bin/clang-tidy ]; then
    CLANG_TIDY=/opt/llvm/bin/clang-tidy
fi

if ! command -v "${CLANG_TIDY}" >/dev/null 2>&1; then
    echo "clang-tidy not found; install clang-tidy or set CLANG_TIDY" >&2
    exit 1
fi

is_excluded_path() {
    [[ "$1" =~ (^|/)(build|test|tests|third_party|3rdparty)(/|$) ]]
}

# Drop diagnostics (and their trailing notes) from vendor trees under 3rdparty/ or third_party/.
filter_3rdparty_diagnostics() {
    awk '
        /^Error while processing / {
            if ($0 ~ /\/(3rdparty|third_party)\//) {
                skip_block = 1
                pending_error = ""
                next
            }
            pending_error = $0
            next
        }
        /^error: too many errors emitted/ {
            next
        }
        /^[^ ]+:[0-9]+:[0-9]+:/ {
            if ($0 ~ /: note:/) {
                if (skip_block) {
                    next
                }
                print
                next
            }
            if ($1 ~ /\/(3rdparty|third_party)\//) {
                skip_block = 1
                next
            }
            if (pending_error != "") {
                print pending_error
                pending_error = ""
            }
            skip_block = 0
            print
            next
        }
        skip_block { next }
        { print }
    '
}

EXTRA_ARGS=(
    --config-file="${ROOT}/.clang-tidy"
    --quiet
    # LLVM Regex is POSIX ERE (no PCRE lookaround); rely on AWK to drop 3rdparty diagnostics.
    --header-filter='.*'
)

add_include() {
    if [ -d "$1" ]; then
        EXTRA_ARGS+=(--extra-arg=-I"$1")
    fi
}

add_system_include() {
    if [ -d "$1" ]; then
        EXTRA_ARGS+=(--extra-arg=-isystem"$1")
    fi
}

# AccSDK public headers
add_include "${ACC_SDK}/include"
add_include "${ACC_SDK}/source/inc"
add_include "${ACC_SDK}/source/py/include"

# acc_data internal headers (resolves common/*.h, operator/*.h, etc.)
add_include "${ACC_DATA_CPP}"
add_include "${ACC_DATA_CPP}/interface"

# Third-party / toolkit headers (use -isystem to avoid tidy noise in vendor code)
add_system_include "${ACC_SDK}/opensource/libjpeg-turbo/include"
add_system_include "${ACC_SDK}/opensource/FFmpeg/include"
add_system_include "${ACC_SDK}/opensource/soxr/include"
add_system_include "${ACC_SDK}/acc_data/3rdparty/pybind/pybind11/include"

ASCEND_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
add_system_include "${ASCEND_HOME}/acllib/include"
add_system_include /usr/local/Ascend/driver

PYTHON_INCLUDE="${PYTHON_INCLUDE:-}"
if [ -z "${PYTHON_INCLUDE}" ]; then
    PYTHON_INCLUDE="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null || true)"
fi
if [ -n "${PYTHON_INCLUDE}" ] && [ -d "${PYTHON_INCLUDE}" ]; then
    add_system_include "${PYTHON_INCLUDE}"
fi

ACC_SDK_TARGETS=()
ACC_DATA_TARGETS=()
for file in "$@"; do
    if is_excluded_path "${file}"; then
        continue
    fi
    case "${file#"${ROOT}/"}" in
        AccSDK/acc_data/*) ACC_DATA_TARGETS+=("${file}") ;;
        *) ACC_SDK_TARGETS+=("${file}") ;;
    esac
done

run_tidy() {
    local build_dir="$1"
    shift
    if [ "$#" -eq 0 ]; then
        return 0
    fi
    if [ ! -f "${build_dir}/compile_commands.json" ]; then
        echo "Missing ${build_dir}/compile_commands.json. Build the project before running clang-tidy." >&2
        return 1
    fi

    local status=0 output filtered
    output="$("${CLANG_TIDY}" "${EXTRA_ARGS[@]}" -p "${build_dir}" "$@" 2>&1)" || status=$?
    filtered="$(printf '%s\n' "${output}" | filter_3rdparty_diagnostics)"

    if [ -n "${filtered}" ]; then
        printf '%s\n' "${filtered}"
    fi

    # WarningsAsErrors still applies to the complete translation unit.
    if grep -qE ':[0-9]+:[0-9]+: error:' <<< "${filtered}"; then
        return 1
    fi

    if [ "${status}" -ne 0 ]; then
        if [ -z "${filtered}" ] && [ -n "${output}" ]; then
            printf '%s\n' "${output}" >&2
        fi
        echo "clang-tidy failed with exit code ${status}" >&2
        return 1
    fi
}

status=0
run_tidy "${ACC_SDK}/build" "${ACC_SDK_TARGETS[@]}" || status=1
run_tidy "${ACC_SDK}/acc_data/build" "${ACC_DATA_TARGETS[@]}" || status=1
exit "${status}"
