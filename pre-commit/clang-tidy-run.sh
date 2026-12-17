#!/usr/bin/env bash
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

is_3rdparty_path() {
    case "$1" in
        */3rdparty/* | */third_party/*) return 0 ;;
        *) return 1 ;;
    esac
}

# A TU that directly includes an acl/*.h header cannot be parsed without CANN
# headers. Detect this from the source itself instead of relying on clang's
# (English) diagnostic wording, which can change across versions/locales.
includes_acl_header() {
    grep -qE '^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"]acl/' "$1"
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
    # Incremental gating: an empty-anchored regex matches no header paths, so
    # diagnostics fire only for the main files passed as arguments (their
    # diagnostics are always shown regardless of this filter). Legacy debt in
    # unchanged headers included by the TU no longer blocks incremental PRs.
    --header-filter='^$'
)

# Language flags are applied per file. Headers (.h) are otherwise inferred as C
# by clang, which rejects '-std=c++17' and cannot find C++ headers (<cstdint>),
# so force C++ for headers and C++ sources. Keep '.c' files as C so C-specific
# diagnostics are preserved. '--extra-arg-before' places the flag ahead of the
# driver's extension-based language inference.
run_clang_tidy() {
    local file="$1"
    local -a lang_args=()
    case "${file}" in
        *.c) lang_args+=(--extra-arg-before=-xc) ;;
        *) lang_args+=(--extra-arg-before=-xc++ --extra-arg-before=-std=c++17) ;;
    esac
    RUN_STATUS=0
    RUN_OUTPUT="$("${CLANG_TIDY}" "${EXTRA_ARGS[@]}" "${lang_args[@]}" "${file}" 2>&1)" || RUN_STATUS=$?
    RUN_FILTERED="$(printf '%s\n' "${RUN_OUTPUT}" | filter_3rdparty_diagnostics)"
}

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
add_system_include "${ACC_SDK}/acc_data/3rdparty/gtest/googletest/googletest/include"
add_system_include "${ACC_SDK}/acc_data/3rdparty/gtest/googletest/googlemock/include"

# Locate acl/acl.h across CANN 8/9 layouts and install roots.
acl_include=""
for root in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" /usr/local/Ascend/ascend-toolkit/latest \
    /usr/local/Ascend/cann /usr/local/Ascend/cann-*; do
    [ -d "${root}" ] || continue
    for inc in include acllib/include x86_64-linux/include aarch64-linux/include runtime/include; do
        if [ -f "${root}/${inc}/acl/acl.h" ]; then
            acl_include="${root}/${inc}"
            break 2
        fi
    done
done
if [ -z "${acl_include}" ]; then
    header="$(find /usr/local/Ascend -maxdepth 6 -type f -path '*/acl/acl.h' -print -quit 2>/dev/null || true)"
    [ -n "${header}" ] && acl_include="$(dirname "$(dirname "${header}")")"
fi
CANN_HEADERS_AVAILABLE=0
if [ -n "${acl_include}" ]; then
    add_system_include "${acl_include}"
    CANN_HEADERS_AVAILABLE=1
fi
add_system_include /usr/local/Ascend/driver

PYTHON_INCLUDE="${PYTHON_INCLUDE:-}"
if [ -z "${PYTHON_INCLUDE}" ]; then
    PYTHON_INCLUDE="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null || true)"
fi
if [ -n "${PYTHON_INCLUDE}" ] && [ -d "${PYTHON_INCLUDE}" ]; then
    add_system_include "${PYTHON_INCLUDE}"
fi

if [ -f "${ROOT}/compile_commands.json" ]; then
    EXTRA_ARGS+=(-p "${ROOT}")
fi

TARGETS=()
for file in "$@"; do
    [ -n "${file}" ] || continue
    if is_3rdparty_path "${file}"; then
        continue
    fi
    TARGETS+=("${file}")
done

# Guard: only hand real files to clang-tidy. Callers in CI pipelines may pass
# empty strings or non-file entries; an empty list exits cleanly instead of
# letting clang-tidy fail with "no input files specified".
VALID_TARGETS=()
for file in "${TARGETS[@]}"; do
    if [ -n "${file}" ] && [ -f "${file}" ]; then
        VALID_TARGETS+=("${file}")
    fi
done
if [ "${#VALID_TARGETS[@]}" -eq 0 ]; then
    echo "no valid C/C++ target files; skip clang-tidy" >&2
    exit 0
fi
TARGETS=("${VALID_TARGETS[@]}")

if [ "${#TARGETS[@]}" -eq 0 ]; then
    exit 0
fi

if [ "${CANN_HEADERS_AVAILABLE}" -eq 1 ]; then
    TIDY_FAILED=0
    for file in "${TARGETS[@]}"; do
        run_clang_tidy "${file}"

        if [ -n "${RUN_FILTERED}" ]; then
            printf '%s\n' "${RUN_FILTERED}"
        fi

        # Fail on errors only, including clang's 'fatal error:' form.
        # WarningsAsErrors elevates gated checks; naming stays advisory.
        if printf '%s\n' "${RUN_FILTERED}" | grep -qE ':[0-9]+:[0-9]+: (fatal )?error:'; then
            TIDY_FAILED=1
            continue
        fi

        # Non-zero without diagnostic lines => tool/config failure (do not silently pass).
        if [ "${RUN_STATUS}" -ne 0 ]; then
            if [ -z "${RUN_FILTERED}" ] && [ -n "${RUN_OUTPUT}" ]; then
                printf '%s\n' "${RUN_OUTPUT}" >&2
            fi
            echo "clang-tidy failed with exit code ${RUN_STATUS} for ${file}" >&2
            TIDY_FAILED=1
        fi
    done
    if [ "${TIDY_FAILED}" -ne 0 ]; then
        exit 1
    fi
else
    # CANN/ACL headers are unavailable in this environment (for example the
    # remote pre-commit runner). TUs that include acl/*.h cannot be parsed and
    # would emit bogus clang-diagnostic-errors, so skip only those files and
    # keep gating the rest. A machine with CANN installed runs the full check
    # in the branch above.
    #
    # Known trade-off: ACL-dependent headers are skipped here, and the CI
    # build-side gate only receives source extensions (cpp/cc/cxx/c), so a
    # header-only change is not clang-tidy-gated in either place. This is
    # accepted because such headers cannot be parsed without CANN headers; if
    # that becomes unacceptable, add .h* to the build-side CHECK_ARRAY or run
    # this hook on a runner with CANN installed.
    echo "warning: CANN acl headers not found; skipping ACL-dependent C/C++ files" >&2
    TIDY_FAILED=0
    for file in "${TARGETS[@]}"; do
        # Source-based detection is authoritative; the diagnostic text below is
        # only a fallback for indirect includes.
        acl_dependent=0
        if includes_acl_header "${file}"; then
            acl_dependent=1
        fi

        run_clang_tidy "${file}"

        if [ "${acl_dependent}" -eq 1 ] || printf '%s\n' "${RUN_FILTERED}" | grep -qE "'acl/[^']*' file not found"; then
            # Keep diagnostics unrelated to the missing CANN header visible.
            ACL_RESIDUAL="$(printf '%s\n' "${RUN_FILTERED}" | grep -vE "'acl/[^']*' file not found" || true)"
            if [ -n "${ACL_RESIDUAL}" ]; then
                printf '%s\n' "${ACL_RESIDUAL}" >&2
            fi
            # Skip only when every error is caused by the missing ACL headers;
            # a residual real error (including 'fatal error:') must still fail.
            if printf '%s\n' "${ACL_RESIDUAL}" | grep -qE ':[0-9]+:[0-9]+: (fatal )?error:'; then
                echo "real error(s) in ACL-dependent file (not skipped): ${file}" >&2
                TIDY_FAILED=1
            else
                echo "skip (CANN headers unavailable): ${file}" >&2
            fi
            continue
        fi
        if [ -n "${RUN_FILTERED}" ]; then
            printf '%s\n' "${RUN_FILTERED}"
        fi
        if printf '%s\n' "${RUN_FILTERED}" | grep -qE ':[0-9]+:[0-9]+: (fatal )?error:'; then
            TIDY_FAILED=1
            continue
        fi
        if [ "${RUN_STATUS}" -ne 0 ]; then
            if [ -z "${RUN_FILTERED}" ] && [ -n "${RUN_OUTPUT}" ]; then
                printf '%s\n' "${RUN_OUTPUT}" >&2
            fi
            echo "clang-tidy failed with exit code ${RUN_STATUS} for ${file}" >&2
            TIDY_FAILED=1
        fi
    done
    if [ "${TIDY_FAILED}" -ne 0 ]; then
        exit 1
    fi
fi
