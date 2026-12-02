#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# MultimodalSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

set -e
serviceName=$1


# 读取变更文件列表
MODIFY_FILE="change.txt"
FILE_ARRAY=()
exec 3< "${MODIFY_FILE}"
while IFS= read -r raw_line <&3 || [[ -n "${raw_line}" ]]; do
    fp=$(echo "${raw_line}" | sed -e 's/^"//' -e 's/"$//' -e 's/^[ \t]*//' -e 's/[ \t]*$//')
    if [[ -n "${fp}" ]]; then
        FILE_ARRAY+=("${fp}")
    fi
done
exec 3<&-

# 收集仍存在的 C/C++ 源文件和头文件，交给 clang-tidy hook。
CHECK_ARRAY=()
for file in "${FILE_ARRAY[@]}"; do
    if [[ "${file}" =~ [.](h|hpp|cpp|cc|cxx|c)$ && -f "${serviceName}/${file}" ]]; then
        CHECK_ARRAY+=("${file}")
    fi
done

if [[ ${#CHECK_ARRAY[@]} -eq 0 ]]; then
    echo "INFO: 本次变更没有可检查的 C/C++ 源文件或头文件"
    exit 0
fi

echo "===== 开始安装 clang-tidy 并执行静态检测 ====="
ARCH=$(uname -m)
echo "检测到架构: ${ARCH}"

# 根据架构选择包名
if [[ "${ARCH}" == "x86_64" ]]; then
    PKG_NAME="LLVM-22.1.8-Linux-X64.tar.xz"
elif [[ "${ARCH}" == "aarch64" ]]; then
    PKG_NAME="LLVM-22.1.8-Linux-ARM64.tar.xz"
else
    echo "ERROR: 不支持的架构 ${ARCH}"
    exit 1
fi

# 下载地址
RAW_URL="https://mindcluster.obs.cn-north-4.myhuaweicloud.com/blueImageDependency/clang-tidy/22.1.8/${PKG_NAME}"
DOWNLOAD_URL="${RAW_URL}"

echo "准备下载包: ${PKG_NAME}"
wget -q --no-host-directories -c --no-check-certificate "${DOWNLOAD_URL}"

mkdir -p clang-tools
# 解压
tar -Jxf "${PKG_NAME}" -C ./clang-tools --strip-components=1

export CLANG_TIDY="${ATOMGIT_WORKSPACE}/clang-tools/bin/clang-tidy"
"${CLANG_TIDY}" --version

cd "./${serviceName}"
echo "待检测 C/C++ 文件总数：${#CHECK_ARRAY[@]}"
bash ./pre-commit/clang-tidy-run.sh "${CHECK_ARRAY[@]}"
