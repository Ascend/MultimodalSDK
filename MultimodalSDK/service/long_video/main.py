#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
#  This file is part of the MultimodalSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MultimodalSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#           http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Service entry point: ``python -m service.long_video.main``.

Environment variables (prefix LONG_VIDEO_): see ``config.ServiceConfig``.
Startup runs the deployment gate (``ServiceConfig.validate``): the service
refuses to start when the shared root is unusable (RFC §11-5).

The API has no authentication, so it binds to ``127.0.0.1`` by default instead
of exposing every interface. Container / cross-host deployments must set
``LONG_VIDEO_HOST=0.0.0.0`` and put an authenticating gateway in front.
"""

import logging
import os

from .app import create_app
from .config import ServiceConfig


def main() -> None:
    # 服务自身观测日志（segment_runner 的 [LV-*] 系列 tag）：uvicorn 只配置自己的
    # logger，root 无 handler 时 INFO 会被吞掉，须显式 basicConfig 落到 stdout
    # （经 nohup 重定向进 lv_service.log）
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    config = ServiceConfig.from_env()
    config.validate()  # deployment gate: shared_root write-read loopback + embed url

    import uvicorn

    app = create_app(config)
    uvicorn.run(
        app,
        # 无鉴权接口，默认只监听回环地址；容器/跨主机部署显式设置 LONG_VIDEO_HOST=0.0.0.0
        host=os.environ.get("LONG_VIDEO_HOST", "127.0.0.1"),
        port=int(os.environ.get("LONG_VIDEO_PORT", "8090")),
        log_level=os.environ.get("LONG_VIDEO_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
