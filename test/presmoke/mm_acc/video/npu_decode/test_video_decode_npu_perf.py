"""NPU VDEC hardware decode performance regression tests.

These tests establish latency baselines for the `device="npu"` video decode
path (Ascend VDEC hardware decoder).  They mirror the CPU performance tests
in ``test_video_decode_perf.py`` but use ``device="npu"``.

IMPORTANT — NPU has no random access:
    VDEC decodes the stream sequentially and cannot seek to target frames.
    So sampling N frames from a long video still decodes the ENTIRE video
    (only the requested frames are colour-converted).  As a result the NPU
    baselines here are governed by the FULL video duration, NOT the sample
    count — which is why they are much larger than the CPU seek-based
    baselines in ``test_video_decode_perf.py`` (the CPU path only decodes the
    keyframe segments around the target frames).

Baseline calibration (480p, measured full-decode rate ~1800 fps — close to the
VDEC hardware ceiling at this resolution, largely content-independent):
    - 480p 10fps 300s = 3000 frames,  full decode ~1.7s -> baseline 3.0s
    - 480p 60fps 300s = 18000 frames, full decode ~10s  -> baseline 18s

Each test warms up once (first call loads the VDEC engine + creates the
channel) and then measures latency over a few repeats.  Regression threshold
is baseline × 1.1, matching the CPU convention.

Prerequisites:
    - Ascend NPU (910B+) + CANN 8.5.1+
    - ASCEND_RT_VISIBLE_DEVICES set to a valid device
    - Test videos in TEST_HW_USER_VIDEO_PATH (same as CPU tests)

Environment variables:
    ACC_VIDEO_NPU_DEVICE_ID  NPU device id (default 0)
"""

import os
import os.path
import time
import logging
from mm import video_decode
from mm_test.common import TEST_HW_USER_VIDEO_PATH

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEVICE_NPU = "npu"


def npu_video_decode_perf(video_name, frame_id, frame_num, repeat=10):
    """Measure NPU VDEC decode latency for a single video.

    Args:
        video_name: Filename under TEST_HW_USER_VIDEO_PATH.
        frame_id: Set of target frame indices (empty list = use frame_num).
        frame_num: Number of frames to sample (used when frame_id is empty).
        repeat: Number of timed iterations (after 1 warmup).

    Returns:
        Average latency in seconds.
    """
    file_path = os.path.join(TEST_HW_USER_VIDEO_PATH, video_name)
    expected_frames = len(frame_id) if frame_id else frame_num
    durations = []
    frame_total = []

    # Warm up — first call loads VDEC engine + creates channel.
    video_decode(file_path, DEVICE_NPU, frame_id, frame_num)

    for _ in range(repeat):
        start = time.time()
        mm_images = video_decode(file_path, DEVICE_NPU, frame_id, frame_num)
        end = time.time()
        # A silent partial decode (e.g. truncated NPU output) must not pass the
        # latency baseline as if it had produced the requested frames.
        assert len(mm_images) == expected_frames, (
            f"{file_path}: requested {expected_frames} frames, got {len(mm_images)}"
        )
        durations.append(end - start)
        frame_total.append(len(mm_images))

    average_delay = sum(durations) / repeat
    frame_single = sum(frame_total) / repeat

    msg = f"Durations list: {durations}"
    logger.info(msg)
    msg = (
        f"NPU video decode performance - File: {file_path}, Repeat: {repeat}, "
        f"Cumulative Frames: {sum(frame_total)}, Average Frames per Run: {frame_single}, "
        f"Average Latency: {average_delay:.6f} s"
    )
    logger.info(msg)

    return average_delay


def test_480p_10fps_5min_600_num():
    """NPU VDEC latency for 480p / 10fps / 5min video, 600 frames requested.

    NPU has no random access: 600 frames requested still means a full decode
    of all 3000 frames (~2-3s on synthetic 480p, more on real content).
    """
    video_name = '480p_10fps_300s.mp4'
    frame_id = []
    frame_num = 600
    delay = npu_video_decode_perf(video_name=video_name, frame_id=frame_id, frame_num=frame_num, repeat=2)
    # Baseline: 4.0 s (full decode of a 3000-frame 480p video; ~1780 fps
    # measured decode rate with headroom for real-world content).
    # Regression threshold = baseline × 1.1 = 4.4 s.
    assert delay < (4.0 * 1.1)


def test_480p_60fps_5min_32_num():
    """NPU VDEC latency for 480p / 60fps / 5min video, 32 frames requested.

    NPU has no random access: 32 frames requested still means a full decode
    of all 18000 frames (~10-20s on synthetic 480p, more on real content).
    """
    video_name = '480p_60fps_300s.mp4'
    frame_id = []
    frame_num = 32
    delay = npu_video_decode_perf(video_name=video_name, frame_id=frame_id, frame_num=frame_num, repeat=3)
    # Baseline: 25 s (full decode of an 18000-frame 480p video; ~1800 fps
    # measured decode rate with headroom for real-world content).
    # Regression threshold = baseline × 1.1 = 27.5 s.
    assert delay < (25.0 * 1.1)
