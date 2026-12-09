# 长视频语义分段（KTS）

本文档适用于 Multimodal SDK 最新发布版本。接口异常通常以 `ValueError`、`TypeError`、`RuntimeError`、`PermissionError` 或 `FileNotFoundError` 抛出。

KTS（Kernel Temporal Segmentation）长视频语义分段提供**与查询无关**的视频语义切分能力：将长视频按内容边界切分为语义连贯的段落，并支持按问题检索相关段落、段内选帧，适配长视频理解的"检索+精读"形态。与查询驱动的 [关键帧提取](./function_reference.md#mmbaseframeselector) 互补。

整体流程：`KtsSegmenter.segment()`（1fps 时间采样 → 远程帧 embedding（L2 归一化，本地缓存）→ KTS 核矩阵动态规划 + λ 自动标定 → 边界对齐 → 短段合并）→ `retrieve()`（问题检索 top-k 段）→ `select_frames()`（段内均匀选帧）。

**依赖说明**：分段功能仅依赖 `numpy` 与 `openai`（懒加载，不使用远程后端时无硬依赖）。

## mm.KtsSegmenter

KTS 语义分段器。生命周期：`__init__`（仅参数校验，不联网、不解码）→ `segment()`（可重复调用，幂等）→ `retrieve()` / `select_frames()` → `close()`。

### KtsSegmenter 构造函数

**功能描述**

创建分段器实例，绑定视频文件与 embedding 后端。构造阶段只做参数校验与文件安全校验，不访问网络、不解码视频。

**函数原型**

```python
KtsSegmenter(
    video_path: str,
    embed_backend: Optional[EmbeddingBackend] = None,
    embed_base_url: Optional[str] = None,
    embed_model_name: str = "Qwen3-VL-Embedding-2B",
    sample_interval_sec: float = 1.0,
    target_segment_duration: float = 60.0,
    min_segment_duration: float = 10.0,
    lambda_penalty: Optional[float] = None,
    boundary_align_window: int = 3,
    cache_dir: Optional[str] = None,
    use_cache: bool = True,
    keep_frames: bool = True,
    jpeg_quality: int = 80,
    batch_size: int = 64,
    embed_workers: int = 4,
    embed_timeout: float = 60.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
)
```

**输入参数说明**

|参数名|数据类型|可选/必选|说明|
|--|--|--|--|
|video_path|str|必选|视频文件路径。要求：存在、常规文件、非软链、属主为当前用户、权限不超过 0640、扩展名 mp4/MP4（与 `mm.video_decode` 安全基线一致）。|
|embed_backend|EmbeddingBackend|可选|预构建的 embedding 后端实例。给出时 `embed_base_url`/`embed_model_name`/`embed_timeout` 被忽略。|
|embed_base_url|str|条件必选|OpenAI 兼容 embedding 服务地址（`http(s)://ip:port/v1`，必须以 `/v1` 结尾）。`embed_backend` 未给出时必填。|
|embed_model_name|str|可选|embedding 服务的 served-model-name。默认 `Qwen3-VL-Embedding-2B`。|
|sample_interval_sec|float|可选|时间采样间隔（秒），默认 1.0（即 1fps，论文基线）。取值 (0, 3600]。|
|target_segment_duration|float|可选|目标段平均时长（秒），驱动 λ 自动标定。默认 60.0。取值 (0, 86400]。|
|min_segment_duration|float|可选|最短段时长（秒），更短的段合并到前一段。默认 10.0。取值 [0, target_segment_duration]，0 表示不合并。|
|lambda_penalty|float|可选|KTS 切分代价系数。`None`（默认）为 19 档网格自动标定（见下文"λ 自动标定"）。|
|boundary_align_window|int|可选|边界对齐窗口（秒），每个切点吸附到窗口内帧间差异峰值。默认 3，0 表示关闭。取值 [0, 10]。|
|cache_dir|str|可选|缓存目录（帧 JPEG + embedding）。默认视频同目录 `.kts_cache`。要求存在且当前用户可写。|
|use_cache|bool|可选|是否使用本地缓存。默认 True。|
|keep_frames|bool|可选|embedding 完成后是否保留帧 JPEG 文件（`select_frames` 需要）。默认 True。|
|jpeg_quality|int|可选|采样帧 JPEG 编码质量。默认 80（精度基线值）。取值 [50, 100]。|
|batch_size|int|可选|embedding 每批帧数（内存控制）。默认 64。|
|embed_workers|int|可选|embedding 并行 worker 数。默认 4（调测最优值）。|
|embed_timeout|float|可选|embedding 单次请求超时（秒），自建后端时透传。默认 60.0。|
|progress_callback|Callable|可选|embedding 进度回调 `callback(done_frames, total_frames)`，每完成一批触发一次；回调抛出的异常仅记录告警、不中断流程。|

**示例**

```python
from mm import KtsSegmenter

seg = KtsSegmenter(
    "/path/video.mp4",
    embed_base_url="http://192.168.9.144:18080/v1",
    progress_callback=lambda done, total: print(f"{done}/{total}"),
)
```

### KtsSegmenter.segment

**功能描述**

执行完整语义分段流水线。幂等：重复调用直接返回内存中的缓存结果。首次调用依次执行：读取视频元信息（`mm.video_info`）→ 1fps 采样与解码（`mm.video_decode` 分批）→ 帧落盘（JPEG）→ 远程 embedding（分批并行，写缓存）→ 差异序列 → λ 标定（如未显式指定）→ KTS DP → 边界对齐 → 短段合并。

**函数原型**

```python
segment() -> SegmentResult
```

**返回值说明**

|数据类型|说明|
|--|--|
|[SegmentResult](#segmentresult)|分段结果，含段列表、视频元信息、有效 λ 与诊断统计。|

**示例**

```python
result = seg.segment()
print(len(result.segments), result.lambda_penalty)
```

### KtsSegmenter.retrieve

**功能描述**

用问题文本检索最相关的 top-k 个段，按时间顺序返回。段表征为段内采样帧 embedding 的均值池化向量（L2 归一化），与问题向量做点积排序。

**函数原型**

```python
retrieve(query: str, top_k: int = 3) -> List[VideoSegment]
```

**输入参数说明**

|参数名|数据类型|可选/必选|说明|
|--|--|--|--|
|query|str|必选|问题文本，非空。多选题等需要拼接选项文本的场景，由调用方自行将选项文本拼入 query。|
|top_k|int|可选|检索段数，正整数。超过段总数时返回全部段，不报错。默认 3。|

**返回值说明**

|数据类型|说明|
|--|--|
|List[VideoSegment]|命中的段列表，按时间升序。|

**示例**

```python
top_segs = seg.retrieve("视频中出现了哪些交通标志", top_k=3)
```

### KtsSegmenter.select_frames

**功能描述**

在给定段内均匀选帧，返回帧 JPEG 文件路径（按时间顺序、去重）。供上层送 VLM。

**函数原型**

```python
select_frames(segments: Sequence[VideoSegment], seg_frames: int = 4,
              max_frames: int = 24) -> List[str]
```

**输入参数说明**

|参数名|数据类型|可选/必选|说明|
|--|--|--|--|
|segments|Sequence[VideoSegment]|必选|段列表（通常取 `retrieve()` 结果），非空。|
|seg_frames|int|可选|每段选帧数，正整数。默认 4。|
|max_frames|int|可选|总帧数上限，正整数。超出时每段预算收缩为 `max(1, max_frames // 段数)`。默认 24。|

**返回值说明**

|数据类型|说明|
|--|--|
|List[str]|帧文件路径列表（升序、去重）。帧文件被清理（`keep_frames=False`）时抛 `RuntimeError`。|

**示例**

```python
frame_paths = seg.select_frames(top_segs, seg_frames=4, max_frames=24)
```

### KtsSegmenter.close

**功能描述**

释放资源（仅关闭自建后端的 HTTP 连接池）。幂等；关闭后再调用任何方法抛 `RuntimeError`。

**函数原型**

```python
close() -> None
```

## SegmentResult

`segment()` 的返回类型。

|属性名|类型|说明|
|--|--|--|
|segments|List[VideoSegment]|段列表：时间升序、无缝、覆盖 [0, 视频时长]。|
|video_duration_sec|float|视频时长（秒），取视频流 duration（容器 duration 兜底）。|
|fps|float|视频帧率。|
|n_sample_frames|int|采样帧总数（含末尾兜底帧）。|
|lambda_penalty|float|生效的 λ（标定结果或用户指定值）。|
|stats|dict|诊断统计：`diff_min`/`diff_max`/`diff_mean`/`diff_std`（帧间差异序列统计）与 `timing`（`decode_s`/`embed_s`/`lambda_s`/`kts_dp_s`/`total_s` 耗时）。|

## VideoSegment

单个语义段。

|属性名|类型|说明|
|--|--|--|
|start_sec|float|段起始时间（秒）。|
|end_sec|float|段结束时间（秒）。|
|n_frames|int|段内采样帧数。|
|frame_indices|List[int]|段内采样帧序号（升序，对应采样时刻序列下标）。|

## mm.OpenAIEmbeddingBackend

内置 OpenAI 兼容 embedding 后端（通常经由 `KtsSegmenter(embed_base_url=...)` 自动构建，也可显式注入）。

**函数原型**

```python
OpenAIEmbeddingBackend(
    base_url: str,
    model_name: str = "Qwen3-VL-Embedding-2B",
    timeout: float = 60.0,
    max_concurrent: int = 32,
    api_key: Optional[str] = None,
)
```

|参数名|数据类型|可选/必选|说明|
|--|--|--|--|
|base_url|str|必选|服务地址，`http(s)://` 开头且以 `/v1` 结尾。|
|model_name|str|可选|served-model-name，非空。|
|timeout|float|可选|单次请求超时（秒），大于 0。|
|max_concurrent|int|可选|图像编码的最大并发请求数，正整数。默认 32。|
|api_key|str|可选|服务鉴权 key。默认 `None`，此时使用占位值 `"EMPTY"`（vLLM 默认不校验鉴权）。|

`encode_images` / `encode_text` 返回前统一做 L2 归一化；图像走 vLLM Chat Embeddings 协议，文本走标准 `/embeddings` 接口。

## mm.video_info

**功能描述**

读取视频元信息（帧率、总帧数、时长），不解码。文件校验规则与 `mm.video_decode` 一致。

**函数原型**

```python
video_info(video_path: str | bytes) -> dict
```

**返回值说明**

|数据类型|说明|
|--|--|
|dict|`{"fps": float, "n_frames": int, "duration_sec": float}`。`duration_sec` 取视频流 duration（容器 duration 兜底），不是 `n_frames / fps`。|

## λ 自动标定

`lambda_penalty=None` 时启用：在 19 档对数线性混合网格（1e-4 ~ 10，悬崖区 0.05~0.7 加密）上全链扫描（DP → 对齐 → 转段 → 合并，统计合并后段数），按"连续相同段数"分组；目标段数 `n_target = round(时长 / target_segment_duration)`，有效组取段数在 `[max(1, n_target//2), max(lo+1, n_target*2)]` 内者；有效组中选**最长平台**（平局取段数少），λ 取该组**首个（最小）λ**；无有效组时回退**最接近 n_target** 的 λ。标定结果记录在 `SegmentResult.lambda_penalty` 与日志中。

## 异常一览

|异常|触发场景|
|--|--|
|TypeError|参数类型错误（如 `video_path` 非 str、`progress_callback` 不可调用等）。|
|ValueError|参数取值越界（区间见参数表）；`embed_base_url` 缺失或格式错误；`retrieve`/`select_frames` 参数非法。|
|FileNotFoundError|视频文件不存在；`cache_dir` 不存在。|
|PermissionError|视频为软链/非常规文件/属主不符/权限超过 0640；`cache_dir` 不可写。|
|RuntimeError|视频元信息非法（fps/帧数/时长 ≤ 0）；后端服务错误（含 HTTP 状态码与响应体摘要）；`segment()` 前调用 `retrieve()`/`select_frames()`；对象已关闭；帧文件缺失时调用 `select_frames()`。|

## 完整示例

```python
from mm import KtsSegmenter

seg = KtsSegmenter(                                   # ① 创建分段器（只校验，不联网不解码）
    "/path/video.mp4",
    embed_base_url="http://192.168.9.144:18080/v1",
    progress_callback=lambda d, t: print(f"{d}/{t}"),  # embedding 进度回调（可选）
)
result = seg.segment()                                # ② 语义分段（缓存命中秒级返回）
top_segs = seg.retrieve("视频中出现了哪些交通标志", top_k=3)   # ③ 检索 top-3 相关段
frame_paths = seg.select_frames(top_segs, seg_frames=4, max_frames=24)  # ④ 段内选帧
# ⑤ 上层将 frame_paths 编码后送 VLM 问答（参考 examples/KTS/kts_qa_example.py）
seg.close()                                           # ⑥ 释放后端资源（幂等）
```
