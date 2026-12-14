# 版本说明

## 关键特性

- SCC视觉 Token 压缩：按语义相似度聚合视觉 embedding 并同步调整 image/video placeholder 数量，在尽量保持模型效果的前提下减少视觉 Token 数量、提升多模态推理吞吐。
- 图片、视频解码与预处理加速：SDK提供高性能的图片、视频解码与预处理，降低多模态推理的预处理时延。
- 关键帧筛选：基于文本-图像相似度筛选与查询最相关的离散关键帧，支持在连续场景区间内自适应重采样，提升视频问答、目标出现时间定位的上下文召回。
- 自动寻优与多尺度重采样：提供基于Video RAG的视频理解与问答参考设计，覆盖帧提取、音频提取、ASR、OCR、目标检测、语义检索、重排序与 Prompt 组装，提升长视频问答的上下文召回与生成效果。

## 版本配套说明

### 产品版本信息

| 项目 | 内容 |
| -- | -- |
| 产品名称 | Multimodal SDK |
| 产品版本 | 26.3.0 |
| 版本类型 | Release 版本 |

### 相关产品版本配套说明

| 产品名称 | 版本 |
| -- | -- |
| Ascend HDK | 26.3.0 |
| CANN | 9.3.0 |

## 版本兼容性说明

> [!NOTE]
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。

**表 1** Multimodal SDK与CANN版本兼容

<table style="table-layout: fixed; width: 443px"><colgroup>
<col style="width: 156px">
<col style="width: 98px">
<col style="width: 98px">
<col style="width: 98px">
<col style="width: 98px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Multimodal SDK</th>
    <th colspan="4" style="text-align: center;">CANN版本</th>
  </tr>
  <tr>
    <th>9.0.0</th>
    <th>9.1.0</th>
    <th>9.2.0</th>
    <th>9.3.0</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>26.0.0</td>
    <td>Y</td>
    <td>/</td>
    <td>/</td>
    <td>/</td>
  </tr>
  <tr>
    <td>26.1.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>/</td>
    <td>/</td>
  </tr>
  <tr>
    <td>26.2.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>/</td>
  </tr>
  <tr>
    <td>26.3.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
</tbody>
</table>

**表 2** Multimodal SDK与Ascend HDK版本兼容

<table style="table-layout: fixed; width: 443px"><colgroup>
<col style="width: 156px">
<col style="width: 98px">
<col style="width: 98px">
<col style="width: 98px">
<col style="width: 98px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Multimodal SDK</th>
    <th colspan="4" style="text-align: center;">Ascend HDK版本</th>
  </tr>
  <tr>
    <th>26.0.RC1</th>
    <th>26.1.0</th>
    <th>26.2.0</th>
    <th>26.3.0</th>
  </tr></thead>
<tbody>
  <tr>
    <td>26.0.0</td>
    <td>Y</td>
    <td>/</td>
    <td>/</td>
    <td>/</td>
  </tr>
  <tr>
    <td>26.1.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>/</td>
    <td>/</td>
  </tr>
  <tr>
    <td>26.2.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>/</td>
  </tr>
  <tr>
    <td>26.3.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
</tbody>
</table>

## 版本使用注意事项

无

## 更新说明

### 新增特性

无

### 业务接口变更

**Multimodal SDK**

无

### 关键特性变更

**Multimodal SDK**

无

### 已解决的问题

无

### 遗留问题

无

## 升级影响

### 升级过程对现行系统的影响

无

### 升级后对现行系统的影响

无

## 26.3.0版本配套文档

| 文档名称 | 内容简介 | 更新说明 |
| -- | -- | -- |
| 《[Multimodal SDK 26.3.0 用户指南](./04_user_guide/user_guide.md)》 | 主要包括 Multimodal SDK 图片处理、视频处理和音频处理典型场景的基础预处理接口使用样例与操作指导。 | 变更详见《[Multimodal SDK 26.3.0 用户指南](./04_user_guide/user_guide.md)》。 |

## 病毒扫描结果

病毒扫描通过。

## 漏洞修补列表

无

## 修订记录

**表 3**

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-12 | 第一次正式发布。 |
