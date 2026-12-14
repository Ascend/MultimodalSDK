# 样例和指导

本文通过图片、视频和音频三个典型场景，说明Multimodal SDK的基础预处理接口使用方式。整体流程如下：

<img src="../figures/user_guide_overview_flow.svg" alt="样例和指导整体流程：准备输入数据后选择处理场景，根据图片、视频、音频对应进行读取和预处理操作" width="1200"/>

## 使用前准备

- 本文档适用于Multimodal SDK最新发布版本，建议使用Python 3.10或3.12。
- 请先完成[快速入门](../02_quickstart/quickstart.md)或[安装部署](../03_installation_guide/installation_guide.md)，确认 `import mm` 成功。
- 图片示例需要安装 `matplotlib`，仅用于展示处理结果：`pip3 install matplotlib`。
- 示例文件权限不应高于640。图片当前支持jpg/jpeg，视频当前支持mp4，音频当前支持wav。
- 建议在Jupyter中运行文中样例，可直观查看处理结果。以下脚本一键完成“启动容器 → 安装依赖 → 启动Jupyter”（镜像与设备挂载与[快速入门](../02_quickstart/quickstart.md)一致，设备编号按实际NPU调整）：

  ```bash
  # 1. 启动容器（若已存在先删除：docker stop multimodal_container && docker rm multimodal_container）
  docker run \
      --name multimodal_container \
      --device /dev/davinci0 \
      --device /dev/davinci_manager \
      --device /dev/devmm_svm \
      --device /dev/hisi_hdc \
      -v /usr/local/dcmi:/usr/local/dcmi \
      -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
      -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
      -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
      -v /etc/ascend_install.info:/etc/ascend_install.info \
      -p 8888:8888 \
      -itd multimodalsdk:26.2.0-cann9.2.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12-aarch64 bash

  # 2. 进入容器，安装依赖并启动 Jupyter
  docker exec -it multimodal_container bash -c '
  pip3 install --no-cache-dir jupyterlab matplotlib
  export MULTIMODAL_SDK_HOME="/usr/local/multimodal"
  source ${MULTIMODAL_SDK_HOME}/script/set_env.sh
  jupyter lab --no-browser --port=8888 --ip=0.0.0.0 --allow-root
  '
  ```

  启动后终端会打印访问地址（含token），形如 `http://127.0.0.1:8888/lab?token=xxxx`。在宿主机浏览器中打开该地址（容器已通过`-p 8888:8888`映射端口，本机直接访问 `http://127.0.0.1:8888/lab?token=xxxx` 即可），新建Notebook，将文中样例代码复制进去执行。

## 图片处理

以下是一个简单的参考样例，通过多模态SDK的Image类读取图像，并进行缩放、裁剪，最后转化为通用的NumPy数组展示上述操作的效果。

<img src="../figures/user_guide_image_flow.svg" alt="图片处理流程：通过Image类读取图像，并进行缩放、裁剪，最后转化为通用的NumPy数组" width="1200"/>

```python
import mm  # 引入多模态SDK包
import matplotlib.pyplot as plt  # 仅做图像展示使用
from matplotlib.patches import Rectangle  # 仅做图像展示使用，用于绘制矩形框

dog_img = mm.Image.open("/data/test.jpg")  # 通过多模态Image类，从实际文件构造Image变量（注意文件权限不能超过640）
dog_resized_img = dog_img.resize((480, 480), mm.Interpolation.BICUBIC, mm.DeviceMode.CPU)  # 使用双三次插值算法在CPU模式下对图像进行缩放
dog_cropped_img = dog_resized_img.crop(100, 100, 300, 300, mm.DeviceMode.CPU)  # 基于缩放后的图像使用CPU模式进行裁剪

resized_np = dog_resized_img.numpy()  # 将缩放的图像转化为 NumPy 数组，方便后续对其进行展示
cropped_np = dog_cropped_img.numpy()  # 将裁剪的图像转化为 NumPy 数组，方便后续对其进行展示
original_dog = dog_img.numpy()  # 将构造的原图像转化为 NumPy 数组，方便后续对其进行展示

# 以下为展示图像代码
h_orig, w_orig = original_dog.shape[:2]
h_resize, w_resize = resized_np.shape[:2]
h_crop, w_crop = cropped_np.shape[:2]

fig, axes = plt.subplots(1, 3, figsize=(15, 5),
                         gridspec_kw={'width_ratios': [w_orig, w_resize, w_crop]})

# 准备数据
images = [original_dog, resized_np, cropped_np]
titles = [
    f"Original\n{w_orig}×{h_orig}",
    f"Resized\n{w_resize}×{h_resize}",
    f"Cropped\n{w_crop}×{h_crop}"
]

# 循环显示
for ax, img, title in zip(axes, images, titles):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis('off')
    rect = Rectangle((0, 0), 1, 1, transform=ax.transAxes, linewidth=3, edgecolor='black', facecolor='none', clip_on=False)
    ax.add_patch(rect)

plt.tight_layout()
plt.show()
```

![图片处理结果](../figures/zh-cn_image_0000002433291540.png)

## 视频处理

多模态SDK的视频解码接口支持两种参数设置方式，用户可按需选择。`frame_indices` 的类型为 `set`，表示期望解码的视频帧ID集合；`sample_num` 表示当 `frame_indices` 为空时均匀采样的目标帧数。若 `frame_indices` 非空，接口优先按指定帧ID解码，`sample_num` 不再生效。

- 如果传入了**期望解码的视频帧ID**集合且其内容合法，SDK会根据这些帧ID进行解码，返回的image对象列表长度与帧ID集合大小一致。
- 如果帧ID集合为空，则可以通过**期望解码后获取的总帧数**参数进行设置，此时接口会从视频中均匀采样指定数量的帧，最终返回的image对象列表长度等于设定的帧数。

<img src="../figures/user_guide_video_flow.svg" alt="视频处理流程：输入视频文件后设置文件权限，当视频帧ID列表非空时，按指定帧解码并返回对应帧列表；当视频帧ID列表为空时，进行均匀采样并返回指定数量的目标帧列表，最终均需检查返回列表长度" width="1200"/>

1. 克隆仓库并拉取测试数据。测试视频位于仓库根目录下的 `AccSDK/test/data/videos/video_1min_30fps.mp4`。

   ```bash
    git clone https://gitcode.com/Ascend/MultimodalSDK.git
    cd MultimodalSDK && git lfs pull
   ```

2. 传入目标解码的帧ID集合，得到的返回值列表大小为传入的帧ID集合大小。可以使用：

   ```python
   from mm import video_decode
   import os

   norm_file_path = "/path/to/video_1min_30fps.mp4"  # 要解码的视频文件地址
   os.chmod(norm_file_path, 0o640)  # 修改权限
   frame_indices = {0, 48, 96, 145, 193, 241}
   mm_images = video_decode(norm_file_path, "cpu", frame_indices)
   print(f"mm_images count: {len(mm_images)}")
   ```

3. 传入目标解码的帧ID集合为空，传入期望解码后获取的总帧数，得到的返回值列表大小为传入的期望解码后获取的总帧数大小。

   ```python
   from mm import video_decode
   import os

   norm_file_path = "/home/test/xxx.mp4"  # 要解码的视频文件地址
   os.chmod(norm_file_path, 0o640)  # 修改权限
   mm_images = video_decode(norm_file_path, "cpu", set(), 10)
   print(f"mm_images count: {len(mm_images)}")
   ```

## 音频处理

以下示例演示单音频文件加载与批量加载：

<img src="../figures/user_guide_audio_flow.svg" alt="音频处理流程：准备wav输入，可以通过单文件路径、文件路径列表或目录路径三种方式输入，均通过load_audio函数处理，之后可指定sr重采样或保持默认采样率返回音频数据和采样率" width="1200"/>

可以从仓库根目录下的 `AccSDK/test/data/audios` 复制音频文件进行测试。请跳过空文件 `audio_empty.wav`，并确保复制后的文件权限不高于640。

```python
from mm import load_audio

# 单文件加载
single_audio_path = "/path/to/speech.wav"
waveform, sr = load_audio(single_audio_path)
print(f"single audio shape: {waveform.shape}, sample rate: {sr}")

# 从文件列表批量加载
audio_file_paths = ["/path/to/audio1.wav", "/path/to/audio2.wav"]
batch_from_filelist = load_audio(audio_file_paths)
print(f"batch count: {len(batch_from_filelist)}")

# 从目录批量加载
audio_directory = "/path/to/audio_dir"
batch_from_directory = load_audio(audio_directory)
print(f"directory batch count: {len(batch_from_directory)}")
```

如需指定重采样率，可传入 `sr` 参数，例如 `load_audio(single_audio_path, sr=16000)`。

返回值说明：

- 输入单个音频文件时，返回 `(waveform, sr)`，其中 `waveform` 为音频Tensor，`sr` 为采样率。
- 输入音频文件列表或目录时，返回 `(waveform, sr)` 元组列表。

## 下一步

| 目标                    | 文档                                                   |
| ----------------------- | ------------------------------------------------------ |
| 查看完整API参数和约束 | [功能函数参考](../05_api/function_reference.md)         |
| 排查常见错误码          | [附录 &gt; 错误码](../06_references/appendix.md#错误码) |
| vLLM推理框架集成       | [patcher](../05_api/patcher.md)                         |
