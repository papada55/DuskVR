# DuskVR · 连续动作研究

这里提供两套已完成离线评测的 **Qwen3.5-4B LoRA 和自训动作网络**。默认用通过六类独立测试的 `t100`。若想直接试玩集合、跟随、让行和 30 种动作，请使用[游戏版安装包](../../README.md)。游戏安装器不会加载本目录。

[评测结果与未通过案例](RESULTS.md) · [编码器与数据约定](ENCODER.md) · [权重清单](weights.json) · [文件校验](SHA256SUMS)

| 配套目录 | LoRA 步数 | 生成器步数 | 结论 |
|---|---:|---:|---|
| [t100](t100) | 3,954 | 7,640 | 同渲染器 236 段独立测试，160 次完成首选并回稳，76 次正确静默。移动上托等未见组合仍会失败 |
| [t234-dev](t234-dev) | 4,802 | 10,736 | 1,872 段换演员开发测试，启动与静默全部正确，576 段正例中 560 段按时完成首选并回稳。未通过全部标准 |

## 先在 CPU 上检查

在本目录运行。使用 64 位小端 Linux，Python 3.10 或更高版本。准备 NumPy、OpenCV、PyTorch 和 safetensors。无需下载 Qwen 基座。保留原文件名和 LF 换行，脚本会核对运动测量代码及权重的 SHA-256。运行时保留 Python 断言。

```bash
sha256sum -c SHA256SUMS
python3 -B smoke.py
```

脚本读取两个版本的实际推理参数，使用合成色块、模拟隐状态和固定连续条件，核对节奏测量、投影、静默、异常时长、解码输出与独立 NumPy 计算。它不评价动作是否符合社交情境。

发布前在 Python 3.10.21、PyTorch 2.13.0、NumPy 2.2.6、OpenCV 5.0.0、safetensors 0.8.0 环境下核对了两个版本。与原实验实现对照时，每版 5 组合成投影输入和 5 种解码长度的结果完全一致。独立 NumPy 解码对照的最大绝对差均为 `2.38 × 10⁻⁷`。使用实际视频处理器和模拟骨干，另检查了每版两次连续调用的注入、池化与清理。

## 从一段新画面生成动作编码

1. 使用[指定版本的本地 Qwen3.5-4B](../../models/Qwen3.5-4B/SOURCE.txt)，包括两片基座权重、配置、聊天模板、分词器和图像处理器文件。请参阅[基座许可](../../models/Qwen3.5-4B/LICENSE)。命令只读本地文件，不自动下载。
2. 使用支持 BF16 和 SDPA 的 NVIDIA GPU 与对应 CUDA 版 PyTorch。参考环境还装有 Transformers 5.3.0、PEFT 0.21.2、Accelerate 1.15.0、Torchvision 0.28.0 和 Pillow 12.3.0。版本限定与视频时间位置处理及未合并的 LoRA 接口有关。
3. 准备新的 `clip.npz`。仅放下表三项。画面为固定机位、主体居中的拟人动画。保留原始顺序，不补帧。根姿态是回应者的初始朝向。

| 键 | 数组 | 含义 |
|---|---|---|
| `rgb` | `uint8[16,384,384,3]` | 连续存储、按时间排列的 RGB，过去 1.5 秒 |
| `times` | `float64[16]` | 相对秒数，`np.arange(16) / 10.0` |
| `root` | `float32[1,4]` | 初始单位四元数，顺序为 w、x、y、z |

```python
import numpy as np

# rgb、times 和 root 来自同一次观测
np.savez("clip.npz", rgb=np.ascontiguousarray(rgb), times=times, root=root)
```

```bash
python3 -B offline.py /path/to/Qwen3.5-4B clip.npz response.npy
```

可选 `--version t234-dev`。每次调用使用新的输出路径。脚本只接受一段观测，不需要动作名、来源或期望回应。结果包含启动分、估计行数和状态。

- `generated` 时才写入 `float32[N,64]`。模型决定长度，按 50 Hz 表示动作，最多 305 行。每行是 SONIC 的连续动作编码，不能直接当作关节角。
- `idle` 表示启动分不大于零。`rejected_duration` 表示取整后的行数超出 1 至 305。两种情况都不写文件，不修补或强制启动。
- [offline.py](offline.py) 是从原实验提取的单段推理入口。它不启动 SONIC、不接入游戏，也不连接实体。表中指标来自原实验的独立推理和离线仿真。公开入口尚未重新跑完整 GPU 和 SONIC 验收，不能将输出视为已通过安全或实时验证的控制指令。

## 实现与范围

[运动感知](temporal13/sensor.py)和[原始节奏](temporal88/rhythm88.py)读取同一段画面。T100 使用[四项运动量](temporal22/evidence.py)，开发版使用[六项运动量](temporal187/evidence.py)及[对齐节奏](temporal116/temporal_rhythm.py)。导入感知模块会将 OpenCV 设为单线程并关闭 OpenCL。

Qwen 只做一次视觉与语言骨干前向，不生成动作名称或数字文本。[活动特征](activity.py)和[连续投影](continuous.py)计算启动分、24 维连续条件与时长。53,184 参数的小型网络在一次批处理中生成完整序列。已有同次观测的隐状态可以直接调用 [Backend](backend.py)。不得在不同视频之间复用隐状态或视觉特征。

每套 LoRA 含 64 个张量，共 3,145,728 个参数。适配器权重保留原字节，配置中的基座地址改为公共模型名。启动、投影、时长及解码器只导出推理需要的数值张量，保留原精度。两版共享 `activity.safetensors`，其余文件须按版本配套。这里不分发基座、训练样本、保留集、优化器或仿真环境。
