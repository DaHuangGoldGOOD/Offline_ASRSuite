# Offline_ASRSuite

**完全离线的语音工具箱**：批量转写 / 实时语音输入 / Premiere 轨道字幕 / HTTP API。

支持三个可切换的本地识别引擎：[Whisper](https://github.com/openai/whisper)、[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)（中文准确率比 Whisper 提升约 50%，CPU 即可实时）、[Paraformer](https://github.com/modelscope/FunASR)（中英混合稳定高精度），全部识别在本地 GPU / CPU 上完成——**不上传任何音频、无需任何 API Key**，模型下载完成断网也能用。内置中文标点引导与归一化、Premiere 一键导入的轨道字幕导出、不抢焦点的悬浮窗语音输入。

## 功能一览

| 功能 | 入口 | 说明 |
|---|---|---|
| 批量转写 + PR字幕 | `gui.py` | 按钮或拖拽添加，输出 txt/srt/vtt/tsv/json 或者 Premiere 轨道字幕 XML（字体、字号、描边、分辨率、帧率可调整，更详细设置推荐PR里改） |
| 语音输入 | `voice_input.py` | 点击按钮说话，停顿自动断句，文字直接粘贴到当前窗口；不抢焦点窗口；中文标点归一化；全局热键 |
| HTTP API 服务 | `server.py` | `POST /transcribe`、`GET /health`，自带 Swagger 调试页 |
| 命令行 | `transcribe.bat` | 透传官方 whisper CLI 全部参数 |

## 环境要求

- Windows 10 / 11
- NVIDIA 显卡（推荐，4GB+ 显存即可流畅运行默认模型；无 N 卡可切 CPU 模式，速度换体积）
- Python 3.10+（源码部署时需要）
- 网络连接：仅**首次**安装依赖和下载模型时需要，之后完全离线

## 快速开始

你可以直接从网盘下载打包好的程序，或者是跟着下面的提示在自己的电脑上部署。
已打包程序下载地址：https://pan.baidu.com/s/1lEtp4X9YcuGYnLZNyQMJGw?pwd=6gs9 提取码: 6gs9 

部署方法：

```bat
git clone https://github.com/<DaHuangGoldGOOD>/Offline_ASRSuite.git
cd Offline_ASRSuite
setup.bat
```

`setup.bat` 会自动完成：创建虚拟环境 `.venv` → 安装 faster-whisper、sherpa-onnx 与全部依赖（约 200MB，无需 PyTorch）→ 提取便携版 ffmpeg。

启动三个程序：

```bat
:: 批量转写图形界面
.venv\Scripts\python gui.py

:: 语音输入（悬浮窗 + 托盘，pythonw = 不带黑窗口）
.venv\Scripts\pythonw voice_input.py

:: HTTP API 服务（可选）
.venv\Scripts\python server.py
```

> 提示：双击 `.py` 文件是不会运行程序的（Python 脚本需要解释器），请用上面的命令，或按「打包成 EXE」章节做成双击即用的 exe。

首次启动对应功能时会自动下载所需模型到 `models\` 目录（Whisper 为 ctranslate2 格式、SenseVoice/Paraformer 均走 hf-mirror，失败自动切换备用源），之后即可完全离线使用。

## 功能说明

### 批量语音转写 + PR字幕（gui.py）

- **添加文件 / 添加文件夹 / 直接拖入窗口**：文件夹递归扫描音视频文件（mp3/wav/flac/m4a/mp4/mkv/mov 等），自动去重
- **一键批量**：转写跑在后台线程，列表实时显示每个文件的状态与耗时；双击某行可在资源管理器中定位输出文件
- **识别引擎**：下拉选择 Whisper / SenseVoice / Paraformer，模型档位随引擎联动；SenseVoice / Paraformer 走 CPU 实时推理，不占显存
- **输出格式**：`txt` / `srt` / `vtt` / `tsv` / `json` 按需勾选，默认写入 `outputs\`
- **字幕自动断句**：`srt` / `vtt` / `prxml` 会按标点把 Whisper 拼在一起的长句自动拆成短字幕（默认单条 ≤16 字，PR 参数面板可调 8-80），时间按字数比例分配；`txt` / `json` / `tsv` 保持 Whisper 原始分段，方便二次处理
- **提示词（可选，非必填）**：界面上的"提示词"留空时按 Whisper 原始行为输出（不引导）；填写后可引导专有名词、标点与简繁风格，例如「以下是关于音游 Arc 和 PTT 评分系统的普通话讲解，用简体中文和中文标点。」把关键词自然写进一句话里即可。注意与语音输入不同——批量转写不会自动套用引导语，要不要引导完全由这里决定
- **PR 轨道字幕**：勾选后每个音频额外生成 Premiere 序列 XML（xmeml v5）——在 PR 里 `文件 > 导入`，每句字幕是轨道上独立的文本剪辑，可拖动、裁剪、双击改字。参数面板可调字体、字号、描边宽度、分辨率、帧率
- **设置自动记忆**：模型、语言、输出目录等下次打开无需重配

### 语音输入（voice_input.py）

- 点击悬浮窗麦克风按钮开始说话；**再次点击**或**停顿 2.5 秒**自动停止转写
- **停顿压缩 + 无标点模式**：模型会按声学停顿自行加标点，句中思考停顿容易被误判成句子结束。语音输入默认开启**停顿压缩**（送识别前把句中 0.35 秒以上的停顿压到 0.18 秒——长停顿证据消失、降调保留，实测能消除词中误断句，且转写更快）；托盘「标点」里还可切**无标点**模式（输出纯文本，数字小数点/千分位不受影响），「停顿压缩」也可在托盘关闭
- 识别文字自动**粘贴到当前正在打字的窗口**——悬浮窗使用 Windows NOACTIVATE 样式，点击不抢焦点，文字必然落在正确的输入框；前台是桌面（无输入框）时只复制到剪贴板
- **中文优化**：SenseVoice 引擎自带标点（默认引擎）；Whisper 引擎用提示词引导「简体中文 + 中文标点」；识别结果标点归一化（英文 `, ? ! .` 自动转中文，小数点/千分位/时间不受影响）
- **托盘菜单**：识别语言、输入方式（粘贴/逐字键入）、识别引擎（SenseVoice/Whisper/Paraformer）、识别模型（随引擎联动）、模型设备（仅 Whisper 引擎，显卡或 CPU）、热键开关、暂停
- 从头未说话自动取消、太短或纯静音忽略，不会误出字

### HTTP API（server.py）

```bash
curl -F "file=@audio.mp3" -F "language=zh" http://127.0.0.1:8000/transcribe
# {"text": "识别结果……", "elapsed_seconds": 1.2}
```

启动时可用 `--engine sensevoice` 等切换识别引擎（`/health` 会返回 engine 字段）；`task=translate` 仅 Whisper 引擎支持。

`response_format` 支持 `json` / `verbose_json` / `txt` / `srt` / `vtt` / `tsv` / `prxml`。浏览器打开 `http://127.0.0.1:8000/docs` 有可视化调试页。服务默认只监听本机、无鉴权，请勿直接暴露公网。

## 识别引擎与模型选择

### 为什么要支持多个识别引擎

Whisper 是目前最流行的开源离线方案之一，但实际用下来问题不少，这也是本项目做引擎适配层、接入更多识别模型的直接原因：

- **中文准确率有限**：medium 以下的模型速度快但准确度堪忧；medium 及以上对日常用词、四字词语也经常识别错，普通话稍微不标准，错别字就明显变多。
- **显存占用高**：medium 约 5GB、large-v3 约 10GB，想要效果就得堆卡。
- **偶发输出乱码**：偶尔会识别不上，输出一大段无意义的乱码或重复文本。
- **长语音不加标点**：一长段对话经常整段没有标点，提示词引导基本没用，说了跟没说一样。
- **幻觉**：偶尔删掉说过的一段话，或者插入根本没说过的话——典型的大模型幻觉表现。

另外，只绑定一家的识别模型本身也不够合理——不同引擎各有所长，没有谁是全能选手。这正是现在四个引擎可切换的原因：SenseVoice 用约 240MB 的 int8 模型在 CPU 上实时转写，中文准确率反而更高；Qwen3-ASR 用 LLM 底座做上下文纠错、支持 30 种语言和热词；Whisper 继续负责多语言与英译。

四个引擎输出统一的 `text / segments` 结构，字幕断句与 PR XML 导出对所有引擎生效；在 GUI 下拉框、语音输入托盘菜单或 server 的 `--engine` 参数中随时切换：

| 引擎 | 中文能力 | 硬件 | 时间戳/标点 | 提示词引导 | 英译 | 建议场景 |
|---|---|---|---|---|---|---|
| **SenseVoice** | 比 Whisper 提升约 50%，带情感/事件检测 | CPU 实时（int8 ≈240MB） | ✅/✅（自带） | ❌ | ❌ | **三程序默认引擎**（发布包内置此模型） |
| **Paraformer** | 中英混合稳定高精度 | CPU 实时（int8 ≈230MB + 标点模型） | ✅/✅（外挂标点模型） | ❌ | ❌ | 批量转写的 CPU 方案 |
| **Qwen3-ASR 0.6B** | LLM 底座上下文纠错，30 种语言、方言强 | CPU 可跑（int8 ≈0.9GB），GPU 更快 | ❌/✅（VAD 段级时间戳） | ✅ 热词（逗号分隔） | ❌ | 中文/方言精度优先、慢工出细活 |
| Whisper medium/large-v3 | 多语言通用 | 建议 GPU（1.5-3.1GB） | ✅/✅ | ✅ | ✅ | 多语言内容、需要英译 |

Whisper 档位参考（GPU）：

| 模型 | 磁盘 | 显存 | 相对速度 | 建议 |
|---|---|---|---|---|
| tiny | 75 MB | ~1 GB | ~32x | 最快，中文质量有限 |
| **base** | 142 MB | ~1 GB | ~16x | 速度精度均衡 |
| small | 466 MB | ~2 GB | ~6x | 更准 |
| **medium** | 1.5 GB | ~5 GB | ~2x | 切到 Whisper 引擎时的默认档（按需下载），中文效果好 |
| large-v3-turbo | 1.6 GB | ~6 GB | ~8x | 接近 large-v3 精度且快 |
| large-v3 | 3.1 GB | ~10 GB | 1x | 精度天花板；8GB 显存建议关闭其他占显存程序再跑 |

首次使用某个引擎/模型时自动下载，可随时在界面/托盘切换。显存不足会提示 `CUDA out of memory`，换小一号模型、切 SenseVoice 引擎或在托盘切 CPU 模式即可。注意：

- **模型档位**：SenseVoice 有 `2024-07-17` / `2025-09-09`（迭代新版）两档；Paraformer 有 `中英混合` / `轻量版 (78MB，适合低配机与语音输入)` / `中粤英三语` / `川渝方言增强` 四档；Qwen3-ASR 目前 `0.6B` 一档（sherpa-onnx 尚未导出 1.7B）。各档默认用引擎默认档，选中未下载的档位首次使用时自动下载
- **语言下拉随引擎联动**：Whisper / Qwen3-ASR 支持中英日韩法德西俄葡意阿；SenseVoice 仅中英日韩粤；Paraformer 是中英双语自动混合、无需选择（三语档额外支持粤语）。切换引擎时若原语言设置不被支持，会自动回退「自动检测」
- **提示词按引擎生效**：Whisper 用 conditioning 引导标点与专有名词；Qwen3-ASR 把提示词框内容当作**逗号分隔热词**（如填 `Arc,PTT` 会强化这两个词的识别）；其余引擎忽略
- 「翻译成英语」是 Whisper 专属能力，其他引擎下相关控件会置灰
- HTTP API 对不支持的语言码直接返回 400 并列出支持的语言
- Qwen3-ASR 是 LLM 解码（CPU 上速度约为 SenseVoice 的几分之一），追求速度用 SenseVoice，追求精度用 Qwen3-ASR

## GPU 加速

**Whisper 引擎**：走 faster-whisper（ctranslate2），无需 PyTorch。GPU 自动启用——需 cuDNN/cuBLAS DLL（源码部署时 `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` 即可，程序会自动找到；实测 RTX 4060 上 10.5 秒音频转写 0.2 秒），缺失时自动回退 CPU。

**SenseVoice / Paraformer / Qwen3-ASR：固定 CPU，这是有意为之。** 我们实测过 sherpa-onnx 官方的 CUDA 运行库（v2.0.1，onnxruntime 1.28 CUDA EP，RTX 4060 + 最新驱动）：Paraformer 在 GPU 上**输出错误内容**（attention 内核 broadcast 错误）、SenseVoice 比慢 55% 且输出漂移、Qwen3-ASR 慢一倍——三个模型全都不适合走这条路线。int8 模型在 CPU 上本来就实时（SenseVoice 转写 17 秒音频只要 0.6 秒），没有 GPU 化的必要。仓库保留 `apply_gpu_runtime.py` 实验工具与适配层的 opt-in 通道，供未来 onnxruntime 修复后复测，**当前请勿在生产上启用**。

## 打包成免安装 EXE（可选）

改完代码想更新 exe，一条命令即可（脚本只构建并替换 exe 本体，不重复拷贝 4GB 运行库；有 `build\` 缓存时只需 1-2 分钟）：

```bat
.venv\Scripts\python repackage.py             :: 更新两个程序（全量）
.venv\Scripts\python repackage.py ASRWrite    :: 只更新批量转写
.venv\Scripts\python repackage.py --lite     :: 轻量版（不含 Whisper 推理栈，见下）
.venv\Scripts\python repackage.py --clean     :: 清空缓存完整重建（升级依赖后建议执行）
```

### 轻量版与 Whisper 运行库按需下载

`--lite` 打出的发布包**不包含 Whisper 推理栈**（ctranslate2/tokenizers/av，约 200MB），SenseVoice / Paraformer / Qwen3 引擎开箱即用；用户首次切到 Whisper 引擎时，程序会自动补齐运行库：

1. 优先解压 `models\whisper-runtime-cpu-cp310.tar.bz2`（离线场景：手动把运行库包放进 models\ 即可）
2. 没有本地包时从项目 GitHub Releases（`runtime-v1.0`）下载（约 46MB），悬浮窗/GUI 会显示下载进度
3. 解压到 exe 旁 `runtime\` 目录后自动加载，之后断网可用

运行库包的制作与托管：

```bat
.venv\Scripts\python build_runtime_pack.py    :: 从 .venv 制作（输出到 dist_packs\）
```

- 制作机的 .venv 必须与打包机同 Python 版本；运行库包不含 CUDA DLL（GPU 用户按 GPU 加速章节补装即可）
- 产物上传到项目 GitHub Releases（tag `runtime-v1.0`），**文件名保持 `whisper-runtime-cpu-cp310.tar.bz2` 不变**（程序侧常量 `asr_engine.WHISPER_RUNTIME_PACK_NAME` 与之对应）
- 注意：全量构建会显式收集 Whisper 推理栈（faster_whisper/ctranslate2/tokenizers/av 等），轻量构建则显式 `--exclude-module`——因为三入口的推理栈导入是延迟的，PyInstaller 静态分析对函数内导入照样收集，两条路径都不能省

说明：

- 产物在 `dist\WhisperSuite\`，该文件夹就是最终发布目录（两个 exe 共用一份 `_internal` 运行库，整体约 4.1GB）
- 默认**只换 exe 本体、不动运行库**——没升级依赖就不需要重复拷贝；升级了 pip 依赖或新增第三方库时加 `--with-runtime` 连 `_internal` 一起覆盖
- `build\` 是 PyInstaller 的分析缓存（几个 GB），保留它后续打包只需 1-2 分钟；不需要时可整个删掉
- PyInstaller 不在 `requirements.txt` 里（打包是可选步骤）：首次打包前执行 `.venv\Scripts\pip install pyinstaller` 即可
- 模型不打包，放在 exe 旁的 `models\` 目录即可；`gui.py` 启动时会自动把 imageio_ffmpeg 自带的 ffmpeg 复制改名为 `ffmpeg.exe`（whisper 按这个名字调用），无需手动处理

## 项目结构

```
Offline_ASRSuite\
├── gui.py               # 批量转写图形界面
├── voice_input.py       # 语音输入主程序（托盘 + 悬浮窗）
├── floating_bar.py      # 语音输入悬浮窗
├── pr_xml.py            # Premiere 轨道字幕 XML 生成器
├── server.py            # HTTP API 服务
├── asr_engine.py        # 识别引擎适配层（Whisper/SenseVoice/Paraformer 下载、加载、统一转写）
├── sub_split.py         # 字幕断句（srt/vtt/prxml 共用）
├── transcribe.bat       # whisper 命令行透传
├── setup.bat            # 一键部署（建 .venv / 装依赖 / 提取 ffmpeg）
├── fetch_ffmpeg.py      # setup.bat 辅助脚本
├── repackage.py         # 增量打包 exe（见「打包成免安装 EXE」）
├── test_sub_split.py    # sub_split 单元测试
├── requirements.txt     # 运行依赖（requirements-dev.txt 为测试依赖）
├── ASRWrite.ico / VoiceInput.ico / mic.png / background.png   # 界面素材
├── samples\             # 测试音频
└── outputs\             # 默认转写输出目录
```

## 常见问题

**CUDA out of memory？** 换小一号模型，或在语音输入托盘切 CPU 模式；批量转写关掉占显存的程序。

**语音输入没反应？** ① 系统设置允许桌面应用访问麦克风；② 托盘菜单点"重新打开麦克风"；③ F9 与其他软件冲突时在托盘关闭热键；④ 提示权限问题时以管理员身份运行。

**中文标点不对？** 已内置提示词引导 + 标点归一化；SenseVoice 引擎自带标点模型，效果通常更好。偶尔残留的英文逗号和个别错字是小模型特性，切换更大的模型会改善。

**想提高专有名词的准确率？** Whisper 用提示词引导（写一句话）；**Qwen3-ASR 用逗号分隔热词**：提示词框里填 `Arc,PTT` 这样的短语列表（程序会自动过滤整句——实测整句提示词会被 Qwen3 复读进转写结果）。

**只有 AMD/Intel 显卡？** Whisper 引擎自动回退 CPU 运行；或者直接用 SenseVoice / Paraformer 引擎——int8 模型 CPU 即可实时转写。

## 致谢

- [Whisper](https://github.com/openai/whisper) / [faster-whisper](https://github.com/SYSTRAN/faster-whisper)（ctranslate2 推理）
- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[FunASR](https://github.com/modelscope/FunASR)（Paraformer）与 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)——中文识别引擎与其 ONNX 运行时
- [tkinterdnd2](https://github.com/pmgagne/tkinterdnd2)、[pystray](https://github.com/moses-palmer/pynput)、[sounddevice](https://python-sounddevice.readthedocs.io/)、[imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 等优秀的开源库

## 许可证

本项目代码以 [MIT](LICENSE) 许可证发布。

第三方组件遵循其各自许可：Whisper 模型权重为 MIT，faster-whisper/ctranslate2 为 MIT/Apache-2.0；SenseVoice / Paraformer / 标点模型为 Apache-2.0 或 ModelScope 使用条款；便携版 ffmpeg 为 GPL 构建，自用无碍，对外分发打包版时请留意相应的 GPL 义务。
