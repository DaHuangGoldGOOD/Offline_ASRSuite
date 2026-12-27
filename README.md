# Offline_ASRSuite

**本地离线语音工具箱**：批量转写 / 实时语音输入 / Premiere 轨道字幕 / HTTP API。

支持四个可切换的本地识别引擎：[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)（**默认引擎**，使用 CPU 识别中文）、[Paraformer](https://github.com/modelscope/FunASR)（中英混合稳定高精度）、[Qwen3-ASR](https://github.com/k2-fsa/sherpa-onnx)（LLM 底座上下文纠错、支持 30 种语言与热词，onnx 版由 sherpa-onnx 发布）、[Whisper](https://github.com/openai/whisper)（多语言通用、可英译），全部识别在本地 GPU / CPU 上完成——**不上传任何音频、无需任何 API Key**，模型下载完成断网也能用。内置中文标点引导与归一化、Premiere 一键导入的轨道字幕导出、不抢焦点的悬浮窗语音输入（带停顿压缩与无标点模式）。

## 2.0 本地候选版

[查看 2.0 相对 1.4.0 的完整变更](CHANGELOG.md)

双击 `VoiceInput.exe` 即可使用悬浮窗和托盘，双击 `ASRWrite.exe` 打开文件队列。两端各自读写设置和日志，任何一端都可以单独运行或退出。批量端只在开始任务后加载模型。两端同时使用同一模型时各自占用推理内存。首次补齐组件时会协调磁盘写入。

- 文件转写区分设备偏好、实际设备与首次推理验证状态。GPU 初始化失败后，只有 CPU 成功接管才报告回退。运行中途的推理故障会中断当前文件，可查看原因再重试。
- 语音输入显示时长、电平和上一条口述的去向。默认录音上限为 60 秒，达到上限时停录并识别已录内容。切换前台窗口时默认仅复制。
- 两个 Windows 入口默认使用一个 OpenBLAS 线程处理 NumPy 数组，降低空闲内存占用。已显式设置的 `OPENBLAS_NUM_THREADS` 优先，Qwen3 和 Whisper 的推理线程单独配置。

## 功能亮点

- **四个本地引擎随时切换**：SenseVoice（默认）/ Paraformer / Qwen3-ASR / Whisper，文件转写、语音输入和 HTTP API 各自选择，输出结构统一，字幕断句与 PR 字幕对所有引擎生效
- **区分说话人**：批量转写勾选后自动分辨"谁在说话"（pyannote segmentation + CAM++ 声纹 + 聚类与声纹复核，约 34MB，首次按提示下载，纯 CPU、引擎无关）——txt 出对话合并式文稿（`说话人1: ……`），srt/vtt 字幕带说话人前缀，json 携带 speaker 字段；可指定人数（2~6）或自动聚类
- **新增 Qwen3-ASR**：LLM 底座上下文纠错，30 种语言、方言表现强；提示词框即逗号分隔热词，专有名词识别明显改善
- **Whisper 使用 CTranslate2**：切换 faster-whisper（ctranslate2）推理，GPU 加速需匹配的 NVIDIA 驱动、cuDNN 和 cuBLAS，依赖体积大幅缩小
- **语音输入抗误断句**：停顿压缩分级保护——思考停顿压缩、句子边界停顿原样保留；Qwen3-ASR 语音输入（≤15 秒录音）整段一次识别，不再按停顿切块，句中思考停顿不会被误判成句尾；另有**无标点**模式（口述宁缺勿错）
- **轻量版发布包**：Whisper 推理栈（约 200MB）与主程序分离，SenseVoice / Paraformer / Qwen3 开箱即用，首次使用 Whisper 前确认补齐运行库

## 功能一览

| 功能 | 入口 | 说明 |
|---|---|---|
| 批量转写 + PR字幕 | `gui.py` | 按钮或拖拽添加，输出 txt/srt/vtt/tsv/json 或者 Premiere 轨道字幕 XML（字体、字号、描边、分辨率、帧率可调整，更详细设置推荐PR里改） |
| 语音输入 | `voice_input.py` | 点击或按 F9 口述，支持粘贴、逐字键入和仅复制。悬浮窗不主动获取焦点 |
| HTTP API 服务 | `server.py` | `POST /transcribe`、`GET /health`，自带 Swagger 调试页 |
| 命令行 | `transcribe.bat` | 透传官方 whisper CLI 全部参数 |

## 环境要求

- Windows 10 / 11
- NVIDIA 显卡（推荐，4GB+ 显存即可流畅运行默认模型；无 N 卡可切 CPU 模式，速度换体积）
- Python 3.10+（源码部署时需要）
- 网络连接：仅**首次**安装依赖和下载模型时需要，之后完全离线

## 快速开始

你可以直接从 GitHub Releases 下载打包好的程序（约 300MB），也可以跟着下面的提示在自己的电脑上部署。
下载地址：https://github.com/DaHuangGoldGOOD/Offline_ASRSuite/releases

部署方法：

```bat
git clone https://github.com/DaHuangGoldGOOD/Offline_ASRSuite.git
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
:: 或双击 start_server.bat（自动用 venv 解释器，报错不闪退；勿直接双击 server.py）
```

> 提示：双击 `.py` 文件是不会运行程序的（Python 脚本需要解释器），请用上面的命令，或按「打包成 EXE」章节做成双击即用的 exe。

模型存放在 `models\` 目录（Whisper 为 ctranslate2 格式、SenseVoice/Paraformer 走 hf-mirror，失败自动切换备用源；Qwen3-ASR 仅 sherpa-onnx GitHub Releases 单源，约 0.9GB，慢网络请耐心等待）。SenseVoice / Paraformer / Qwen3-ASR 另需约 0.6MB 的 silero VAD 模型（GitHub Releases 单源）。之后即可完全离线使用。

## 功能说明

### 批量语音转写 + PR字幕（gui.py）

- **添加文件 / 添加文件夹 / 直接拖入窗口**：文件夹递归扫描音视频文件（mp3/wav/flac/m4a/mp4/mkv/mov 等），自动去重
- **一键批量**：后台转写期间，本批设置锁定。可在当前文件结束后停止，或请求中止当前文件，实际响应取决于解码或推理阶段。选中已完成项查看产物或重新运行。同名输出会自动避让
- **试跑与重试**　在已运行项的「更多操作」中试跑前 30 秒。可临时去掉提示词，原设置保留。写出失败会先暂停队列并在内存暂存这一项，换目录只补写未完成的格式。关闭程序或断电会丢失未写出的部分。
- **设备与进度**　Whisper 默认优先 GPU，长任务可选择仅用 GPU，加载失败就暂停。识别与分离按各自进度显示，面板同时保留最近进展时间。遇到回退可点「查看原因」，补齐依赖后重新检测，实际设备在下一次推理时验证。
- **识别引擎**：下拉选择 SenseVoice（默认）/ Paraformer / Qwen3-ASR / Whisper，模型档位随引擎联动（下拉项用 ✓ 标注已下载状态与体积）；SenseVoice / Paraformer / Qwen3-ASR 走 CPU int8 推理，不占显存（Qwen3 较慢但更准），Whisper 支持 GPU 加速和 CPU
- **输出格式**：`txt` / `srt` / `vtt` / `tsv` / `json` / `prxml` 按需勾选，默认写入 `outputs\`
- **区分说话人（可选）**。在「转写设置 → 识别与说话人」中勾选。已知人数时建议直接指定 2～6 人。选择「多人访谈」预设会保留已选人数。自动模式适合人数未知的录音，发言片段足够时会在同一文件内复核声纹，减少同一个人反复出现时产生的新编号。声纹只在内存中处理，每个文件独立编号。
  - TXT 会合并同一人的连续发言，SRT 和 VTT 加说话人前缀，JSON 在分段中提供 `speaker` 字段。TSV 和 Premiere XML 沿用原格式。
  - 短促插话、重叠发言仍可能分错。一条识别结果跨越多个说话人时，整条只标主导说话人。音频中检测到的部分声音可能没有对应文字。
  - 四种引擎共用两个本地分离模型，约 34 MB，首次补齐后可离线使用。音频只解码一次。Whisper 使用 GPU 时，CPU 可以同步分离说话人。使用 CPU 识别时，分离安排在转写完成后。
- **字幕自动断句**：`srt` / `vtt` / `prxml` 会按标点把 Whisper 拼在一起的长句自动拆成短字幕（默认单条 ≤16 字，PR 参数面板可调 8-80），时间按字数比例分配；`txt` / `json` / `tsv` 保持 Whisper 原始分段，方便二次处理
- **提示词（可选，非必填）**：界面上的"提示词"留空时按 Whisper 原始行为输出（不引导）；填写后可引导专有名词、标点与简繁风格，例如「以下是关于音游 Arc 和 PTT 评分系统的普通话讲解，用简体中文和中文标点。」把关键词自然写进一句话里即可。注意与语音输入不同——批量转写不会自动套用引导语，要不要引导完全由这里决定
- **PR 轨道字幕**：勾选后每个音频额外生成 Premiere 序列 XML（xmeml v5）——在 PR 里 `文件 > 导入`，每句字幕是轨道上独立的文本剪辑，可拖动、裁剪、双击改字。参数面板可调字体、字号、描边宽度、分辨率、帧率
- **设置自动记忆**：模型、语言、输出目录等下次打开无需重配

### 语音输入（voice_input.py）

- 点击悬浮窗麦克风按钮或按全局热键 **F9** 开始说话（按一下开、再按一下停）；**停顿 2.5 秒**也会自动停止转写
- **停顿压缩 + 无标点模式**：模型会按声学停顿自行加标点，句中思考停顿容易被误判成句子结束。语音输入默认开启**停顿压缩**，并按停顿时长分级保护：短于 0.35 秒不动；0.35~0.7 秒（口述思考停顿区间）压到 0.18 秒，误断句的声学证据消失；不短于 0.7 秒视为句子边界**原样保留**（句号不被压掉）；头尾长静音始终裁剪，转写更快。在「语音输入设置 → 录音与输入」可以关闭「保留标点」或「压缩短暂停顿」
- **Qwen3-ASR 长句加速**　预处理后不超过 15 秒的短句整段识别。长句录音过程中，后台可提前识别已经结束的语音段。停录后重新核对分段和音频，只在输入完全一致时复用结果，最后一次性输入全文。没有可提前处理的段时，等待时间取决于停录后的推理速度。
- **性能设置**　Qwen3 默认按逻辑处理器数量选择 CPU 线程数，最多 6 个。若需要减少占用，启动前可设置环境变量 `ASR_QWEN_THREADS=2`。在「识别模型」中可以关闭 Qwen3 录音中预识别。
- **录音期间切换**　切换引擎、模型或设备前请先完成当前录音和识别。长按 F9 时会忽略自动重复的按键事件。
- **粘贴反馈**　前台仍为录音开始时的窗口时才尝试发送 Ctrl+V。已发送指令不能证明目标应用收到了文字。同一窗口内切换输入框也可能改变光标位置。桌面、任务栏或切换到其他窗口时只复制，剪贴板失败时可从诊断页重试。
- 悬浮窗位置可随意摆放（按住文字区拖动），位置自动记忆
- **中文优化**：SenseVoice 引擎自带标点（默认引擎）；Whisper 引擎用提示词引导「简体中文 + 中文标点」；识别结果标点归一化（英文 `, ? ! .` 自动转中文，小数点/千分位/时间不受影响）
- **托盘和设置**　托盘提供暂停、恢复、重连麦克风、重新加载模型和退出。右键悬浮窗或点 ⋮ 打开设置，可选模型、语言、快捷键、输入方式和录音参数。「诊断与恢复」显示设备、故障和恢复操作。关闭设置窗口后释放该窗口资源。
- 从头未说话自动取消、太短或纯静音忽略，不会误出字

### HTTP API（server.py）

```bash
curl -F "file=@audio.mp3" -F "language=zh" http://127.0.0.1:8000/transcribe
# {"text": "识别结果……", "elapsed_seconds": 1.2}
```

启动参数：`python server.py --engine sensevoice --model <模型档，留空用引擎默认> --host 127.0.0.1 --port 8000`，也可用环境变量 `ASR_ENGINE` / `WHISPER_MODEL`；`GET /health` 返回 engine / model / device / gpu_name；`task=translate` 仅 Whisper 引擎支持。

`POST /transcribe` 除 `file` / `language` / `task` / `initial_prompt`（提示词，按引擎生效）外，还接受 `sub_max_chars`（字幕单条最大字数，srt/vtt/prxml 断句用）、`diarize=true`（区分说话人，txt 出对话合并式文稿、srt/vtt 带说话人前缀、verbose_json 的 segments 带 speaker 字段）、`num_speakers`（说话人数：0=自动，2~7=指定）与 prxml 样式参数（`fps` / `pr_width` / `pr_height` / `pr_font` / `pr_font_size` / `pr_stroke_width`）。`response_format` 支持 `json` / `verbose_json` / `txt` / `srt` / `vtt` / `tsv` / `prxml`。浏览器打开 `http://127.0.0.1:8000/docs` 有可视化调试页（全部参数带说明）。服务默认只监听本机、无鉴权，请勿直接暴露公网。

## 识别引擎与模型选择

### 为什么要支持多个识别引擎

Whisper 是目前最流行的开源离线方案之一，但实际用下来问题不少，这也是本项目做引擎适配层、接入更多识别模型的直接原因：

- **中文准确率有限**：medium 以下的模型速度快但准确度堪忧；medium 及以上对日常用词、四字词语也经常识别错，普通话稍微不标准，错别字就明显变多。
- **显存占用高**：medium 约 5GB、large-v3 约 10GB，想要效果就得堆卡。
- **偶发输出乱码**：偶尔会识别不上，输出一大段无意义的乱码或重复文本。
- **长语音不加标点**：一长段对话经常整段没有标点，提示词引导基本没用，说了跟没说一样。
- **幻觉**：偶尔删掉说过的一段话，或者插入根本没说过的话——典型的大模型幻觉表现。

另外，只绑定一家的识别模型本身也不够合理——不同引擎各有所长，没有谁是全能选手。这正是现在四个引擎可切换的原因：SenseVoice 用约 240MB 的 int8 模型在 CPU 上实时转写，中文准确率反而更高；Qwen3-ASR 用 LLM 底座做上下文纠错、支持 30 种语言和热词；Whisper 继续负责多语言与英译。

四个引擎输出统一的 `text / segments` 结构，字幕断句与 PR XML 导出对所有引擎生效；在文件转写、语音输入设置或 server 的 `--engine` 参数中随时切换：

| 引擎 | 中文能力 | 硬件 | 时间戳/标点 | 提示词引导 | 英译 | 建议场景 |
|---|---|---|---|---|---|---|
| **SenseVoice** | 比 Whisper 提升约 50%，带情感/事件检测 | CPU 实时（int8 ≈240MB） | ✅/✅（自带） | ❌ | ❌ | **三程序默认引擎**（发布包内置此模型） |
| **Paraformer** | 中英混合稳定高精度 | CPU 实时（int8 ≈230MB + 标点模型） | ✅/✅（外挂标点模型） | ❌ | ❌ | 批量转写的 CPU 方案 |
| **Qwen3-ASR 0.6B** | LLM 底座上下文纠错，30 种语言、方言强 | CPU（int8 ≈0.9GB） | ❌/✅（VAD 段级时间戳） | ✅ 热词（逗号分隔） | ❌ | 中文/方言精度优先、慢工出细活 |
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

首次使用前检查所需模型是否齐备。语音输入缺少模型时，可从「诊断与恢复」选择下载。显存不足时可换小一号模型、关闭其他占用显存的程序或改用 CPU。

- **模型档位**：SenseVoice 有 `2024-07-17` / `2025-09-09`（迭代新版）两档；Paraformer 有 `中英混合` / `轻量版 (78MB，适合低配机与语音输入)` / `中粤英三语` / `川渝方言增强` 四档；Qwen3-ASR 目前 `0.6B` 一档（sherpa-onnx 尚未导出 1.7B）。各档默认用引擎默认档，缺少组件时由用户确认后下载
- **语言下拉随引擎联动**：Whisper / Qwen3-ASR 支持中英日韩法德西俄葡意阿；SenseVoice 仅中英日韩粤；Paraformer 是中英双语自动混合、无需选择（三语档额外支持粤语）。切换引擎时若原语言设置不被支持，会自动回退「自动检测」
- **提示词按引擎生效**：Whisper 用 conditioning 引导标点与专有名词；Qwen3-ASR 把提示词框内容当作**逗号分隔热词**（如填 `Arc,PTT` 会强化这两个词的识别）；其余引擎忽略
- 「翻译成英语」是 Whisper 专属能力，其他引擎下相关控件会置灰
- HTTP API 对不支持的语言码直接返回 400 并列出支持的语言
- Qwen3-ASR 是 LLM 解码（CPU 上速度约为 SenseVoice 的几分之一），追求速度用 SenseVoice，追求精度用 Qwen3-ASR

## GPU 加速

**Whisper 引擎**：走 faster-whisper（ctranslate2），无需 PyTorch。GPU 自动启用——需 cuDNN/cuBLAS DLL（源码部署时 `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` 即可，程序会自动找到；实测 RTX 4060 上 10.5 秒音频转写 0.2 秒），缺失时自动回退 CPU。批量转写窗口和 `gui.log` 显示实际使用的设备。

在已有 cuDNN 的 Windows 打包环境中，可用 `repackage.py --whisper-cuda` 把本机虚拟环境内的两个 CUDA 12 cuBLAS 文件放到 EXE 同级的 `whisper-cuda\` 目录。迁移时保留这个子目录。完成后用一段音频实际转写，确认日志有 `provider=cuda` 且文稿正常。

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

`--lite` 打出的发布包**不包含 Whisper 推理栈**（ctranslate2/tokenizers/av，约 200MB），SenseVoice / Paraformer / Qwen3 引擎开箱即用；首次使用 Whisper 前，由用户确认补齐运行库。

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

- `dist\WhisperSuite\` 只用于构建中转。两个 EXE 共用一份 `_internal` 运行库。中转目录可能已有设置、录音、日志、模型和本机依赖，不可直接打包分发。
- 对外候选应从干净检出重新构建。排除本机录音留存模块 `rec_keep.py`，核查冻结归档中的模块，以及样音、模型和第三方运行库授权。按已审核的文件清单另建目录，再运行 `qa_release.py` 检查。
- 默认**只换 exe 本体、不动运行库**——没升级依赖就不需要重复拷贝；升级了 pip 依赖或新增第三方库时加 `--with-runtime` 连 `_internal` 一起覆盖
- `build\` 是 PyInstaller 的分析缓存（几个 GB），保留它后续打包只需 1-2 分钟；不需要时可整个删掉
- PyInstaller 不在 `requirements.txt` 里（打包是可选步骤）：首次打包前执行 `.venv\Scripts\pip install pyinstaller` 即可
- 模型不打包，放在 exe 旁的 `models\` 目录即可；`gui.py` 启动时会自动把 imageio_ffmpeg 自带的 ffmpeg 复制改名为 `ffmpeg.exe`（whisper 按这个名字调用），无需手动处理

## 项目结构

```
Offline_ASRSuite\
├── gui.py               # 批量转写图形界面
├── batch_widgets.py     # 队列、设置、进度与结果预览
├── batch_worker.py      # 调度、设备反馈、取消和重试
├── batch_export.py      # 逐项写出、重名保护与内存恢复
├── batch_worker.py / batch_export.py / batch_widgets.py   # 队列任务、写出恢复与界面控件
├── voice_settings.py    # 语音输入的独立设置和诊断
├── batch_selftest.py / voice_selftest.py  # 明确指定参数才运行的本机自检
├── voice_input.py       # 语音输入主程序（托盘 + 悬浮窗）
├── voice_settings.py    # 按需创建的语音输入设置
├── floating_bar.py      # 语音输入悬浮窗
├── pr_xml.py            # Premiere 轨道字幕 XML 生成器
├── server.py            # HTTP API 服务
├── asr_engine.py        # 识别引擎适配层（Whisper/SenseVoice/Paraformer/Qwen3 下载、加载、统一转写）
├── writers.py           # txt/srt/vtt/tsv/json 输出（复刻 whisper 官方写出器，轻量版零 torch）
├── sub_split.py         # 字幕断句（srt/vtt/prxml 共用）
├── transcribe.bat       # whisper 命令行透传
├── setup.bat            # 一键部署（建 .venv / 装依赖 / 提取 ffmpeg）
├── fetch_ffmpeg.py      # setup.bat 辅助脚本
├── repackage.py         # 增量打包 exe（见「打包成免安装 EXE」）
├── build_runtime_pack.py  # 制作 Whisper 运行库包（轻量版按需下载用）
├── apply_gpu_runtime.py   # sherpa 系引擎 GPU 实验工具（见「GPU 加速」，当前勿启用）
├── lite_sim_test.py       # 轻量版环境端到端模拟测试
├── test_sub_split.py / test_writers.py / test_asr_engine.py   # 单元测试
├── requirements.txt     # 运行依赖（requirements-dev.txt 为测试依赖）
├── ASRWrite.ico / VoiceInput.ico / mic.png / background.png   # 界面素材
├── models\              # 识别模型与 Whisper 运行库包（桌面端首次使用前确认下载）
├── runtime\             # 轻量版 Whisper 运行库解压目录（自动生成）
├── samples\             # 测试音频
└── outputs\             # 默认转写输出目录
```

## 常见问题

**CUDA out of memory？** 换小一号模型，或在语音输入设置中切换到 CPU；批量转写关掉占显存的程序。

**语音输入没反应？** 打开「诊断与恢复」核对模型、麦克风和快捷键。麦克风异常时检查 Windows 录音权限和输入设备，快捷键冲突时可更换按键或直接点击悬浮按钮。

**中文标点不对？** 已内置提示词引导 + 标点归一化；SenseVoice 引擎自带标点模型，效果通常更好。偶尔残留的英文逗号和个别错字是小模型特性，切换更大的模型会改善。另外，口误自纠类句子（说到一半重新组织语言，如「比我想象的，远比想象的要困难」）的逗号位置属于歧义裁决——说话时没有停顿证据，模型只能按更常见的搭配断句，这是本地小模型的固有局限；在自纠处稍作停顿再继续说，多数情况能点到正确的位置。

**想提高专有名词的准确率？** Whisper 用提示词引导（写一句话）；**Qwen3-ASR 用逗号分隔热词**：提示词框里填 `Arc,PTT` 这样的短语列表（程序会自动过滤整句——实测整句提示词会被 Qwen3 复读进转写结果）。

**只有 AMD/Intel 显卡？** Whisper 引擎自动回退 CPU 运行；或者直接用 SenseVoice / Paraformer 引擎——int8 模型 CPU 即可实时转写。

## 致谢

- [Whisper](https://github.com/openai/whisper) / [faster-whisper](https://github.com/SYSTRAN/faster-whisper)（ctranslate2 推理）
- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[FunASR](https://github.com/modelscope/FunASR)（Paraformer）与 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)——中文识别引擎与其 ONNX 运行时
- [tkinterdnd2](https://github.com/pmgagne/tkinterdnd2)、[pystray](https://github.com/moses-palmer/pynput)、[sounddevice](https://python-sounddevice.readthedocs.io/)、[imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 等优秀的开源库

## 许可证

本项目代码以 [MIT](LICENSE) 许可证发布。

第三方组件遵循其各自许可：Whisper 模型权重为 MIT，faster-whisper/ctranslate2 为 MIT/Apache-2.0；SenseVoice / Paraformer / 标点模型为 Apache-2.0 或 ModelScope 使用条款；便携版 ffmpeg 为 GPL 构建，自用无碍，对外分发打包版时请留意相应的 GPL 义务。
