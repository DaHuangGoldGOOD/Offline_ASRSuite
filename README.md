# OpenAI Whisper ASR 本地部署

本目录是一套**已部署完成、开箱即用**的 [OpenAI Whisper](https://github.com/openai/whisper) 语音识别（ASR）环境：支持 GPU 加速，可将音频/视频转写为文字或字幕（支持 99 种语言），也可将其他语言翻译成英语，并提供一个 HTTP API 服务供其他程序调用。

本机部署环境：

| 项目 | 版本/说明 |
|---|---|
| 操作系统 | Windows 10 |
| Python | 3.10.11（虚拟环境 `.venv`，未污染系统 Python） |
| PyTorch | 2.9.1 + **CUDA 12.6**（GPU 版） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存） |
| Whisper | openai-whisper 20250625（OpenAI 官方实现） |
| ffmpeg | 7.1 便携版，位于 `ffmpeg\bin\ffmpeg.exe`，免安装 |
| 图形界面 | Tkinter 批量转写工具（`gui.py`，零额外依赖） |
| API 服务 | FastAPI + Uvicorn（`server.py`） |

---

## 目录结构

```
OpenAI Whisper\
├── .venv\              # Python 虚拟环境（torch、whisper 等都装在这里）
├── ffmpeg\bin\         # 便携版 ffmpeg.exe（whisper 解码音视频必需）
├── models\             # Whisper 模型权重，自动下载，首次用哪个下哪个
├── samples\            # 测试音频（jfk.flac 英文官方样例 + zh_tts.wav 中文样例）
├── outputs\            # 转写结果的默认输出目录
├── dist\WhisperSuite\  # ★ 打包好的免安装程序（日常使用就开这里）
│   ├── ASRWrite.exe    #    批量转写图形界面
│   └── VoiceInput.exe  #    语音输入悬浮窗
├── gui.py              # 图形界面源码
├── voice_input.py      # 语音输入主程序（托盘 + 悬浮窗）
├── floating_bar.py     # 语音输入悬浮窗
├── pr_xml.py           # Premiere 轨道字幕 XML 生成器
├── server.py           # HTTP API 服务源码
├── setup.bat           # 一键重新部署脚本（换机器时用）
├── fetch_ffmpeg.py     # setup.bat 的辅助脚本（提取便携 ffmpeg）
└── requirements.txt    # Python 依赖清单
```

> 程序运行后会在自己的程序目录生成设置（`gui_settings.json`、`voice_input_settings.json`）与日志（`gui.log`、`voice_input.log`），属正常现象。源码方式则生成在项目根目录。

---

## 快速开始（30 秒上手）

打开 `dist\WhisperSuite\` 文件夹，双击对应程序即可：

- **`ASRWrite.exe`** → 批量转写：添加文件（或直接拖入）→ 选好输出目录 → 点「开始转写」，详见下一节
- **`VoiceInput.exe`** → 语音输入：点悬浮窗按钮说话，详见「语音输入」章节

> 模型说明：本环境已预下载 base（语音输入用）和 medium（批量转写用）；换新机器首次启动会自动从 OpenAI CDN 下载到 `models\` 目录，之后即可完全离线使用。

---

## 图形界面（批量转写）

双击 `dist\WhisperSuite\ASRWrite.exe` 打开，一次性批量转写多个文件，不用逐个敲命令：

- **添加文件 / 添加文件夹**：文件夹会递归扫描其中所有音视频文件（mp3/wav/flac/m4a/mp4/mkv/mov 等）；重复添加同一文件会自动去重；**也支持直接把文件或文件夹拖进窗口**（需 `tkinterdnd2` 依赖，`setup.bat` 会装好；非音视频文件自动忽略）
- **文件列表**：实时显示每个文件的状态（待处理/转写中/完成/失败/已跳过）与耗时；**双击某一行**可在资源管理器中定位它的输出文件（失败的行会弹出错误详情）
- **输出目录**：每个文件按勾选的格式写入结果，文件名与源文件一致（重名自动加 " (2)"），不会互相覆盖
- **转写设置**：模型（**默认 medium**）/ 语言 / 任务（转写或翻译成英语）/ 输出格式 / 提示词，与命令行参数一一对应。模型下拉框中带 ✓ 的是已下载到 `models\` 的，未下载的会标注大小——只有选中并开始转写时才会真正下载
- **PR XML 轨道字幕**：勾选 `PR XML (Premiere轨道)` 后，每个音频会额外生成一个 `.xml`（Premiere 序列格式 xmeml v5）。在 PR 里 `文件 > 导入` 选中它，项目面板会出现一个序列，每句字幕是轨道上一个独立的文本剪辑——像普通素材一样拖动、裁剪、双击改字
- **PR XML 字幕参数面板**：勾选 PR XML 后界面会多出一个参数区，改一次即可作用到全部字幕，无需在 PR 里逐条调整：
  - **字体**（微软雅黑/黑体/宋体/楷体/仿宋）、**字号**、**描边宽度**（像素，0 = 关闭描边）
  - **分辨率预设**（1920×1080 / 1280×720 / 2560×1440 / 3840×2160，也可在宽/高里手填）
  - **帧率**：要与 PR 工程一致，否则字幕时间会对不上
  - 文本框宽度自动取帧宽的 80%，位置固定在底部居中；字色白、描边黑、阴影灰与 PR 默认样式一致；所有参数会随设置一起记住
- **开始转写**：自动跳过列表里已完成的文件，因此中途「停止」后再次点击即可**断点续跑**
- **停止**：等当前这个文件转完后停下（模型推理无法在文件中途打断）
- 关闭窗口时自动记住本次设置，下次打开无需重配

> 提示：首次启动加载模型约需半分钟，界面底部状态栏会显示进度；换更大的模型后第一次使用会自动下载，下载进度见 `gui.log`。

---

## 语音输入（悬浮窗 + 托盘，全部离线）

双击 `dist\WhisperSuite\VoiceInput.exe`，屏幕上会出现一个**置顶悬浮小窗**（托盘里也有图标），在任意软件里都能用：

1. **点击悬浮窗的麦克风按钮**开始说话；**再次点击**停止，或者**停顿约 2.5 秒**自动停止
2. 识别出的文字自动**粘贴到你正在打字的窗口**的光标处（默认中文，全程离线、默认 base 模型）
3. 结束时剪贴板会被临时借用约 1 秒，之后自动还原

几个关键行为：

- **不抢焦点**：悬浮窗用了 Windows 的 NOACTIVATE 样式，点它时你正在编辑的窗口仍是前台，文字会粘到正确的输入框里；识别期间焦点始终在原窗口
- **没有输入框也不出错**：如果前台是桌面/任务栏（明显无输入框），不会乱粘贴——文字只复制到剪贴板并提示，需要时自己 Ctrl+V
- **没说话不误出字**：从头到尾没检测到人声会安静取消；太短（<0.35s）或纯静音的片段直接忽略
- **悬浮窗可拖动**：按住右侧文字区域拖到顺眼的位置，位置自动记住
- **托盘菜单**：识别语言（默认中文，可切自动/英/日）、输入方式（粘贴 / 逐字键入）、识别模型（tiny / base / small / medium）、模型设备（显卡 / **CPU 不占显卡**）、F9 热键开关（按下 F9 等价于点按钮）、提示音、暂停、退出
- **首次启动自动下载模型**：会自动下载 **base**（语音输入用，139MB）和 **medium**（批量转写用，1.5GB），下载在后台进行、不耽误语音输入，之后完全离线
- **中文标点**：tiny 这类小模型对中文标点很随意（英文逗号、甚至整句无标点、还爱输出繁体），语音输入已默认加提示词引导「简体中文 + 中文标点」并对结果做标点归一化，中英混排时偶尔残留英文逗号属模型特性
- base 模型常驻约 1GB 显存，5 秒语音识别不到 1 秒，平时零占用；嫌占显存就在托盘切到 CPU 模式
- **自定义提示词**：编辑 `voice_input_settings.json` 加 `"prompt": "你的提示词"` 可覆盖默认引导语（留空则按语言自动处理）

---

## 模型怎么选

| 模型 | 参数量 | 磁盘占用 | 显存需求 | 相对速度 | 适用场景 |
|---|---|---|---|---|---|
| `tiny` | 39 M | ~75 MB | ~1 GB | ~32x | 快速验证/测试 |
| `base` | 74 M | ~142 MB | ~1 GB | ~16x | 轻量任务 |
| `small` | 244 M | ~466 MB | ~2 GB | ~6x | 速度与精度均衡 |
| `medium` | 769 M | ~1.5 GB | ~5 GB | ~2x | **默认推荐**，中文效果良好 |
| `large-v3-turbo` | 809 M | ~1.6 GB | ~6 GB | ~8x | 接近 large-v3 的准确率，速度快 |
| `large-v3` | 1550 M | ~3.1 GB | ~10 GB | 1x | 精度最高；8GB 显存需关闭其他占显存程序 |

速度倍数是相对 large 模型的粗略值（官方数据）。显存不足时会报 `CUDA out of memory`，此时换小一号的模型即可（见 FAQ）。

---

## 命令行转写

图形界面之外，也可以直接用官方 `whisper` 命令行（需先跑过 `setup.bat` 建好 `.venv` 源码环境）。在本目录打开 CMD：

```bat
:: 先在本窗口把 ffmpeg 加入 PATH（每个新窗口执行一次）
set PATH=%CD%\ffmpeg\bin;%PATH%

:: 中文音频，生成 SRT 字幕文件
.venv\Scripts\whisper.exe --model_dir models --output_dir outputs --language zh --output_format srt 视频.mp4

:: 转写 + 翻译成英语
.venv\Scripts\whisper.exe --model_dir models --output_dir outputs --task translate 会议录音.m4a

:: 用提示词引导专有名词/标点风格
.venv\Scripts\whisper.exe --model_dir models --initial_prompt "以下是普通话的句子，涉及深度学习、PyTorch 等术语。" 音频.wav

:: 最高精度
.venv\Scripts\whisper.exe --model_dir models --model large-v3-turbo 音频.wav
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--model` | 模型名，见上表；默认 `medium` |
| `--language` | 源语言代码（`zh` 中 / `en` 英 / `ja` 日…）；不填则自动检测前 30 秒 |
| `--task` | `transcribe` 转写原文（默认）/ `translate` 翻译成英语 |
| `--output_format` | `txt` / `srt` / `vtt` / `tsv` / `json` / `all`（默认 `all`，五种全出） |
| `--output_dir` | 输出目录，默认本项目 `outputs\` |
| `--initial_prompt` | 提示词，用于引导专有名词、标点、简繁风格 |
| `--word_timestamps` | 词级时间戳（输出 JSON/SRT 时更精细） |
| `--beam_size` | 束搜索宽度，默认 5；设 1 可提速 |
| `--device` | 强制设备：`cuda`（默认，无 GPU 时自动回退 CPU）/ `cpu` |

模型会先加载到显存再推理；whisper 自动按 30 秒窗口切分，几个小时的音频也可以直接转写，只是耗时按倍数增长。

**想直接用官方 CLI 也可以**：激活虚拟环境后（`.venv\Scripts\activate`），执行 `whisper --help` 查看全部参数。注意手动调用时要自己带上 `--model_dir models`，并把 `ffmpeg\bin` 加入 PATH，否则会找不到模型/无法解码音视频。

---

## 在 Python 中调用

```bat
.venv\Scripts\activate
python
```

```python
import whisper

# download_root 指定模型存放位置（本项目为 models 目录）
model = whisper.load_model("medium", device="cuda", download_root="models")

result = model.transcribe("你的音频.mp3", language="zh", fp16=True)
print(result["text"])                    # 全文

for seg in result["segments"]:           # 分段 + 时间戳
    print(f"[{seg['start']:.2f} -> {seg['end']:.2f}] {seg['text']}")
```

输出格式细节见官方 README：https://github.com/openai/whisper

---

## HTTP API 服务

除了命令行，本环境还内置一个 HTTP 服务，方便其他程序（网页、脚本、自动化）调用。

### 启动（源码方式，需先跑过 `setup.bat`）

```bat
.venv\Scripts\python server.py
```

- 默认加载 `medium` 模型、监听 `127.0.0.1:8000`，启动时加载模型约需半分钟
- 换模型/端口：`.venv\Scripts\python server.py --model small --port 9000`，或设置环境变量 `set WHISPER_MODEL=small`
- 浏览器打开 **http://127.0.0.1:8000/docs** 有可视化调试页面（Swagger），所有参数都可以在网页上试

### 接口

**`GET /health`** — 健康检查，返回当前模型、设备（cuda/cpu）。

**`POST /transcribe`** — 上传音频/视频文件进行识别。

| 表单字段 | 类型 | 说明 |
|---|---|---|
| `file` | 文件 | 音频/视频文件（mp3/wav/m4a/flac/mp4/…，ffmpeg 支持的都行） |
| `language` | 可选 | 语言代码，如 `zh`；留空自动检测 |
| `task` | 可选 | `transcribe`（默认）/ `translate` |
| `response_format` | 可选 | `json`（默认，只回文本）/ `verbose_json`（含分段时间戳）/ `txt` / `srt` / `vtt` / `tsv` / `prxml`（Premiere 轨道字幕 XML） |
| `prxml` 专用参数 | 可选 | `fps` 帧率（默认 25）、`pr_width`/`pr_height` 分辨率（默认 1920×1080）、`pr_font` 字体内部名（默认 Microsoft YaHei）、`pr_font_size` 字号（默认 72）、`pr_stroke_width` 描边宽度（默认 5，0 关闭） |
| `initial_prompt` | 可选 | 提示词 |

### 调用示例

CMD / Git Bash（curl）：

```bash
curl -F "file=@samples/jfk.flac" "http://127.0.0.1:8000/transcribe?language=en"
# {"text": " And so my fellow Americans, ...", "elapsed_seconds": 0.9}

curl -F "file=@录音.mp3" -F "language=zh" -F "response_format=srt" \
     -o outputs/录音.srt http://127.0.0.1:8000/transcribe
```

PowerShell：

```powershell
curl.exe -F "file=@samples/jfk.flac" http://127.0.0.1:8000/transcribe
```

> 注意：服务默认只监听本机（127.0.0.1）。如需局域网访问，用 `python server.py --host 0.0.0.0`，但该服务**没有鉴权**，请勿直接暴露到公网。模型不支持并发推理，多个请求会自动排队串行处理。

---

## 常见问题（FAQ）

**1. 报 `CUDA out of memory` 显存不足？**
换小一号的模型（如 `--model small`），或关闭占用显存的程序（游戏、浏览器硬件加速等）后重试。也可以在命令行用 `--device cpu` 强制 CPU（速度慢很多）。

**2. 提示找不到 `ffmpeg`？**
图形界面和打包版 exe 已内置 ffmpeg 路径，正常不会遇到。只有手动跑官方 CLI 时才会出现——按「命令行转写」章节先把 `ffmpeg\bin` 加入 PATH 即可。

**3. 模型下载慢或失败？**
模型托管在 OpenAI 的 Azure CDN（openaipublic.azureedge.net），下载中断重跑一次即可续传。也可以从官方仓库 README 中复制对应模型的链接，把 `.pt` 文件手动下载后放入 `models\` 目录。

**4. 中文转写建议？**
加 `--language zh` 可跳过语言检测、更稳定；配合 `--initial_prompt "以下是普通话的句子。"` 常能改善简繁体和标点表现。追求中文最佳效果用 `large-v3`。

**5. 控制台中文乱码？**
图形界面 / 打包版 exe 的输出不会乱码。手动运行官方 CLI 出现乱码时，先执行 `chcp 65001`。

**6. 结果文件输出到哪里？**
命令行默认输出到 `outputs\`，文件名与音频同名；图形界面写到你自己指定的输出目录；HTTP 服务则直接在响应里返回内容，不落盘。

**7. 图形界面打不开或闪退？**
重新双击 `dist\WhisperSuite\ASRWrite.exe`。如仍有问题，用源码方式运行 `.venv\Scripts\python.exe gui.py` 查看具体报错；模型下载/加载的细节可看程序目录下的 `gui.log`。

**8. 语音输入没反应？**
按顺序检查：① 悬浮窗按钮是否变红（录音中）；② 系统设置 > 隐私 > 麦克风，允许桌面应用访问麦克风；③ 托盘菜单状态行是否显示"就绪"——显示"麦克风打开失败"就点一下"重新打开麦克风"；④ F9 与其他软件冲突时，在托盘菜单关闭热键，只用悬浮窗按钮；⑤ 热键注册失败提示管理员权限时，以管理员身份重新运行 `VoiceInput.exe`。

**9. 语音输入会影响游戏/PR 吗？**
默认 base 模型只占约 1GB 显存、每次识别是一次 1 秒左右的短时 GPU 调用，正常使用无感。8GB 显存跑大型游戏吃紧时，在托盘菜单把模型设备切到 **CPU**（识别会慢 1～2 秒，但完全不占显卡）。

**10. 语音输入的中文标点不对（英文逗号/无标点/繁体）？**
已默认通过提示词引导简体中文和中文标点，并对含中文的结果自动做标点归一化（英文 `, ? ! . ; :` 转成中文标点，小数点、千分位、时间等数字场景不受影响）。个别错字（如"逗号→豆号"）和偶尔混入的繁体是模型层面的，托盘里把识别模型切到 base 或 small 会明显改善。也可以在 `voice_input_settings.json` 里加 `"prompt"` 自定义引导语，例如加入你常用的专有名词。

---

## 重新部署 / 迁移到其他机器

**打包版（推荐）**：把 `dist\WhisperSuite\` 整个文件夹连同 `models\` 拷到目标机器（需 NVIDIA 显卡），双击 exe 即用，无需安装任何东西。

**源码版**：复制整个文件夹到目标机器（需 NVIDIA 显卡 + 已安装 Python 3.10）后重跑：

```bat
setup.bat
```

它会自动：重建 `.venv` → 安装 CUDA 版 PyTorch → 安装 Whisper 及依赖 → 提取便携版 ffmpeg。

**从 GitHub 克隆部署**：仓库不含 `.venv`、模型和 ffmpeg（太大），克隆后直接运行 `setup.bat` 即可，模型在首次使用对应功能时自动下载。

- CPU-only 机器：按 `setup.bat` 内注释把 torch 换成 CPU 版（`pip install torch`）
- 不想复制 `.venv`（体积大）：复制时排除 `.venv\`，到新机器跑一遍 `setup.bat` 即可；`models\` 可以保留，免去重新下载

## 版本信息

本环境锁定版本见 `requirements.txt`。升级 Whisper：`.venv\Scripts\pip install -U openai-whisper`（升级前建议先确认官方仓库有无破坏性变更）。
