# Offline_ASRSuite

**完全离线的 Whisper 语音工具箱**：批量转写 / 实时语音输入 / Premiere 轨道字幕 / HTTP API。

基于 [OpenAI Whisper](https://github.com/openai/whisper)，所有识别在本地 GPU / CPU 上完成——**不上传任何音频、无需任何 API Key**，模型下载完成断网也能用。内置中文标点引导与归一化、Premiere 一键导入的轨道字幕导出、不抢焦点的悬浮窗语音输入。

## 功能一览

| 功能 | 入口 | 说明 |
|---|---|---|
| 批量转写 + PR字幕 | `gui.py` | 按钮或拖拽添加，输出 txt/srt/vtt/tsv/json 或者 Premiere 轨道字幕 XML（字体、字号、描边、分辨率、帧率可调整，更详细设置推荐PR里改） |
| 语音输入 | `voice_input.py` | 点击按钮说话，停顿自动断句，文字直接粘贴到当前窗口；不抢焦点窗口；中文标点归一化；全局热键 |
| HTTP API 服务 | `server.py` | `POST /transcribe`、`GET /health`，自带 Swagger 调试页 |
| 命令行 | `whisper` CLI | 透传官方 whisper 全部参数 |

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

`setup.bat` 会自动完成：创建虚拟环境 `.venv` → 安装 CUDA 版 PyTorch（约 2.9GB）→ 安装 Whisper 与全部依赖 → 提取便携版 ffmpeg。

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

首次启动对应功能时会自动从 OpenAI CDN 下载所需模型到 `models\` 目录（base 约 139MB、medium 约 1.5GB），之后即可完全离线使用。

## 功能说明

### 批量语音转写 + PR字幕（gui.py）

- **添加文件 / 添加文件夹 / 直接拖入窗口**：文件夹递归扫描音视频文件（mp3/wav/flac/m4a/mp4/mkv/mov 等），自动去重
- **一键批量**：转写跑在后台线程，列表实时显示每个文件的状态与耗时；双击某行可在资源管理器中定位输出文件
- **输出格式**：`txt` / `srt` / `vtt` / `tsv` / `json` 按需勾选，默认写入 `outputs\`
- **提示词（可选，非必填）**：界面上的"提示词"留空时按 Whisper 原始行为输出（不引导）；填写后可引导专有名词、标点与简繁风格，例如「以下是关于音游 Arc 和 PTT 评分系统的普通话讲解，用简体中文和中文标点。」把关键词自然写进一句话里即可。注意与语音输入不同——批量转写不会自动套用引导语，要不要引导完全由这里决定
- **PR 轨道字幕**：勾选后每个音频额外生成 Premiere 序列 XML（xmeml v5）——在 PR 里 `文件 > 导入`，每句字幕是轨道上独立的文本剪辑，可拖动、裁剪、双击改字。参数面板可调字体、字号、描边宽度、分辨率、帧率
- **设置自动记忆**：模型、语言、输出目录等下次打开无需重配

### 语音输入（voice_input.py）

- 点击悬浮窗麦克风按钮开始说话；**再次点击**或**停顿 2.5 秒**自动停止转写
- 识别文字自动**粘贴到当前正在打字的窗口**——悬浮窗使用 Windows NOACTIVATE 样式，点击不抢焦点，文字必然落在正确的输入框；前台是桌面（无输入框）时只复制到剪贴板
- **中文优化**：提示词引导「简体中文 + 中文标点」+ 识别结果标点归一化（英文 `, ? ! .` 自动转中文，小数点/千分位/时间不受影响）
- **托盘菜单**：识别语言、输入方式（粘贴/逐字键入）、识别模型（tiny/base/small/medium）、显卡或 CPU、热键开关、暂停
- 从头未说话自动取消、太短或纯静音忽略，不会误出字

### HTTP API（server.py）

```bash
curl -F "file=@audio.mp3" -F "language=zh" http://127.0.0.1:8000/transcribe
# {"text": "识别结果……", "elapsed_seconds": 1.2}
```

`response_format` 支持 `json` / `verbose_json` / `txt` / `srt` / `vtt` / `tsv` / `prxml`。浏览器打开 `http://127.0.0.1:8000/docs` 有可视化调试页。服务默认只监听本机、无鉴权，请勿直接暴露公网。

## 模型选择

| 模型 | 磁盘 | 显存 | 相对速度 | 建议 |
|---|---|---|---|---|
| tiny | 75 MB | ~1 GB | ~32x | 最快，中文质量有限 |
| **base** | 142 MB | ~1 GB | ~16x | **语音输入默认**，速度精度均衡 |
| small | 466 MB | ~2 GB | ~6x | 更准 |
| **medium** | 1.5 GB | ~5 GB | ~2x | **批量转写默认**，中文效果好 |
| large-v3-turbo | 1.6 GB | ~6 GB | ~8x | 接近 large-v3 精度且快 |
| large-v3 | 3.1 GB | ~10 GB | 1x | 精度天花板；8GB 显存建议关闭其他占显存程序再跑 |

首次使用某个模型时自动下载，可随时在界面/托盘切换。显存不足会提示 `CUDA out of memory`，换小一号模型或在托盘切 CPU 模式即可。

## 打包成免安装 EXE（可选）

装好 PyInstaller（`pip install pyinstaller`）后在本目录执行：

```bat
.venv\Scripts\python -m PyInstaller --noconfirm --clean --onedir --windowed --name ASRWrite --icon ASRWrite.ico --collect-all whisper --collect-all tiktoken --collect-all tkinterdnd2 --collect-all numba --collect-data imageio_ffmpeg gui.py

.venv\Scripts\python -m PyInstaller --noconfirm --clean --onedir --windowed --name VoiceInput --icon VoiceInput.ico --collect-all whisper --collect-all tiktoken --collect-all numba --collect-all pystray --collect-all pynput --collect-all sounddevice --add-data "mic.png;." --add-data "background.png;." voice_input.py
```

**两个 exe 可以共用一份 `_internal` 运行库**：把 `dist\VoiceInput\_internal` 中 ASRWrite 缺少的文件并入 `dist\ASRWrite\_internal`，再把 `VoiceInput.exe` 拷过去，整体积从 8GB 降到约 4.3GB。模型不打包，放在 exe 旁的 `models\` 目录即可。`gui.py` 启动时会自动把 imageio_ffmpeg 自带的 ffmpeg 复制改名为 `ffmpeg.exe`（whisper 按这个名字调用），无需手动处理。

## 项目结构

```
Offline_ASRSuite\
├── gui.py               # 批量转写图形界面
├── voice_input.py       # 语音输入主程序（托盘 + 悬浮窗）
├── floating_bar.py      # 语音输入悬浮窗
├── pr_xml.py            # Premiere 轨道字幕 XML 生成器
├── server.py            # HTTP API 服务
├── setup.bat            # 一键部署（建 .venv / 装依赖 / 提取 ffmpeg）
├── fetch_ffmpeg.py      # setup.bat 辅助脚本
├── requirements.txt     # 依赖清单
├── ASRWrite.ico / VoiceInput.ico / mic.png / background.png   # 界面素材
├── samples\             # 测试音频
└── outputs\             # 默认转写输出目录
```

## 常见问题

**CUDA out of memory？** 换小一号模型，或在语音输入托盘切 CPU 模式；批量转写关掉占显存的程序。

**语音输入没反应？** ① 系统设置允许桌面应用访问麦克风；② 托盘菜单点"重新打开麦克风"；③ F9 与其他软件冲突时在托盘关闭热键；④ 提示权限问题时以管理员身份运行。

**中文标点不对？** 已内置提示词引导 + 标点归一化，偶尔残留的英文逗号和个别错字是小模型特性，切换更大的模型会改善。

**想提高专有名词的准确率？** 用提示词引导：GUI 填"提示词"输入框、语音输入在 `voice_input_settings.json` 加 `"prompt"`、命令行用 `--initial_prompt`，把关键词自然地写进一句话里即可。

**只有 AMD/Intel 显卡或想省显存？** 安装时把 `setup.bat` 里的 torch 换成 CPU 版（文件内有注释说明），程序会自动以 CPU 运行。

## 致谢

- [OpenAI Whisper](https://github.com/openai/whisper) 及 [openai-whisper](https://pypi.org/project/openai-whisper/) 官方实现
- [tkinterdnd2](https://github.com/pmgagne/tkinterdnd2)、[pystray](https://github.com/moses-palmer/pynput)、[sounddevice](https://python-sounddevice.readthedocs.io/)、[imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 等优秀的开源库

## 许可证

本项目代码以 [MIT](LICENSE) 许可证发布。

第三方组件遵循其各自许可：Whisper 模型权重与 openai-whisper 为 MIT；便携版 ffmpeg 为 GPL 构建，自用无碍，对外分发打包版时请留意相应的 GPL 义务。
