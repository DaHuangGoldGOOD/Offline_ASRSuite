"""增量打包：只构建并替换 dist\\WhisperSuite 里的 exe 本体。

运行库 _internal 默认完全不动——没升级依赖就
不需要重新拷贝，WhisperSuite 里本来就有一份。

用法（在项目根目录）:
  .venv\\Scripts\\python repackage.py             # 打包并更新两个 exe
  .venv\\Scripts\\python repackage.py ASRWrite    # 只更新批量转写
  .venv\\Scripts\\python repackage.py VoiceInput  # 只更新语音输入

可选参数:
  --with-runtime  连 _internal 运行库一起覆盖（升级了 pip 依赖、
                  新增了第三方库，或想完整重建发布目录时使用）
  --clean         清空 PyInstaller 缓存完整重建
  --whisper-cuda  为本机 Whisper 另备 cuBLAS，不改动 sherpa 和 _internal

提示: PyInstaller 不在 requirements.txt 里（打包是可选步骤），
首次打包前执行 .venv\\Scripts\\pip install pyinstaller 即可。
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
PYI = ROOT / ".venv" / "Scripts" / "python.exe"
SUITE = ROOT / "dist" / "WhisperSuite"

# tkinterdnd2 的 tkdnd 二进制目录：新版 PyInstaller 的 collect_all 收不齐它，
# 必须显式 --add-data；两个 app 都带上，保证共用 _internal 时两边都可用
_TKDND_DIR = PYI.parent.parent / "Lib" / "site-packages" / "tkinterdnd2" / "tkdnd"
_TKDND_ARGS = (["--add-data", f"{_TKDND_DIR};tkinterdnd2/tkdnd"]
               if _TKDND_DIR.is_dir() else [])

# abi3 稳定 ABI 扩展（tokenizers.pyd 无 cp3xx 标签）链接的是转发 DLL
# python3.dll 而非 python310.dll——PyInstaller 不会自动收集它（常规扩展都带
# cp3xx 标签直接链 python310.dll），lite 包运行库按需加载 tokenizers 时冻结
# 进程缺它即报"DLL load failed while importing tokenizers: 找不到指定的模块"。
# 2026-11-29 实证：pyi-bindepend 定位依赖 + 冻结探针复现/验证。
_PY3DLL = subprocess.run(
    [str(PYI), "-c",
     "import sys, os; print(os.path.join(sys.base_prefix, 'python3.dll'))"],
    capture_output=True, text=True).stdout.strip()
_PY3DLL_ARGS = (["--add-binary", f"{_PY3DLL};."]
                if _PY3DLL and Path(_PY3DLL).is_file() else [])

# 全量构建的 whisper 推理栈收集项。⚠️ 三入口的 faster_whisper 导入都是延迟的
# （轻量版按需下载运行库），PyInstaller 静态分析看不见它们——全量构建必须
# 显式 collect，否则推理栈会从运行库里消失、Whisper 引擎在全量包里坏掉。
# av/ctranslate2 等被 faster_whisper 依赖图带入，但显式收集更稳。
_WHISPER_ARGS = [
    "--collect-all", "faster_whisper", "--collect-all", "ctranslate2",
    "--collect-all", "tokenizers", "--collect-all", "av",
    "--collect-all", "huggingface_hub", "--collect-all", "coloredlogs",
    "--collect-all", "humanfriendly", "--collect-all", "tqdm",
]

APPS = {
    "ASRWrite": {
        "entry": "gui.py",
        "args": [
            *_WHISPER_ARGS,
            "--collect-all", "tkinterdnd2",
            # sherpa_onnx 的原生 DLL（onnxruntime 等）都在 sherpa_onnx 包目录内，
            # collect-all 一次即可；依赖的 sherpa-onnx-core 发行包不是可导入模块
            "--collect-all", "sherpa_onnx",
            "--collect-data", "imageio_ffmpeg",
            "--hidden-import", "pr_xml", "--hidden-import", "sub_split",
            "--hidden-import", "writers", "--hidden-import", "asr_engine",
            "--hidden-import", "diarize",
            *_TKDND_ARGS,
            *_PY3DLL_ARGS,
        ],
    },
    "VoiceInput": {
        "entry": "voice_input.py",
        "args": [
            *_WHISPER_ARGS,
            "--collect-all", "pystray",
            "--collect-all", "pynput", "--collect-all", "sounddevice",
            "--collect-all", "sherpa_onnx",
            # 发布目录两个 exe 共用 _internal（部署时后者覆盖前者），
            # 因此 VoiceInput 也要收 tkinterdnd2，保证运行库是全量超集
            "--collect-all", "tkinterdnd2",
            # ⚠️ 同理：ASRWrite 顶层的共享模块也要收进 VoiceInput 的 PYZ，
            # 否则 VoiceInput 最后部署时 _internal 缺它们，ASRWrite.exe
            # 冻结启动即 ModuleNotFoundError（voice_input 自身不消费，
            # 纯为共用运行库兜底；2026-12-09 实证 ASRWrite 构建覆盖后
            # VoiceInput 缺 pystray / VoiceInput 覆盖后 ASRWrite 缺 pr_xml）
            "--hidden-import", "asr_engine", "--hidden-import", "writers",
            "--hidden-import", "pr_xml", "--hidden-import", "sub_split",
            "--hidden-import", "diarize",
            *_TKDND_ARGS,
            *_PY3DLL_ARGS,
            "--add-data", "mic.png;.", "--add-data", "background.png;.",
        ],
    },
}

# 轻量构建要剔除的收集项（whisper 推理栈，运行库改为首次使用时下载）
_LITE_DROP = ("faster_whisper", "ctranslate2", "tokenizers", "av",
              "huggingface_hub", "coloredlogs", "humanfriendly", "tqdm")
# ⚠️ PyInstaller 会跟踪函数内的延迟导入（asr_engine.load 里的 import
# faster_whisper 照样被收集），光剔除 collect-all 不够，必须显式 exclude-module
_LITE_EXCLUDES = ("faster_whisper", "ctranslate2", "tokenizers", "av",
                  "huggingface_hub", "tqdm")


def _app_args(name: str, lite: bool) -> list:
    args = list(APPS[name]["args"])
    if not lite:
        return args
    out, i = [], 0
    while i < len(args):
        if (args[i] == "--collect-all" and i + 1 < len(args)
                and args[i + 1] in _LITE_DROP):
            i += 2  # 连同参数值一起剔除
            continue
        out.append(args[i])
        i += 1
    for mod in _LITE_EXCLUDES:  # 延迟导入也会被静态分析收集，必须显式排除
        out += ["--exclude-module", mod]
    return out


def build(name: str, clean: bool, lite: bool):
    cfg = APPS[name]
    cmd = [str(PYI), "-m", "PyInstaller", "--noconfirm", "--onedir",
           "--windowed", "--name", name, "--icon", f"{name}.ico",
           "--version-file", "windows_version.txt"]
    if clean:
        cmd.append("--clean")
    cmd += _app_args(name, lite) + [cfg["entry"]]
    tag = "（轻量版：不含 torch/whisper，首次使用时下载）" if lite else ""
    print(f"[{name}] 开始打包{tag}" + ("（完整重建）" if clean else "（复用缓存）") + " ...")
    env = os.environ.copy()
    # 本地 Python 的 Tcl 目录可能不可读。只对构建子进程使用已准备的同版本资源。
    tcl = ROOT / "build" / "pyi-tcl"
    if (tcl / "tcl8.6/init.tcl").is_file() and (tcl / "tk8.6/tk.tcl").is_file():
        env.setdefault("TCL_LIBRARY", str(tcl / "tcl8.6"))
        env.setdefault("TK_LIBRARY", str(tcl / "tk8.6"))
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)


def deploy(name: str, with_runtime: bool):
    src = ROOT / "dist" / name
    exe_src = src / f"{name}.exe"
    if not exe_src.is_file():
        raise SystemExit(f"[{name}] 打包产物缺失: {exe_src}")
    SUITE.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exe_src, SUITE / f"{name}.exe")
    if with_runtime:
        dst_int = SUITE / "_internal"
        if dst_int.exists():
            shutil.rmtree(dst_int)
        shutil.copytree(src / "_internal", dst_int)
        print(f"[{name}] exe + 运行库已覆盖更新")
    else:
        print(f"[{name}] exe 已更新（运行库未动）")
    shutil.rmtree(src)  # 清掉临时输出文件夹
    print(f"[{name}] 完成：dist\\WhisperSuite\\{name}.exe")


def stage_whisper_cuda():
    """本机 CTranslate2 已带 cuDNN，另补同一 CUDA 12 版本的两个 cuBLAS 文件。"""
    src = ROOT / ".venv" / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin"
    files = [src / name for name in ("cublas64_12.dll", "cublasLt64_12.dll")]
    if not all(f.is_file() for f in files):
        raise SystemExit(f"cuBLAS 12 文件不全，请检查 {src}")
    dest = SUITE / "whisper-cuda"
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)
    print(f"Whisper GPU 本机依赖已就绪：{dest}")


def _warn_upload_unsafe():
    """发布目录若兼作过测试运行目录，会残留个人数据——上传/压缩 zip 前必须移出。

    只警告不自动删：voice_recordings 里的录音是测试复现的原始素材，删了不可再生。"""
    unsafe = []
    rec = SUITE / "voice_recordings"
    if rec.is_dir():
        n = len(list(rec.glob("rec_*.wav")))
        unsafe.append(f"voice_recordings/（{n} 条测试录音，个人语音数据）")
    unsafe += [p.name for p in SUITE.glob("*.log")]
    unsafe += [p.name for p in SUITE.glob("*settings.json")]
    if unsafe:
        print("\n⚠️ 发布目录内发现个人数据/运行残留，上传或打包 zip 前先移出：")
        for item in unsafe:
            print(f"   - {item}")


def main():
    parser = argparse.ArgumentParser(description="增量打包 WhisperSuite 的 exe（只换程序本体）")
    # 不用 choices：argparse 在 nargs="*" + choices + 缺省参数时会把空列表
    # 拿去校验报 invalid choice，手工校验更稳
    parser.add_argument("apps", nargs="*",
                        help="要打包的程序，缺省为全部")
    parser.add_argument("--with-runtime", action="store_true",
                        help="连 _internal 运行库一起覆盖（依赖有变化时用）")
    parser.add_argument("--clean", action="store_true",
                        help="清空 PyInstaller 缓存完整重建")
    parser.add_argument("--whisper-cuda", action="store_true",
                        help="本机 Whisper GPU 增补包（约 735 MiB）")
    parser.add_argument("--lite", action="store_true",
                        help="轻量版：不打包 torch/whisper/numba（体积减半），"
                             "用户首次切 Whisper 引擎时按需下载运行库")
    args = parser.parse_args()
    bad = [a for a in args.apps if a not in APPS]
    if bad:
        parser.error(f"未知程序 {', '.join(bad)}，可选: {' / '.join(APPS)}")
    if not PYI.is_file():
        raise SystemExit("未找到 .venv，请先运行 setup.bat")
    names = args.apps or list(APPS)
    names = list(dict.fromkeys(names))
    for name in names:
        build(name, args.clean, args.lite)
    # 不能让第二个目标的构建错误在中转目录留下新旧混合的 EXE。
    for name in names:
        deploy(name, args.with_runtime)
    if args.whisper_cuda:
        stage_whisper_cuda()
    _warn_upload_unsafe()
    print("打包完成：dist\\WhisperSuite。其他目录的日用包尚未更新。")
    if (ROOT / "AGENTS.md").exists():
        print("本机维护请按 CLAUDE.md 第 0.2 节同步本次产物，并核对日用包。")


if __name__ == "__main__":
    main()
