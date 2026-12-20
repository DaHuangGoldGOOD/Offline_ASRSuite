"""ASR 引擎适配层。

统一 Whisper / SenseVoice / Paraformer / Qwen3-ASR 的模型下载、加载与转写接口，
对外输出与 openai-whisper 兼容的结果结构::

    {"text": str, "segments": [{"start": float, "end": float, "text": str}], "language": str}

供 writers / sub_split / pr_xml 直接消费，下游代码无需感知引擎差异。

sherpa-onnx 路线说明（sensevoice / paraformer / qwen3 引擎）：
- int8 ONNX 模型，CPU 即可实时转写，不依赖 torch；
- 长音频先经 silero VAD 分段，段边界作为时间戳来源；
- SenseVoice 开启 use_itn 自带标点，并可用 token 级时间戳按子句聚合，
  时间精度优于按字数比例分配；Paraformer 裸输出无标点，转写后由
  ct-transformer 标点模型补齐（模型包自动一并下载）；
- initial_prompt 在 Whisper 中作提示词，在 Qwen3 中作热词。
"""
from __future__ import annotations

import errno
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent


def _find_models_dir() -> Path:
    """优先 ROOT/models，不存在则回退 ROOT.parent/models（与 gui/voice_input 的旧逻辑一致）。"""
    if (ROOT / "models").exists() or not (ROOT.parent / "models").exists():
        return ROOT / "models"
    return ROOT.parent / "models"


MODEL_DIR = _find_models_dir()

_HF_MIRROR = "https://hf-mirror.com"
_GH_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

# 模型来源格式：
#   {"base": url前缀, "files": [文件名]}          —— 逐文件下载（hf-mirror 散装文件）
#   {"tarball": url, "members": {成员名: 目标名}} —— 下载 tar.bz2 后按成员 basename 提取
_VAD_ENTRY = {
    "dir": "vad",
    "files": ["silero_vad.onnx"],
    "sources": [
        {"base": f"{_GH_RELEASE}/asr-models/", "files": ["silero_vad.onnx"]},
    ],
}

_PUNCT_ENTRY = {
    "dir": "punct-ct-zh-en-int8",
    "files": ["model.onnx"],
    "sources": [
        {"tarball": f"{_GH_RELEASE}/punctuation-models/"
                    "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2",
         "members": {"model.onnx": "model.onnx", "model.int8.onnx": "model.onnx"}},
    ],
}

# Whisper 模型沿用原 gui.py 的 6 档清单与大小标注
_WHISPER_SIZES = {
    "tiny": "75MB", "base": "142MB", "small": "466MB",
    "medium": "1.5GB", "large-v3-turbo": "1.6GB", "large-v3": "3.1GB",
}

# 语言支持矩阵：各引擎可指定的语言不同，UI 下拉与 API 校验据此过滤，
# 避免给引擎塞不认识的语言码导致静默乱码（如 Paraformer + 西班牙语）
WHISPER_LANGUAGES = [
    ("自动检测", ""), ("中文", "zh"), ("英语", "en"), ("日语", "ja"),
    ("韩语", "ko"), ("法语", "fr"), ("德语", "de"), ("西班牙语", "es"),
    ("俄语", "ru"), ("葡萄牙语", "pt"), ("意大利语", "it"), ("阿拉伯语", "ar"),
]
_SENSEVOICE_LANGUAGES = [
    ("自动检测", ""), ("中文", "zh"), ("英语", "en"),
    ("日语", "ja"), ("韩语", "ko"), ("粤语", "yue"),
]
_PARAFORMER_LANGUAGES = [
    # Paraformer 是中英双语模型，无语言参数，任何语言码都会被忽略
    ("中英自动混合（无需选择）", ""),
]

# Qwen3-ASR 走 30 语 LLM 解码，set_option("language", <英文名>) 按流指定；
# 这里只暴露与 Whisper 语言栏对齐的常用集，其余语言走自动检测
_QWEN3_LANG_NAMES = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
    "fr": "French", "de": "German", "es": "Spanish", "ru": "Russian",
    "pt": "Portuguese", "it": "Italian", "ar": "Arabic",
}
_QWEN3_LANGUAGES = [
    ("自动检测", ""), ("中文", "zh"), ("英语", "en"), ("日语", "ja"),
    ("韩语", "ko"), ("法语", "fr"), ("德语", "de"), ("西班牙语", "es"),
    ("俄语", "ru"), ("葡萄牙语", "pt"), ("意大利语", "it"), ("阿拉伯语", "ar"),
]

ENGINES = {
    "whisper": {
        "label": "Whisper",
        "models": {k: {"label": k, "size": v} for k, v in _WHISPER_SIZES.items()},
        "languages": WHISPER_LANGUAGES,
        "supports_prompt": True,
        "supports_translate": True,
        "device_options": ("cuda", "cpu"),
    },
    "sensevoice": {
        "label": "SenseVoice",
        "models": {
            "2024-07-17": {
                "label": "中文 (英日韩粤)",
                "size": "≈240MB",
                "dir": "sensevoice-2024-07-17",
                "files": ["model.int8.onnx", "tokens.txt"],
                "sources": [
                    {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/",
                     "files": ["model.int8.onnx", "tokens.txt"]},
                    {"tarball": f"{_GH_RELEASE}/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
                     "members": {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"}},
                ],
            },
            "2025-09-09": {
                "label": "中文 (英日韩粤) 新版",
                "size": "≈226MB (+65MB 标点)",
                "dir": "sensevoice-2025-09-09",
                "files": ["model.int8.onnx", "tokens.txt"],
                "sources": [
                    {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/resolve/main/",
                     "files": ["model.int8.onnx", "tokens.txt"]},
                    {"tarball": f"{_GH_RELEASE}/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
                     "members": {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"}},
                ],
                # 该变体不内嵌标点/ITN，转写结果需外挂 ct-punc 标点模型补齐
                "punct": True,
            },
        },
        "supports_prompt": False,
        "supports_translate": False,
        "device_options": ("cpu",),
        "languages": _SENSEVOICE_LANGUAGES,
    },
    "paraformer": {
        "label": "Paraformer",
        "models": {
            "zh-2024-03-09": {
                "label": "中英混合",
                "size": "≈230MB (+65MB 标点)",
                "dir": "paraformer-zh-2024-03-09",
                "files": ["model.int8.onnx", "tokens.txt"],
                "sources": [
                    {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-paraformer-zh-2024-03-09/resolve/main/",
                     "files": ["model.int8.onnx", "tokens.txt"]},
                    {"tarball": f"{_GH_RELEASE}/asr-models/sherpa-onnx-paraformer-zh-2024-03-09.tar.bz2",
                     "members": {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"}},
                ],
            },
            "zh-small-2024-03-09": {
                "label": "中英混合 轻量版",
                "size": "≈78MB (+65MB 标点)",
                "dir": "paraformer-zh-small-2024-03-09",
                "files": ["model.int8.onnx", "tokens.txt"],
                "sources": [
                    {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main/",
                     "files": ["model.int8.onnx", "tokens.txt"]},
                    {"tarball": f"{_GH_RELEASE}/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2",
                     "members": {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"}},
                ],
            },
            "trilingual-zh-cantonese-en": {
                "label": "中粤英三语",
                "size": "≈233MB (+65MB 标点)",
                "dir": "paraformer-trilingual-zh-cantonese-en",
                "files": ["model.int8.onnx", "tokens.txt"],
                "sources": [
                    {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-paraformer-trilingual-zh-cantonese-en/resolve/main/",
                     "files": ["model.int8.onnx", "tokens.txt"]},
                    {"tarball": f"{_GH_RELEASE}/asr-models/sherpa-onnx-paraformer-trilingual-zh-cantonese-en.tar.bz2",
                     "members": {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"}},
                ],
            },
            "zh-2025-10-07": {
                "label": "中英 (川渝方言增强)",
                "size": "≈227MB (+65MB 标点)",
                "dir": "paraformer-zh-2025-10-07",
                "files": ["model.int8.onnx", "tokens.txt"],
                "sources": [
                    {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-paraformer-zh-int8-2025-10-07/resolve/main/",
                     "files": ["model.int8.onnx", "tokens.txt"]},
                    {"tarball": f"{_GH_RELEASE}/asr-models/sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2",
                     "members": {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"}},
                ],
            },
        },
        "supports_prompt": False,
        "supports_translate": False,
        "device_options": ("cpu",),
        "languages": _PARAFORMER_LANGUAGES,
        # 中英双语模型原生自动混合，不消费语言参数：请求里带什么语言码都无害，
        # 服务端不应因此拒绝请求（保持对 Whisper API 客户端的兼容）
        "ignores_language": True,
    },
    "qwen3": {
        "label": "Qwen3-ASR",
        "models": {
            "0.6B": {
                "label": "0.6B（30语，LLM纠错）",
                "size": "≈0.9GB",
                "dir": "qwen3-asr-0.6B",
                "files": ["conv_frontend.onnx", "encoder.int8.onnx",
                          "decoder.int8.onnx", "tokenizer/vocab.json",
                          "tokenizer/merges.txt"],
                "sources": [
                    {"tarball": f"{_GH_RELEASE}/asr-models/"
                                "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
                     "members": {"conv_frontend.onnx": "conv_frontend.onnx",
                                 "encoder.int8.onnx": "encoder.int8.onnx",
                                 "encoder.onnx": "encoder.int8.onnx",
                                 "decoder.int8.onnx": "decoder.int8.onnx",
                                 "decoder.onnx": "decoder.int8.onnx"},
                     "dir_members": {"tokenizer/": "tokenizer"}},
                ],
            }
        },
        # 提示词框映射为逗号分隔热词（hotwords），构造时传入
        "supports_prompt": True,
        "supports_translate": False,
        "device_options": ("cpu",),
        "languages": _QWEN3_LANGUAGES,
    },
}

_DEFAULT_MODEL = {"whisper": "medium", "sensevoice": "2024-07-17",
                  "paraformer": "zh-2024-03-09", "qwen3": "0.6B"}

# ---------- Whisper 运行库按需下载（轻量版构建） ----------
# 轻量版 exe 不打包 faster-whisper 推理栈（ctranslate2/tokenizers/av 等），
# 首次切到 Whisper 引擎时从这里补齐：解压到 exe 旁 runtime\ 目录并注入
# sys.path。运行库包由 build_runtime_pack.py 从全量 venv 制作，托管在项目
# GitHub Releases；离线场景可直接把包放到 models\ 下（文件名见常量）。
WHISPER_RUNTIME_PACK_NAME = "whisper-runtime-cpu-cp310.tar.bz2"
WHISPER_RUNTIME_URLS = [
    "https://github.com/DaHuangGoldGOOD/Offline_ASRSuite/releases/download/"
    f"runtime-v1.0/{WHISPER_RUNTIME_PACK_NAME}",
]
WHISPER_RUNTIME_DIR = ROOT / "runtime"

_RUNTIME_MODULES = ("faster_whisper", "ctranslate2", "tokenizers")


def _try_lock(file):
    """尝试非阻塞文件锁，随文件句柄关闭自动释放。"""
    try:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        return False


def _install_active(directory: Path) -> bool:
    # 只读探测 OS 持锁状态，异常退出后残留的锁文件不影响用户手动离线补齐。
    try:
        with (directory / ".asr-install.lock").open("rb") as lock:
            return not _try_lock(lock)
    except FileNotFoundError:
        return False


@contextmanager
def _install_guard(directory: Path, ready, cancel_event):
    """仅首次安装写锁。进程退出时 OS 自动释放，下一次检查并补齐未完成的安装。

    锁文件本身保留，避免在仍有等待者时删除并重建导致两把锁并存。就绪路径仅读。
    ready 仅读取实际文件，锁状态由本函数处理，避免将自己的写锁误认为另一个进程。
    """
    _check_cancel(cancel_event)
    if ready() and not _install_active(directory):
        yield False
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".asr-install.lock").open("a+b") as lock:
        while not _try_lock(lock):
            _check_cancel(cancel_event)
            time.sleep(.1)
        _check_cancel(cancel_event)
        yield not ready()


def _extract_member(archive, member, dest, cancel_event):
    """仅发布完整成员。异常或取消时旧文件仍可用，未写完的模型不会通过体积检查。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with archive.extractfile(member) as src, part.open("wb") as out:
            while True:
                _check_cancel(cancel_event)
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
            if out.tell() != member.size:
                raise OSError("解压文件长度不完整")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def whisper_backend_available() -> bool:
    """当前环境是否已可用 Whisper 推理后端（faster-whisper 推理栈）。"""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in _RUNTIME_MODULES)


def whisper_cuda_available() -> bool:
    """Whisper 引擎（ctranslate2）是否值得尝试 GPU：有 NVIDIA 驱动即可尝试，
    cuDNN/cuBLAS 缺失时由加载层的回退兜底（见 apply_gpu_runtime 思路）。"""
    return has_cuda_driver()


def _inject_runtime_path() -> None:
    if str(WHISPER_RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(WHISPER_RUNTIME_DIR))
    try:
        os.add_dll_directory(str(WHISPER_RUNTIME_DIR))
    except (OSError, AttributeError):
        pass


def _runtime_files_ready() -> bool:
    return all((WHISPER_RUNTIME_DIR / m / "__init__.py").is_file() for m in _RUNTIME_MODULES)


def _runtime_ready() -> bool:
    return _runtime_files_ready() and not _install_active(WHISPER_RUNTIME_DIR)


def ensure_whisper_runtime(progress_cb=None, cancel_event=None, *, allow_download=True) -> None:
    r"""确保 faster-whisper 推理栈可用（轻量版首次切 Whisper 引擎时调用）。

    全量构建/源码 venv 里推理栈本来就存在，直接返回；轻量构建依次尝试：
    exe 旁 runtime\ 已解压 → models\ 里的本地包 → 远程下载（并行分块）。
    """
    if whisper_backend_available():
        return
    with _install_guard(WHISPER_RUNTIME_DIR, _runtime_files_ready, cancel_event) as install:
        if install:
            _install_whisper_runtime(progress_cb, cancel_event, allow_download)
            if not _runtime_files_ready():
                raise EngineError("load", "runtime", "Whisper 运行库不完整，请检查离线包。")
    _inject_runtime_path()


def _install_whisper_runtime(progress_cb, cancel_event, allow_download):
    # 1) 本地包（离线场景：手动把包放进 models\）
    local = MODEL_DIR / WHISPER_RUNTIME_PACK_NAME
    if _file_ok(local):
        try:
            _extract_runtime(local, cancel_event)
        except (tarfile.TarError, EOFError) as exc:
            raise EngineError("load", "runtime",
                              "Whisper 离线运行库包损坏，请更换配套压缩包后重试。") from exc
        return
    if not allow_download:
        raise EngineError("load", "runtime", "缺少 Whisper 运行库，请检查离线包。")

    # 2) 远程下载
    # 明确说在下载"运行库"而非模型——✓ 判定只看模型文件，运行库是另一回事；
    # 两者混在"首次使用需下载"一句里曾让用户误以为已下载的模型没被识别
    print(f"[asr_engine] Whisper 运行库缺失，开始下载 {WHISPER_RUNTIME_PACK_NAME}"
          "（约46MB，仅首次）...")
    _check_cancel(cancel_event)
    last_err: Exception | None = None
    for url in WHISPER_RUNTIME_URLS:
        try:
            _download_file(url, local, progress_cb, cancel_event)
            _extract_runtime(local, cancel_event)
            return
        except DownloadCancelled:
            raise  # 取消不换源重试
        except Exception as e:
            last_err = e
            (MODEL_DIR / (WHISPER_RUNTIME_PACK_NAME + ".part")).unlink(missing_ok=True)
    raise RuntimeError(
        "Whisper 运行库下载失败。可手动下载 "
        f"{WHISPER_RUNTIME_PACK_NAME} 放到 models\\ 目录后重试"
        f"（已尝试 {len(WHISPER_RUNTIME_URLS)} 个下载源）: {last_err}")


def _extract_runtime(tar_path: Path, cancel_event=None) -> None:
    """解压运行库包到 runtime\（成员名必须是顶层目录/文件，防路径穿越）。"""
    import tarfile
    print("[asr_engine] 解压 Whisper 运行库")
    # 至少一个缺失的入口文件留到最后才发布。取消或崩溃后不会误把半套库判为可用。
    entries = [(WHISPER_RUNTIME_DIR / m / "__init__.py").resolve() for m in _RUNTIME_MODULES]
    last = next((p for p in entries if not p.is_file()), None)
    pending = None
    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf:
            _check_cancel(cancel_event)
            dest = (WHISPER_RUNTIME_DIR / m.name).resolve()
            if not dest.is_relative_to(WHISPER_RUNTIME_DIR.resolve()):
                continue  # 跳过可疑成员
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if dest == last and m.isfile():
                pending = m
            elif m.isfile() and not dest.name.startswith(".asr-install"):
                _extract_member(tf, m, dest, cancel_event)
        if pending and all(p == last or p.is_file() for p in entries):
            _extract_member(tf, pending, last, cancel_event)
    if _runtime_files_ready():
        print("[asr_engine] Whisper 运行库就绪")


# 子句聚合按句末标点切分；句内的逗号等次级标点交给 sub_split 按比例分配
_CLAUSE_ENDERS = ("。", "！", "？", "；", "!", "?", ";", "…")


def _sanitize_hotwords(prompt: str) -> str:
    """Qwen3 的 hotwords 是热词偏置而非提示词：整句提示词会被模型复读进
    转写结果（实测）。只保留逗号分隔的短语片段（单个 ≤20 字，最多 8 个）。"""
    frags = re.split(r"[，,、；;。！？\n\t]+", prompt)
    kept = [f.strip() for f in frags if 0 < len(f.strip()) <= 20]
    return ",".join(kept[:8])


def engine_label(engine: str) -> str:
    return ENGINES.get(engine, {}).get("label", engine)


def engine_languages(engine: str) -> list[tuple[str, str]]:
    """引擎支持的语言列表 [(显示名, 语言码)]，语言码 "" 表示自动检测。"""
    return ENGINES.get(engine, {}).get("languages", [])


def language_supported(engine: str, code: str) -> bool:
    return any(c == code for _, c in engine_languages(engine))


def has_cuda_driver() -> bool:
    """机器上是否有 NVIDIA 驱动（nvcuda.dll 随驱动安装，与 torch 无关）。

    作为 sherpa 系引擎尝试 CUDA provider 的开关：有驱动才值得尝试，
    运行库（onnxruntime CUDA 版）缺不缺由 load() 的回退逻辑兜底。
    """
    try:
        import ctypes
        ctypes.WinDLL("nvcuda.dll")
        return True
    except (OSError, AttributeError):
        return False


def gpu_name() -> str | None:
    """NVIDIA 显卡名（nvidia-smi），取不到返回 None（/health 展示用）。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, timeout=5)
        name = out.stdout.decode(errors="replace").strip().splitlines()[0]
        return name or None
    except Exception:
        return None


_nvidia_dll_handles = {}
_WHISPER_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll")


def _add_nvidia_dll_dirs() -> None:
    """注册当前进程的 Whisper 依赖。打包时 cuBLAS 可独立增补，不替换 _internal。"""
    sp = ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    for bin_dir in [*sorted(sp.glob("*/bin")), ROOT / "whisper-cuda"]:
        if not bin_dir.is_dir() or bin_dir in _nvidia_dll_handles:
            continue
        try:
            # 句柄被回收时 Windows 会移除目录，首次编码才加载的 DLL 也需要它。
            _nvidia_dll_handles[bin_dir] = os.add_dll_directory(str(bin_dir))
        except (OSError, AttributeError):
            pass
        if str(bin_dir) not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


class AudioDecodeError(RuntimeError):
    """输入文件无法解码，与运行库或模型加载错误分开处理。"""


class EngineError(RuntimeError):
    """可直接显示的错误。原始异常仅保留在异常链，避免泄漏路径、热词或正文。"""

    def __init__(self, stage: str, reason_code: str, reason: str):
        self.stage = stage
        self.reason_code = reason_code
        self.reason = reason
        label = "识别中断" if stage == "inference" else "模型加载失败"
        super().__init__(f"{label}：{reason}")


def _dll_failure(name: str) -> tuple[str, str]:
    """只报告已知库名和相对检查位置。Windows 的错误 126 也可能是依赖缺失。"""
    ct2 = sys.modules.get("ctranslate2")
    dirs = [ROOT / "whisper-cuda", ROOT / "_internal" / "ctranslate2",
            ROOT / "_internal", WHISPER_RUNTIME_DIR / "ctranslate2", ROOT,
            *_nvidia_dll_handles]
    if getattr(ct2, "__file__", None):
        dirs.append(Path(ct2.__file__).parent)
    def found(dll):
        return any((d / dll).is_file() for d in dirs) or shutil.which(dll)

    location = r"_internal\ctranslate2 或 runtime\ctranslate2" if name.startswith("cudnn") else "whisper-cuda"
    if found(name):
        check = ("未找到配套的 cublasLt64_12.dll" if name == "cublas64_12.dll"
                 and not found("cublasLt64_12.dll") else "请核对依赖库、版本及位数")
        return ("dll_dependency", f"找到 {name} 但加载失败。{check}，"
                f"请用配套离线包检查 {location} 后重新检测。")
    return ("dll_missing", f"未找到 {name}。请检查程序旁的 {location} 目录，"
            "从配套离线包补齐运行库后重新检测。")


def _failure_reason(exc: Exception, *, gpu=False) -> tuple[str, str]:
    """诊断只采用白名单文案，第三方异常可能含完整路径、请求参数甚至模型输入。"""
    if isinstance(exc, EngineError):
        return exc.reason_code, exc.reason
    text = str(exc).lower()
    if isinstance(exc, AudioDecodeError):
        return "audio_decode", "无法解码音频，请检查文件及 ffmpeg。"
    if "translate" in text and "不支持" in text:
        return "unsupported_task", "仅 Whisper 支持 translate 翻译任务。"
    if isinstance(exc, PermissionError):
        return "permission", "访问被拒绝，请检查模型和运行库目录的权限。"
    if getattr(exc, "errno", None) == 28 or getattr(exc, "winerror", None) == 112:
        return "disk_full", "磁盘空间不足，请清理空间后重试。"
    if "下载失败" in text or isinstance(exc, (TimeoutError, urllib.error.URLError)):
        return "download_failed", "下载未完成，请检查网络或离线补齐模型及运行库后重试。"
    if ("out of memory" in text or "out_of_memory" in text
            or "alloc_failed" in text or isinstance(exc, MemoryError)):
        if gpu or any(s in text for s in ("cuda", "cublas", "cudnn", "gpu")):
            # HTTP 入口仍通过此短语映射 503。
            return "gpu_oom", "显存不足（out of memory），请释放显存或选用较小的模型。"
        return "memory", "内存不足，请释放内存或选用较小的模型。"
    for dll in _WHISPER_DLLS:
        if dll.lower() in text:
            return _dll_failure(dll)
    if any(s in text for s in ("driver", "no cuda", "nvcuda.dll", "no device",
                               "cuda is not", "not compiled with cuda")):
        return "gpu_driver", "无法使用 CUDA，请检查 NVIDIA 显卡、驱动及运行库版本。"
    if isinstance(exc, ImportError) or "dll" in text:
        return "runtime", "运行库缺失或加载失败，请检查配套运行库的版本和完整性。"
    if isinstance(exc, FileNotFoundError) or any(s in text for s in
            ("模型文件", "model.bin", "model file", "no such file", "model not found")):
        return "model_missing", "模型文件缺失或不完整，请补齐相应模型后重新加载。"
    if gpu or "cuda" in text:
        return "gpu_unavailable", "显卡加速异常，请检查驱动和 GPU 运行库，或选用 CPU。"
    return "engine", "请检查模型和运行库，重新加载后重试。"


def describe_error(exc: Exception, stage="load") -> str:
    """适用于设备面板及离线诊断，不回显第三方错误中的私有内容。"""
    if isinstance(exc, DownloadCancelled):
        return "已取消"
    if isinstance(exc, EngineError):
        return str(exc)
    if isinstance(exc, AudioDecodeError):
        return _failure_reason(exc)[1]
    return str(EngineError(stage, *_failure_reason(exc)))


@contextmanager
def _error_boundary(stage, provider="cpu", *, component=""):
    try:
        yield
    except (EngineError, DownloadCancelled, AudioDecodeError):
        raise
    except Exception as exc:
        code, reason = _failure_reason(exc, gpu=provider == "cuda")
        if component:
            reason = f"{component}异常，{reason}"
        raise EngineError(stage, code, reason) from exc


def _sherpa_cuda_ready(lib_dir: Path) -> bool:
    """CUDA 运行库是否已叠加且依赖齐备（CUDA 版 onnxruntime + cuBLAS/cuDNN
    DLL 同目录）。不齐备时不请求 cuda——sherpa 的 C++ 层会静默回退 CPU，
    请求了也拿不到 GPU，还刷一屏 ORT 报错。"""
    needed = ("onnxruntime_providers_cuda.dll", "cublasLt64_12.dll", "cudnn64_9.dll")
    return all((lib_dir / n).exists() for n in needed)


def default_model(engine: str) -> str:
    return _DEFAULT_MODEL[engine]


def _file_ok(p: Path) -> bool:
    """模型文件是否完整。下载器用 .part + 原子改名保证落盘即完整，
    门槛只需排除极小的残缺文件（如 silero_vad.onnx 仅 0.6MB，
    用 10MB 门槛会误判不完整导致每次加载都重新下载，断网时加载直接失败）。"""
    if not p.is_file():
        return False
    if p.suffix == ".onnx":
        return p.stat().st_size > 100 * 1024
    return p.stat().st_size > 0


def _files_ready(directory, names):
    return all(_file_ok(directory / f) for f in names)


def _package_ready(entry: dict) -> bool:
    d = MODEL_DIR / entry["dir"]
    return _files_ready(d, entry["files"]) and not _install_active(d)


def is_downloaded(engine: str, model_key: str) -> bool:
    """模型文件是否已完整落盘（.part 机制保证出现即完整）。"""
    if engine == "whisper":
        return _fw_is_downloaded(model_key)
    entry = ENGINES[engine]["models"].get(model_key)
    if not entry:
        return False
    return _package_ready(entry)


def _fw_is_downloaded(model_key: str) -> bool:
    d = _fw_model_dir(model_key)
    return _files_ready(d, _FW_REQUIRED_FILES) and not _install_active(d)


def missing_components(engine: str, model_key: str) -> list[str]:
    """仅检查本地缺项，不加载模型、联网或创建目录。已有离线运行库包可就地解压。"""
    missing = [] if is_downloaded(engine, model_key) else ["识别模型"]
    if engine == "whisper":
        if not (whisper_backend_available() or _runtime_ready()
                or _file_ok(MODEL_DIR / WHISPER_RUNTIME_PACK_NAME)):
            missing.append("Whisper 运行库")
    else:
        if not _has_vad():
            missing.append("语音检测模型")
        entry = ENGINES[engine]["models"].get(model_key, {})
        if (engine == "paraformer" or entry.get("punct")) and not _has_punct():
            missing.append("标点模型")
    return missing


# ---------- faster-whisper 模型（ctranslate2 格式，HF Systran 仓库） ----------
# 与旧 openai-whisper 的 {key}.pt 完全不同的布局：models/faster-whisper-{key}/
_FW_SOURCES = [  # 按序尝试，失败换下一个源
    "https://hf-mirror.com/Systran/{repo}/resolve/main/",
    "https://huggingface.co/Systran/{repo}/resolve/main/",
]
_FW_REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json")
_FW_OPTIONAL_FILES = ("vocabulary.txt", "vocabulary.json", "preprocessor_config.json")


def _fw_model_dir(model_key: str) -> Path:
    return MODEL_DIR / f"faster-whisper-{model_key}"


def _fw_ensure_model(model_key: str, progress_cb=None, cancel_event=None) -> None:
    """下载 faster-whisper 模型（逐文件，required 缺一不可，optional 容忍 404）。"""
    d = _fw_model_dir(model_key)
    with _install_guard(d, lambda: _files_ready(d, _FW_REQUIRED_FILES), cancel_event) as install:
        if install:
            _download_whisper_model(d, model_key, progress_cb, cancel_event)


def _download_whisper_model(d, model_key, progress_cb, cancel_event):
    repo = f"faster-whisper-{model_key}"
    for fname in (*_FW_REQUIRED_FILES, *_FW_OPTIONAL_FILES):
        _check_cancel(cancel_event)
        dest = d / fname
        if _file_ok(dest) or (fname in _FW_OPTIONAL_FILES and dest.exists()):
            continue
        last_err: Exception | None = None
        for base in _FW_SOURCES:
            try:
                _download_file(base.format(repo=repo) + fname, dest, progress_cb,
                               cancel_event)
                last_err = None
                break
            except DownloadCancelled:
                raise  # 取消不换源重试
            except Exception as e:
                last_err = e
                dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
        if last_err is not None:
            if fname in _FW_OPTIONAL_FILES:
                continue  # 可选文件：404/网络失败都跳过
            raise RuntimeError(f"模型 {repo} 的 {fname} 下载失败: {last_err}")


def _has_vad() -> bool:
    return _package_ready(_VAD_ENTRY)


def _has_punct() -> bool:
    return _package_ready(_PUNCT_ENTRY)


class DownloadCancelled(Exception):
    """用户主动取消。下载、分块推理及说话人分离共用此异常，以兼容旧入口。"""


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled()


def _fetch_range(url: str, start: int, end: int, out_path: Path,
                 cancel_event=None) -> None:
    """下载 [start, end] 字节区间到独立分片文件（多连接并行用）。"""
    _check_cancel(cancel_event)
    req = urllib.request.Request(
        url, headers={"User-Agent": "OfflineASRSuite/2.0", "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r, \
            open(out_path, "wb") as f:
        # 部分镜像会忽略 Range 并返回整个文件，不能把 16 份模型拼起来。
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                f"bytes {start}-{end}/"):
            raise OSError("服务器未返回请求的字节范围")
        while True:
            _check_cancel(cancel_event)  # 1MB 分块间隙响应取消
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
        if f.tell() != end - start + 1:
            raise OSError("下载分片长度不完整")


def _download_file(url: str, dest: Path, progress_cb=None, cancel_event=None) -> None:
    """下载到 .part 再原子改名；大文件（>64MB）自动 16 连接分块并行（GitHub
    Releases 对单连接限速明显，多连接可快一个数量级），失败回退单连接。

    进度经 progress_cb(已下载字节, 总字节或0) 回报；cancel_event 置位时抛
    DownloadCancelled（.part 清理后中止，不留残缺文件）。
    """
    _check_cancel(cancel_event)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "OfflineASRSuite/2.0"}
    total = 0
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            total = int(r.headers.get("Content-Length") or 0)
    except Exception:
        total = 0
    _check_cancel(cancel_event)

    if total > (64 << 20):
        try:
            _download_parallel(url, part, total, progress_cb, cancel_event)
            _check_cancel(cancel_event)
            part.replace(dest)
            return
        except DownloadCancelled:
            part.unlink(missing_ok=True)
            raise  # 取消不能再回退单连接重试
        except Exception:  # 并行失败（不支持 Range/网络抖动）回退单连接
            part.unlink(missing_ok=True)

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            expected = int(r.headers.get("Content-Length") or 0)
            done = 0
            with open(part, "wb") as f:
                while True:
                    _check_cancel(cancel_event)
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if progress_cb:
                        progress_cb(done, expected or total)
            if not done or ((expected or total) and done != (expected or total)):
                raise OSError("下载长度与响应不一致")
            _check_cancel(cancel_event)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)


def _download_parallel(url: str, part: Path, total: int, progress_cb=None,
                       cancel_event=None, n_conn: int = 16) -> None:
    """16 连接 Range 分块下载，各分片落盘后顺序拼接（先写分片目录再合并）。"""
    from concurrent.futures import ThreadPoolExecutor
    import tempfile

    chunk = (total + n_conn - 1) // n_conn
    # ignore_cleanup_errors：Windows 上杀软常在清理时仍占用刚写完的大分片，
    # 清理失败不能连累下载成果（残留目录交给系统临时目录清理）
    with tempfile.TemporaryDirectory(prefix="asr_par_",
                                     ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        done_bytes = [0]
        lock = threading.Lock()

        def job(i: int) -> None:
            start = i * chunk
            end = min(start + chunk - 1, total - 1)
            _fetch_range(url, start, end, tmp / f"p{i}", cancel_event)
            with lock:
                done_bytes[0] += end - start + 1
                if progress_cb:
                    progress_cb(done_bytes[0], total)

        with ThreadPoolExecutor(max_workers=n_conn) as ex:
            list(ex.map(job, range(n_conn)))
        with open(part, "wb") as out:
            for i in range(n_conn):
                _check_cancel(cancel_event)
                with open(tmp / f"p{i}", "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 20)


def _download_from_source(source: dict, entry: dict, progress_cb=None,
                          dest_dir: Path | None = None,
                          cancel_event=None) -> None:
    """按一种来源把 entry 需要的文件补齐；失败抛异常，由调用方换下一个来源。

    dest_dir 供测试注入目标目录；缺省解压到 MODEL_DIR/entry["dir"]。
    """
    _check_cancel(cancel_event)
    d = dest_dir or (MODEL_DIR / entry["dir"])
    d.mkdir(parents=True, exist_ok=True)
    if "tarball" in source:
        members = source["members"]
        dir_members = source.get("dir_members") or {}  # {"tokenizer/": "tokenizer"}
        # ignore_cleanup_errors：杀软扫描刚写完的大 tar 包常导致清理期
        # PermissionError——解包已完成的成果不能被清理失败连累（曾致
        # "下载 100% 后加载仍失败"的假性无限加载）
        with tempfile.TemporaryDirectory(prefix="asr_dl_",
                                         ignore_cleanup_errors=True) as tmp:
            tar_path = Path(tmp) / "model.tar.bz2"
            # tarball 字段是本地已有文件时直接复用（重试省去 878MB 重下）
            if Path(source["tarball"]).is_file():
                shutil.copyfile(source["tarball"], tar_path)
            else:
                _check_cancel(cancel_event)
                _download_file(source["tarball"], tar_path, progress_cb,
                               cancel_event)
            with tarfile.open(tar_path, "r:bz2") as tf:
                written = set()
                # 按成员 basename 匹配，兼容打包目录层级差异；
                # 多个成员名可映射到同一目标文件（如 fp32/int8 二选一）
                for m in tf:
                    _check_cancel(cancel_event)
                    if not m.isfile():
                        continue
                    base = Path(m.name).name
                    dest_dir_root = None
                    rel = None
                    for src_prefix, dst_dir in dir_members.items():
                        norm = m.name.replace("\\", "/")
                        # 目录前缀可能带压缩包顶层目录（如
                        # "sherpa-onnx-.../tokenizer/vocab.json"），取前缀
                        # 之后的部分；找不到前缀才视为不匹配
                        idx = norm.find(src_prefix)
                        if idx != -1:
                            dest_dir_root = dst_dir
                            rel = norm[idx + len(src_prefix):]
                            break
                    if dest_dir_root is not None:
                        # 目录成员（如 HF tokenizer 的 vocab.json/merges.txt）
                        dest = d / dest_dir_root / rel
                        if not dest.resolve().is_relative_to((d / dest_dir_root).resolve()):
                            continue  # 防路径穿越
                        _extract_member(tf, m, dest, cancel_event)
                        continue
                    if base in members:
                        dest_name = members[base]
                        if dest_name not in written:
                            _extract_member(tf, m, d / dest_name, cancel_event)
                            written.add(dest_name)
                missing = set(members.values()) - written
                if missing:
                    raise RuntimeError(f"压缩包内缺少成员: {', '.join(sorted(missing))}")
    else:
        for fname in entry["files"]:
            _check_cancel(cancel_event)
            dest = d / fname
            if _file_ok(dest):  # 断点续传式的逐文件补齐
                continue
            _download_file(source["base"] + fname, dest, progress_cb, cancel_event)


def _ensure_package(entry: dict, progress_cb=None, cancel_event=None) -> None:
    d = MODEL_DIR / entry["dir"]
    with _install_guard(d, lambda: _files_ready(d, entry["files"]), cancel_event) as install:
        if install:
            _download_package(d, entry, progress_cb, cancel_event)


def _download_package(d, entry, progress_cb, cancel_event):
    # 下载可能耗时数分钟（GB 级 tar 包），必须让用户知道卡住的原因；
    # 进度条本体只报字节数，看不出在下载哪个模型
    print(f"[asr_engine] 模型缺失，开始下载补齐: {entry['dir']} "
          f"（下载期间托盘会显示进度，完成后自动继续加载）")
    _check_cancel(cancel_event)
    last_err: Exception | None = None
    for source in entry["sources"]:
        try:
            _download_from_source(source, entry, progress_cb,
                                  cancel_event=cancel_event)
            missing = [f for f in entry["files"] if not _file_ok(d / f)]
            if missing:
                raise RuntimeError(f"模型文件缺失或不完整: {', '.join(missing)}")
            return
        except DownloadCancelled:
            raise  # 取消不换源重试
        except Exception as e:  # 换下一个来源
            last_err = e
    raise RuntimeError(
        f"模型下载失败，请检查网络后重试（已尝试 {len(entry['sources'])} 个下载源）: {last_err}")


def ensure_downloaded(engine: str, model_key: str, progress_cb=None,
                      cancel_event=None) -> None:
    """确保引擎所需模型齐备（首次使用自动下载）。sherpa 系引擎会顺带补齐 VAD 与标点模型。"""
    if engine == "whisper":
        if not whisper_backend_available():
            ensure_whisper_runtime(progress_cb, cancel_event)  # 轻量版：按需下载推理栈
        _fw_ensure_model(model_key, progress_cb, cancel_event)
        return
    entry = ENGINES[engine]["models"][model_key]
    _ensure_package(entry, progress_cb, cancel_event)
    _ensure_package(_VAD_ENTRY, progress_cb, cancel_event)
    # Paraformer 全系与无内嵌标点的 SenseVoice 变体都需要外挂标点模型
    if engine == "paraformer" or entry.get("punct"):
        _ensure_package(_PUNCT_ENTRY, progress_cb, cancel_event)


class _DeviceState:
    """状态随实例生存，读取时给出快照，避免后台线程改写已经入队的事件。"""

    _verified = False
    _reason = ("", "")

    @property
    def device_info(self) -> dict:
        return dict(requested=self._requested, actual=self.provider,
                    stage="verified" if self._verified else "loaded",
                    reason_code=self._reason[0], reason=self._reason[1],
                    compute_type=getattr(self, "compute_type", ""))


class _AudioProgress:
    """报告已识别音频位置，单位为秒。生成器完全消费前不报 100%。"""

    def __init__(self, samples, callback, cancel_event):
        self.total = samples.size / 16000.0
        self.callback = callback
        self.cancel_event = cancel_event
        self._last = self._next = 0
        if callback and self.total:
            callback(0., self.total)
        _check_cancel(cancel_event)

    def advance(self, seconds):
        _check_cancel(self.cancel_event)
        if not self.callback or not self._last < seconds < self.total:
            return
        now = time.monotonic()
        if now >= self._next:
            self._last = seconds
            self._next = now + .12
            self.callback(seconds, self.total)
            _check_cancel(self.cancel_event)

    def finish(self):
        _check_cancel(self.cancel_event)
        if self.callback and self.total:
            self.callback(self.total, self.total)
            _check_cancel(self.cancel_event)


class WhisperEngine(_DeviceState):
    """faster-whisper（ctranslate2）后端包装，对外保持 whisper 行为。

    与 openai-whisper 的差异都在这里消化：fp16 换成 compute_type、
    生成器结果换成 whisper 风格 dict、音频文件统一走 ffmpeg 自解码
    （绕开 PyAV 依赖，缩小运行库包）。
    """

    engine = "whisper"

    def __init__(self, model, device: str, compute_type: str, *, requested=None, reason=("", "")):
        self.model = model  # faster_whisper.WhisperModel
        self.provider = device  # 实际生效设备（请求 cuda 失败会回退 cpu）
        self.compute_type = compute_type
        self._requested = requested or device
        self._reason = reason

    def transcribe(self, audio, language=None, initial_prompt=None, task="transcribe",
                   want_timestamps=True, fast=False, progress_cb=None, cancel_event=None):
        _check_cancel(cancel_event)
        if isinstance(audio, np.ndarray):
            samples = audio
        else:
            samples = _decode_audio(audio, cancel_event=cancel_event)  # ffmpeg 直解，不经 PyAV
        if not samples.size:
            raise AudioDecodeError("音频解码后无数据，请检查文件是否损坏")
        progress = _AudioProgress(samples, progress_cb, cancel_event)
        kwargs = dict(
            language=language or None,
            task=task,
            beam_size=1 if fast else 5,
            # fast 档对齐旧 whisper 行为（贪心 + 不要时间戳）
            without_timestamps=bool(fast),
            condition_on_previous_text=True,
            vad_filter=False,  # 时间戳用自带 segment 边界，长音频交给调用方
        )
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        # 实际的 GPU 编码也可能在消费生成器时才发生。中途失败不能静默重跑。
        with _error_boundary("inference", self.provider):
            segments_iter, info = self.model.transcribe(samples, **kwargs)
            _check_cancel(cancel_event)
            segments = []
            for s in segments_iter:
                segments.append({"start": float(s.start), "end": float(s.end),
                                 "text": (s.text or "").strip()})
                progress.advance(float(s.end))
        self._verified = True
        progress.finish()
        return {"text": _join_texts(s["text"] for s in segments),
                "segments": segments,
                "language": getattr(info, "language", None) or language or "zh"}


def _direct_decode_limit(engine: str) -> float:
    """语音输入档（want_timestamps=False）免 VAD 整段直解的时长上限。

    Qwen3 上限与 VAD 块长一致（15s）：等价单个合法块，KV cache 预算
    （max_total_len=1024）不变；其余引擎沿用 30s。此前 Qwen3 被排除在
    直解外、一律 VAD 分块（0.4s 判线），句中思考停顿（停顿压缩"句界
    保护档"保留的 ≥0.7s 静音）必然被切成两段，块尾各自收句号。"""
    return 15.0 if engine == "qwen3" else 30.0


def _qwen_threads() -> int:
    """本机 2/4/6/8 线程对照，6 线程收益最好。小机器留出录音和 UI 余量。"""
    cpus = os.cpu_count() or 2
    default = min(6, max(1, cpus // 2))
    try:
        override = int(os.environ.get("ASR_QWEN_THREADS", "0"))
    except ValueError:
        return default
    return min(override, cpus) if override > 0 else default


class SherpaEngine(_DeviceState):
    """sherpa-onnx 离线引擎（SenseVoice / Paraformer / Qwen3）的统一转写管线。"""

    # SenseVoice 支持的语言码（其余语言一律回退自动检测）
    _SV_LANGS = {"zh", "en", "ja", "ko", "yue"}

    def __init__(self, recognizer, engine: str, punct=None, factory=None, language="",
                 provider="cpu"):
        self.recognizer = recognizer
        self.engine = engine
        self.punct = punct  # Paraformer 无标点输出，需外挂标点模型；SenseVoice 为 None
        self.factory = factory  # 重建识别器的工厂（SenseVoice 换语言 / Qwen3 换热词）
        self.language = language  # 当前识别器构造时使用的语言码（"" = 自动）
        self.hotwords = ""  # Qwen3-ASR：当前识别器构造时使用的热词（逗号分隔）
        self.provider = provider  # 实际生效的执行后端（请求 cuda 失败会回退 "cpu"）
        self._requested = provider

    def _rebuild_for_language(self, language) -> None:
        """SenseVoice 的 language 是构造参数：请求语言变化时重建识别器（约几秒）。"""
        target = language if language in self._SV_LANGS else ""
        if target == self.language or self.factory is None:
            return
        # 语言重建失败不能继续用上一个请求的语言。
        self.recognizer = self.factory(target)
        self.language = target
        self._verified = False

    def _rebuild_for_hotwords(self, hotwords: str) -> None:
        """Qwen3-ASR 的热词是构造参数：提示词内容变化时重建识别器。"""
        if self.engine != "qwen3" or self.factory is None or hotwords == self.hotwords:
            return
        # 失败时不能把上一条请求的热词用于本次转写。
        self.recognizer = self.factory(hotwords)
        self.hotwords = hotwords
        self._verified = False

    def _lang_name(self, language) -> str | None:
        """语言码 → 每流 set_option 用的名字；仅 Qwen3 支持（英文全名），其余 None。"""
        if self.engine == "qwen3":
            return _QWEN3_LANG_NAMES.get(language or "")
        return None

    def _decode_stream(self, samples: np.ndarray, lang_name: str | None = None):
        stream = self.recognizer.create_stream()
        if lang_name:
            try:
                stream.set_option("language", lang_name)
            except Exception:  # 语言名不被接受时退回自动检测
                pass
        stream.accept_waveform(16000, samples)
        self.recognizer.decode_stream(stream)
        return stream.result

    # ---------- 内部工具 ----------

    def _punctuate(self, text: str) -> str:
        if self.punct is not None and text:
            try:
                text = self.punct.add_punctuation(text)
            except Exception:  # 标点失败不影响转写主流程
                pass
        return text

    def _clause_segments(self, result, offset: float):
        """用 token 级时间戳把一段文本按句末标点聚合成子句级 segments。

        仅当 tokens 与 timestamps 一一对应、且与 result.text 一致时使用
        （SenseVoice + use_itn 的情况），否则返回 None 回退到段级边界。
        """
        tokens = list(getattr(result, "tokens", None) or [])
        stamps = list(getattr(result, "timestamps", None) or [])
        if not tokens or len(tokens) != len(stamps):
            return None
        joined = "".join(tokens).replace(" ", "")
        text = (result.text or "").replace(" ", "")
        if not joined or abs(len(joined) - len(text)) > max(2, len(text) // 10):
            return None
        groups, cur = [], []
        for tok, ts in zip(tokens, stamps):
            cur.append((tok, ts))
            if any(p in tok for p in _CLAUSE_ENDERS):
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        segs = []
        for g in groups:
            text_part = "".join(t for t, _ in g).strip()
            if not text_part:
                continue
            segs.append({"start": round(offset + g[0][1], 3),
                         "end": round(offset + g[-1][1] + 0.06, 3),
                         "text": text_part})
        return segs or None

    def _decode_chunk(self, chunk, start_sample: int, group: bool, out: list,
                      lang_name: str | None = None, prefetch=None):
        chunk = np.asarray(chunk, dtype=np.float32)  # VAD 段的 samples 可能是 list
        if chunk.size == 0:
            return
        text = None
        if prefetch is not None and self.engine == "qwen3" and not group:
            text = prefetch.lookup(self.recognizer, lang_name, start_sample, chunk)
        if text is None:
            result = self._decode_stream(chunk, lang_name)
            text = (result.text or "").strip()
        if not text:
            return
        offset = start_sample / 16000.0
        if self.punct is not None:  # Paraformer：先补标点再入段
            text = self._punctuate(text)
        if group:
            segs = self._clause_segments(result, offset)
            if segs:
                out.extend(segs)
                return
        end = (start_sample + chunk.size) / 16000.0
        out.append({"start": round(offset, 3), "end": round(end, 3), "text": text})

    def _recognize(self, samples: np.ndarray, want_timestamps: bool,
                   lang_name: str | None = None, prefetch=None, progress=None):
        """返回 (segments, lang)。短音频单次解码，长音频经 VAD 分段。"""
        duration = samples.size / 16000.0
        lang = ""
        if not want_timestamps and duration <= _direct_decode_limit(self.engine):
            # 语音输入档：整段直接解码，免 VAD 开销与块边界强断句
            # （Qwen3 上限 15s，受 KV cache 预算约束，见 _direct_decode_limit）
            result = self._decode_stream(samples, lang_name)
            self._verified = True
            lang = getattr(result, "lang", "") or ""
            text = (result.text or "").strip()
            if self.punct is not None and text:
                text = self._punctuate(text)
            segs = []
            if text:
                segs.append({"start": 0.0, "end": round(duration, 3), "text": text})
            return segs, lang

        vad = self._new_vad(want_timestamps)
        segments: list = []
        group = (want_timestamps and self.engine == "sensevoice"
                 and self.punct is None)
        stop = progress.cancel_event if progress else None
        for start, chunk in _vad_chunks(vad, samples, final=True, cancel_event=stop):
            _check_cancel(stop)
            self._decode_chunk(chunk, start, group, segments, lang_name, prefetch)
            if chunk.size:
                self._verified = True
            if progress:
                progress.advance((start + chunk.size) / 16000.0)
        return segments, lang

    def _new_vad(self, want_timestamps: bool):
        import sherpa_onnx
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(MODEL_DIR / _VAD_ENTRY["dir"] / "silero_vad.onnx"),
                threshold=0.5,
                # 时间戳档保持 0.4s 细分段（GUI/server 依赖段边界作时间戳）；
                # 语音输入档抬到 2.0s——只在真长静音切块，配合 2.5s 自动停线，
                # 句中思考停顿不再成为切块点
                min_silence_duration=0.4 if want_timestamps else 2.0,
                min_speech_duration=0.25, window_size=512,
                # Qwen3 的 LLM 解码器有 KV cache 上限，块长留出输出预算
                max_speech_duration=15.0 if self.engine == "qwen3" else 20.0),
            sample_rate=16000)
        return sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=120)

    # ---------- 对外接口 ----------

    def transcribe(self, audio, language=None, initial_prompt=None, task="transcribe",
                   want_timestamps=True, fast=False, prefetch=None, progress_cb=None,
                   cancel_event=None):
        _check_cancel(cancel_event)
        if task != "transcribe":
            raise EngineError("inference", "unsupported_task", "仅 Whisper 支持 translate 翻译任务。")
        lang_name = self._lang_name(language or "")
        with _error_boundary("load", self.provider):
            if self.engine == "qwen3":
                self._rebuild_for_hotwords(_sanitize_hotwords(initial_prompt or ""))
            else:
                self._rebuild_for_language(language or "")
        samples = (audio if isinstance(audio, np.ndarray)
                   else _decode_audio(audio, cancel_event=cancel_event))
        if samples.size == 0:
            raise AudioDecodeError("音频解码后无数据，请检查文件是否损坏")
        progress = _AudioProgress(samples, progress_cb, cancel_event)
        with _error_boundary("inference", self.provider):
            segments, detected = self._recognize(samples, want_timestamps, lang_name,
                                                 prefetch, progress)
        progress.finish()
        if self.engine == "qwen3":
            # 输出侧护栏：截断解码器漂移（EOS 后幻觉续写），空段丢弃
            segments = [{"start": s["start"], "end": s["end"],
                         "text": t}
                        for s in segments
                        if (t := _strip_generated_special_tokens(s["text"]))]
        full_text = _join_texts(s["text"] for s in segments)
        # 检测语言优先（SenseVoice 提供 lang），否则沿用请求里的 language
        return {"text": full_text,
                "segments": segments,
                "language": detected or language or "zh"}


def _vad_chunks(vad, samples, *, final, cancel_event=None):
    """仅在完整录音末尾 flush，录音中的最后半句不提前断开。"""
    def ready():
        while not vad.empty():
            front = vad.front
            yield front.start, np.asarray(front.samples, dtype=np.float32)
            vad.pop()

    for i in range(0, samples.size, 512):
        if cancel_event is not None and i % 16384 == 0:
            _check_cancel(cancel_event)  # 长静音也能取消
        vad.accept_waveform(samples[i:i + 512])
        if not vad.empty():
            yield from ready()
    if final:
        vad.flush()
        yield from ready()


class QwenVoicePrefetch:
    """单次口述期间预识别 VAD 已结束的段。结果仅在本次录音内存中保留。"""

    def __init__(self, model: SherpaEngine, language, frames, preprocess=None):
        self.recognizer = model.recognizer
        self.lang = model._lang_name(language)
        self._stop = threading.Event()
        self._ready = {}
        self.hits = 0
        self.thread = threading.Thread(target=self._run, args=(model, frames, preprocess),
                                       daemon=True, name="QwenVoicePrefetch")
        self.thread.start()

    def _run(self, model, frames, preprocess):
        try:
            # 短句直接走原有整段路径，不加载 VAD。frames 由录音线程只追加不修改。
            if self._stop.wait(_direct_decode_limit("qwen3")):
                return
            vad = model._new_vad(False)
            consumed = 0
            pending = np.empty(0, dtype=np.float32)
            while not self._stop.is_set():
                batch = frames[consumed:]
                if batch:
                    consumed += len(batch)
                    data = np.concatenate((pending, np.concatenate(batch)[:, 0]))
                    end = data.size // 512 * 512
                    pending = data[end:].copy()
                    for start, chunk in _vad_chunks(vad, data[:end], final=False):
                        if self._stop.is_set():
                            return
                        if preprocess is not None:
                            # 已知停顿压缩会改变本段时，避免做一次注定无效的推理。
                            pcm = np.concatenate(frames[:consumed])[:, 0]
                            prepared = preprocess(pcm)
                            if not np.array_equal(prepared[start:start + chunk.size], chunk):
                                continue
                        if self._stop.is_set():
                            return
                        result = model._decode_stream(chunk, self.lang)
                        self._ready[start] = (chunk, (result.text or "").strip())
                self._stop.wait(0.25)
        except Exception as exc:
            # 最终仍会完整分段，未预识别的部分走正常路径。
            print(f"[qwen3] 预识别中止，停录后正常识别 ({type(exc).__name__})")

    def stop(self):
        self._stop.set()

    def join(self):
        self.stop()
        self.thread.join()

    def lookup(self, recognizer, lang, start, chunk):
        # 停顿压缩可能改变分段，即使起点相同也必须核对全部样本。
        entry = self._ready.get(start)
        if (recognizer is self.recognizer and lang == self.lang
                and entry is not None and np.array_equal(entry[0], chunk)):
            self.hits += 1
            return entry[1]
        return None


def _join_texts(texts) -> str:
    """拼接全文；前段以 ASCII 字符（含句末标点）结尾且后段以 ASCII 字母数字
    开头时补空格（英文分块边界；中文句号后不加空格）。"""
    out = ""
    for t in texts:
        t = t.strip()
        if not t:
            continue
        if out and out[-1].isascii() and t[0].isascii() and t[0].isalnum():
            out += " "
        out += t
    return out.strip()


# Qwen3 的特殊标记（tokenizer decode 会把它们混进纯文本输出）
_QWEN_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>\s]{2,32}\|>")


def _strip_generated_special_tokens(text: str) -> str:
    """截断 Qwen3 解码器漂移产生的幻觉文本（输出侧护栏）。

    sherpa-onnx 的 qwen3 解码在 EOS 处不稳定：模型明明生成了 <|endoftext|>，
    却被当普通 token decode 进输出且不停止生成，EOS 之后是"百科/对话续写"
    幻觉（2026-12-08 实证：4.4s 语音"买高了还要退"后接 Human Rights Watch
    百科段，同音频两次幻觉内容不同=概率性漂移）。特殊标记不可能出现在真实
    语音里 → 标记及之后内容零误杀截断，标记前是正常转写。"""
    m = _QWEN_SPECIAL_TOKEN_RE.search(text)
    return text[:m.start()].rstrip() if m else text


def _find_ffmpeg() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_audio(path, *, cancel_event=None, limit_seconds=0) -> np.ndarray:
    """任意音/视频文件 → 16kHz 单声道 float32。取消时仅终止本次解码子进程。"""
    _check_cancel(cancel_event)
    ff = _find_ffmpeg()
    if not ff:
        raise AudioDecodeError("未找到 ffmpeg，无法解码音频文件")
    args = [ff, "-nostdin", "-v", "error", "-i", str(path)]
    if limit_seconds > 0:
        args += ["-t", str(float(limit_seconds))]
    args += ["-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    try:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    if proc.poll() is None:
                        proc.kill()
                    proc.communicate()
                    raise DownloadCancelled()
                try:
                    data, error = proc.communicate(timeout=.2 if cancel_event is not None else None)
                    break
                except subprocess.TimeoutExpired:
                    continue
    except OSError as exc:
        raise AudioDecodeError("无法运行 ffmpeg，请检查解码组件及权限。") from exc
    _check_cancel(cancel_event)
    if proc.returncode != 0:
        # 原始 stderr 可能含用户文件名或媒体元数据。
        if b"does not contain any stream" in error:
            raise AudioDecodeError("未找到音轨，请选择包含音频的文件。")
        raise AudioDecodeError("ffmpeg 解码失败，请确认文件可读且格式受支持。")
    if not data:
        raise AudioDecodeError("音频解码后无数据，请检查文件是否损坏")
    pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    pcm /= 32768.0  # 避免长课音频额外驻留一份 float32 副本
    return pcm


def _load_punctuator():
    """加载 ct-transformer 标点模型（Paraformer 全系与无内嵌标点的 SenseVoice 变体共用）。"""
    import sherpa_onnx

    return sherpa_onnx.OfflinePunctuation(sherpa_onnx.OfflinePunctuationConfig(
        model=sherpa_onnx.OfflinePunctuationModelConfig(
            ct_transformer=str(MODEL_DIR / _PUNCT_ENTRY["dir"] / "model.onnx"),
            num_threads=2)))


def load(engine: str, model_key: str, device: str = "cpu", progress_cb=None,
         cancel_event=None, initial_prompt=None, *, allow_download=True):
    """加载引擎模型；sherpa 系模型缺失时先自动下载（进度经 progress_cb 回报）。

    cancel_event（threading.Event）置位时下载中止并抛 DownloadCancelled，
    allow_download=False 时仅用已有本地文件，缺项直接报错。返回模型上的
    device_info 为当前快照，验证阶段应在首次推理完成后重新取值。

    ⚠️ sherpa 系的 device="cuda" 是实验通道（apply_gpu_runtime.py 叠加官方
    CUDA 运行库后可用）：实测 ORT 1.28 的 CUDA EP 对这三个模型有正确性/性能
    问题（Paraformer GPU 输出错误、SenseVoice/Qwen3 反而更慢），入口层一律
    固定 CPU，不要在生产上启用。Whisper 走 faster-whisper/ctranslate2：
    GPU 仅需 cuDNN/cuBLAS DLL（无需 torch），缺失时自动回退 CPU。
    """
    if engine not in ENGINES:
        raise ValueError(f"未知引擎: {engine}")
    _check_cancel(cancel_event)
    with _error_boundary("load"):
        if not allow_download:
            missing = missing_components(engine, model_key)
            if missing:
                raise EngineError("load", "model_missing",
                                  "缺少" + "、".join(missing) + "，请补齐后重新加载。")
            if engine == "whisper" and not whisper_backend_available():
                ensure_whisper_runtime(progress_cb, cancel_event, allow_download=False)
        else:
            ensure_downloaded(engine, model_key, progress_cb, cancel_event)
        _check_cancel(cancel_event)
        if engine == "whisper":
            model = _load_whisper(model_key, device, cancel_event)
        else:
            model = _load_sherpa(engine, model_key, device, initial_prompt)
        _check_cancel(cancel_event)
        return model


def _load_whisper(model_key, device, cancel_event):
    if device == "cuda":
        _add_nvidia_dll_dirs()
    import ctranslate2
    import faster_whisper

    def build(provider, compute_type):
        return faster_whisper.WhisperModel(
            str(_fw_model_dir(model_key)), device=provider,
            compute_type=compute_type, cpu_threads=4)

    reason = ("", "")
    if device == "cuda":
        try:
            supported = ctranslate2.get_supported_compute_types("cuda")
            # 驱动查询无法验证首次编码才会加载的用户态库。仅探测，不安装。
            import ctypes
            for dll in _WHISPER_DLLS:
                try:
                    ctypes.WinDLL(dll)
                except (OSError, AttributeError) as exc:
                    raise EngineError("load", *_dll_failure(dll)) from exc
            compute = "int8_float16" if "int8_float16" in supported else "float16"
            _check_cancel(cancel_event)
            model = build("cuda", compute)
            if getattr(getattr(model, "model", None), "device", None) == "cpu":
                reason = ("gpu_unavailable", "推理后端未能启用显卡，请检查 GPU 运行库。")
                del model
            else:
                return WhisperEngine(model, "cuda", compute)
        except DownloadCancelled:
            raise
        except Exception as exc:
            reason = _failure_reason(exc, gpu=True)

    _check_cancel(cancel_event)
    try:
        model = build("cpu", "int8")
    except Exception as exc:
        if not reason[0] or isinstance(exc, DownloadCancelled):
            raise
        code, cause = _failure_reason(exc)
        raise EngineError("load", code,
                          f"GPU 启动失败，{reason[1]} CPU 也无法启动，{cause}") from exc
    if reason[0]:
        print(f"[asr_engine] Whisper GPU 不可用，已改用 CPU（{reason[0]}：{reason[1]}）")
    return WhisperEngine(model, "cpu", "int8", requested=device, reason=reason)


def _load_sherpa(engine, model_key, device, initial_prompt):
    import sherpa_onnx

    entry = ENGINES[engine]["models"][model_key]
    d = MODEL_DIR / entry["dir"]
    # 有 NVIDIA 驱动 + CUDA 运行库叠加齐备才真正请求 cuda；
    # sherpa C++ 层对 CUDA 失败是"静默回退 CPU"，靠请求前的完整性检查保证
    # provider 字段名实相符（缺失时的 ORT 报错也不刷屏）
    lib_dir = Path(sherpa_onnx.__file__).parent / "lib"
    # CUDA 版运行库的依赖（cudnn/cublas 等）也在这个目录里，但 ORT 内部
    # LoadLibrary 走标准搜索链（exe 目录/system32/PATH）找不到它：
    # add_dll_directory 只对带 USER_DIRS 标志的加载生效，而 cudnn 9 的
    # shim 用普通 LoadLibrary 加载子模块——所以两个手段都用上：
    # 注册目录 + 把目录前置进 PATH（传统搜索链兜底）
    if lib_dir.is_dir():
        try:
            os.add_dll_directory(str(lib_dir))
        except (OSError, AttributeError):
            pass
        if str(lib_dir) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
    provider, reason = "cpu", ("", "")
    if device == "cuda":
        if not has_cuda_driver():
            reason = ("gpu_driver", "无法使用 NVIDIA 驱动，建议此引擎按默认设置使用 CPU。")
        elif not _sherpa_cuda_ready(lib_dir):
            reason = ("dll_missing", "缺少实验版 CUDA 运行库或其依赖，建议此引擎按默认设置使用 CPU。")
        else:
            provider = "cuda"

    def _create(make_once):
        """按 provider 创建识别器；请求 CUDA 但运行时不可用（缺 CUDA 版
        onnxruntime / cuDNN 等）时回退 CPU。"""
        nonlocal provider, reason
        try:
            return make_once(provider)
        except DownloadCancelled:
            raise
        except Exception as exc:
            if provider != "cuda":
                raise
            reason = _failure_reason(exc, gpu=True)
            provider = "cpu"
            return make_once("cpu")

    def _wrap(rec, **kwargs):
        model = SherpaEngine(rec, engine, provider=provider, **kwargs)
        model._requested, model._reason = device, reason
        if reason[0]:
            print(f"[asr_engine] {engine} 已改用 CPU（{reason[0]}：{reason[1]}）")
        return model

    if engine == "sensevoice":
        def factory(lang: str, prov: str | None = None):
            # prov 缺省读外层 provider：CUDA 回退后，后续换语言重建也走 CPU
            return sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"),
                num_threads=2, use_itn=True, language=lang,
                provider=prov or provider)

        rec = _create(lambda p: factory("", p))
        punct = None
        if entry.get("punct") and _has_punct():  # 无内嵌标点的变体走外挂标点
            punct = _load_punctuator()
        return _wrap(rec, punct=punct, factory=factory, language="")
    if engine == "paraformer":
        rec = _create(lambda p: sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"),
            num_threads=2, provider=p))
        punct = _load_punctuator() if _has_punct() else None
        return _wrap(rec, punct=punct)
    if engine == "qwen3":
        # 护栏：模型文件不完整（如历史版本下载器的目录提取 bug）时，
        # 进入原生层前验证模型和 tokenizer（缺文件可能直接崩溃）。
        missing = [f for f in entry["files"] if not _file_ok(d / f)]
        if missing:
            raise RuntimeError(f"Qwen3-ASR 模型文件不完整: {', '.join(missing)}")
        threads = _qwen_threads()
        def factory(hotwords: str, prov: str | None = None):
            # max_total_len/max_new_tokens 放宽默认值：VAD 块长 15 秒，
            # 中文密集语音约需百余输出 token，给 KV cache 留足预算
            return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(d / "conv_frontend.onnx"),
                encoder=str(d / "encoder.int8.onnx"),
                decoder=str(d / "decoder.int8.onnx"),
                tokenizer=str(d / "tokenizer"),
                num_threads=threads, provider=prov or provider,
                max_total_len=1024, max_new_tokens=256,
                hotwords=hotwords)

        # 首次已知热词时直接构建，避免首句再加载一次完整模型。
        hotwords = _sanitize_hotwords(initial_prompt or "")
        rec = _create(lambda p: factory(hotwords, p))
        model = _wrap(rec, factory=factory)
        model.hotwords = hotwords
        print(f"[qwen3] provider={provider}, threads={threads}")
        return model
    raise ValueError(f"未知引擎: {engine}")
