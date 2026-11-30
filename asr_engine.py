"""ASR 引擎适配层。

统一 Whisper / SenseVoice / Paraformer 等本地引擎的模型下载、加载与转写接口，
对外输出与 openai-whisper 兼容的结果结构::

    {"text": str, "segments": [{"start": float, "end": float, "text": str}], "language": str}

供 whisper.utils.get_writer / sub_split / pr_xml 直接消费，下游代码无需感知引擎差异。

sherpa-onnx 路线说明（sensevoice / paraformer 引擎）：
- int8 ONNX 模型，CPU 即可实时转写，不依赖 torch；
- 长音频先经 silero VAD 分段（单段 <=20 秒），段边界作为时间戳来源；
- SenseVoice 开启 use_itn 自带标点，并可用 token 级时间戳按子句聚合，
  时间精度优于按字数比例分配；Paraformer 裸输出无标点，转写后由
  ct-transformer 标点模型补齐（模型包自动一并下载）；
- 提示词引导（initial_prompt）是 Whisper 专属能力，其他引擎传入时忽略。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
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


def _runtime_ready() -> bool:
    d = WHISPER_RUNTIME_DIR
    return (d / "faster_whisper" / "__init__.py").exists() \
        and (d / "ctranslate2").is_dir()


def ensure_whisper_runtime(progress_cb=None, cancel_event=None) -> None:
    """确保 faster-whisper 推理栈可用（轻量版首次切 Whisper 引擎时调用）。

    全量构建/源码 venv 里推理栈本来就存在，直接返回；轻量构建依次尝试：
    exe 旁 runtime\ 已解压 → models\ 里的本地包 → 远程下载（并行分块）。
    """
    if whisper_backend_available():
        return
    if _runtime_ready():
        _inject_runtime_path()
        return
    WHISPER_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 本地包（离线场景：手动把包放进 models\）
    local = MODEL_DIR / WHISPER_RUNTIME_PACK_NAME
    if local.exists():
        _extract_runtime(local)
        _inject_runtime_path()
        return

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
            _extract_runtime(local)
            _inject_runtime_path()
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


def _extract_runtime(tar_path: Path) -> None:
    """解压运行库包到 runtime\（成员名必须是顶层目录/文件，防路径穿越）。"""
    import tarfile
    print(f"[asr_engine] 解压 Whisper 运行库 {tar_path.name} -> {WHISPER_RUNTIME_DIR}")
    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf.getmembers():
            dest = (WHISPER_RUNTIME_DIR / m.name).resolve()
            if not dest.is_relative_to(WHISPER_RUNTIME_DIR.resolve()):
                continue  # 跳过可疑成员
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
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
    except OSError:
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


def _add_nvidia_dll_dirs() -> None:
    """把 pip nvidia wheel（cublas/cudnn/cudart）的 bin 目录加进 DLL 搜索路径。

    ctranslate2 的 GPU 初始化需要这些 DLL；源码模式从 .venv 找，打包模式
    由 apply_gpu_runtime 把 DLL 放进 _internal（bootloader 已在搜索路径上）。
    """
    sp = ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    for bin_dir in sorted(sp.glob("*")):
        bin_dir = bin_dir / "bin"
        if not bin_dir.is_dir():
            continue
        try:
            os.add_dll_directory(str(bin_dir))
        except (OSError, AttributeError):
            pass
        if str(bin_dir) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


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
    if not p.exists():
        return False
    if p.suffix == ".onnx":
        return p.stat().st_size > 100 * 1024
    return True


def is_downloaded(engine: str, model_key: str) -> bool:
    """模型文件是否已完整落盘（.part 机制保证出现即完整）。"""
    if engine == "whisper":
        return _fw_is_downloaded(model_key)
    entry = ENGINES[engine]["models"].get(model_key)
    if not entry:
        return False
    d = MODEL_DIR / entry["dir"]
    return all(_file_ok(d / f) for f in entry["files"])


def _fw_is_downloaded(model_key: str) -> bool:
    d = _fw_model_dir(model_key)
    return all(_file_ok(d / f) for f in _FW_REQUIRED_FILES)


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
    if _fw_is_downloaded(model_key):
        return
    repo = f"faster-whisper-{model_key}"
    d.mkdir(parents=True, exist_ok=True)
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
    return (MODEL_DIR / _VAD_ENTRY["dir"] / "silero_vad.onnx").exists()


def _has_punct() -> bool:
    return (MODEL_DIR / _PUNCT_ENTRY["dir"] / "model.onnx").exists()


class DownloadCancelled(Exception):
    """用户取消下载（GUI 进度框「取消下载」/ 停止按钮）。

    下载链路在分块间隙检查 cancel_event（threading.Event），置位即抛出；
    上层据此把"取消下载"与"加载失败"区分开（取消时连本次转写一起终止）。"""


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled()


def _fetch_range(url: str, start: int, end: int, out_path: Path,
                 cancel_event=None) -> None:
    """下载 [start, end] 字节区间到独立分片文件（多连接并行用）。"""
    _check_cancel(cancel_event)
    req = urllib.request.Request(
        url, headers={"User-Agent": "OfflineASRSuite/1.0", "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r, \
            open(out_path, "wb") as f:
        while True:
            _check_cancel(cancel_event)  # 1MB 分块间隙响应取消
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def _download_file(url: str, dest: Path, progress_cb=None, cancel_event=None) -> None:
    """下载到 .part 再原子改名；大文件（>64MB）自动 16 连接分块并行（GitHub
    Releases 对单连接限速明显，多连接可快一个数量级），失败回退单连接。

    进度经 progress_cb(已下载字节, 总字节或0) 回报；cancel_event 置位时抛
    DownloadCancelled（.part 清理后中止，不留残缺文件）。
    """
    _check_cancel(cancel_event)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "OfflineASRSuite/1.0"}
    total = 0
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            total = int(r.headers.get("Content-Length") or 0)
    except Exception:
        total = 0

    if total > (64 << 20):
        try:
            _download_parallel(url, part, total, progress_cb, cancel_event)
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
                        progress_cb(done, total)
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
                for m in tf.getmembers():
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
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(m) as src, open(dest, "wb") as out:
                            shutil.copyfileobj(src, out)
                        continue
                    if base in members:
                        dest_name = members[base]
                        if dest_name not in written:
                            with tf.extractfile(m) as src, open(d / dest_name, "wb") as out:
                                shutil.copyfileobj(src, out)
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
    if all(_file_ok(d / f) for f in entry["files"]):
        return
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


class WhisperEngine:
    """faster-whisper（ctranslate2）后端包装，对外保持 whisper 行为。

    与 openai-whisper 的差异都在这里消化：fp16 换成 compute_type、
    生成器结果换成 whisper 风格 dict、音频文件统一走 ffmpeg 自解码
    （绕开 PyAV 依赖，缩小运行库包）。
    """

    engine = "whisper"

    def __init__(self, model, device: str, compute_type: str):
        self.model = model  # faster_whisper.WhisperModel
        self.provider = device  # 实际生效设备（请求 cuda 失败会回退 cpu）
        self.compute_type = compute_type

    def transcribe(self, audio, language=None, initial_prompt=None, task="transcribe",
                   want_timestamps=True, fast=False):
        import faster_whisper  # noqa: F401  确认栈可用（load 已保证）
        if isinstance(audio, np.ndarray):
            samples = audio
        else:
            samples = _decode_audio(audio)  # ffmpeg 直解，不经 PyAV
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
        segments_iter, info = self.model.transcribe(samples, **kwargs)
        segments = [{"start": float(s.start), "end": float(s.end),
                     "text": (s.text or "").strip()} for s in segments_iter]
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


class SherpaEngine:
    """sherpa-onnx 离线引擎（SenseVoice / Paraformer）的统一转写管线。"""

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

    def _rebuild_for_language(self, language) -> None:
        """SenseVoice 的 language 是构造参数：请求语言变化时重建识别器（约几秒）。"""
        target = language if language in self._SV_LANGS else ""
        if target == self.language or self.factory is None:
            return
        try:
            self.recognizer = self.factory(target)
            self.language = target
        except Exception:  # 重建失败沿用现有识别器（自动检测）
            pass

    def _rebuild_for_hotwords(self, hotwords: str) -> None:
        """Qwen3-ASR 的热词是构造参数：提示词内容变化时重建识别器。"""
        if self.engine != "qwen3" or self.factory is None or hotwords == self.hotwords:
            return
        try:
            self.recognizer = self.factory(hotwords)
            self.hotwords = hotwords
        except Exception:
            pass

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
                      lang_name: str | None = None):
        chunk = np.asarray(chunk, dtype=np.float32)  # VAD 段的 samples 可能是 list
        if chunk.size == 0:
            return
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
                   lang_name: str | None = None):
        """返回 (segments, lang)。短音频单次解码，长音频经 VAD 分段。"""
        import sherpa_onnx

        duration = samples.size / 16000.0
        lang = ""
        if not want_timestamps and duration <= _direct_decode_limit(self.engine):
            # 语音输入档：整段直接解码，免 VAD 开销与块边界强断句
            # （Qwen3 上限 15s，受 KV cache 预算约束，见 _direct_decode_limit）
            result = self._decode_stream(samples, lang_name)
            lang = getattr(result, "lang", "") or ""
            text = (result.text or "").strip()
            if self.punct is not None and text:
                text = self._punctuate(text)
            segs = []
            if text:
                segs.append({"start": 0.0, "end": round(duration, 3), "text": text})
            return segs, lang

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
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=120)

        segments: list = []
        window = 512
        # token 级子句聚合仅适用于自带标点的 SenseVoice（tokens 里有句末标点）；
        # 无内嵌标点的变体（外挂标点）走分块路径，与 Paraformer 一致
        group = (want_timestamps and self.engine == "sensevoice"
                 and self.punct is None)
        for i in range(0, samples.size, window):
            vad.accept_waveform(samples[i:i + window])
            while not vad.empty():
                front = vad.front
                self._decode_chunk(front.samples, front.start, group, segments,
                                   lang_name)
                vad.pop()
        vad.flush()
        while not vad.empty():
            front = vad.front
            self._decode_chunk(front.samples, front.start, group, segments,
                               lang_name)
            vad.pop()
        return segments, lang

    # ---------- 对外接口 ----------

    def transcribe(self, audio, language=None, initial_prompt=None, task="transcribe",
                   want_timestamps=True, fast=False):
        if task != "transcribe":
            raise RuntimeError("当前引擎不支持 translate 任务（仅 Whisper 支持）")
        lang_name = self._lang_name(language or "")
        if self.engine == "qwen3":
            # 提示词框 → 逗号分隔热词（Qwen3 的 context 引导能力）
            self._rebuild_for_hotwords(_sanitize_hotwords(initial_prompt or ""))
        else:
            self._rebuild_for_language(language or "")
        samples = audio if isinstance(audio, np.ndarray) else _decode_audio(audio)
        if samples.size == 0:
            raise RuntimeError("音频解码后无数据，请检查文件是否损坏")
        segments, detected = self._recognize(samples, want_timestamps, lang_name)
        full_text = _join_texts(s["text"] for s in segments)
        # 检测语言优先（SenseVoice 提供 lang），否则沿用请求里的 language
        return {"text": full_text,
                "segments": segments,
                "language": detected or language or "zh"}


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


def _find_ffmpeg() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_audio(path) -> np.ndarray:
    """任意音/视频文件 → 16kHz 单声道 float32（ffmpeg 子进程）。"""
    ff = _find_ffmpeg()
    if not ff:
        raise RuntimeError("未找到 ffmpeg，无法解码音频文件")
    proc = subprocess.run(
        [ff, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
        capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace")[-300:]
        raise RuntimeError(f"ffmpeg 解码失败: {err}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _load_punctuator():
    """加载 ct-transformer 标点模型（Paraformer 全系与无内嵌标点的 SenseVoice 变体共用）。"""
    import sherpa_onnx

    return sherpa_onnx.OfflinePunctuation(sherpa_onnx.OfflinePunctuationConfig(
        model=sherpa_onnx.OfflinePunctuationModelConfig(
            ct_transformer=str(MODEL_DIR / _PUNCT_ENTRY["dir"] / "model.onnx"),
            num_threads=2)))


def load(engine: str, model_key: str, device: str = "cpu", progress_cb=None,
         cancel_event=None):
    """加载引擎模型；sherpa 系模型缺失时先自动下载（进度经 progress_cb 回报）。

    cancel_event（threading.Event）置位时下载中止并抛 DownloadCancelled，
    GUI 进度框的「取消下载」经此实现"取消下载 = 连本次转写一起终止"。

    ⚠️ sherpa 系的 device="cuda" 是实验通道（apply_gpu_runtime.py 叠加官方
    CUDA 运行库后可用）：实测 ORT 1.28 的 CUDA EP 对这三个模型有正确性/性能
    问题（Paraformer GPU 输出错误、SenseVoice/Qwen3 反而更慢），入口层一律
    固定 CPU，不要在生产上启用。Whisper 走 faster-whisper/ctranslate2：
    GPU 仅需 cuDNN/cuBLAS DLL（无需 torch），缺失时自动回退 CPU。
    """
    if engine not in ENGINES:
        raise ValueError(f"未知引擎: {engine}")
    if engine == "whisper":
        if not whisper_backend_available():
            ensure_whisper_runtime(progress_cb, cancel_event)  # 轻量版：按需下载推理栈
        ensure_downloaded(engine, model_key, progress_cb, cancel_event)
        import ctranslate2
        import faster_whisper

        compute_type, provider = "int8", "cpu"
        if device == "cuda":
            try:
                _add_nvidia_dll_dirs()  # cuDNN/cuBLAS（pip nvidia wheel）
                supported = ctranslate2.get_supported_compute_types("cuda")
                # ⚠️ 驱动层查询通过 ≠ GPU 真可用：cuBLAS/cuDNN 用户态 DLL 到
                # 首次编码才加载，缺失会拖到转写时炸 RuntimeError（那时已无法
                # 回退 CPU）。2026-11-29 AI 包实证：冻结包没有 .venv 的 nvidia
                # wheels，load 报 cuda OK、转写报 cublas64_12.dll not found。
                # 先试加载，缺了就地回退 CPU；打包版要 GPU 把 nvidia wheels 的
                # cublas/cudnn bin DLL 复制进 _internal（见 CLAUDE.md）。
                import ctypes
                for _dll in ("cublas64_12.dll", "cublasLt64_12.dll",
                             "cudnn64_9.dll"):
                    ctypes.WinDLL(_dll)
                compute_type = ("int8_float16"
                                if "int8_float16" in supported else "float16")
                provider = "cuda"
            except Exception as e:
                print(f"[asr_engine] Whisper GPU 不可用，回退 CPU（{e}）")
        try:
            model = faster_whisper.WhisperModel(
                str(_fw_model_dir(model_key)), device=provider,
                compute_type=compute_type, cpu_threads=4)
        except Exception as e:
            if provider != "cuda":
                raise
            print(f"[asr_engine] Whisper GPU 初始化失败，回退 CPU（{e}）")
            model = faster_whisper.WhisperModel(
                str(_fw_model_dir(model_key)), device="cpu",
                compute_type="int8", cpu_threads=4)
            provider = "cpu"
        return WhisperEngine(model, provider, compute_type)

    ensure_downloaded(engine, model_key, progress_cb, cancel_event)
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
    if device == "cuda" and has_cuda_driver() and _sherpa_cuda_ready(lib_dir):
        provider = "cuda"
    else:
        provider = "cpu"
        if device == "cuda":
            print("[asr_engine] CUDA 运行库未叠加或依赖不齐，使用 CPU"
                  "（见 README「GPU 加速」/ apply_gpu_runtime.py）")

    def _create(make_once):
        """按 provider 创建识别器；请求 CUDA 但运行时不可用（缺 CUDA 版
        onnxruntime / cuDNN 等）时回退 CPU。"""
        nonlocal provider
        try:
            return make_once(provider)
        except Exception as e:
            if provider != "cuda":
                raise
            print(f"[asr_engine] CUDA provider 不可用，回退 CPU（{e}）")
            provider = "cpu"
            return make_once("cpu")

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
        return SherpaEngine(rec, engine, punct=punct, factory=factory,
                            language="", provider=provider)
    if engine == "paraformer":
        rec = _create(lambda p: sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"),
            num_threads=2, provider=p))
        punct = _load_punctuator() if _has_punct() else None
        return SherpaEngine(rec, engine, punct=punct, provider=provider)
    if engine == "qwen3":
        # 护栏：模型文件不完整（如历史版本下载器的目录提取 bug）时，
        # ct2 的 C++ 层对缺失文件是硬崩而非 Python 异常——必须提前拦截
        if not (d / "tokenizer" / "vocab.json").exists():
            raise RuntimeError(
                "Qwen3-ASR 模型文件不完整（缺少 tokenizer），请删除 "
                f"{d} 后重新下载")
        def factory(hotwords: str, prov: str | None = None):
            # max_total_len/max_new_tokens 放宽默认值：VAD 块长 15 秒，
            # 中文密集语音约需百余输出 token，给 KV cache 留足预算
            return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(d / "conv_frontend.onnx"),
                encoder=str(d / "encoder.int8.onnx"),
                decoder=str(d / "decoder.int8.onnx"),
                tokenizer=str(d / "tokenizer"),
                num_threads=2, provider=prov or provider,
                max_total_len=1024, max_new_tokens=256,
                hotwords=hotwords)

        rec = _create(lambda p: factory("", p))
        return SherpaEngine(rec, engine, factory=factory, provider=provider)
    raise ValueError(f"未知引擎: {engine}")
