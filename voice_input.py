"""独立的离线语音输入。常驻悬浮窗与托盘，设置窗口按需创建。"""
import ctypes
import json
import math
import os

# 只限制本进程中 NumPy 音频预处理的 OpenBLAS 线程，尊重外部覆盖。
# Qwen3 和 Whisper 的推理线程仍由各后端单独设置。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import queue
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# 打包成 exe 后以 exe 所在目录为根；源码运行时为脚本目录
ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
if sys.stdout is None or sys.stderr is None:  # pythonw 启动时重定向到日志
    _log = open(ROOT / "voice_input.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

import numpy as np
import pyperclip
import pystray
import sounddevice as sd
import winsound
from PIL import Image, ImageDraw

import asr_engine  # 本地模块：引擎适配层（下载/加载/转写）
import floating_bar  # 本地模块：悬浮窗（顶层导入，PyInstaller 才能静态打包）

SETTINGS_FILE = ROOT / "voice_input_settings.json"
MODEL_DIR = asr_engine.MODEL_DIR
SAMPLE_RATE = 16000
BLOCK_MS = 100  # 音频块大小，用于静音检测

# 语言列表按引擎不同，设置窗口据此过滤。
# Whisper 小模型对中文标点很随意（常见英文逗号或整句无标点、还爱输出繁体），
# 用提示词 conditioning 引导简体中文 + 中文标点，实测有效（仅 Whisper 引擎使用）
ZH_DEFAULT_PROMPT = "以下是普通话的句子，用简体中文和中文标点。"
# 语音输入场景的 Whisper 档位（large 系太大不进语音输入菜单）
WHISPER_VOICE_KEYS = ("tiny", "base", "small", "medium")
# 各引擎可选的模型档位：{(引擎): [(显示名, 模型key), ...]}
VOICE_MODELS = {
    eng: [(f"{info['label']}（{info['size']}）", key)
          for key, info in data["models"].items()
          if eng != "whisper" or key in WHISPER_VOICE_KEYS]
    for eng, data in asr_engine.ENGINES.items()
}
# 语音输入默认引擎：SenseVoice（中文准确率高、CPU 即实时，短句延迟最低）
DEFAULT_ENGINE = "sensevoice"
DEFAULTS = {
    "hotkey": "f9", "hotkey_enabled": True, "language": "zh",
    "insert_mode": "paste", "beep": True, "device": "cuda",
    "silence": 2.5, "max_seconds": 60, "fx": None, "fy": None,
    "engine": DEFAULT_ENGINE, "voice_model": "2024-07-17", "prompt": "",
    "punct_mode": "on", "compress_pauses": True, "keep_recordings": True,
    "qwen_prefetch": True, "rms_threshold": 0.012, "microphone": None,
}
RMS_VOICE = 0.012  # 高于此视为有人声
# 明显没有输入框的前台窗口类（桌面/任务栏）：只复制不粘贴
NO_INPUT_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}

# 中文语境的英文标点 → 中文标点。数字间不转（小数点 3.5 / 千分位 1,000 / 时间 12:30）
_PUNCT_RULES = [
    (re.compile(r"(?<!\d),(?!\d)"), "，"),
    (re.compile(r"(?<!\d);(?!\d)"), "；"),
    (re.compile(r"(?<!\d):(?!\d)"), "："),
    (re.compile(r"\.{2,}"), "……"),
    (re.compile(r"(?<!\d)\.(?!\d)"), "。"),
    (re.compile(r"\?"), "？"),
    (re.compile(r"!"), "！"),
    # 说明性冒号旁若又生成了逗号，只保留冒号。兼容数字旁未转全角的符号。
    (re.compile(r"[,，]+[ \t]*[:：]"), "："),
    (re.compile(r"[:：][ \t]*[,，]+"), "："),
]
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 无标点模式的去除集：全角标点直接去；ASCII 句点/逗号需保护数字（3.5 / 1,000）
_PUNCT_STRIP_RE = re.compile(
    r"[，。？！；：、．…“”‘’（）《》〈〉【】·—]+|(?<!\d)[,.?!;:]+(?!\d)|\s{2,}")


def strip_punct(text: str) -> str:
    """无标点模式：去掉模型输出的标点（数字间的小数点/千分位保留）。"""
    text = _PUNCT_STRIP_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip(" ,.?!;:")


def compress_pauses(audio: np.ndarray, sr: int = SAMPLE_RATE,
                    frame_ms: int = 20, max_pause_s: float = 0.35,
                    preserve_s: float = 0.7, keep_s: float = 0.18) -> np.ndarray:
    """静音压缩（按停顿时长分级，保护句子边界）：

    - 停顿 < max_pause_s：不动（本就不会触发误断句）；
    - max_pause_s ≤ 停顿 < preserve_s（口述时的"略微停顿/思考停顿"区间）：
      压到 keep_s——误断句的声学证据消失，句子保持完整；
    - 停顿 ≥ preserve_s：视为句子边界，**原样保留**（句号不受影响）；
    - 整条录音的头/尾长静音始终裁剪（无信息且加快转写）。
    静音阈值取语音段 RMS 中位数的 12%（相对值，适配不同底噪环境）。
    """
    frame = int(sr * frame_ms / 1000)
    n = len(audio) // frame
    if n < 3:
        return audio
    rms = np.sqrt((audio[:n * frame].reshape(n, frame) ** 2).mean(axis=1))
    speech = rms[rms > 0.01]
    speech_med = float(np.median(speech)) if speech.size else 0.0
    thr = max(0.004, speech_med * 0.12) if speech.size else 0.01
    silent = rms < thr
    keep_n = max(1, int(keep_s * 1000 / frame_ms))
    min_n = int(max_pause_s * 1000 / frame_ms)
    preserve_n = int(preserve_s * 1000 / frame_ms)

    keep_mask = np.ones(n, dtype=bool)  # False = 该帧被压缩掉
    i = 0
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        run = j - i
        if run <= min_n:
            pass  # 短停顿：不处理
        elif i == 0 or j == n:
            keep_mask[i + keep_n:j] = False  # 头尾长静音：裁剪（无信息且加快转写）
        elif run >= preserve_n:
            pass  # 句子边界停顿：原样保留（句号安全）
        else:
            keep_mask[i + keep_n:j] = False  # 思考停顿区间：压缩
        i = j
    if keep_mask.all():
        return audio
    kept = audio[:n * frame].reshape(n, frame)[keep_mask].reshape(-1)
    # 压缩过静音时，末尾不足一帧的有声样本也要保留。
    return np.concatenate((kept, audio[n * frame:])) if len(audio) % frame else kept


# 测试专用录音留存（不入库的本地模块 rec_keep.py）：模块存在时启用并显示
# 设置项；发布构建 / 新 clone 没有此文件 → 空实现回退，无录音留存能力
try:
    from rec_keep import save_recording as _save_recording
    _REC_ENABLED = True
except ImportError:
    def _save_recording(audio, sr):
        pass
    _REC_ENABLED = False


def normalize_punct(text: str) -> str:
    """中文口述统一标点并清理相邻的冒号和逗号，纯英文结果原样返回。"""
    if not _CJK_RE.search(text):
        return text
    for pat, rep in _PUNCT_RULES:
        text = pat.sub(rep, text)
    return text


def _voice_text(result: dict, engine: str) -> str:
    """只在口述输出时修正 Qwen3 分块末尾的句号，保留引擎原始分段。"""
    text = result["text"].strip()
    if engine == "qwen3":
        parts = [part for s in result.get("segments", ()) if (part := s["text"].strip())]
        if len(parts) > 1:
            # 分块可能截断同一句话。按约定接受偶尔合并真句界，保留最后一段。
            parts[:-1] = [part.removesuffix("。") for part in parts[:-1]]
            text = asr_engine._join_texts(parts)
    return normalize_punct(text)


@dataclass(frozen=True)
class InsertResult:
    """记录本进程实际完成的动作。按键已发出不代表目标应用已接收。"""
    status: str
    reason: str = ""


def _number(value, default, low, high):
    try:
        n = float(value)
        if math.isfinite(n) and low <= n <= high:
            return n
    except (TypeError, ValueError):
        pass
    return default


def load_settings() -> dict:
    s = dict(DEFAULTS)
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            s.update(data)
    except (OSError, ValueError):
        pass
    # 保留扩展字段及 Whisper 的设备偏好，加载其他 CPU 引擎时也不改写。
    engine = s["engine"]
    if not isinstance(engine, str) or engine not in asr_engine.ENGINES:
        engine = s["engine"] = DEFAULT_ENGINE
    if s["voice_model"] not in [key for _, key in VOICE_MODELS[engine]]:
        s["voice_model"] = asr_engine.default_model(engine)
    if s["language"] not in [code for _, code in asr_engine.engine_languages(engine)]:
        s["language"] = ""
    for k in ("hotkey", "prompt"):
        if not isinstance(s[k], str):
            s[k] = DEFAULTS[k]
    for k, default in DEFAULTS.items():
        if isinstance(default, bool) and not isinstance(s[k], bool):
            s[k] = default
    for k, allowed in (("device", ("cuda", "cpu")), ("punct_mode", ("on", "off")),
                       ("insert_mode", ("type", "paste", "copy"))):
        if s[k] not in allowed:
            s[k] = DEFAULTS[k]
    for k, lo, hi in (("max_seconds", 1, 3600), ("silence", 0.1, 3600),
                      ("rms_threshold", 0.0001, 1)):
        s[k] = _number(s[k], DEFAULTS[k], lo, hi)
    if not isinstance(s["microphone"], str):
        s["microphone"] = None
    return s


def save_settings(s: dict) -> bool:
    """同目录原子替换，写入失败保留原设置。"""
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=SETTINGS_FILE.parent, delete=False,
                                         encoding="utf-8", prefix=".voice-") as out:
            temp = Path(out.name)
            json.dump(s, out, ensure_ascii=False, indent=2)
        os.replace(temp, SETTINGS_FILE)
        return True
    except OSError:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _user32():
    return ctypes.windll.user32


def foreground_window() -> int:
    try:
        get = _user32().GetForegroundWindow
        get.restype = ctypes.c_void_p
        return get() or 0
    except Exception:
        return 0


def foreground_class() -> str | None:
    try:
        hwnd = foreground_window()
        buf = ctypes.create_unicode_buffer(128)
        if hwnd and _user32().GetClassNameW(ctypes.c_void_p(hwnd), buf, len(buf)):
            return buf.value
    except Exception:
        pass
    return None


def clipboard_sequence() -> int:
    """无权限或无法追踪版本时返回 0，此时禁用延迟恢复。"""
    try:
        return _user32().GetClipboardSequenceNumber()
    except Exception:
        return 0


def microphone_choices() -> dict:
    # 持久化主机接口与设备名称，避免拔插后相同设备索引指向另一麦克风。
    choices = {}
    hosts = sd.query_hostapis()
    for i, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            label = f"{device['name']} · {hosts[device['hostapi']]['name']}"
            choices.setdefault(label, i)
    return choices


class VoiceInput:
    models = VOICE_MODELS
    can_keep_recordings = _REC_ENABLED

    def __init__(self):
        self.settings = load_settings()
        self.model = self.engine = self.device = self.stream = None
        self.loading = True
        self.recording = self.busy = self._reconnecting = False
        self.frames: list[np.ndarray] = []
        self._record_lock = threading.RLock()
        self._prefetch = self._pynput = None
        self._target_hwnd = 0
        self._blocked_target = False
        self._hotkey_down = self._hotkey_registered = False
        self._remove_hook = None
        self.speech_started = False
        self.last_voice_time = self.last_frame_time = self.record_start = self.stopped_at = 0.0
        self.samples = self.silent_samples = 0
        self.level = 0.0
        self.icon = self.fw = self.settings_window = None
        self.ui_q: queue.Queue = queue.Queue()
        self.status_text = "正在启动"
        self.model_error = self.mic_error = self.hotkey_error = ""
        self.last_error = self.last_result_text = self.stop_reason = ""
        self.last_result: InsertResult | None = None
        self.last_result_time = self.load_seconds = self.asr_seconds = 0.0
        self._load_cancel = threading.Event()
        self._download_active = False
        self._missing = False
        self._closing = False
        self._tray_snapshot = None
        self._next_mic_check = 0.0
        self._recover_text = ""  # 仅在写入失败时暂存一条，成功后立即清除

    @property
    def device_info(self):
        if self.model is None:
            return {}
        return getattr(self.model, "device_info", {}) or {}

    @property
    def device_text(self):
        info = self.device_info
        actual = info.get("actual") or self.device
        if actual == "cuda":
            return "GPU · 已验证" if info.get("stage") == "verified" else "GPU · 待首次识别验证"
        if actual == "cpu":
            if info.get("reason"):
                return "CPU · 显卡加速未生效"
            return "CPU · 按设置运行" if self.engine == "whisper" else "CPU · 引擎默认"
        return "加载中" if self.loading else "未加载"

    def missing_components(self, engine=None, model=None):
        try:
            return asr_engine.missing_components(engine or self.settings["engine"],
                                                 model or self.settings["voice_model"])
        except OSError:
            return ["无法读取模型文件"]

    def diagnostics(self) -> str:
        """仅输出白名单字段，绝不包含文稿、热词、路径、窗口信息或原始异常。"""
        engine = self.settings["engine"]
        pref = ("优先 GPU" if self.settings["device"] == "cuda" else "CPU")
        components = "、".join(self.missing_components())
        lines = [
            f"识别模型  {asr_engine.engine_label(engine)}  {self.settings['voice_model']}",
            "本地组件  " + (f"缺少 {components}" if components else "已齐备"),
            f"设备偏好  {pref if engine == 'whisper' else '引擎默认'}",
            f"实际设备  {self.device_text}",
            f"加载耗时  {self.load_seconds:.2f} 秒    最近识别  {self.asr_seconds:.2f} 秒",
            "麦克风  " + (self.mic_error or ("已连接" if self.stream else "未连接")),
            "快捷键  " + (self.hotkey_error or ("已注册" if self._hotkey_registered else "未启用")),
        ]
        if self.model_error:
            lines.append("模型  " + self.model_error)
        if self.device_info.get("reason"):
            lines.append("回退原因  " + self.device_info["reason"])
        if self.last_result_text:
            lines.append("上次口述  " + self.last_result_text)
        lines.append("最近异常  " + (self.last_error or "无"))
        return "\n".join(lines)

    def _push_status(self, text):
        self.status_text = text
        self.ui_q.put(("status", text))
        print(f"[voice_input] {text}")

    def _push_state(self, state):
        self.ui_q.put(("state", state))

    def _result(self, message, result=None, *, error=False):
        if self.stop_reason in ("limit", "disconnect"):
            message = ("达到上限" if self.stop_reason == "limit" else "麦克风断开") + " · " + message
        self.last_result = result
        self.last_result_time = time.monotonic()
        self.last_result_text = message
        if error or (result and result.status == "failed"):
            self.last_error = message
        self._push_status(message)

    def _beep(self, freq: int, ms: int):
        if self.settings.get("beep"):
            try:
                winsound.Beep(freq, ms)
            except Exception:
                pass

    def _load_model(self, allow_download=False):
        """具体设备与回退只由引擎决定。缺少组件时等待显式下载操作。"""
        self.loading = True
        self._push_state("loading")
        engine = self.engine = self.settings["engine"]
        key = self.settings["voice_model"]
        want = self.settings["device"] if engine == "whisper" else "cpu"
        self._push_status("正在检查显卡加速" if want == "cuda" else "正在加载识别模型")
        self.model = self.device = None
        self._missing = False
        last_progress = 0.0

        def download(done, total):
            nonlocal last_progress
            self._download_active = True
            now = time.monotonic()
            if now - last_progress >= 0.3 or done == total:
                last_progress = now
                size = f" / {total / (1 << 20):.0f}" if total else ""
                self._push_status(f"下载中 {done / (1 << 20):.0f}{size} MB")

        start = time.perf_counter()
        try:
            model = asr_engine.load(engine, key, device=want, progress_cb=download,
                                   initial_prompt=self.settings.get("prompt"),
                                   cancel_event=self._load_cancel, allow_download=allow_download)
            if self._closing:
                return
            self.model, self.device = model, model.provider
            self.model_error = ""
            reason = self.device_info.get("reason")
            if reason:
                self.last_error = reason
            self._push_status(f"{asr_engine.engine_label(engine)} · {self.device_text}")
        except asr_engine.DownloadCancelled:
            self._missing = True
            self.model_error = "已取消下载，可在设置中重新下载"
            self._push_status(self.model_error)
        except Exception as exc:
            self._missing = getattr(exc, "reason_code", "") in ("model_missing", "download_failed")
            self.model_error = asr_engine.describe_error(exc, "load")
            self.last_error = self.model_error
            self._push_status(self.model_error)
        finally:
            self.load_seconds = time.perf_counter() - start
            self._download_active = self.loading = False
            self._push_state(self.state())

    def _reserve_reload(self):
        with self._record_lock:
            if self.recording or self.busy or self.loading or self._closing:
                self._push_status("请等录音、识别或模型加载完成")
                return False
            self._load_cancel.clear()
            self.loading = True
            return True

    def reload_model(self, allow_download=False):
        if self._reserve_reload():
            threading.Thread(target=self._load_model, args=(allow_download,), daemon=True).start()
            return True
        return False

    def microphone_choices(self):
        return microphone_choices()

    def _close_mic(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            for action in ("stop", "close"):
                try:
                    getattr(stream, action)()
                except Exception:
                    pass

    def _open_mic(self):
        self._close_mic()
        try:
            name = self.settings.get("microphone")
            kwargs = {"device": microphone_choices()[name]} if name else {}
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=SAMPLE_RATE * BLOCK_MS // 1000,
                callback=self._audio_callback, **kwargs)
            self.stream.start()
            self.mic_error = ""
        except Exception:
            self._close_mic()
            self.mic_error = self.last_error = "麦克风不可用，请检查连接、权限或更换设备"
            self._push_status(self.mic_error)
        finally:
            self._reconnecting = False

    def reconnect_mic(self):
        with self._record_lock:
            if self.recording or self._reconnecting or self._closing or self.settings.get("paused"):
                return False
            self._reconnecting = True
        self._open_mic()  # 不持有音频锁来等待 PortAudio 回调结束
        return True

    def _check_mic(self):
        if self.stream is None or self._reconnecting:
            return
        try:
            # 部分驱动拔线后仍报告 active，却不再发送回调。不要让录音无限等待。
            stalled = self.recording and time.monotonic() - self.last_frame_time > 3
            if getattr(self.stream, "active", True) and not stalled:
                return
        except Exception:
            pass
        with self._record_lock:
            self.mic_error = self.last_error = "麦克风已断开，请重新连接"
            self._end_record("disconnect")
        self._close_mic()
        self._push_status(self.mic_error)

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.recording:
            return
        with self._record_lock:
            if not self.recording:
                return
            now = time.monotonic()
            self.last_frame_time = now
            limit = float(self.settings["max_seconds"])
            max_samples = round(limit * SAMPLE_RATE)
            chunk = indata[:max_samples - self.samples]
            if len(chunk):
                self.frames.append(chunk.copy())
                self.samples += len(chunk)
                self.level = float(np.sqrt(np.mean(chunk ** 2)))
                if self.level > self.settings.get("rms_threshold", RMS_VOICE):
                    self.speech_started = True
                    self.last_voice_time = now
                    self.silent_samples = 0
                else:
                    self.silent_samples += len(chunk)
            # 持续说话也必须走上限判断；按样本数截断跨越边界的最后一帧。
            if self.samples >= max_samples or now - self.record_start >= limit:
                self._end_record("limit" if self.speech_started else "cancel")
            elif max(now - self.last_voice_time, self.silent_samples / SAMPLE_RATE) >= float(self.settings["silence"]):
                self._end_record("auto" if self.speech_started else "cancel")

    def state(self):
        if self.recording:
            return "rec"
        if self.busy:
            return "busy"
        if self.settings.get("paused"):
            return "paused"
        if self.loading:
            return "loading"
        if self.model is None:
            return "model_error"
        if self.stream is None or self.mic_error or self._reconnecting:
            return "mic_error"
        return "idle"

    def can_start(self):
        return self.state() == "idle" and not self._closing

    def primary_action(self):
        state = self.state()
        if state == "model_error":
            if self._missing:
                self._show_settings()
            else:
                self.reload_model()
        elif state == "mic_error":
            self.reconnect_mic()
        elif state == "paused":
            self._toggle_pause()
        else:
            self.toggle_record()

    def toggle_record(self):
        with self._record_lock:
            if self.recording:
                self._end_record("manual")
            elif self.can_start():
                self._begin_record()
            elif not self._closing:
                self._push_status({
                    "paused": "已暂停，点击悬浮按钮恢复",
                    "loading": "正在加载模型，请稍候",
                    "busy": "上一条还在识别",
                    "model_error": "模型不可用，请在设置中检查或重新加载",
                    "mic_error": "麦克风不可用，请重新连接",
                }.get(self.state(), "暂时无法录音"))

    def _begin_record(self):
        self._target_hwnd = foreground_window()
        self._blocked_target = not self._target_hwnd or self._target_hwnd in (
            getattr(self.fw, "hwnd", None), getattr(self.settings_window, "hwnd", None))
        self.frames = []
        self.samples = self.silent_samples = 0
        self.level = 0.0
        self.speech_started = False
        self.stop_reason = ""
        self.record_start = self.last_voice_time = self.last_frame_time = time.monotonic()
        if self.engine == "qwen3" and self.settings.get("qwen_prefetch", True):
            try:
                self._prefetch = asr_engine.QwenVoicePrefetch(
                    self.model, self.settings.get("language"), self.frames,
                    compress_pauses if self.settings.get("compress_pauses", True) else None)
            except RuntimeError:
                self._prefetch = None
        self.recording = True
        self._push_state("rec")
        self._beep(1200, 50)

    def _end_record(self, reason):
        if not self.recording:
            return
        stopped = time.perf_counter()
        self.stopped_at = time.monotonic()
        self.stop_reason = reason
        self.busy = True
        self.recording = False
        frames, self.frames = self.frames, []
        prefetch, self._prefetch = self._prefetch, None
        if prefetch is not None:
            prefetch.stop()
        self._push_state("busy")
        threading.Thread(target=self._finish, args=(frames, prefetch, reason, stopped),
                         daemon=True).start()

    def _finish(self, frames, prefetch, reason, stopped):
        try:
            if prefetch is not None:
                prefetch.join()
            joined = time.perf_counter()
            if reason == "cancel":
                self._result("未检测到说话，已取消")
                return
            audio = (np.concatenate(frames).reshape(-1)
                     if frames else np.zeros(0, dtype=np.float32))
            dur = len(audio) / SAMPLE_RATE
            if dur < 0.35 or float(np.abs(audio).max(initial=0.0)) < 0.004:
                self._result("太短或无声，已忽略")
                return
            if self.settings.get("keep_recordings", True):
                _save_recording(audio, SAMPLE_RATE)
            if self.settings.get("compress_pauses", True):
                audio = compress_pauses(audio)
            prompt = (self.settings.get("prompt") or "").strip()
            if self.engine == "whisper" and not prompt and self.settings.get("language") == "zh":
                prompt = ZH_DEFAULT_PROMPT
            ready = time.perf_counter()
            result = self.model.transcribe(
                audio, language=self.settings.get("language") or None,
                task="transcribe", fast=True, want_timestamps=False,
                initial_prompt=(prompt or None) if self.engine in ("whisper", "qwen3") else None,
                **({"prefetch": prefetch} if prefetch is not None else {}))
            decoded = time.perf_counter()
            self.asr_seconds = decoded - ready
            text = _voice_text(result, self.engine)
            if self.settings.get("punct_mode") == "off":
                text = strip_punct(text)
            if not text or self._closing:
                self._result("没听清，请再试一次")
                return
            try:
                outcome = self._insert(text)
            except Exception:
                outcome = InsertResult("failed", "无法发送文字，可在设置中重试复制")
            done = time.perf_counter()
            print(f"[timing] {self.engine} {reason} audio={dur:.2f}s "
                  f"wait={joined-stopped:.3f}s prep={ready-joined:.3f}s "
                  f"asr={decoded-ready:.3f}s insert={done-decoded:.3f}s "
                  f"reused={prefetch.hits if prefetch else 0}", flush=True)
            if not isinstance(outcome, InsertResult):
                outcome = InsertResult("failed", "未确认输入结果")
            self._recover_text = text if outcome.status == "failed" else ""
            action = {"paste_sent": "已发送粘贴指令", "copied": "仅复制到剪贴板",
                      "typed": "已发送键入指令", "failed": "输入失败"}[outcome.status]
            detail = outcome.reason or f"{len(text)} 字 · {done-stopped:.1f} 秒"
            self._result(f"{action} · {detail}", outcome)
            self._beep(700, 60)
        except Exception as exc:
            error = asr_engine.describe_error(exc, "inference")
            self._result(error, error=True)
        finally:
            self.busy = False
            self._push_state(self.state())

    # ---------- 目标与剪贴板保护 ----------

    def _target_problem(self):
        if self._blocked_target or not self._target_hwnd:
            return "无法确认输入窗口"
        if foreground_window() != self._target_hwnd:
            return "目标窗口已切换"
        kind = foreground_class()
        if not kind or kind in NO_INPUT_CLASSES:
            return "没有可用的输入窗口"
        if foreground_window() != self._target_hwnd:
            return "目标窗口已切换"
        return ""

    @staticmethod
    def _copy_only(text, reason):
        try:
            pyperclip.copy(text)
            return InsertResult("copied", reason)
        except Exception:
            return InsertResult("failed", "剪贴板不可用，可在设置中重试复制")

    def retry_copy(self):
        if self.busy or self.recording or not self._recover_text:
            return
        outcome = self._copy_only(self._recover_text, "手动重试")
        if outcome.status == "copied":
            self._recover_text = ""
            self._result("已重新复制到剪贴板", outcome)
        else:
            self._result("复制失败 · " + outcome.reason, outcome)

    @staticmethod
    def _restore_clipboard(seq, text, backup):
        try:
            # 只看文本无法区分用户主动复制了相同内容，必须再核对序列号。
            if (seq and clipboard_sequence() == seq and pyperclip.paste() == text
                    and clipboard_sequence() == seq):
                pyperclip.copy(backup)
        except Exception:
            pass

    def _insert(self, text: str) -> InsertResult:
        mode = self.settings.get("insert_mode", "paste")
        if mode == "copy":
            return self._copy_only(text, "按设置仅复制")
        problem = self._target_problem()
        if problem:
            return self._copy_only(text, problem)
        if mode == "type":
            typed = 0
            try:
                if self._pynput is None:
                    from pynput.keyboard import Controller
                    self._pynput = Controller()
                for char in text:
                    if self._closing or foreground_window() != self._target_hwnd:
                        return self._copy_only(text, f"窗口切换，已发送 {typed} 字，已复制全文")
                    self._pynput.type(char)
                    typed += 1
                return InsertResult("typed")
            except Exception:
                return self._copy_only(text, f"键入中断，已发送 {typed} 字，已复制全文")
        try:
            backup = pyperclip.paste()
        except Exception:
            backup = None
        copied = self._copy_only(text, "")
        if copied.status == "failed":
            return copied
        seq = clipboard_sequence()
        try:
            import keyboard
            problem = self._target_problem()
            if problem or self._closing:
                return InsertResult("copied", problem or "程序即将退出")
            if (seq and seq != clipboard_sequence()) or pyperclip.paste() != text:
                return InsertResult("failed", "剪贴板已变化，可在设置中重试复制")
            if foreground_window() != self._target_hwnd:
                return InsertResult("copied", "目标窗口已切换")
            keyboard.send("ctrl+v")
        except Exception:
            return InsertResult("copied", "未能发送粘贴指令")
        if seq and backup and backup != text:
            timer = threading.Timer(0.8, self._restore_clipboard, (seq, text, backup))
            timer.daemon = True
            try:
                timer.start()
            except RuntimeError:
                pass  # 粘贴指令已发送，无法安排恢复时保留新文字。
        return InsertResult("paste_sent")

    # ---------- 设置与资源 ----------

    def _show_settings(self, hidden=False):
        if self.settings_window is None:
            from voice_settings import VoiceSettings
            self.settings_window = VoiceSettings(self, hidden=hidden)
        elif not hidden:
            self.settings_window.window.deiconify()
            self.settings_window.window.lift()
        return self.settings_window

    def save_position(self, x, y):
        self.settings.update(fx=x, fy=y)
        if save_settings(self.settings) is False:
            self.last_error = "悬浮窗位置保存失败，请检查目录写入权限"

    def apply_settings(self, changes):
        with self._record_lock:
            loading_blocked = self.loading and changes.keys() - {"hotkey_enabled", "hotkey"}
            if self.recording or self.busy or loading_blocked or self._closing:
                return "请在录音、识别或模型加载完成后保存"
            old = self.settings
            new = dict(old, **changes)
            if save_settings(new) is False:
                return "保存失败，请检查程序目录的写入权限"
            self.settings = new
            if any(old.get(k) != new[k] for k in ("hotkey", "hotkey_enabled")):
                self._unregister_hotkey()
                self._register_hotkey()
            if old.get("microphone") != new["microphone"] and not new.get("paused"):
                self._reconnecting = True
            if (any(old.get(k) != new[k] for k in ("engine", "voice_model", "device"))
                    or (new["engine"] == "qwen3" and old["prompt"] != new["prompt"])):
                self.reload_model()
        if self._reconnecting:
            self._open_mic()
        return ""

    def _register_hotkey(self):
        if not self.settings.get("hotkey_enabled", True):
            return False
        if self._hotkey_registered:
            return True
        try:
            import keyboard
            self._remove_hook = keyboard.hook_key(self.settings["hotkey"], self._hotkey_event)
            self._hotkey_registered = True
            self.hotkey_error = ""
            return True
        except Exception:
            self.hotkey_error = self.last_error = "快捷键注册失败，可点击话筒或在设置中重试"
            self._push_status(self.hotkey_error)
            return False

    def _unregister_hotkey(self):
        if self._remove_hook:
            try:
                self._remove_hook()
            except Exception:
                pass
        self._remove_hook = None
        self._hotkey_down = self._hotkey_registered = False
        self.hotkey_error = ""

    def _hotkey_event(self, event):
        if event.event_type == "up":
            self._hotkey_down = False
            return
        if self._hotkey_down:
            return
        self._hotkey_down = True
        if self.settings.get("hotkey_enabled", True):
            self.toggle_record()

    def _toggle_hotkey(self, icon, item):
        self.apply_settings({"hotkey_enabled": not self.settings.get("hotkey_enabled", True)})
        icon.update_menu()

    def _toggle_pause(self):
        with self._record_lock:
            if self.recording or self.busy or self._closing:
                return
            paused = self.settings["paused"] = not self.settings.get("paused", False)
            self._reconnecting = not paused
            if save_settings(self.settings) is False:
                self.last_error = "暂停状态保存失败，请检查目录写入权限"
        if paused:
            self._close_mic()
        else:
            self._open_mic()
        self._push_state(self.state())

    # ---------- 托盘与主线程 ----------

    def _build_icon(self):
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((2, 2, 62, 62), fill="#126459")
        d.rounded_rectangle((25, 11, 39, 37), radius=7, fill="white")
        d.arc((17, 15, 47, 45), 0, 180, fill="white", width=4)
        d.line((32, 45, 32, 53), fill="white", width=4)
        item = pystray.MenuItem

        def command(name):
            def enqueue(icon, menu_item):
                self.ui_q.put((name, None))
            return enqueue

        menu = pystray.Menu(
            item(lambda _: self._tray_title(), None, enabled=False),
            item(lambda _: self.device_text, None, enabled=False),
            pystray.Menu.SEPARATOR,
            item("语音输入设置", command("settings"), default=True),
            item(lambda _: "恢复监听" if self.settings.get("paused") else "暂停监听",
                 command("pause"), enabled=lambda _: not (self.recording or self.busy)),
            item("重新连接麦克风", command("mic"),
                 enabled=lambda _: not (self.recording or self.settings.get("paused"))),
            item("重新加载模型", command("model"),
                 enabled=lambda _: not (self.recording or self.busy or self.loading)),
            pystray.Menu.SEPARATOR,
            item("退出", command("quit"), enabled=lambda _: not (self.busy or self.recording)),
        )
        self.icon = pystray.Icon("whisper_voice", img, "离线语音输入", menu)

    def _tray_title(self):
        state = {"idle": "待命", "rec": "录音中", "busy": "识别中", "paused": "已暂停",
                 "loading": "正在加载", "model_error": "模型异常", "mic_error": "麦克风异常"}
        return f"{asr_engine.engine_label(self.settings['engine'])} · {state[self.state()]}"

    def run(self):
        try:
            self.fw = floating_bar.FloatingBar(self)
            self._build_icon()
            self.icon.run_detached()
            threading.Thread(target=self._load_model, daemon=True).start()
            if not self.settings.get("paused"):
                self._open_mic()
            self._register_hotkey()
            self.fw.after(80, self._poll_ui)
            self.fw.run()
        finally:
            self._shutdown()

    def _poll_ui(self):
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                if kind == "quit":
                    if self.recording or self.busy:
                        self._push_status("请等待识别结束后退出")
                    else:
                        self._shutdown()
                        return
                elif kind == "settings":
                    self._show_settings()
                elif kind == "pause":
                    self._toggle_pause()
                elif kind == "mic":
                    self.reconnect_mic()
                elif kind == "model":
                    self.reload_model()
                elif kind == "state":
                    self.fw.set_state(payload)
                elif kind == "status":
                    self.fw.set_status(payload)
        except queue.Empty:
            pass
        if self._closing:
            return
        now = time.monotonic()
        if now >= self._next_mic_check:
            self._next_mic_check = now + 1.0
            self._check_mic()
        self.fw.refresh(now)
        if self.settings_window is not None:
            self.settings_window.refresh(now)
        snapshot = (self._tray_title(), self.device_text)
        if self.icon and snapshot != self._tray_snapshot:
            self._tray_snapshot = snapshot
            self.icon.title = " · ".join(snapshot)
            self.icon.update_menu()
        self.fw.after(90 if self.recording or self.busy else 160, self._poll_ui)

    def _shutdown(self):
        if self._closing:
            return
        self._closing = True
        self._load_cancel.set()
        self._unregister_hotkey()
        self._close_mic()
        if self._prefetch is not None:
            self._prefetch.stop()
            self._prefetch = None
        if self.icon is not None:
            self.icon.stop()
        if self.settings_window is not None:
            self.settings_window.close()
        if self.fw is not None:
            self.fw.quit()
        self.frames.clear()
        self.model = self.icon = self.fw = self._pynput = None
        self._recover_text = ""


def main():
    if sys.argv[1:2] == ["--self-test"]:
        try:
            import voice_selftest
            voice_selftest.run(sys.modules[__name__], sys.argv[2:])
        except Exception:
            import traceback
            traceback.print_exc()
            raise SystemExit(1)
        return
    VoiceInput().run()


if __name__ == "__main__":
    main()
