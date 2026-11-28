"""离线语音输入：置顶悬浮小窗 + 托盘常驻。

- 点击悬浮窗的麦克风按钮开始录音；再次点击、或静音约 2.5 秒后自动停止，
  识别出的文字自动粘贴到当前焦点窗口的输入处（全程离线）。
- 默认引擎为 SenseVoice（中文更准、CPU 实时），托盘里可切换 Whisper / Paraformer，
  引擎与模型的下载、加载、转写统一走 asr_engine 适配层。
- 悬浮窗不抢焦点（WS_EX_NOACTIVATE）：点它时你正在打字的窗口仍是前台，
  文字会粘到正确的地方；前台是桌面/任务栏时只复制到剪贴板，不乱粘贴。
- 托盘菜单：识别语言 / 输入方式 / 识别引擎 / 识别模型 / 模型设备（仅 Whisper 引擎）/
  F9 热键开关 / 暂停 / 退出。默认中文。
启动: start_voice_input.bat（无控制台窗口）。
"""
import ctypes
import json
import queue
import re
import sys
import threading
import time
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

# 语言列表按引擎不同，托盘菜单据此过滤；见 asr_engine.ENGINES[engine]["languages"]
# Whisper 小模型对中文标点很随意（常见英文逗号或整句无标点、还爱输出繁体），
# 用提示词 conditioning 引导简体中文 + 中文标点，实测有效（仅 Whisper 引擎使用）
ZH_DEFAULT_PROMPT = "以下是普通话的句子，用简体中文和中文标点。"
# 语音输入场景的 Whisper 档位（large 系太大不进语音输入菜单）
WHISPER_VOICE_KEYS = ("tiny", "base", "small", "medium")
# 各引擎在托盘里可选的模型档位：{(引擎): [(显示名, 模型key), ...]}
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
    # 按保留帧重建音频（每帧 frame 个样本，向量化展开）
    idx = (np.nonzero(keep_mask)[0][:, None] * frame
           + np.arange(frame)[None, :]).reshape(-1)
    return audio[idx]


# 测试专用录音留存（不入库的本地模块 rec_keep.py）：模块存在时启用并显示
# 托盘项；发布构建 / 新 clone 没有此文件 → 空实现回退，无录音能力、无菜单项
try:
    from rec_keep import save_recording as _save_recording
    _REC_ENABLED = True
except ImportError:
    def _save_recording(audio, sr):
        pass
    _REC_ENABLED = False


def normalize_punct(text: str) -> str:
    """识别文本含中文时，把英文标点换成中文标点；纯英文结果原样返回。"""
    if not _CJK_RE.search(text):
        return text
    for pat, rep in _PUNCT_RULES:
        text = pat.sub(rep, text)
    return text


def load_settings() -> dict:
    s = dict(DEFAULTS)
    try:
        s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except Exception:
        pass
    return s


def save_settings(s: dict):
    try:
        SETTINGS_FILE.write_text(
            json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _user32():
    return ctypes.windll.user32


def foreground_class() -> str | None:
    """当前前台窗口的类名，取不到返回 None。"""
    try:
        u = _user32()
        hwnd = u.GetForegroundWindow()
        if not hwnd:
            return None
        buf = ctypes.create_unicode_buffer(64)
        u.GetClassNameW(hwnd, buf, 64)
        return buf.value
    except Exception:
        return None


class VoiceInput:
    def __init__(self):
        self.settings = load_settings()
        self.model = None
        self.device = None
        self.engine = None  # 当前引擎（加载后由 _load_model 写入）
        self.loading = True
        self.recording = False
        self.busy = False
        self.frames: list[np.ndarray] = []
        self.speech_started = False
        self.last_voice_time = 0.0
        self.record_start = 0.0
        self.stream = None
        self.icon = None
        self.fw = None  # FloatingBar，由 run() 创建
        self.ui_q: queue.Queue = queue.Queue()
        self._pynput = None
        self._prefetch_lock = threading.Lock()  # 防止多次加载模型并发预取
        self.status_text = "正在启动..."  # 托盘菜单首行的动态标签

    # ---------- UI 事件（悬浮窗在主线程 Tk，跨线程用队列）----------

    def _push_state(self, state: str):
        self.ui_q.put(("state", state))

    def _push_status(self, text: str):
        self.status_text = text
        self.ui_q.put(("status", text))
        print(f"[voice_input] {text}")
        if self.icon is not None:
            try:
                self.icon.tooltip = f"离线语音输入 | {text}"
            except Exception:
                pass

    def _beep(self, freq: int, ms: int):
        if self.settings.get("beep"):
            try:
                winsound.Beep(freq, ms)
            except Exception:
                pass

    # ---------- 模型 ----------

    def _load_model(self):
        self.loading = True
        self._push_state("loading")
        engine = str(self.settings.get("engine") or DEFAULT_ENGINE)
        if engine not in asr_engine.ENGINES:
            engine = DEFAULT_ENGINE
        self.engine = engine
        model_name = str(self.settings.get("voice_model") or
                         asr_engine.default_model(engine))
        if model_name not in asr_engine.ENGINES[engine]["models"]:
            # 旧配置里的模型名与新引擎不匹配时回退引擎默认档
            model_name = asr_engine.default_model(engine)
            self.settings["voice_model"] = model_name
            save_settings(self.settings)
        self._push_status(f"正在加载 {asr_engine.engine_label(engine)} {model_name}...")
        want = self.settings.get("device", "cuda")
        if engine == "whisper":
            candidates = [d for d in dict.fromkeys((want, "cpu"))
                          if d != "cuda" or asr_engine.whisper_cuda_available()]
        else:
            candidates = ["cpu"]  # sherpa 系固定 CPU（其 CUDA EP 有正确性问题，见 README）
        self.model = None

        def download_progress(done_bytes: int, total_bytes: int):
            if total_bytes:
                self._push_status(f"正在下载模型... {done_bytes / (1 << 20):.0f}MB / "
                                  f"{total_bytes / (1 << 20):.0f}MB")
            else:
                self._push_status(f"正在下载模型... {done_bytes / (1 << 20):.0f}MB")

        for device in candidates:
            try:
                self.model = asr_engine.load(engine, model_name, device=device,
                                             progress_cb=download_progress)
                self.device = device
                if engine == "whisper" and device != want:
                    self.settings["device"] = "cpu"
                    save_settings(self.settings)
                self._push_status(
                    f"就绪（{asr_engine.engine_label(engine)} · {device}）")
                break
            except Exception as e:
                print(f"[voice_input] {engine}/{model_name} {device} 加载失败: {e}")
                self.model = None
        if self.model is None:
            self._push_status("模型加载失败，请查看日志")
        self.loading = False
        self._push_state("paused" if self.settings.get("paused") else "idle")
        if self.model is not None:
            threading.Thread(target=self._prefetch_models, daemon=True).start()

    def _prefetch_models(self):
        """首次使用时后台补齐批量转写用的 Whisper medium 模型（已存在则跳过）。

        进度只写日志、不推悬浮窗状态：预取与当前引擎无关，若推送会长时间
        覆盖"就绪（引擎 · 设备）"提示，让用户误以为识别还没准备好。
        加锁防止每次切换模型都新起一个预取线程重复下载。"""
        if not self._prefetch_lock.acquire(blocking=False):
            return  # 已有预取在跑
        try:
            if asr_engine.is_downloaded("whisper", "medium"):
                return
            print("[voice_input] 后台下载 medium 模型（批量转写用，约1.5GB，不影响语音输入）...")
            asr_engine.ensure_downloaded("whisper", "medium")
            print("[voice_input] medium 模型已就绪（批量转写可直接使用）")
        except Exception as e:
            print(f"[voice_input] medium 预下载失败: {e}")
        finally:
            self._prefetch_lock.release()

    def _switch_device(self, device: str):
        if self._current_engine() != "whisper":
            self._push_status("模型设备选项仅 Whisper 引擎支持（其他引擎固定 CPU）")
            return
        if self.settings.get("device") == device and self.model is not None:
            return
        self.settings["device"] = device
        save_settings(self.settings)
        if self.model is None:
            threading.Thread(target=self._load_model, daemon=True).start()
        else:
            threading.Thread(target=self._reload_model, daemon=True).start()

    def _reload_model(self):
        self.loading = True
        self._push_state("loading")
        self._push_status("正在切换设备...")
        old, self.model = self.model, None
        del old
        self._load_model()

    # ---------- 麦克风 ----------

    def _open_mic(self):
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=SAMPLE_RATE * BLOCK_MS // 1000,
                callback=self._audio_callback)
            self.stream.start()
            if self.model is not None and not self.loading:
                self._push_status("就绪")
        except Exception as e:
            self.stream = None
            self._push_status(f"麦克风打开失败: {e}（托盘菜单可重试）")

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.recording:
            return
        self.frames.append(indata.copy())
        now = time.time()
        rms = float(np.sqrt(np.mean(indata ** 2)))
        if rms > RMS_VOICE:
            self.speech_started = True
            self.last_voice_time = now
            return
        silence = float(self.settings.get("silence", 2.5))
        if self.speech_started and now - self.last_voice_time > silence:
            self._end_record("auto")
        elif not self.speech_started and now - self.record_start > silence:
            self._end_record("cancel")  # 从头到尾没说话，安静取消
        elif now - self.record_start > float(self.settings.get("max_seconds", 60)):
            self._end_record("auto")

    # ---------- 录音控制 ----------

    def can_start(self) -> bool:
        return (not self.recording and not self.loading and not self.busy
                and not self.settings.get("paused")
                and self.model is not None and self.stream is not None)

    def toggle_record(self):
        """悬浮窗按钮 / 热键入口：开始录音或手动停止。"""
        if self.recording:
            self._end_record("manual")
        elif self.can_start():
            self._begin_record()
        elif self.settings.get("paused"):
            self._push_status("已暂停（托盘菜单里恢复）")
        elif self.loading:
            self._push_status("模型还在加载...")
        elif self.busy:
            self._push_status("上一条还在识别...")
        else:
            self._push_status("麦克风不可用，请在托盘菜单重试")

    def _begin_record(self):
        self.frames = []
        self.speech_started = False
        self.record_start = time.time()
        self.last_voice_time = self.record_start
        self.recording = True
        self._push_state("rec")
        self._beep(1200, 50)

    def _end_record(self, reason: str):
        if not self.recording:
            return
        self.recording = False
        audio = (np.concatenate(self.frames)[:, 0]
                 if self.frames else np.zeros(0, dtype=np.float32))
        self.frames = []
        if reason == "cancel":
            self._push_state("idle")
            self._push_status("未检测到说话，已取消")
            return
        self._push_state("busy")
        threading.Thread(target=self._finish, args=(audio,), daemon=True).start()

    # ---------- 转写与输入 ----------

    def _finish(self, audio: np.ndarray):
        self.busy = True
        try:
            dur = len(audio) / SAMPLE_RATE
            if dur < 0.35 or float(np.abs(audio).max(initial=0.0)) < 0.004:
                self._push_status("太短或无声，已忽略")
                return
            t0 = time.time()
            if self.settings.get("keep_recordings", True):
                _save_recording(audio, SAMPLE_RATE)  # 原始音频（压缩前），离线复现用
            if self.settings.get("compress_pauses", True):
                # 停顿压缩：思考停顿的长静音是模型误判句子结束、强行加
                # 标点的主要声学证据，压缩后（压到 0.18s）证据消失，
                # 真句尾的降调保留、句号不受影响
                audio = compress_pauses(audio)
            # 提示词引导：Whisper 用 conditioning（中文默认引导简体+中文标点），
            # Qwen3 映射为逗号分隔热词；其余引擎不支持，不传
            prompt = (self.settings.get("prompt") or "").strip()
            if self.engine == "whisper" and not prompt \
                    and self.settings.get("language") == "zh":
                prompt = ZH_DEFAULT_PROMPT
            init_prompt = (prompt or None) if self.engine in ("whisper", "qwen3") \
                else None
            # 适配层统一转写：SenseVoice/Paraformer 直接收 16k float32 数组，
            # 模型下载/加载/CPU 回退等差异都在 asr_engine 内部处理
            result = self.model.transcribe(
                audio,
                language=self.settings.get("language") or None,
                task="transcribe",
                fast=True,
                want_timestamps=False,
                initial_prompt=init_prompt,
            )
            text = result["text"].strip()
            if not text:
                self._push_status("没听清，再试一次")
                return
            text = normalize_punct(text)
            if self.settings.get("punct_mode", "on") == "off":
                # 无标点模式：停顿处的标点是模型自行推断的，口述场景宁缺勿错
                text = strip_punct(text)
            self._insert(text)
            self._push_status(
                f"已输入 {len(text)} 字（{time.time() - t0:.1f}s，音频 {dur:.1f}s）")
            self._beep(700, 60)
        except Exception as e:
            self._push_status(f"出错: {e}")
        finally:
            self.busy = False
            if not self.settings.get("paused"):
                self._push_state("idle")

    def _insert(self, text: str):
        mode = self.settings.get("insert_mode", "paste")
        if mode == "type":
            from pynput.keyboard import Controller
            if self._pynput is None:
                self._pynput = Controller()
            self._pynput.type(text)
            return

        # 粘贴模式：前台明显没有输入框（桌面/任务栏）时只复制，不粘贴
        fclass = foreground_class()
        if fclass in NO_INPUT_CLASSES:
            pyperclip.copy(text)
            self._push_status("当前没有输入框，文字已复制到剪贴板")
            return

        backup = None
        try:
            backup = pyperclip.paste()
        except Exception:
            pass
        pyperclip.copy(text)
        try:
            import keyboard
            keyboard.send("ctrl+v")
        except Exception as e:
            pyperclip.copy(text)
            self._push_status(f"自动粘贴失败，文字已复制到剪贴板（{e}）")
            return

        def restore():
            time.sleep(0.8)
            try:
                if backup:
                    pyperclip.copy(backup)
            except Exception:
                pass

        threading.Thread(target=restore, daemon=True).start()

    # ---------- 托盘 ----------

    def _icon_image(self, color: tuple) -> Image.Image:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((6, 6, 58, 58), fill=color)
        d.ellipse((24, 20, 40, 44), fill="white")
        return img

    def _build_icon(self):
        # 识别模型子菜单：所有引擎的档位都在列，仅当前引擎的项可选（radio 按引擎+模型勾选）
        model_items = []
        for eng, models in VOICE_MODELS.items():
            for label, name in models:
                model_items.append(pystray.MenuItem(
                    f"{asr_engine.engine_label(eng)} · {label}",
                    self._make_model_action(eng, name), radio=True,
                    checked=lambda item, e=eng, n=name:
                    self._current_engine() == e and self.settings.get("voice_model") == n,
                    enabled=lambda item, e=eng: self._current_engine() == e))
        # 语言子菜单：各引擎支持的语言都在列（引擎前缀区分），仅当前引擎的项可选，
        # 避免给引擎塞不认识的语言码（如 Paraformer + 法语）导致静默乱码
        lang_items = []
        for eng in asr_engine.ENGINES:
            for d, code in asr_engine.engine_languages(eng):
                lang_items.append(pystray.MenuItem(
                    f"{asr_engine.engine_label(eng)} · {d}",
                    self._make_lang_action(code), radio=True,
                    checked=lambda item, e=eng, c=code:
                    self._current_engine() == e and self.settings.get("language") == c,
                    enabled=lambda item, e=eng: self._current_engine() == e))
        menu = pystray.Menu(
            pystray.MenuItem(lambda item: self.status_text, action=None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("语言", pystray.Menu(*lang_items)),
            pystray.MenuItem("输入方式", pystray.Menu(
                pystray.MenuItem("粘贴（推荐）", self._mode_paste, radio=True,
                                 checked=lambda item: self.settings.get("insert_mode") == "paste"),
                pystray.MenuItem("逐字键入", self._mode_type, radio=True,
                                 checked=lambda item: self.settings.get("insert_mode") == "type"))),
            pystray.MenuItem("识别引擎", pystray.Menu(*[
                pystray.MenuItem(asr_engine.engine_label(k),
                                 self._make_engine_action(k), radio=True,
                                 checked=lambda item, e=k: self._current_engine() == e)
                for k in asr_engine.ENGINES])),
            pystray.MenuItem("识别模型", pystray.Menu(*model_items)),
            pystray.MenuItem("模型设备（仅 Whisper 引擎）", pystray.Menu(
                pystray.MenuItem("显卡（快）", self._dev_cuda, radio=True,
                                 checked=lambda item: self.settings.get("device") == "cuda",
                                 enabled=lambda item: self._current_engine() == "whisper"),
                pystray.MenuItem("CPU（不占显卡）", self._dev_cpu, radio=True,
                                 checked=lambda item: self.settings.get("device") == "cpu",
                                 enabled=lambda item: self._current_engine() == "whisper"))),
            pystray.MenuItem("标点", pystray.Menu(
                pystray.MenuItem("加标点（默认）", self._punct_on, radio=True,
                                 checked=lambda item: self.settings.get("punct_mode", "on") == "on"),
                pystray.MenuItem("无标点（口述宁缺勿错）", self._punct_off, radio=True,
                                 checked=lambda item: self.settings.get("punct_mode") == "off"))),
            pystray.MenuItem("停顿压缩（防思考停顿误断句）", self._toggle_compress,
                             checked=lambda item: self.settings.get("compress_pauses", True)),
            *([pystray.MenuItem("保留录音（最近30条，复现测试用）",
                                self._toggle_recordings,
                                checked=lambda item: self.settings.get("keep_recordings", True))]
              if _REC_ENABLED else []),
            pystray.MenuItem("提示音", self._toggle_beep,
                             checked=lambda item: self.settings.get("beep", True)),
            pystray.MenuItem(lambda item:
                             f"{self.settings.get('hotkey', 'f9').upper()} 热键",
                             self._toggle_hotkey,
                             checked=lambda item: self.settings.get("hotkey_enabled", True)),
            pystray.MenuItem(lambda item: "恢复监听" if self.settings.get("paused")
                             else "暂停监听", self._toggle_pause),
            pystray.MenuItem("重新打开麦克风", self._reopen_mic),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("退出", self._quit),
        )
        self.icon = pystray.Icon("whisper_voice", self._icon_image((120, 120, 120, 255)),
                                 "离线语音输入", menu)

    def _make_lang_action(self, code: str):
        def action(icon, item):
            self.settings["language"] = code
            save_settings(self.settings)
            self._push_status(f"语言: {self._lang_display() or '自动检测'}")
            icon.update_menu()
        return action

    def _current_engine(self) -> str:
        """当前生效引擎：未加载时以设置里的引擎为准。"""
        return getattr(self, "engine", None) or \
            str(self.settings.get("engine") or DEFAULT_ENGINE)

    def _make_engine_action(self, engine: str):
        def action(icon, item):
            if self._current_engine() == engine and self.model is not None:
                icon.update_menu()
                return
            self.settings["engine"] = engine
            self.settings["voice_model"] = asr_engine.default_model(engine)
            if not asr_engine.language_supported(engine, self.settings.get("language") or ""):
                # 新引擎不支持原语言（如粤语切到 Whisper）时回退自动检测
                self.settings["language"] = ""
                self._push_status(f"语言已回退自动检测（{asr_engine.engine_label(engine)} 引擎不支持原语言）")
            save_settings(self.settings)
            if self.recording:
                self._end_record("cancel")  # 换引擎时丢弃半截录音
            if self.model is None:
                threading.Thread(target=self._load_model, daemon=True).start()
            else:
                threading.Thread(target=self._reload_model, daemon=True).start()
            icon.update_menu()
        return action

    def _make_model_action(self, engine: str, name: str):
        def action(icon, item):
            self._switch_model(engine, name)
            icon.update_menu()
        return action

    def _switch_model(self, engine: str, name: str):
        if (self._current_engine() == engine
                and self.settings.get("voice_model") == name and self.model is not None):
            return
        self.settings["engine"] = engine
        self.settings["voice_model"] = name
        save_settings(self.settings)
        if self.recording:
            self._end_record("cancel")  # 换模型时丢弃半截录音
        if self.model is None:
            threading.Thread(target=self._load_model, daemon=True).start()
        else:
            threading.Thread(target=self._reload_model, daemon=True).start()

    def _lang_display(self) -> str:
        code = self.settings.get("language")
        return next((d for d, c in asr_engine.engine_languages(self._current_engine())
                     if c == code), code or "自动检测")

    def _mode_paste(self, icon, item):
        self.settings["insert_mode"] = "paste"
        save_settings(self.settings)
        icon.update_menu()

    def _mode_type(self, icon, item):
        self.settings["insert_mode"] = "type"
        save_settings(self.settings)
        icon.update_menu()

    def _dev_cuda(self, icon, item):
        self._switch_device("cuda")
        icon.update_menu()

    def _dev_cpu(self, icon, item):
        self._switch_device("cpu")
        icon.update_menu()

    def _toggle_beep(self, icon, item):
        self.settings["beep"] = not self.settings.get("beep", True)
        save_settings(self.settings)
        icon.update_menu()

    def _punct_on(self, icon, item):
        self.settings["punct_mode"] = "on"
        save_settings(self.settings)
        self._push_status("标点：加标点")
        icon.update_menu()

    def _punct_off(self, icon, item):
        self.settings["punct_mode"] = "off"
        save_settings(self.settings)
        self._push_status("标点：无标点")
        icon.update_menu()

    def _toggle_compress(self, icon, item):
        self.settings["compress_pauses"] = not self.settings.get("compress_pauses", True)
        save_settings(self.settings)
        self._push_status("停顿压缩：" + ("开" if self.settings["compress_pauses"] else "关"))
        icon.update_menu()

    def _toggle_recordings(self, icon, item):
        self.settings["keep_recordings"] = not self.settings.get("keep_recordings", True)
        save_settings(self.settings)
        self._push_status("保留录音：" + ("开" if self.settings["keep_recordings"] else "关"))
        icon.update_menu()

    def _toggle_hotkey(self, icon, item):
        self.settings["hotkey_enabled"] = not self.settings.get("hotkey_enabled", True)
        save_settings(self.settings)
        self._push_status("热键已开启" if self.settings["hotkey_enabled"] else "热键已关闭")
        icon.update_menu()

    def _toggle_pause(self, icon, item):
        self.settings["paused"] = not self.settings.get("paused", False)
        if self.settings["paused"]:
            self._push_status("已暂停")
            self._push_state("paused")
        else:
            self._push_status("已恢复")
            self._push_state("idle")
        icon.update_menu()

    def _reopen_mic(self, icon, item):
        self._open_mic()
        icon.update_menu()

    def _quit(self, icon, item):
        icon.stop()
        self.ui_q.put(("quit", None))

    # ---------- 主循环 ----------

    def run(self):
        self._build_icon()
        self.icon.run_detached()  # 托盘在自己的线程里跑
        self.fw = floating_bar.FloatingBar(self)  # Tk 必须在主线程
        threading.Thread(target=self._load_model, daemon=True).start()
        self._open_mic()
        self._register_hotkey()
        self.fw.after(80, self._poll_ui)
        self.fw.run()  # 阻塞直到退出
        # ---- 清理 ----
        try:
            import keyboard
            keyboard.unhook_all()
        except Exception:
            pass
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass

    def _poll_ui(self):
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                if kind == "state":
                    self.fw.set_state(payload)
                elif kind == "status":
                    self.fw.set_status(payload)
                elif kind == "quit":
                    self.fw.quit()
                    return
        except queue.Empty:
            pass
        if self.fw is not None:
            self.fw.after(80, self._poll_ui)

    def _register_hotkey(self):
        if not self.settings.get("hotkey_enabled", True):
            return
        key = self.settings.get("hotkey", "f9")
        try:
            import keyboard
            keyboard.on_press_key(key, self._hotkey_press)
            keyboard.on_release_key(key, self._hotkey_release)
        except Exception as e:
            self._push_status(f"热键 {key} 注册失败: {e}（试试以管理员运行）")

    def _hotkey_press(self, _event):
        if self.settings.get("hotkey_enabled", True):
            self.toggle_record()

    def _hotkey_release(self, _event):
        pass  # 按钮模式：热键也走点击切换，与悬浮窗行为一致


def main():
    VoiceInput().run()


if __name__ == "__main__":
    main()
