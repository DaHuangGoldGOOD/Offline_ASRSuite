"""离线验收入口。仅显式 --self-test 时加载，不启动麦克风、热键和系统输入。"""
from __future__ import annotations

import gc
import hashlib
import sys
import tempfile
import time
import wave
from pathlib import Path
from types import SimpleNamespace


def run(vi, args):
    if len(args) not in (1, 2) or (len(args) == 2 and args[1] != "--hold"):
        raise ValueError("--self-test SAMPLE_16K_MONO_PCM16.wav [--hold]")
    # 仅用本地 PCM 样音，避免依赖额外的解码器。测试模式不会联网补模型。
    ae = vi.asr_engine
    if ae.missing_components("qwen3", "0.6B"):
        raise RuntimeError("自检需要已安装的 Qwen3-ASR 0.6B 及 VAD 模型")
    with wave.open(str(args[0]), "rb") as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, 16000, 2):
            raise ValueError("请提供 16 kHz、单声道、16 位 PCM 样音")
        samples = vi.np.frombuffer(audio.readframes(16000 * 30), dtype="<i2")
        samples = (samples.astype(vi.np.float32) / 32768).reshape(-1, 1)
    with tempfile.TemporaryDirectory(prefix="voice-check-") as temp:
        vi.SETTINGS_FILE = Path(temp) / "voice_input_settings.json"
        app = vi.VoiceInput()
        app.settings = dict(vi.DEFAULTS, engine="qwen3", voice_model="0.6B",
                            hotkey_enabled=False, keep_recordings=False, beep=False)
        app.stream = SimpleNamespace(stop=lambda: None, close=lambda: None, active=True)
        app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
        ui = app.fw.root
        errors = []
        ui.report_callback_exception = lambda kind, value, tb: errors.append(kind.__name__)
        captured = []

        def capture(text):
            captured.append(text)
            return vi.InsertResult("copied", "自检替身")

        def pump(seconds):
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                ui.update()
                time.sleep(.01)
            if errors:
                raise RuntimeError(f"Tk 回调失败 {errors}")

        app._insert = capture
        app._build_icon()  # 构建托盘菜单，不安装系统托盘和全局热键。
        app.fw.after(80, app._poll_ui)
        start = time.perf_counter()
        app._load_model()
        if not app.can_start() or app.model.provider != "cpu":
            raise RuntimeError("Qwen3 CPU 加载失败")
        print(f"[voice-check] loaded cpu {time.perf_counter()-start:.3f}s", flush=True)
        pump(2)
        if any(m in sys.modules for m in ("diarize", "gui", "pr_xml", "writers", "faster_whisper")):
            raise RuntimeError("输入进程意外加载了批量模块")
        for cycle in (0, 10, 20, 30):
            if cycle:
                for _ in range(10):
                    dialog = app._show_settings(hidden=True)
                    ui.update_idletasks()
                    dialog.close()
                    if dialog.window.winfo_exists():
                        raise RuntimeError("关闭后设置窗口仍存在")
                    del dialog
            gc.collect()
            print(f"[voice-check] idle {cycle}", flush=True)
            pump(1)
        if "--hold" in args:
            pump(13)
        for attempt in range(2):
            app.toggle_record()
            for pos in range(0, len(samples), 1600):
                block = samples[pos:pos + 1600]
                app._audio_callback(block, len(block), None, None)
            start = time.perf_counter()
            if app.recording:
                app.toggle_record()
            while app.busy and time.perf_counter() - start < 90:
                pump(.01)
            if (not app.can_start() or len(captured) != attempt + 1
                    or not captured[-1] or app.last_result.status != "copied"
                    or app.device_info.get("stage") != "verified"
                    or app.device_info.get("actual") != "cpu"
                    or app.device_info.get("reason")):
                raise RuntimeError("口述自检未得到独立的仅复制结果")
            print(f"[voice-check] result {attempt} device={app.model.provider} "
                  f"elapsed={time.perf_counter()-start:.3f}s chars={len(captured[-1])} "
                  f"sha256={hashlib.sha256(captured[-1].encode()).hexdigest()}", flush=True)
            pump(.25)
        if app.settings_window or app._hotkey_registered or vi.SETTINGS_FILE.exists():
            raise RuntimeError("自检意外保留了设置窗口、注册了热键或改写了配置")
        app._shutdown()
        print("[voice-check] ok", flush=True)

