"""离线语音回归。禁止访问系统输入、真实麦克风、用户剪贴板和私人录音。"""
import ctypes
import json
import os
import time
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import keyboard
import numpy as np
import pytest

import voice_input as vi

_window_class = vi.foreground_class


@pytest.fixture
def app(monkeypatch, tmp_path):
    for name, folder in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
        location = vi.ROOT / "build" / "pyi-tcl" / folder
        if name not in os.environ and location.is_dir():
            monkeypatch.setenv(name, str(location))
    monkeypatch.setattr(vi, "SETTINGS_FILE", tmp_path / "voice_input_settings.json")
    monkeypatch.setattr(vi, "foreground_window", lambda: 42)
    monkeypatch.setattr(vi, "foreground_class", lambda: "Editor")
    monkeypatch.setattr(vi, "_save_recording", Mock(side_effect=AssertionError))
    monkeypatch.setattr(vi.sd, "InputStream", Mock(side_effect=AssertionError))
    monkeypatch.setattr(vi.asr_engine, "load", Mock(side_effect=AssertionError))
    monkeypatch.setattr(vi.asr_engine, "missing_components", lambda *a: [])
    monkeypatch.setattr(keyboard, "hook_key", Mock(side_effect=AssertionError))
    monkeypatch.setattr(keyboard, "send", Mock())
    fake = SimpleNamespace(seq=1, text="old")

    def copy(text):
        fake.seq += 1
        fake.text = text

    monkeypatch.setattr(vi, "clipboard_sequence", lambda: fake.seq)
    monkeypatch.setattr(vi.pyperclip, "copy", copy)
    monkeypatch.setattr(vi.pyperclip, "paste", lambda: fake.text)
    instance = vi.VoiceInput()
    instance.clip = fake
    instance.settings.update(keep_recordings=False, beep=False, qwen_prefetch=False)
    instance._target_hwnd = 42
    instance._pynput = Mock()
    instance.stream = SimpleNamespace(active=True, stop=Mock(), close=Mock())
    instance.engine = instance.settings["engine"]
    instance.model = SimpleNamespace(transcribe=Mock(return_value={"text": "文稿"}),
                                     device_info={"actual": "cpu"}, provider="cpu")
    instance.loading = False
    yield instance
    instance._shutdown()


@pytest.mark.parametrize("mode", ["type", "paste"])
@pytest.mark.parametrize("window,kind", [(0, None), (43, "Other"), (42, "Progman"),
                                         (42, "Shell_TrayWnd"), (42, None)])
def test_no_target_sticks_to_copy(app, mode, window, kind, monkeypatch):
    app.settings["insert_mode"] = mode
    monkeypatch.setattr(vi, "foreground_window", lambda: window)
    monkeypatch.setattr(vi, "foreground_class", lambda: kind)
    assert app._insert("内容").status == "copied"
    assert app.clip.text == "内容"
    app._pynput.type.assert_not_called()
    keyboard.send.assert_not_called()


def test_focus_checked_after_clipboard_write(app, monkeypatch):
    def focus():
        return 42 if app.clip.seq == 1 else 77

    monkeypatch.setattr(vi, "foreground_window", focus)
    result = app._insert("保留")
    assert result.status == "copied" and "切换" in result.reason
    keyboard.send.assert_not_called()
    assert app.clip.text == "保留"


def test_type_switch_during_send(app, monkeypatch):
    app.settings["insert_mode"] = "type"
    monkeypatch.setattr(vi, "foreground_window",
                        lambda: 42 if not app._pynput.type.called else 77)
    result = app._insert("完整文本")
    assert result.status == "copied" and "已发送 1 字" in result.reason
    app._pynput.type.assert_called_once_with("完")
    assert app.clip.text == "完整文本"


@pytest.mark.parametrize("changed", ["新文字", "口述", None])
def test_restore_checks_sequence_and_text(app, monkeypatch, changed):
    timer = Mock()
    monkeypatch.setattr(vi.threading, "Timer", timer)
    result = app._insert("口述")
    assert result.status == "paste_sent" and app.clip.text == "口述"
    keyboard.send.assert_called_once_with("ctrl+v")
    if changed:
        vi.pyperclip.copy(changed)
    _, restore, args = timer.call_args.args
    restore(*args)
    assert app.clip.text == (changed or "old")


def test_shortcut_failure_does_not_restore(app):
    keyboard.send.side_effect = OSError("fake")
    result = app._insert("保留新文字")
    assert result.status == "copied" and app.clip.text == "保留新文字"


@pytest.mark.parametrize("raw,expected", [
    ("思路是：，首先，听一遍。", "思路是：首先，听一遍。"),
    ("思路是，：其次", "思路是：其次"),
    ("例如, :，1,000 次", "例如：1,000 次"),
    ("第一点： ,先听。", "第一点：先听。"),
    ("看时间12:30，得分3.5，数量1,000。", "看时间12:30，得分3.5，数量1,000。"),
    ("例如：首先，听一遍。", "例如：首先，听一遍。"),
    ("English: one, two.", "English: one, two."),
])
def test_voice_colon_cleanup(raw, expected):
    assert vi.normalize_punct(raw) == expected
    assert vi.normalize_punct(expected) == expected


@pytest.mark.parametrize("engine,parts,expected", [
    ("qwen3", ["开场。音乐。", "游戏的。", "设计。结尾。"], "开场。音乐游戏的设计。结尾。"),
    ("qwen3", ["先听。再试。"], "先听。再试。"),
    ("qwen3", ["行吗？", "好！", "听，", "接着说：", "，开始。"], "行吗？好！听，接着说：开始。"),
    ("qwen3", ["前半。 ", "  ", "后半。", ""], "前半后半。"),
    ("qwen3", ["One.", "Two."], "One. Two."),
    ("whisper", ["第一句。", "第二句。"], "第一句。第二句。"),
])
def test_voice_only_joins_qwen_chunks_before_insertion(app, engine, parts, expected):
    app.engine = engine
    app.settings.update(insert_mode="copy", punct_mode="on")
    raw = vi.asr_engine._join_texts(parts)
    result = {"text": raw, "segments": [{"text": t} for t in parts]}
    app.model.transcribe.return_value = result
    app._finish([np.ones((8000, 1))], None, "manual", time.perf_counter())
    assert app.clip.text == expected
    assert result["text"] == raw
    assert [s["text"] for s in result["segments"]] == parts
    app.model.transcribe.assert_called_once()
    keyboard.send.assert_not_called()


def test_clipboard_busy_retry(app, monkeypatch):
    copy = vi.pyperclip.copy
    monkeypatch.setattr(vi.pyperclip, "copy", Mock(side_effect=RuntimeError("fake")))
    app._finish([np.ones((8000, 1))], None, "manual", time.perf_counter())
    assert app.last_result.status == "failed" and app._recover_text == "文稿"
    monkeypatch.setattr(vi.pyperclip, "copy", copy)
    app.retry_copy()
    assert app.last_result.status == "copied" and app.clip.text == "文稿"
    assert app._recover_text == ""
    keyboard.send.assert_not_called()


def _pump(app):
    end = time.monotonic() + 2
    while app.busy and time.monotonic() < end:
        time.sleep(0.005)
    assert not app.busy


def test_continuous_speech_and_overlapping_stop(app, monkeypatch):
    app._insert = Mock(return_value=vi.InsertResult("copied", "测试替身"))
    app.settings.update(max_seconds=1.05, compress_pauses=False)
    app.toggle_record()
    for _ in range(12):
        app._audio_callback(np.ones((1600, 1), np.float32), 1600, None, None)
    _pump(app)
    assert app.stop_reason == "limit" and not app.recording
    app.model.transcribe.assert_called_once()
    assert len(app.model.transcribe.call_args.args[0]) == 16800
    app._insert.assert_called_once_with("文稿")
    assert "达到上限" in app.last_result_text and "仅复制" in app.last_result_text


def test_pure_silence_cancels(app):
    app.toggle_record()
    app.last_voice_time -= 3
    app._audio_callback(np.zeros((1600, 1)), 1600, None, None)
    _pump(app)
    assert not app.recording and "取消" in app.last_result_text
    app.model.transcribe.assert_not_called()


def test_manual_and_silent_stop(app):
    app.settings["insert_mode"] = "copy"
    app.toggle_record()
    app._audio_callback(np.ones((8000, 1)), 8000, None, None)
    app.toggle_record()
    _pump(app)
    assert app.stop_reason == "manual" and app.last_result.status == "copied"
    app.toggle_record()
    app._audio_callback(np.ones((8000, 1)), 8000, None, None)
    app.last_voice_time -= 3
    app._audio_callback(np.zeros((1600, 1)), 1600, None, None)
    _pump(app)
    assert app.stop_reason == "auto" and app.last_result.status == "copied"
    assert app.model.transcribe.call_count == 2


def test_busy_and_failure_states(app):
    app.busy = True
    app.toggle_record()
    assert "识别" in app.status_text and not app.recording
    app.busy = False
    app.model = None
    app.toggle_record()
    assert "模型" in app.status_text and "麦克风" not in app.status_text
    app.model, app.stream = object(), None
    app.toggle_record()
    assert "麦克风" in app.status_text and "模型" not in app.status_text


def test_microphone_recovery_releases_stream(app, monkeypatch):
    stream, model = app.stream, app.model
    app._toggle_pause()
    stream.close.assert_called_once()
    assert app.state() == "paused" and not app.can_start()
    monkeypatch.setattr(vi.sd, "InputStream", Mock(side_effect=OSError("private")))
    app._toggle_pause()
    assert app.state() == "mic_error" and app.model is model
    assert "private" not in app.mic_error
    new = Mock(active=True)
    monkeypatch.setattr(vi.sd, "InputStream", Mock(return_value=new))
    app.reconnect_mic()
    assert app.stream is new and app.can_start() and app.model is model
    new.active = False
    app._check_mic()
    assert app.state() == "mic_error"
    new.close.assert_called_once()


def test_no_auto_download_or_second_load(app, monkeypatch):
    app.settings.update(engine="whisper", voice_model="medium", device="cuda")
    model = app.model
    model.device_info = dict(actual="cpu", reason="缺少 cuBLAS")
    factory = Mock(return_value=model)
    monkeypatch.setattr(vi.asr_engine, "load", factory)
    app._load_model()
    assert factory.call_args.kwargs["device"] == "cuda"
    assert not factory.call_args.kwargs["allow_download"]
    assert "显卡加速未生效" in app.device_text
    assert "缺少 cuBLAS" in app.diagnostics()
    app.settings.update(engine="qwen3", voice_model="0.6B")
    model.device_info = dict(actual="cpu", reason="")
    app._load_model()
    assert factory.call_count == 2 and factory.call_args.kwargs["device"] == "cpu"
    assert app.settings["device"] == "cuda"
    assert "引擎默认" in app.device_text


def test_load_error_sticky_after_idle(app, monkeypatch):
    err = vi.asr_engine.EngineError("load", "model_missing", "缺少识别模型")
    monkeypatch.setattr(vi.asr_engine, "load", Mock(side_effect=err))
    app._load_model()
    app._push_state("idle")
    assert app.state() == "model_error" and app._missing and "缺少" in app.model_error
    assert app.stream is not None and not app.mic_error


def test_hotkey_change_and_shutdown(app, monkeypatch):
    rm1, rm2 = Mock(), Mock()
    hook = Mock(side_effect=[rm1, rm2])
    monkeypatch.setattr(keyboard, "hook_key", hook)
    assert app._register_hotkey()
    assert app.apply_settings({"hotkey": "f8"}) == ""
    rm1.assert_called_once()
    assert hook.call_count == 2
    stream = app.stream
    app._shutdown()
    rm2.assert_called_once()
    stream.close.assert_called_once()
    assert app.model is app.stream is None


def test_bad_settings_preserve_unrelated(app):
    data = dict(engine="qwen3", voice_model="invalid", hotkey="f10", language="unknown",
                silence="junk", max_seconds=-2, other={"extension": "ok"})
    vi.SETTINGS_FILE.write_text(json.dumps(data), encoding="utf-8")
    cfg = vi.load_settings()
    assert cfg["voice_model"] == "0.6B" and cfg["language"] == ""
    assert cfg["hotkey"] == "f10" and cfg["silence"] == 2.5 and cfg["max_seconds"] == 60
    assert cfg["other"] == data["other"]


@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
def test_hidden_settings_and_bar_lifecycle(app, scale, monkeypatch):
    constructor = tk.Tk

    def scaled_tk():
        root = constructor()
        root.withdraw()
        root.tk.call("tk", "scaling", scale * 96 / 72)
        return root

    monkeypatch.setattr(tk, "Tk", scaled_tk)
    app.fw = bar = vi.floating_bar.FloatingBar(app, hidden=True)
    bar._ensure_noactivate()
    flags = ctypes.windll.user32.GetWindowLongPtrW(ctypes.c_void_p(bar.hwnd), -20)
    assert flags & vi.floating_bar.WS_EX_NOACTIVATE
    app.settings["prompt"] = "敏感热词"
    app._result("仅复制到剪贴板", vi.InsertResult("copied", "窗口已切换"))
    app._push_state("idle")
    app._poll_ui()
    assert "仅复制" in bar.detail.cget("text")
    assert bar.small.measure(bar.detail.cget("text")) <= bar.text_w
    app.model.device_info = dict(actual="cuda", stage="loaded")
    bar.refresh(time.monotonic())
    assert "待验" in bar.device_label.cget("text")
    app.model.device_info.update(stage="verified")
    bar.refresh(time.monotonic())
    assert bar.device_label.cget("text") == "GPU"
    for _ in range(3):
        dialog = app._show_settings(hidden=True)
        assert app._show_settings(hidden=True) is dialog
        assert "敏感热词" not in dialog.preview.get("1.0", "end")
        assert dialog.window.state() == "withdrawn"
        w, h = dialog.window.minsize()
        assert w >= dialog.window.winfo_reqwidth() and h >= dialog.window.winfo_reqheight()
        dialog.close()
        assert app.settings_window is None and not dialog.window.winfo_exists()
    app.toggle_record()
    app._audio_callback(np.ones((8000, 1)) * .06, 8000, None, None)
    bar.refresh(app.record_start + 56)
    assert "上限" in bar.detail.cget("text") and bar._last_level > 0
    app.settings["insert_mode"] = "copy"
    app.toggle_record()
    _pump(app)


def test_settings_save_validation_and_prompt_switch(app, monkeypatch):
    app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
    app.settings.update(engine="qwen3", voice_model="0.6B", prompt="旧热词",
                        language="zh", hotkey_enabled=False)
    app.reload_model = Mock()
    d = app._show_settings(hidden=True)
    d._numbers["silence"].delete(0, "end")
    d._numbers["silence"].insert(0, "nan")
    d.save()
    assert not vi.SETTINGS_FILE.exists()
    assert "静音停录" in d.message.cget("text")
    d._numbers["silence"].delete(0, "end")
    d._numbers["silence"].insert(0, "1.5")
    box, names = d._forms["engine"]
    box.current(names.index("whisper"))
    d._engine_changed(True)
    assert d.prompt.get() == ""
    d.prompt.insert(0, "测试提示词")
    d.save()
    app.reload_model.assert_called_once()
    d.close()
    saved = vi.load_settings()
    assert saved["silence"] == 1.5 and saved["prompt"] == "测试提示词"
    assert saved["device"] == "cuda" and saved["language"] == "zh"
    d = app._show_settings(hidden=True)
    d._forms["engine"][0].current(names.index("qwen3"))
    d._engine_changed(True)
    assert d.prompt.get() == "旧热词" and "disabled" in d.preferred.state()
    d.save()
    assert vi.load_settings()["device"] == "cuda"
    d.close()


def test_utterance_error_does_not_leak_to_diagnostic(app):
    app.model.transcribe.side_effect = RuntimeError("C:/private/voice hidden words")
    app._finish([np.ones((8000, 1))], None, "manual", time.perf_counter())
    assert app.last_result is None and "识别中断" in app.last_result_text
    assert "private" not in app.diagnostics() and "hidden words" not in app.diagnostics()
    assert app.can_start()


def test_download_requires_explicit_action(app, monkeypatch):
    monkeypatch.setattr(vi.asr_engine, "missing_components", lambda *a: ["识别模型"])
    app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
    app.reload_model = Mock()
    app.model_error = "缺少识别模型"
    dialog = app._show_settings(hidden=True)
    assert dialog.load.cget("text") == "下载并加载模型"
    app.reload_model.assert_not_called()
    dialog.load.invoke()
    app.reload_model.assert_called_once_with(allow_download=True)


def test_tray_and_settings_actual_device(app):
    app._build_icon()
    app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
    app.model.device_info = dict(actual="cuda", stage="loaded")
    dialog = app._show_settings(hidden=True)
    assert "待首次" in dialog.device.cget("text")
    assert "待首次" in app.icon.menu.items[1].text
    app.model.device_info.update(stage="verified")
    dialog.refresh(time.monotonic())
    assert "已验证" in dialog.device.cget("text")
    assert "已验证" in app.icon.menu.items[1].text
    app.model.device_info.update(actual="cpu", reason="缺少测试 DLL")
    dialog.refresh(time.monotonic())
    assert "CPU" in dialog.device.cget("text")
    assert "缺少测试 DLL" in dialog.preview.get("1.0", "end")
    assert "CPU" in app.icon.menu.items[1].text


@pytest.mark.parametrize("switch", [False, True])
def test_two_hidden_windows_and_mocked_delivery(app, monkeypatch, switch):
    """使用本进程真实窗口句柄，替代前台查询与系统写入，不激活任何应用。"""
    app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
    ui = app.fw.root
    user = ctypes.windll.user32
    user.GetAncestor.restype = ctypes.c_void_p
    targets = []
    for _ in range(2):
        w = tk.Toplevel(ui)
        w.withdraw()
        tk.Entry(w).pack()
        w.update_idletasks()
        targets.append(user.GetAncestor(ctypes.c_void_p(w.winfo_id()), 2))
    assert all(targets) and targets[0] != targets[1]
    current = targets[0]
    monkeypatch.setattr(vi, "foreground_window", lambda: current)
    monkeypatch.setattr(vi, "foreground_class", _window_class)
    assert vi.foreground_class() == "TkTopLevel"
    app.clip.text = ""

    def press():
        app._hotkey_event(SimpleNamespace(event_type="down"))
        app._hotkey_event(SimpleNamespace(event_type="up"))

    press()
    assert app.recording and app._target_hwnd == targets[0]
    for _ in range(6):
        app._audio_callback(np.ones((1600, 1), np.float32), 1600, None, None)
    if switch:
        current = targets[1]
    press()
    _pump(app)
    app._poll_ui()
    assert app.clip.text == "文稿"
    if switch:
        keyboard.send.assert_not_called()
        assert app.last_result.status == "copied"
        assert "仅复制" in app.fw.detail.cget("text")
    else:
        keyboard.send.assert_called_once_with("ctrl+v")
        assert app.last_result.status == "paste_sent"
        assert "已发送粘贴指令" in app.fw.detail.cget("text")
    assert app.can_start()
