"""离线回归，替身识别器不访问个人录音、麦克风、剪贴板或网络。"""
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import asr_engine as ae
import voice_input as vi


def test_thread_budget_and_override(monkeypatch):
    monkeypatch.delenv("ASR_QWEN_THREADS", raising=False)
    for cpus, expected in [(1, 1), (4, 2), (8, 4), (20, 6), (None, 1)]:
        monkeypatch.setattr(ae.os, "cpu_count", lambda: cpus)
        assert ae._qwen_threads() == expected
    monkeypatch.setattr(ae.os, "cpu_count", lambda: 20)
    for raw, expected in [("2", 2), ("-1", 6), ("bad", 6), ("99", 20)]:
        monkeypatch.setenv("ASR_QWEN_THREADS", raw)
        assert ae._qwen_threads() == expected


def test_first_prompt_does_not_load_twice(monkeypatch):
    import sherpa_onnx
    factory = Mock(side_effect=lambda **kw: object())
    monkeypatch.setattr(ae, "ensure_downloaded", Mock())
    monkeypatch.setattr(ae, "_file_ok", lambda _: True)
    monkeypatch.setattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr", factory)
    monkeypatch.setenv("ASR_QWEN_THREADS", "1")
    model = ae.load("qwen3", "0.6B", initial_prompt="语音，转写")
    model._decode_stream = Mock(return_value=SimpleNamespace(text="转写"))
    model.transcribe(np.ones(100), initial_prompt="语音, 转写", want_timestamps=False)
    assert factory.call_count == 1
    opts = factory.call_args.kwargs
    assert opts["hotwords"] == "语音,转写"
    assert (opts["num_threads"], opts["max_new_tokens"], opts["max_total_len"]) == (1, 256, 1024)
    model.transcribe(np.ones(100), want_timestamps=False)
    assert factory.call_count == 2 and factory.call_args.kwargs["hotwords"] == ""


def test_hotword_failure_is_not_silent():
    model = ae.SherpaEngine(object(), "qwen3", factory=Mock(side_effect=RuntimeError("failed")))
    old = model.recognizer
    with pytest.raises(RuntimeError, match="failed"):
        model._rebuild_for_hotwords("新词")
    assert model.hotwords == "" and model.recognizer is old


class FakeVad:
    """首个完整窗结束一段，其余只在 flush 后给出。"""
    def __init__(self):
        self.windows = []
        self.front = None

    def accept_waveform(self, x):
        self.windows.append(x)
        if len(self.windows) == 1:
            self.front = SimpleNamespace(start=0, samples=x)

    def empty(self):
        return self.front is None

    def pop(self):
        self.front = None

    def flush(self):
        if len(self.windows) > 1:
            self.front = SimpleNamespace(start=512, samples=np.concatenate(self.windows[1:]))


def test_long_recording_reuses_only_exact_match_and_keeps_final_tail(monkeypatch):
    monkeypatch.setattr(ae, "_direct_decode_limit", lambda engine: 0)
    model = ae.SherpaEngine(object(), "qwen3")
    model._new_vad = lambda timestamps: FakeVad()
    audio = np.arange(1600, dtype=np.float32)
    decoded = threading.Event()

    def decode(x, lang):
        decoded.set()
        return SimpleNamespace(text="前段<|endoftext|>多余内容" if x[0] == 0 else "尾段")

    model._decode_stream = Mock(side_effect=decode)
    cache = ae.QwenVoicePrefetch(model, "zh", [audio[:, None]])
    try:
        assert decoded.wait(3)
    finally:
        cache.join()
    assert cache.lookup(object(), "Chinese", 0, audio[:512]) is None
    assert cache.lookup(model.recognizer, "English", 0, audio[:512]) is None
    assert cache.lookup(model.recognizer, "Chinese", 0, audio[:512] + 1) is None
    assert cache.lookup(model.recognizer, "Chinese", 1, audio[:512]) is None
    result = model.transcribe(audio, language="zh", want_timestamps=False, prefetch=cache)
    assert model._decode_stream.call_count == 2 and cache.hits == 1
    assert result["text"] == "前段尾段"
    assert result["segments"][-1]["end"] == .1
    assert result == model.transcribe(audio, language="zh", want_timestamps=False)


def test_prefetch_failure_falls_back(monkeypatch):
    monkeypatch.setattr(ae, "_direct_decode_limit", lambda engine: 0)
    model = ae.SherpaEngine(object(), "qwen3")
    entered = threading.Event()

    def bad_vad(*args):
        entered.set()
        raise RuntimeError("test")

    model._new_vad = bad_vad
    audio = np.ones(512, np.float32)
    cache = ae.QwenVoicePrefetch(model, "zh", [audio[:, None]])
    try:
        assert entered.wait(3)
    finally:
        cache.join()
    model._new_vad = lambda timestamps: FakeVad()
    model._decode_stream = Mock(return_value=SimpleNamespace(text="正常"))
    result = model.transcribe(audio, language="zh", want_timestamps=False, prefetch=cache)
    assert result["text"] == "正常" and cache.hits == 0


def test_short_recording_no_vad_no_early_insert(monkeypatch):
    model = ae.SherpaEngine(object(), "qwen3")
    model._new_vad = Mock(side_effect=AssertionError("short"))
    model._decode_stream = Mock(return_value=SimpleNamespace(text="收到。"))
    app = vi.VoiceInput()
    app.model, app.stream, app.engine = model, object(), "qwen3"
    app.settings = dict(vi.DEFAULTS, keep_recordings=False, beep=False)
    app.loading = False
    app._insert = Mock()
    app.toggle_record()
    for _ in range(8):
        app._audio_callback(np.ones((1600, 1), np.float32), 1600, None, None)
    assert not app._insert.called and not app._reserve_reload()
    app.toggle_record()
    until = time.monotonic() + 3
    while app.busy and time.monotonic() < until:
        time.sleep(.005)
    app._insert.assert_called_once_with("收到。")
    model._new_vad.assert_not_called()
    assert not app.busy and not app.recording


def test_f9_does_not_repeat_or_register_twice(monkeypatch):
    import keyboard
    hook = Mock()
    monkeypatch.setattr(keyboard, "hook_key", hook)
    monkeypatch.setattr(vi, "save_settings", Mock())
    app = vi.VoiceInput()
    app.settings = dict(vi.DEFAULTS, hotkey_enabled=False)
    app.toggle_record = Mock()
    app._toggle_hotkey(Mock(), None)
    app._register_hotkey()
    hook.assert_called_once()
    for action in ("down", "down", "down", "up", "down", "up"):
        app._hotkey_event(SimpleNamespace(event_type=action))
    assert app.toggle_record.call_count == 2


def test_pause_compression_preserves_partial_frame():
    x = np.concatenate((np.zeros(16000), np.ones(405)))
    y = vi.compress_pauses(x)
    assert len(y) < len(x) and np.array_equal(y[-405:], x[-405:])


def test_qwen_clears_whisper_translate():
    from gui import App
    app = Mock(_engine_key="qwen3")
    App._apply_engine_capabilities(app)
    app.var_task.set.assert_called_once_with("transcribe")
    app.ent_prompt.config.assert_called_once_with(state="normal")


@pytest.mark.parametrize("status,header,body", [
    (200, "", b"whole file"), (206, "bytes 2-5/6", b"xxxx"), (206, "bytes 0-3/6", b"x")
])
def test_download_refuses_invalid_range(monkeypatch, tmp_path, status, header, body):
    response = io.BytesIO(body)
    response.status = status
    response.headers = {"Content-Range": header}
    monkeypatch.setattr(ae.urllib.request, "urlopen", lambda *a, **k: response)
    with pytest.raises(OSError):
        ae._fetch_range("https://example.invalid/", 0, 3, tmp_path / "part")


def test_http_decode_error_and_shared_audio(monkeypatch):
    import server
    model = Mock()
    pcm = np.zeros(512, dtype=np.float32)
    decode = Mock(return_value=pcm)
    attach = Mock(return_value=1)
    monkeypatch.setitem(server.state, "model", model)
    monkeypatch.setattr(ae, "_decode_audio", decode)
    monkeypatch.setattr(server.diarize_mod, "attach", attach)
    server._run_transcribe("sample", "zh", "transcribe", None, True)
    decode.assert_called_once_with("sample")
    assert model.transcribe.call_args.args[0] is pcm and attach.call_args.args[1] is pcm
    decode.side_effect = ae.AudioDecodeError("ffmpeg 解码失败")
    with pytest.raises(server.HTTPException) as err:
        server._run_transcribe("bad", "zh", "transcribe", None, True)
    assert err.value.status_code == 400
