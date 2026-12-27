"""隐藏 Tk / 本地替身。禁止触发真实下载、写偏好或向其他应用输入。"""
import json
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import gui
import batch_export


@pytest.fixture
def app(tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(dict(engine="whisper", model="medium", prompt="PrivateHint",
        formats=["txt", "srt"], outdir=str(tmp_path), custom=123)), encoding="utf-8")
    monkeypatch.setattr(gui, "SETTINGS_FILE", settings)
    monkeypatch.setattr(gui, "_missing", lambda _: [])
    monkeypatch.setattr(gui.asr_engine, "is_downloaded", lambda *a: True)
    monkeypatch.setattr(gui.asr_engine, "_decode_audio",
                        lambda *a, **kw: SimpleNamespace(size=16000))
    monkeypatch.setattr(gui.asr_engine, "load", lambda *a, **kw: Fake())
    for name in ("askyesno", "askokcancel", "showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(gui.messagebox, name, Mock(side_effect=AssertionError(name)))
    root = gui.tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    ui = gui.App(root)
    root.update()
    yield ui
    ui.cancel_event.set()
    if ui.worker:
        ui.worker.join(1)
    root.destroy()
    assert not errors


class Fake:
    provider = "cpu"
    engine = "whisper"

    def __init__(self):
        self.device_info = dict(requested="cuda", actual="cpu", stage="loaded",
                                reason="缺少 cuBLAS", reason_code="dll_missing", compute_type="int8")

    def transcribe(self, samples, progress_cb, **kw):
        progress_cb(0., 1.)
        self.device_info["stage"] = "verified"
        progress_cb(1., 1.)
        return dict(text="测试文本", language="zh", segments=[
            dict(start=0., end=1., text="测试文本")])


def pump(ui):
    deadline = time.monotonic() + 4
    while ui.worker:
        ui.root.update()
        assert time.monotonic() < deadline
        time.sleep(.01)


def test_speaker_detection_before_first_chunk_and_on_restart(app):
    app._add_paths(["test.wav"])
    app._batch = dict(app._current_settings(), diarize=True)
    app.files[0]["settings"] = app._batch.copy()
    app._message(("file_start", 0))
    app._live_progress()
    assert "等待音频解码" in app.lbl_split["text"]
    app._message(("duration", 0, 7399.))
    app._message(("split", 0, 0, 0))
    app._live_progress()
    assert "检测语音区间" in app.lbl_split["text"]
    app._message(("split", 0, 1, 4))
    app._live_progress()
    assert "25%" in app.lbl_split["text"]
    app._message(("file_start", 0))
    assert app.files[0]["split_began"] is None


def test_cpu_batch_uses_isolated_speaker_detection(app, monkeypatch):
    import batch_worker
    import numpy as np

    pcm = np.zeros(16000, dtype=np.float32)
    monkeypatch.setattr(gui.asr_engine, "_decode_audio", lambda *a, **kw: pcm)
    split = Mock(return_value=[dict(start=0., end=1., speaker=0)])
    monkeypatch.setattr(batch_worker, "run_isolated", split)
    monkeypatch.setattr(gui.diarize, "downloaded", lambda: True)
    monkeypatch.setattr(gui.diarize, "ensure_models", lambda *a: None)
    app.var_diarize.set(True)
    app._add_paths(["clip.wav"])
    app._start()
    pump(app)
    split.assert_called_once()
    assert split.call_args.args[0] is pcm
    assert split.call_args.args[-1] is app.cancel_event
    assert app.files[0]["status"] == gui.ST_DONE


def test_settings_lock_progress_and_reuse(app, tmp_path):
    assert app.model is None
    app._add_paths(["abc/my.wav", "abc/my.wav", "other/my.wav"])
    assert app.model is None
    app._start()
    for w in (app.ent_prompt, app.chk_diarize, app.cmb_engine,
              app.ent_outdir, app.spn_submax, app.btn_preset, app.rbtn_translate):
        assert w.instate(["disabled"])
    app._add_paths(["x.wav"])
    app._remove_selected()
    app._clear_list()
    app.var_outdir.set("fake_destination")
    pump(app)
    assert len(app.files) == 2
    assert app.files[0]["status"] == gui.ST_DONE
    assert app.files[1]["status"] == gui.ST_DONE
    assert app.files[1]["preview"]["text"] == "测试文本"
    assert app.progress["value"] == app.progress["maximum"] == 2
    assert "CPU" in app.lbl_warning["text"] and "回退" in app.lbl_status["text"]
    assert "验证" in app.lbl_device["text"]
    assert len(list(tmp_path.glob("*.txt"))) == 2
    assert app.ent_prompt.instate(["!disabled"])
    saved = json.loads(gui.SETTINGS_FILE.read_text(encoding="utf-8"))
    assert saved["custom"] == 123
    assert saved["outdir"] == str(tmp_path)
    diagnostics = app._diagnostic_text()
    assert "cuBLAS" in diagnostics
    assert not any(value in diagnostics for value in ("PrivateHint", str(tmp_path), "my.wav", "测试文本"))


def test_try_clip_preserves_original_and_prefs(app, tmp_path):
    app._add_paths(["one.wav"])
    app._start()
    pump(app)
    original = app.files[0]["outputs"].copy()
    app._rerun(clip=True, blank=True)
    pump(app)
    assert len(app.files) == 2
    assert app.files[0]["outputs"] == original
    assert app.files[1]["settings"]["clip_seconds"] == 30
    assert not app.files[1]["settings"]["prompt"]
    assert app.files[1]["previous"]["prompt"] == "PrivateHint"
    assert app.var_prompt.get() == "PrivateHint"
    assert "PrivateHint" in gui.SETTINGS_FILE.read_text(encoding="utf-8")
    assert "试跑" in app.files[1]["outputs"][0]


def test_partial_retry_no_inference(app, monkeypatch, tmp_path):
    old_write = batch_export._write

    def fail(fmt, *args):
        if fmt == "srt":
            raise PermissionError
        old_write(fmt, *args)

    monkeypatch.setattr(batch_export, "_write", fail)
    app._add_paths(["first.wav", "next.wav"])
    app._start()
    pump(app)
    assert app._held() == 0
    assert app.files[0]["status"] == gui.ST_FAILED
    assert app.files[1]["status"] == gui.ST_PENDING
    assert app.btn_start.instate(["disabled"])
    monkeypatch.setattr(gui.messagebox, "askyesno", Mock(return_value=False))
    app._remove_selected()
    app._clear_list()
    assert not app._on_close()
    assert app._held() == 0
    monkeypatch.setattr(batch_export, "_write", old_write)
    app.model.transcribe = Mock(side_effect=AssertionError())
    app._recover(tmp_path / "new")
    pump(app)
    assert not app.model.transcribe.called
    assert app._held() is None
    assert app.files[0]["status"] == gui.ST_DONE
    assert [Path(p).parent for p in app.files[0]["outputs"]] == [tmp_path, tmp_path / "new"]


@pytest.mark.parametrize("abort", (False, True))
def test_stop_boundary(app, monkeypatch, abort):
    release = threading.Event()
    started = threading.Event()

    class Slow(Fake):
        def transcribe(self, samples, **kw):
            started.set()
            assert release.wait(2)
            return super().transcribe(samples, **kw)

    monkeypatch.setattr(gui.asr_engine, "load", lambda *a, **kw: Slow())
    app._add_paths(["first.wav", "next.wav"])
    app._start()
    assert started.wait(2)
    (app._cancel if abort else app._stop)()
    release.set()
    pump(app)
    assert app.files[0]["status"] == (gui.ST_CANCELLED if abort else gui.ST_DONE)
    assert app.files[1]["status"] == gui.ST_PENDING
    assert all(row["status"] != gui.ST_FAILED for row in app.files)
    app._start()
    pump(app)
    assert all(row["status"] == gui.ST_DONE for row in app.files)


def test_qwen_preference_and_presets(app):
    app.var_engine.set(gui.asr_engine.engine_label("qwen3"))
    app._on_engine_changed()
    assert "CPU" in app.lbl_device["text"]
    assert not app.lbl_warning["text"]
    assert app.var_device.get() == "cuda"
    app.cmb_speakers.set("3 人")
    app._preset("单人课程")
    assert app._current_settings()["formats"] == ["txt"]
    assert not app.var_diarize.get()
    app._preset("多人访谈")
    assert app.cmb_speakers.instate(["!disabled"])
    assert app._current_settings()["diarize_speakers"] == 3
    app._preset("视频字幕")
    assert app._current_settings()["formats"] == ["srt"]
    assert app.sub_panel.winfo_manager() and not app.pr_panel.winfo_manager()
    app.var_fmt["prxml"].set(True)
    assert app.pr_panel.winfo_manager()


def test_no_download_without_confirmation(app, monkeypatch):
    monkeypatch.setattr(gui, "_missing", lambda _: ["识别模型"])
    monkeypatch.setattr(gui.messagebox, "askyesno", Mock(return_value=False))
    app._add_paths(["first.wav"])
    app._start()
    assert app.worker is app.model is None
    assert app.files[0]["status"] == gui.ST_PENDING



def test_strict_gpu_pauses_without_fallback_claim(app):
    app.var_strict.set(True)
    app._add_paths(["strict.wav"])
    app._start()
    pump(app)
    assert app.model is None
    assert app.lbl_warning["text"].count("模型加载失败") == 1
    assert "GPU" in app.lbl_device["text"] and "暂停" in app.lbl_device["text"]
    assert "CPU" not in app.lbl_status["text"] + app.lbl_warning["text"] + app.lbl_device["text"]
    assert app.files[0]["status"] == gui.ST_PENDING
    assert not app.files[0]["outputs"]
    app.var_strict.set(False)
    app._start()
    pump(app)
    assert app.files[0]["status"] == gui.ST_DONE
    assert "CPU" in app.lbl_warning["text"]


def test_progress_after_stopped_preserves_previous_batch(app):
    app._add_paths(["first.wav"])
    app._start()
    pump(app)
    summary = app.lbl_status["text"]
    warning = app.lbl_warning["text"]
    app._add_paths(["second.wav"])
    app._clear_list()
    assert app.lbl_status["text"] == summary and warning == app.lbl_warning["text"]
    assert app.progress["value"] == app.progress["maximum"] == 1
