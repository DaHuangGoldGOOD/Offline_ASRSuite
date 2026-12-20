"""2.0 跨模块回归。只用临时配置、合成帧、隐藏 Tk 窗口与模拟设备。"""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import asr_engine as ae

ROOT = Path(__file__).resolve().parent
SECRET = "qa_勿导出_725"


@pytest.fixture(autouse=True)
def local_tk(monkeypatch):
    for var, folder in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
        location = ROOT / "build" / "pyi-tcl" / folder
        if var not in os.environ and location.is_dir():
            monkeypatch.setenv(var, str(location))


@pytest.fixture
def voice(tmp_path, monkeypatch):
    """不调用 run，只触发受测动作。所有能对系统产生输入的边界都使用替身。"""
    import voice_input as vi
    import keyboard

    for module, name in ((vi.sd, "InputStream"), (vi, "_save_recording"),
                         (keyboard, "hook_key"), (keyboard, "send"),
                         (ae, "ensure_downloaded"), (ae, "_download_file")):
        monkeypatch.setattr(module, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(vi, "SETTINGS_FILE", tmp_path / "voice_input_settings.json")
    monkeypatch.setattr(vi, "foreground_window", lambda: 101)
    monkeypatch.setattr(vi, "foreground_class", lambda: "TkTopLevel")
    monkeypatch.setattr(vi, "clipboard_sequence", lambda: 0)
    monkeypatch.setattr(vi.pyperclip, "copy", Mock())
    monkeypatch.setattr(vi.pyperclip, "paste", Mock(return_value=""))
    data = dict(engine="whisper", voice_model="medium", device="cuda", language="zh",
                prompt=SECRET, beep=False, hotkey="f9", keep_recordings=False,
                compress_pauses=False, silence=2.5, max_seconds=60, qwen_prefetch=False)
    vi.SETTINGS_FILE.write_text(json.dumps(data), encoding="utf-8")
    app = vi.VoiceInput()
    app._pynput = Mock()
    app.stream = Mock(active=True)
    yield app
    app._shutdown()
    vi._save_recording.assert_not_called()
    ae.ensure_downloaded.assert_not_called()
    ae._download_file.assert_not_called()
    keyboard.send.assert_not_called()


@pytest.fixture
def whisper_backend(tmp_path, monkeypatch):
    """保留真实 load、WhisperEngine 与故障分类，只在本机依赖边界处模拟。"""
    monkeypatch.setattr(ae, "ROOT", tmp_path)
    monkeypatch.setattr(ae, "WHISPER_RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(ae, "missing_components", lambda *a: [])
    monkeypatch.setattr(ae, "whisper_backend_available", lambda: True)
    monkeypatch.setattr(ae, "_add_nvidia_dll_dirs", lambda: None)
    monkeypatch.setattr(ae, "_nvidia_dll_handles", {})
    monkeypatch.setattr(ae.shutil, "which", lambda *a: None)
    monkeypatch.setattr(ctypes, "WinDLL", Mock())
    backend = SimpleNamespace(query=Mock(return_value={"int8_float16"}), build=Mock())
    monkeypatch.setitem(sys.modules, "ctranslate2",
                        SimpleNamespace(get_supported_compute_types=backend.query))
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        SimpleNamespace(WhisperModel=backend.build))
    return backend


def frame():
    return np.full((8000, 1), .1, dtype=np.float32)


@pytest.mark.parametrize("code, hint", [
    ("dll_missing", "cublas64_12.dll"), ("gpu_driver", "驱动"), ("gpu_oom", "显存不足")])
def test_real_fallback_survives_copy_and_idle(voice, whisper_backend, code, hint, capsys):
    import voice_input as vi
    app, backend = voice, whisper_backend
    app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
    if code == "dll_missing":
        ctypes.WinDLL.side_effect = OSError(SECRET)
    elif code == "gpu_driver":
        backend.query.side_effect = RuntimeError("no CUDA device " + SECRET)
    else:
        backend.build.side_effect = [RuntimeError("out of memory " + SECRET),
                                     backend.build.return_value]
    app._load_model()
    assert app.can_start() and app.device_info["reason_code"] == code
    assert app.settings["device"] == "cuda" and app.device_info["actual"] == "cpu"
    backend.build.return_value.transcribe.return_value = (
        iter([SimpleNamespace(start=0., end=.5, text=SECRET)]), None)
    app._target_hwnd = 202  # 模拟口述后切换窗口
    app._finish([frame()], None, "manual", time.perf_counter())
    app._push_state("idle")
    app._poll_ui()
    assert app.device_info["stage"] == "verified"
    assert app.can_start() and app.last_result.status == "copied"
    vi.pyperclip.copy.assert_called_once_with(SECRET)
    assert "回退" in app.fw.device_label.cget("text")
    assert "仅复制" in app.fw.detail.cget("text")
    settings = app._show_settings(hidden=True)
    diag = settings.preview.get("1.0", "end")
    assert hint in diag and "仅复制" in diag
    assert SECRET not in (diag + capsys.readouterr().out)


def test_gpu_late_oom_never_inserts_partial_text(voice, whisper_backend):
    import voice_input as vi
    app = voice
    app._load_model()

    def fault():
        yield SimpleNamespace(start=0, end=.25, text=SECRET)
        raise RuntimeError("CUDA out of memory " + SECRET)

    whisper_backend.build.return_value.transcribe.return_value = (fault(), None)
    app._finish([frame()], None, "manual", time.perf_counter())
    diag = app.diagnostics()
    assert "显存不足" in diag and "识别中断" in diag and SECRET not in diag
    assert "回退" not in diag and app.device_info["stage"] != "verified"
    assert app.last_result is None and app.device_info["actual"] == "cuda"
    whisper_backend.build.assert_called_once()
    vi.pyperclip.copy.assert_not_called()


def test_three_faults_recover_independently(voice, monkeypatch, tmp_path):
    import voice_input as vi
    import keyboard
    app = voice
    monkeypatch.setattr(ae, "MODEL_DIR", tmp_path / "empty")
    vi.sd.InputStream.side_effect = OSError(SECRET)
    keyboard.hook_key.side_effect = OSError(SECRET)
    app._load_model()
    app.reconnect_mic()
    app._register_hotkey()
    app.toggle_record()
    assert app.model_error and app.mic_error and app.hotkey_error
    assert "模型" in app.status_text and app.state() == "model_error"
    assert SECRET not in app.diagnostics()
    keyboard.hook_key.side_effect = None
    assert app._register_hotkey() and not app.hotkey_error
    assert app.mic_error and app.model_error
    vi.sd.InputStream.side_effect = None
    app.reconnect_mic()
    assert app.model_error and not app.mic_error
    assert app.state() == "model_error" and not app.can_start()
    monkeypatch.setattr(ae, "load", Mock(return_value=SimpleNamespace(provider="cpu")))
    app._load_model()
    assert app.can_start() and not app.model_error


@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
def test_voice_small_screen_recovery_and_save(voice, monkeypatch, scale):
    import voice_input as vi
    make_tk = tk.Tk

    def scaled():
        root = make_tk()
        root.withdraw()
        root.tk.call("tk", "scaling", 96 * scale / 72)
        return root

    monkeypatch.setattr(tk, "Tk", scaled)
    monkeypatch.setattr(tk.Misc, "winfo_screenwidth", lambda _: 1024)
    monkeypatch.setattr(tk.Misc, "winfo_screenheight", lambda _: 768)
    monkeypatch.setattr(ae, "missing_components", lambda *a: ["识别模型", "运行库"])
    app = voice
    app.settings.update(fx=3000, fy=-999, microphone=SECRET * 8)
    app.fw = vi.floating_bar.FloatingBar(app, hidden=True)
    app.loading = False
    app.model_error = "缺少模型，请检查本地模型后重试"
    app._missing = True
    app.fw.refresh(time.monotonic())
    for _ in range(2):
        d = app._show_settings(hidden=True)
        d.window.update_idletasks()
        width, height = d.window.minsize()
        assert d.window.winfo_reqwidth() <= width <= 1024
        assert d.window.winfo_reqheight() <= height <= 768
        assert d.tabs.select() == str(d.diag_tab)
        assert d.load.instate(["!disabled"]) and d.mic.instate(["!disabled"])
        assert d.load.winfo_reqwidth() + d.mic.winfo_reqwidth() + d.key.winfo_reqwidth() < width
        assert SECRET not in d.preview.get("1.0", "end")
        d.save()
        d.close()
        assert not d.window.winfo_exists()
    saved = vi.load_settings()
    assert saved["prompt"] == SECRET and saved["microphone"] == SECRET * 8
    assert saved["device"] == "cuda" and saved["voice_model"] == "medium"


@pytest.mark.parametrize("module, blocked", [
    ("voice_input", "gui batch_worker batch_export diarize pr_xml voice_settings"),
    ("gui", "voice_input voice_settings floating_bar sounddevice pystray keyboard")])
def test_independent_entry_imports(tmp_path, module, blocked):
    """干净的 Python 子进程避免 pytest 的模块缓存掩盖交叉导入。"""
    code = """
import importlib, sys
from pathlib import Path
entry = importlib.import_module(sys.argv[1])
entry.SETTINGS_FILE = Path(sys.argv[2]) / entry.SETTINGS_FILE.name
entry.load_settings()
forbidden = set(sys.argv[3].split()) | {'faster_whisper', 'ctranslate2', 'sherpa_onnx'}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", code, module, str(tmp_path), blocked],
                   cwd=ROOT, timeout=25, check=True)


def test_private_build_never_passes_release_gate(tmp_path, monkeypatch):
    import qa_release as q
    folder = tmp_path / "package"
    (folder / "_internal").mkdir(parents=True)
    approved = {}
    for path in (*q.EXES, "LICENSE", "_internal/base_library.zip"):
        (folder / path).write_bytes(b"QA")
        approved[path] = q.digest(folder / path)
    monkeypatch.setattr(q, "archive_names", lambda path: {"entry"})
    assert not q.audit(folder, approved)
    monkeypatch.setattr(q, "archive_names", lambda path: {"rec_keep"})
    assert q.audit(folder, approved)["冻结包内含私有模块或需另审的资源"] == 2
    monkeypatch.setattr(q, "archive_names", lambda path: {"entry"})
    for name in ("gui.log", "voice_input_settings.json", "回滚日用包.cmd",
                 "_internal/cublas64_12.dll", "_internal/原始.wav"):
        (folder / name).touch()
    (folder / "models").mkdir()
    (folder / "_internal" / "extra.bin").touch()
    (folder / "VoiceInput.exe").write_bytes(b"other")
    (folder / "LICENSE").unlink()
    result = q.audit(folder, approved)
    assert result["私有文件或需另审的组件"] == 6
    assert result["清单外文件"] == result["内容与审核版本不符"] == result["缺少清单文件或必要文件"] == 1


def test_public_gate_understands_pyz_names(monkeypatch):
    import qa_release as q
    modules = {"asyncio.log", "requests.models", "torch.backends.cudnn", "numba.core.runtime"}
    reader = Mock()
    reader.toc = {"entry", "PYZ.pyz"}
    reader.open_embedded_archive.return_value.toc = modules
    monkeypatch.setitem(sys.modules, "PyInstaller.archive.readers",
                        SimpleNamespace(CArchiveReader=lambda _: reader))
    assert not any(q.sensitive(name) for name in q.archive_names("unused"))
    modules.add("rec_keep")
    assert any(q.sensitive(name) for name in q.archive_names("unused"))
    assert not q.sensitive("_internal/requests/models/__init__.py")
    assert q.sensitive("_internal/ctranslate2/cudnn64_9.dll")
    assert q.sensitive("_internal/REC_KEEP.pyc")


@pytest.fixture
def batch_setup(tmp_path, monkeypatch):
    import gui
    import diarize
    from tkinter import messagebox, filedialog

    monkeypatch.setattr(gui, "SETTINGS_FILE", tmp_path / "gui_settings.json")
    monkeypatch.setattr(messagebox, "_show", lambda *a, **kw: "no")
    monkeypatch.setattr(filedialog, "askdirectory", lambda *a, **kw: "")
    monkeypatch.setattr(ae, "missing_components", lambda *a: [])
    monkeypatch.setattr(ae, "is_downloaded", lambda *a: True)
    monkeypatch.setattr(ae, "ensure_downloaded", Mock(side_effect=AssertionError("download")))
    monkeypatch.setattr(ae, "load", Mock(side_effect=AssertionError("load")))
    monkeypatch.setattr(ae, "_decode_audio", Mock(return_value=frame().reshape(-1)))
    monkeypatch.setattr(diarize, "downloaded", lambda: True)
    monkeypatch.setattr(diarize, "ensure_models", Mock(side_effect=AssertionError("diarize")))
    monkeypatch.setattr(diarize, "run", Mock(side_effect=AssertionError("diarize")))
    legacy = dict(engine="whisper", model="medium", language="", task="transcribe",
                  formats=["txt"], prompt=SECRET, outdir=str(tmp_path / SECRET),
                  diarize=False, diarize_speakers=0, prfontsize=72, prstroke=5,
                  prwidth=1920, prheight=1080, prfps=25, prfont="Microsoft YaHei",
                  sub_max=16)
    gui.SETTINGS_FILE.write_text(json.dumps(legacy), encoding="utf-8")
    ui = tk.Tk()
    ui.withdraw()
    tk_errors = []
    ui.report_callback_exception = lambda typ, exc, trace: tk_errors.append(exc)
    try:
        yield ui, legacy
    finally:
        ui.update_idletasks()
        for job in ui.tk.call("after", "info"):
            ui.after_cancel(job)
        ui.destroy()
    ae.ensure_downloaded.assert_not_called()
    diarize.ensure_models.assert_not_called()
    diarize.run.assert_not_called()
    assert not tk_errors


def test_legacy_settings_are_independent(batch_setup, tmp_path, monkeypatch):
    import gui
    import voice_input as vi
    ui, legacy = batch_setup
    assert gui.SETTINGS_FILE.name != vi.SETTINGS_FILE.name
    monkeypatch.setattr(vi, "SETTINGS_FILE", tmp_path / vi.SETTINGS_FILE.name)
    prefs = dict(engine="qwen3", voice_model="0.6B", language="zh",
                 hotkey="f9", device="cuda", silence=2.5, fx=234, fy=567,
                 insert_mode="paste", keep_recordings=False, prompt="原始热词")
    vi.SETTINGS_FILE.write_text(json.dumps(prefs), encoding="utf-8-sig")
    before = vi.SETTINGS_FILE.read_bytes()
    app = gui.App(ui)
    cfg = app._current_settings()
    assert all(cfg[k] == v for k, v in legacy.items())
    app.var_prompt.set("批量新提示词")
    app._save_settings(app._current_settings())
    assert gui.load_settings()["prompt"] == "批量新提示词"
    assert vi.SETTINGS_FILE.read_bytes() == before
    batch_saved = gui.SETTINGS_FILE.read_bytes()
    voice = vi.VoiceInput()
    assert all(voice.settings[k] == v for k, v in prefs.items())
    voice.save_position(345, 678)
    voice._shutdown()
    assert vi.load_settings()["fx"] == 345
    assert gui.SETTINGS_FILE.read_bytes() == batch_saved
    ae.load.assert_not_called()


def _pump(ui, predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ui.update()
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("等待后台事件超时")


def _enough_space(widget):
    assert widget.winfo_manager(), repr(widget)
    assert widget.winfo_width() >= widget.winfo_reqwidth() - 1, repr(widget)
    assert widget.winfo_height() >= widget.winfo_reqheight() - 1, repr(widget)


def test_corrupted_fields_do_not_disable_batch_app(batch_setup):
    import gui
    ui, legacy = batch_setup
    values = dict(legacy, engine=[], diarize=None, strict_gpu="bad")
    gui.SETTINGS_FILE.write_text(json.dumps(values), encoding="utf-8-sig")
    app = gui.App(ui)
    cfg = app._current_settings()
    assert cfg["engine"] in ae.ENGINES
    assert not cfg["diarize"] and not cfg["strict_gpu"]
    assert cfg["prompt"] == SECRET and cfg["outdir"] == legacy["outdir"]


def test_strict_gpu_then_cpu_retry_preserves_error_details(batch_setup, tmp_path, capsys):
    import gui
    ui, _ = batch_setup
    app = gui.App(ui)
    app.var_strict.set(True)
    app._add_paths([str(tmp_path / (SECRET + ".wav"))])
    info = dict(requested="cuda", actual="cpu", stage="loaded",
                reason="缺少 cublas64_12.dll", reason_code="dll_missing", compute_type="int8")
    transcript = dict(text=SECRET, segments=[dict(start=0, end=.5, text=SECRET)])
    backend = Mock(return_value=transcript)
    ae.load.side_effect = None
    ae.load.return_value = SimpleNamespace(provider="cpu", device_info=info, transcribe=backend)
    app._start()
    _pump(ui, lambda: app.worker is None)
    assert app.files[0]["status"] == gui.ST_PENDING
    assert "回退" not in app.lbl_device.cget("text") and "GPU" in app.lbl_device.cget("text")
    assert "cublas64_12.dll" in app._diagnostic_text()
    assert SECRET not in app._diagnostic_text()
    assert app.model is None
    backend.assert_not_called()
    ae._decode_audio.assert_not_called()
    app.var_strict.set(False)
    info["stage"] = "verified"
    app._start()
    _pump(ui, lambda: app.worker is None)
    assert ae.load.call_count == 2
    assert app.files[0]["status"] == gui.ST_DONE
    assert "回退" in app.lbl_device.cget("text") and "CPU" in app.lbl_warning.cget("text")
    assert "cublas64_12.dll" in app._diagnostic_text()
    assert SECRET not in app._diagnostic_text() + capsys.readouterr().out


def test_gui_failed_write_prevents_accidental_loss(batch_setup, tmp_path, monkeypatch):
    import gui
    import batch_export
    ui, legacy = batch_setup
    app = gui.App(ui)
    app.var_fmt["srt"].set(True)
    app._add_paths([str(tmp_path / "one.wav"), str(tmp_path / "two.wav")])
    info = dict(requested="cuda", actual="cuda", stage="verified",
                reason="", reason_code="", compute_type="int8_float16")
    transcript = dict(text=SECRET, segments=[dict(start=0, end=.5, text=SECRET)])
    backend = Mock(return_value=transcript)
    ae.load.side_effect = None
    ae.load.return_value = SimpleNamespace(provider="cuda", device_info=info, transcribe=backend)
    original = batch_export.writers.write

    def reject_srt(fmt, *args):
        if fmt == "srt":
            raise PermissionError(SECRET)
        original(fmt, *args)

    monkeypatch.setattr(batch_export.writers, "write", reject_srt)
    app._start()
    _pump(ui, lambda: app.worker is None)
    row = app.files[0]
    assert row["status"] == gui.ST_FAILED and row["recovery"] is not None
    assert app.files[1]["status"] == gui.ST_PENDING
    assert SECRET not in app._diagnostic_text()
    txt, = map(Path, row["outputs"])
    assert txt.parent == Path(legacy["outdir"]) and SECRET in txt.read_text(encoding="utf-8")
    ask = Mock(return_value=False)
    monkeypatch.setattr(gui.messagebox, "askyesno", ask)
    app._clear_list()
    assert not app._on_close()
    assert ask.call_count == 2 and len(app.files) == 2
    assert app.btn_start.instate(["disabled"]) and app.btn_recover.instate(["!disabled"])
    monkeypatch.setattr(batch_export.writers, "write", original)
    elsewhere = tmp_path / "new-location"
    app._recover(str(elsewhere))
    _pump(ui, lambda: app.worker is None)
    assert row["status"] == gui.ST_DONE and row["recovery"] is None
    assert set(map(Path, row["outputs"])) == {txt, elsewhere / "one.srt"}
    assert app.var_outdir.get() == legacy["outdir"] and app.files[1]["status"] == gui.ST_PENDING
    backend.assert_called_once()
    app._start()
    _pump(ui, lambda: app.worker is None)
    assert all(f["status"] == gui.ST_DONE for f in app.files)
    assert backend.call_count == 2


def test_30s_trial_keeps_preferences_and_original_outputs(batch_setup, tmp_path):
    import gui
    ui, legacy = batch_setup
    app = gui.App(ui)
    folder = tmp_path / "包含 空格"
    folder.mkdir()
    path = folder / "首场会议.wav"
    path.touch()
    (folder / "附记.txt").touch()
    app._on_drop(SimpleNamespace(data=f"{{{folder}}} {{{path}}}"))
    assert len(app.files) == 1

    def result(audio, **kwargs):
        text = kwargs["initial_prompt"] or "清空后的试跑"
        return dict(text=text, segments=[dict(start=0, end=.5, text=text)])

    backend = Mock(side_effect=result)
    ae.load.side_effect = None
    ae.load.return_value = SimpleNamespace(provider="cpu", transcribe=backend)
    app._start()
    _pump(ui, lambda: app.worker is None)
    old = app.files[0]
    original = Path(old["outputs"][0])
    app.var_prompt.set("下一批的提示词")
    app.var_outdir.set(str(tmp_path / "下一批"))
    app._rerun(clip=True, blank=True)
    _pump(ui, lambda: app.worker is None)
    assert ae._decode_audio.call_args.kwargs["limit_seconds"] == 30
    assert len(app.files) == 2 and app.files[0] is old
    trial = app.files[1]
    trial_path = Path(trial["outputs"][0])
    assert trial["previous"]["prompt"] == old["settings"]["prompt"] == SECRET
    assert trial["settings"]["prompt"] == ""
    assert original.parent == trial_path.parent == Path(legacy["outdir"])
    assert SECRET in original.read_text(encoding="utf-8")
    assert "清空后的试跑" in trial_path.read_text(encoding="utf-8")
    assert gui.load_settings()["prompt"] == app.var_prompt.get() == "下一批的提示词"
    assert gui.load_settings()["outdir"] == str(tmp_path / "下一批")
    assert app._selected == 1
    assert "清空后的试跑" in app.views["text"].get("1.0", "end")
    assert "00:00:00" in app.views["timestamps"].get("1.0", "end")
    assert SECRET not in app._diagnostic_text()


@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
def test_batch_small_window_interactive(batch_setup, tmp_path, scale):
    """根窗口保持隐藏。子容器用真实的几何管理器，直接验证控件最终尺寸。"""
    import gui
    ui, legacy = batch_setup
    ui.tk.call("tk", "scaling", scale * 96 / 72)
    app = gui.App(ui)
    shell = app.workspace.master
    shell.pack_forget()
    width, height = ui.minsize()
    shell.place(width=width, height=height)
    ui.update_idletasks()
    assert not ui.winfo_ismapped()
    files = [tmp_path / f"{n}_{'长文件名' * 16}.wav" for n in range(2)]
    for path in files:
        path.touch()
    app._add_paths([str(p) for p in files])
    ui.update_idletasks()
    assert len(app.files) == 2 and app.model is None
    ae.load.assert_not_called()
    ae._decode_audio.assert_not_called()
    _enough_space(app.btn_start)
    holding, release = threading.Event(), threading.Event()
    # 只模拟三小时音频的长度和进度，不分配三小时的 PCM，也不交给真实推理后端。
    seconds = 3 * 3600
    ae._decode_audio.return_value = np.broadcast_to(np.float32(.01), (16000 * seconds,))

    def decode(samples, **kw):
        assert kw["initial_prompt"] == SECRET
        assert samples.size == seconds * 16000
        kw["progress_cb"](seconds / 2, seconds)
        holding.set()
        assert release.wait(6)
        kw["progress_cb"](seconds, seconds)
        return dict(text=SECRET, segments=[dict(start=0, end=.5, text=SECRET)])

    info = dict(requested="cuda", actual="cpu", stage="verified",
                reason="测试缺少 cublas64_12.dll", reason_code="dll_missing",
                compute_type="int8")
    ae.load.side_effect = None
    ae.load.return_value = SimpleNamespace(engine="whisper", provider="cpu",
                                          device_info=info, transcribe=decode)
    app._start()
    try:
        _pump(ui, lambda: holding.is_set() and app.files[0]["status"] == gui.ST_RUNNING)
        for widget in (app.ent_prompt, app.chk_diarize, app.cmb_engine, app.ent_outdir):
            assert widget.instate(["disabled"])
        for widget in (app.btn_stop, app.btn_cancel, app.lbl_batch, app.tree,
                       app.lbl_asr, app.lbl_split, app.lbl_elapsed):
            _enough_space(widget)
        assert app.lbl_warning.cget("text") and app.lbl_warning.winfo_width() > 100
        assert "CPU" in app.lbl_device.cget("text")
        assert "50%" in app.lbl_asr.cget("text")
        assert "3:00:00" in app.lbl_asr.cget("text")
        assert app.scroll.winfo_manager()
        assert app.queue_pane.grid_info()["row"] != app.detail_pane.grid_info()["row"]
        app.canvas.yview_moveto(1.)
        ui.update_idletasks()
        assert app.canvas.yview()[1] == 1.
        shell.place_configure(width=round(1160 * scale), height=round(790 * scale))
        ui.update_idletasks()
        assert app.queue_pane.grid_info()["row"] == app.detail_pane.grid_info()["row"]
        assert not app.scroll.winfo_manager()
        shell.place_configure(width=width, height=height)
        ui.update_idletasks()
        _enough_space(app.btn_cancel)
        assert app.scroll.winfo_manager()
    finally:
        release.set()
        _pump(ui, lambda: app.worker is None)
    assert float(app.progress["maximum"]) == float(app.progress["value"]) == 2
    assert all(f["status"] == gui.ST_DONE and len(f["outputs"]) == 1 for f in app.files)
    assert app.lbl_warning.cget("text") and "CPU" in app.lbl_device.cget("text")
    assert ae.load.call_count == 1
    _enough_space(app.btn_start)
