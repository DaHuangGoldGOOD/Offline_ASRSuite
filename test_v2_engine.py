"""2.0 引擎回归。仅用临时目录、合成音频、替身模型及本地文件。"""
import ctypes
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import asr_engine as ae
import diarize


def _segment(end):
    return SimpleNamespace(start=0., end=end, text="测试")


@pytest.fixture
def fake_gpu(tmp_path, monkeypatch):
    probe = Mock(return_value={"int8_float16"})
    constructor = Mock()
    dll = Mock()
    monkeypatch.setattr(ae, "ROOT", tmp_path)
    monkeypatch.setattr(ae, "WHISPER_RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(ae, "_nvidia_dll_handles", {})
    monkeypatch.setattr(ae, "ensure_downloaded", Mock())
    monkeypatch.setattr(ae, "_add_nvidia_dll_dirs", Mock())
    monkeypatch.setattr(ae.shutil, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "ctranslate2",
                        SimpleNamespace(get_supported_compute_types=probe))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=constructor))
    monkeypatch.setattr(ctypes, "WinDLL", dll, raising=False)
    return SimpleNamespace(probe=probe, constructor=constructor, dll=dll)


def test_whisper_cpu_never_probes_gpu(fake_gpu):
    model = ae.load("whisper", "medium")
    assert model.device_info == dict(requested="cpu", actual="cpu", stage="loaded",
                                     reason_code="", reason="", compute_type="int8")
    fake_gpu.probe.assert_not_called()
    fake_gpu.dll.assert_not_called()


def test_gpu_verified_after_complete_iterator_only(fake_gpu, monkeypatch):
    model = ae.load("whisper", "medium", device="cuda")
    assert model.compute_type == "int8_float16" and model.provider == "cuda"
    assert [c.args[0] for c in fake_gpu.dll.call_args_list] == list(ae._WHISPER_DLLS)
    before = model.device_info
    assert before["stage"] == "loaded" and not before["reason"]
    before["actual"] = "cpu"
    reports = []
    monkeypatch.setattr(ae, "time", SimpleNamespace(monotonic=lambda: 42.))
    model.model.transcribe.return_value = (map(_segment, [-1, .5, .2, .9, 1., 1.3]), None)
    result = model.transcribe(np.ones(16000), progress_cb=lambda *v: reports.append(v))
    assert reports == [(0., 1.), (.5, 1.), (1., 1.)]
    assert len(result["segments"]) == 6  # 进度限频不丢段
    assert model.device_info["stage"] == "verified" and model.device_info["actual"] == "cuda"
    assert before["stage"] == "loaded"


@pytest.mark.parametrize("exists, code", [(False, "dll_missing"), (True, "dll_dependency")])
def test_dll_missing_and_dependency_differ(fake_gpu, tmp_path, exists, code):
    class PyInstallerImportError(OSError):
        pass

    if exists:
        (tmp_path / "whisper-cuda").mkdir()
        (tmp_path / "whisper-cuda" / "cublas64_12.dll").touch()
    fake_gpu.dll.side_effect = PyInstallerImportError("private-user-path")
    model = ae.load("whisper", "medium", "cuda")
    info = model.device_info
    assert info["requested"] == "cuda" and info["actual"] == "cpu"
    assert info["reason_code"] == code and "cublas64_12.dll" in info["reason"]
    assert "private" not in info["reason"]
    model.model.transcribe.return_value = (iter([]), None)
    model.transcribe(np.ones(160))
    assert model.device_info["stage"] == "verified" and model.device_info["reason"] == info["reason"]


def test_no_driver_falls_back_with_reason(fake_gpu):
    fake_gpu.probe.side_effect = RuntimeError("CUDA driver version is insufficient")
    model = ae.load("whisper", "medium", "cuda")
    assert model.provider == "cpu" and model.device_info["reason_code"] == "gpu_driver"
    fake_gpu.dll.assert_not_called()


def test_gpu_oom_load_falls_back_only_after_cpu_success(fake_gpu):
    fake_gpu.constructor.side_effect = [RuntimeError("CUDA out of memory"), object()]
    model = ae.load("whisper", "medium", "cuda")
    assert [c.kwargs["device"] for c in fake_gpu.constructor.call_args_list] == ["cuda", "cpu"]
    assert model.provider == "cpu" and model.device_info["reason_code"] == "gpu_oom"


def test_cpu_failure_after_gpu_failure_never_claims_fallback(fake_gpu, capsys):
    fake_gpu.constructor.side_effect = [RuntimeError("CUDA out of memory"), FileNotFoundError("secret")]
    with pytest.raises(ae.EngineError) as caught:
        ae.load("whisper", "medium", "cuda")
    exc = caught.value
    assert exc.stage == "load" and exc.reason_code == "model_missing"
    assert "显存" in str(exc) and "secret" not in str(exc)
    assert "已改用" not in capsys.readouterr().out + str(exc)


def test_gpu_failure_after_segment_does_not_retry_on_cpu(fake_gpu):
    def chunks():
        yield _segment(1.)
        raise RuntimeError("CUDA out of memory: private-text")

    model = ae.load("whisper", "medium", "cuda")
    model.model.transcribe.return_value = (chunks(), None)
    progress = []
    with pytest.raises(ae.EngineError) as caught:
        model.transcribe(np.ones(32000), progress_cb=lambda *v: progress.append(v))
    assert caught.value.stage == "inference" and caught.value.reason_code == "gpu_oom"
    assert "private-text" not in ae.describe_error(caught.value)
    assert progress[-1] == (1., 2.) and fake_gpu.constructor.call_count == 1
    assert model.provider == "cuda" and model.device_info["stage"] == "loaded"


def test_whisper_cancel_stops_before_next_chunk(fake_gpu):
    event = threading.Event()
    model = ae.load("whisper", "medium", "cuda")

    def chunks():
        yield _segment(.1)
        pytest.fail("取消后不应继续识别")

    model.model.transcribe.return_value = (chunks(), None)
    with pytest.raises(ae.DownloadCancelled):
        model.transcribe(np.ones(16000), cancel_event=event,
                         progress_cb=lambda done, total: event.set() if done else None)
    with pytest.raises(ae.DownloadCancelled):
        model.transcribe(np.ones(16000), cancel_event=event)
    assert model.model.transcribe.call_count == 1
    assert model.device_info["stage"] == "loaded"


def test_sherpa_reports_position_and_keeps_direct_decode(monkeypatch):
    model = ae.SherpaEngine(object(), "qwen3")
    model._decode_stream = Mock(return_value=SimpleNamespace(text="语音"))
    model._new_vad = Mock()
    monkeypatch.setattr(ae, "_vad_chunks", lambda *a, **kw: [(16000, np.ones(16000))])
    reports = []
    model.transcribe(np.ones(64000), progress_cb=lambda *v: reports.append(v))
    assert reports == [(0., 4.), (2., 4.), (4., 4.)]
    assert model.device_info["stage"] == "verified" and not model.device_info["reason_code"]
    model.transcribe(np.ones(12000), want_timestamps=False)
    assert model._new_vad.call_count == 1


@pytest.mark.parametrize("device, driver, ready, code", [
    ("cpu", False, False, ""),
    ("cuda", False, False, "gpu_driver"),
    ("cuda", True, False, "dll_missing"),
    ("cuda", True, True, "gpu_oom"),
])
def test_sherpa_experimental_gpu_fallback(monkeypatch, tmp_path, device, driver, ready, code):
    def create(**kwargs):
        if kwargs["provider"] == "cuda":
            raise RuntimeError("CUDA out of memory")
        return object()

    recognizer = SimpleNamespace(from_qwen3_asr=create)
    monkeypatch.setitem(sys.modules, "sherpa_onnx",
                        SimpleNamespace(__file__=str(tmp_path / "test"), OfflineRecognizer=recognizer))
    monkeypatch.setattr(ae, "has_cuda_driver", lambda: driver)
    monkeypatch.setattr(ae, "_sherpa_cuda_ready", lambda _: ready)
    monkeypatch.setattr(ae, "ensure_downloaded", Mock())
    monkeypatch.setattr(ae, "_file_ok", lambda _: True)
    model = ae.load("qwen3", "0.6B", device)
    assert model.device_info["requested"] == device and model.provider == "cpu"
    assert model.device_info["reason_code"] == code


def test_sherpa_cancel_during_silence():
    model = ae.SherpaEngine(object(), "qwen3")
    stop = threading.Event()
    vad = Mock()
    vad.empty.return_value = True
    vad.accept_waveform.side_effect = lambda _: stop.set()
    model._new_vad = lambda _: vad
    with pytest.raises(ae.DownloadCancelled):
        model.transcribe(np.zeros(64000), cancel_event=stop)
    assert vad.accept_waveform.call_count <= 32 and model.device_info["stage"] == "loaded"


def test_rebuild_failure_has_load_stage_and_keeps_old_settings():
    model = ae.SherpaEngine(object(), "sensevoice", factory=Mock(side_effect=RuntimeError("secret")))
    with pytest.raises(ae.EngineError) as caught:
        model.transcribe(np.ones(256), language="zh")
    assert caught.value.stage == "load" and model.language == ""
    assert "secret" not in ae.describe_error(caught.value)


def test_diagnostics_are_allowlisted():
    message = ae.describe_error(RuntimeError(r"D:\private\source.wav prompt-secret"), "inference")
    assert "识别中断" in message and "private" not in message and "secret" not in message
    assert "模型" in ae.describe_error(FileNotFoundError("secret"))
    assert "取消" in ae.describe_error(ae.DownloadCancelled())


def test_missing_components_is_local_and_rejects_small_vad(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ae.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("联网"))
    assert ae.missing_components("sensevoice", "2025-09-09") == [
        "识别模型", "语音检测模型", "标点模型"]
    assert not list(tmp_path.iterdir())
    (tmp_path / "vad").mkdir()
    (tmp_path / "vad" / "silero_vad.onnx").write_bytes(b"incomplete")
    with pytest.raises(ae.EngineError) as caught:
        ae.load("qwen3", "0.6B", allow_download=False)
    assert caught.value.reason_code == "model_missing" and "语音检测" in str(caught.value)


def test_offline_whisper_runtime_unpack(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ae, "WHISPER_RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(ae, "whisper_backend_available", lambda: False)
    monkeypatch.setattr(ae, "_inject_runtime_path", Mock())
    monkeypatch.setattr(ae.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("联网"))
    assert "Whisper 运行库" in ae.missing_components("whisper", "tiny")
    with tarfile.open(tmp_path / ae.WHISPER_RUNTIME_PACK_NAME, "w:bz2") as tf:
        for module in (*ae._RUNTIME_MODULES, "../forbidden"):
            info = tarfile.TarInfo(f"{module}/__init__.py")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"#"))
    assert ae.missing_components("whisper", "tiny") == ["识别模型"]
    ae.ensure_whisper_runtime(allow_download=False)
    assert ae._runtime_ready() and not (tmp_path / "forbidden").exists()


def test_invalid_local_runtime_fails_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ae, "WHISPER_RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(ae, "whisper_backend_available", lambda: False)
    monkeypatch.setattr(ae.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("联网"))
    (tmp_path / ae.WHISPER_RUNTIME_PACK_NAME).write_bytes(b"corrupt")
    with pytest.raises(ae.EngineError, match="损坏") as error:
        ae.ensure_whisper_runtime(allow_download=False)
    assert error.value.reason_code == "runtime" and not ae._runtime_ready()


def test_cancel_decode_terminates_only_the_current_decoder(monkeypatch):
    event = threading.Event()
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.poll.return_value = None
    monkeypatch.setattr(ae, "_find_ffmpeg", lambda: "fake-ffmpeg")
    monkeypatch.setattr(ae.subprocess, "Popen", Mock(return_value=proc))

    def wait(timeout=None):
        if timeout:
            event.set()
            raise subprocess.TimeoutExpired("fake-ffmpeg", timeout)
        return b"", b""

    proc.communicate.side_effect = wait
    with pytest.raises(ae.DownloadCancelled):
        ae._decode_audio("ignored", cancel_event=event)
    proc.kill.assert_called_once()
    assert proc.communicate.call_count == 2
    with pytest.raises(ae.DownloadCancelled):
        ae._decode_audio("ignored", cancel_event=event)
    assert ae.subprocess.Popen.call_count == 1


def test_decode_matches_original_pcm_and_keeps_paths_out_of_errors(monkeypatch):
    pcm = np.arange(-32768, 32768, dtype=np.int16)
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.returncode = 0
    proc.communicate.return_value = pcm.tobytes(), b""
    monkeypatch.setattr(ae, "_find_ffmpeg", lambda: "fake-ffmpeg")
    monkeypatch.setattr(ae.subprocess, "Popen", Mock(return_value=proc))
    out = ae._decode_audio("ignored")
    assert out.dtype == np.float32 and np.array_equal(out, pcm.astype(np.float32) / 32768.)
    proc.returncode = 1
    proc.communicate.return_value = b"", b"D:\\private\\audio.mp4 does not contain any stream"
    with pytest.raises(ae.AudioDecodeError, match="音轨") as caught:
        ae._decode_audio("ignored")
    assert "private" not in str(caught.value)


def test_partial_member_keeps_old_file(tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"old")
    archive = Mock()
    archive.extractfile.return_value = io.BytesIO(b"x" * 120000)
    with pytest.raises(OSError):
        ae._extract_member(archive, SimpleNamespace(size=130000), dest, None)
    assert dest.read_bytes() == b"old" and not list(tmp_path.glob("*.part"))


def test_cancelled_download_recovers_after_manual_install(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ae, "_download_from_source", Mock(side_effect=ae.DownloadCancelled()))
    monkeypatch.setattr(ae, "_load_sherpa", Mock(return_value="local"))
    with pytest.raises(ae.DownloadCancelled):
        ae.load("qwen3", "0.6B")
    for entry in [ae.ENGINES["qwen3"]["models"]["0.6B"], ae._VAD_ENTRY]:
        for file in entry["files"]:
            dest = tmp_path / entry["dir"] / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * 110000)
    assert ae.missing_components("qwen3", "0.6B") == []
    assert ae.load("qwen3", "0.6B", allow_download=False) == "local"
    assert ae._download_from_source.call_count == 1


def test_package_install_interprocess_wait_cancel_and_recheck(monkeypatch, tmp_path):
    monkeypatch.setattr(ae, "MODEL_DIR", tmp_path)
    entry = {"dir": "demo", "files": ["model.bin"], "sources": []}
    code = """
from pathlib import Path
import sys, time
import asr_engine as ae
d = Path(sys.argv[1])
with ae._install_guard(d / 'demo', lambda: False, None) as install:
    (d / 'demo' / 'model.bin').write_bytes(b'complete')
    (d / 'ready').touch()
    deadline = time.monotonic() + 12
    while not (d / 'release').exists() and time.monotonic() < deadline:
        time.sleep(.02)
"""
    with subprocess.Popen([sys.executable, "-B", "-c", code, str(tmp_path)],
                          cwd=Path(__file__).parent,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        try:
            deadline = time.monotonic() + 10
            while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
                time.sleep(.02)
            assert (tmp_path / "ready").exists() and not ae._package_ready(entry)
            stop = threading.Event()
            timer = threading.Timer(.25, stop.set)
            timer.start()
            with pytest.raises(ae.DownloadCancelled):
                ae._ensure_package(entry, cancel_event=stop)
            timer.join(2)
        finally:
            (tmp_path / "release").touch()
        ae._ensure_package(entry)
        assert child.wait(5) == 0 and ae._package_ready(entry)


def test_diarization_load_and_inference_failures(monkeypatch):
    monkeypatch.setattr(diarize, "_get_pipeline", Mock(side_effect=FileNotFoundError("private")))
    with pytest.raises(ae.EngineError) as caught:
        diarize.run(np.ones(100))
    assert caught.value.stage == "load" and "说话人分离" in str(caught.value)
    pipe = Mock()
    pipe.process.side_effect = RuntimeError("private")
    monkeypatch.setattr(diarize, "_get_pipeline", lambda _: pipe)
    with pytest.raises(ae.EngineError) as caught:
        diarize.run(np.ones(100))
    assert caught.value.stage == "inference" and "private" not in str(caught.value)


def test_diarization_cancellation_survives_native_error(monkeypatch):
    event = threading.Event()
    def process(samples, cb):
        assert cb(1, 2) == 1
        raise RuntimeError("aborted")

    monkeypatch.setattr(diarize, "_get_pipeline", lambda _: SimpleNamespace(process=process))
    with pytest.raises(ae.DownloadCancelled):
        diarize.run(np.ones(100), progress_cb=lambda *v: event.set(), cancel_event=event)
