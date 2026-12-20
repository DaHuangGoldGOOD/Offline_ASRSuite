"""批量离线回归。无需显卡、模型、音频或网络。"""
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import asr_engine as ae
import diarize


def test_speaker_index_matches_exhaustive_search():
    rng = random.Random(23)
    for _ in range(80):
        # 无序、重叠、相同时长、零长度、静音空隙和中点等距。
        turns = [dict(start=x, end=x + rng.randrange(9), speaker=i)
                 for i, x in enumerate(rng.choices(range(40), k=24))]
        segments = [dict(start=x, end=x + rng.randrange(6))
                    for x in rng.choices(range(-5, 55), k=30)]
        diarize.bind_speakers(segments, turns)
        for s in segments:
            overlap = [max(0, min(s["end"], t["end"]) - max(s["start"], t["start"]))
                       for t in turns]
            if max(overlap):
                expected = overlap.index(max(overlap))
            else:
                expected = min(turns, key=lambda t: abs(
                    t["start"] + t["end"] - s["start"] - s["end"]))["speaker"]
            assert s["speaker"] == expected


def test_whisper_gpu_shares_pcm_and_joins(monkeypatch):
    started, finish = threading.Event(), threading.Event()
    audio = object()
    def split(samples, count, cb, stop):
        assert samples is audio and count == 2 and not stop.is_set()
        started.set()
        assert finish.wait(3)
        return [dict(start=1, end=2, speaker=0), dict(start=3, end=4, speaker=1)]

    def recognize(samples, language):
        assert started.wait(3) and samples is audio and language == "zh"
        finish.set()
        return {"segments": [dict(start=2.5, end=4)]}

    monkeypatch.setattr(diarize, "ensure_models", Mock())
    monkeypatch.setattr(diarize, "run", split)
    model = SimpleNamespace(engine="whisper", provider="cuda", transcribe=recognize)
    result, n = diarize.transcribe_with_speakers(model, audio, {"language": "zh"}, 2)
    assert n == 2 and result["segments"][0]["speaker"] == 1


def test_gpu_failure_stops_only_its_own_worker(monkeypatch):
    batch_stop, stopped = threading.Event(), threading.Event()
    def split(samples, count, cb, stop):
        deadline = time.monotonic() + 3
        while not stop.is_set() and time.monotonic() < deadline:
            time.sleep(.002)
        if stop.is_set():
            stopped.set()
            raise ae.DownloadCancelled()

    monkeypatch.setattr(diarize, "ensure_models", Mock())
    monkeypatch.setattr(diarize, "run", split)
    model = SimpleNamespace(engine="whisper", provider="cuda",
                            transcribe=Mock(side_effect=RuntimeError("failure")))
    with pytest.raises(RuntimeError, match="failure"):
        diarize.transcribe_with_speakers(model, object(), {}, cancel_event=batch_stop)
    assert stopped.is_set() and not batch_stop.is_set()
    batch_stop.set()
    with pytest.raises(ae.DownloadCancelled):
        diarize.transcribe_with_speakers(model, object(), {}, cancel_event=batch_stop)
    assert model.transcribe.call_count == 1


def test_local_cublas_registered_once(tmp_path, monkeypatch):
    dlls = tmp_path / "whisper-cuda"
    dlls.mkdir()
    register = Mock()
    monkeypatch.setattr(ae, "ROOT", tmp_path)
    monkeypatch.setattr(ae, "_nvidia_dll_handles", {})
    monkeypatch.setattr(ae.os, "add_dll_directory", register, raising=False)
    monkeypatch.setenv("PATH", "original")
    ae._add_nvidia_dll_dirs()
    ae._add_nvidia_dll_dirs()
    register.assert_called_once_with(str(dlls))
    assert ae._nvidia_dll_handles[dlls] is register.return_value
    assert ae.os.environ["PATH"].split(ae.os.pathsep) == [str(dlls), "original"]
