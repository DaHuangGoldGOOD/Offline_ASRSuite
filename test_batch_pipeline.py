"""批量离线回归。无需显卡、模型、音频或网络。"""
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import asr_engine as ae
import diarize


def test_repeated_voices_across_fragmented_and_mixed_labels(monkeypatch):
    rng = np.random.default_rng(131)
    speakers = [0, 1, 2, 0, 1] * 18
    vectors = np.eye(5)[speakers + [3]]
    vectors += rng.normal(0, .025, size=vectors.shape)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # 三人反复发言，原有的 38 个编号既有过拆也有混用，最后一声噪音缺少旁证。
    lengths = np.full(len(vectors), 3.)
    lengths[-1] = 1.2
    turns = [dict(start=4*i, end=4*i+t, speaker=i % 38) for i, t in enumerate(lengths)]
    times = [(t["start"], t["end"]) for t in turns]
    monkeypatch.setattr(diarize, "_turn_vectors",
                        lambda *args: (np.arange(len(vectors)), vectors, lengths))
    diarize._refine_turns(None, turns, 0)
    diarize._renumber(turns)
    assert [t["speaker"] for t in turns[:-1]] == speakers
    assert turns[-1]["speaker"] < 3
    assert times == [(t["start"], t["end"]) for t in turns]


def test_short_repeated_guest_and_explicit_count():
    speakers = [0, 1, 2, 3, 4, 1, 2, 0] * 8
    vectors = np.eye(5)[speakers]
    seconds = np.array([1.1 if s == 4 else 3. for s in speakers])
    assert len(diarize._profiles(vectors, seconds, 0)) == 5
    assert len(diarize._profiles(vectors, seconds, 3)) == 3
    assert diarize._profiles(vectors, seconds * .1, 0) is None


def test_rare_guest_has_stable_matches_unlike_noisy_interjections():
    # 两位常客，短连麦，另一个只有少数干净片段的弱组。
    speakers = [0, 1] * 160 + [2, 3] * 4
    train = np.eye(5)[speakers]
    duration = np.full(len(train), 4.)
    assert len(diarize._profiles(train, duration, 0)) == 4
    # 这些短片段不参与建组，只用于独立复核。它们对弱组的匹配都不稳定。
    short = np.tile([0., 0., 0., .4, np.sqrt(.84)], (9, 1))
    x = np.vstack([train, short])
    seconds = np.r_[duration, np.full(len(short), .7)]
    centers = diarize._profiles(x, seconds, 0)
    assert set(centers.argmax(axis=1)) == {0, 1, 2}
    assert len(diarize._profiles(x, seconds, 4)) == 4


def test_uncertain_turns_use_same_group_then_nearby():
    data = [(0, .3, 7), (1, 4, 4), (5, 8, 2), (8.1, 8.5, 4), (10, 11, 8)]
    turns = [dict(start=a, end=b, speaker=s) for a, b, s in data]
    diarize._match_profiles(turns, np.array([1, 2]), np.eye(2), np.array([3., 3.]), np.eye(2))
    assert [t["speaker"] for t in turns] == [0, 0, 1, 0, 0]


def test_refine_cancel_and_progress(monkeypatch):
    event = threading.Event()
    segments = [SimpleNamespace(start=i, end=i+.6, speaker=i % 2) for i in range(16)]

    def process(samples, cb):
        assert cb(10, 10) == 0
        return SimpleNamespace(sort_by_start_time=lambda: segments)

    def extract(samples, turns, progress, cancel):
        if cancel is not None:
            cancel.set()
        return np.array([]), np.array([]), np.array([])

    monkeypatch.setattr(diarize, "_get_pipeline", lambda _: SimpleNamespace(process=process))
    monkeypatch.setattr(diarize, "_turn_vectors", extract)
    with pytest.raises(ae.DownloadCancelled):
        diarize.run(np.ones(100), cancel_event=event)
    progress = []
    result = diarize.run(np.ones(100), progress_cb=lambda a, b: progress.append(a/b))
    assert len(result) == len(segments)
    assert progress == sorted(progress) and progress[0] < 1 and progress[-1] == 1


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
