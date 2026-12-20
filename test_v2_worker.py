"""真实后台和六种写出，推理与解码用可控的离线替身。"""
from pathlib import Path
from types import SimpleNamespace
import json
import queue
import threading
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import batch_export as export
import batch_worker as bw
import asr_engine as ae

FORMATS = ("txt", "srt", "vtt", "json", "tsv", "prxml")


def sample():
    return dict(text="第一句。第二句。", language="zh", segments=[
        dict(start=0., end=1., text="第一句。", speaker=2),
        dict(start=1., end=2., text="第二句。", speaker=0)])


class Model:
    provider = "cuda"
    engine = "whisper"

    def __init__(self):
        self.verified = False
        self.runs = 0

    @property
    def device_info(self):
        fallback = self.provider != "cuda"
        return dict(actual=self.provider, requested="cuda",
                    stage="verified" if self.verified else "loaded",
                    compute_type="int8", reason_code="dll_missing" if fallback else "",
                    reason="缺少配套库" if fallback else "")

    def transcribe(self, audio, **opts):
        self.runs += 1
        cb = opts["progress_cb"]
        cb(0., 2.)
        cb(1., 2.)
        self.verified = True
        cb(2., 2.)
        return sample()


@pytest.fixture
def job(monkeypatch, tmp_path):
    model = Model()
    monkeypatch.setattr(ae, "load", lambda *a, **kw: model)
    monkeypatch.setattr(ae, "_decode_audio", lambda *a, **kw: np.zeros(32000, np.float32))
    worker = SimpleNamespace(msg_q=queue.Queue(), stop_event=threading.Event(),
                             cancel_event=threading.Event(), model=None, loaded_model_name=None)
    st = dict(engine="whisper", model="medium", outdir=str(tmp_path),
              prompt="private-prompt", language="", task="transcribe", formats=list(FORMATS))
    paths = [(0, "A/同名.wav"), (1, "B/同名.mp4")]

    def run():
        bw.work(worker, st, paths, len(paths))
        return [worker.msg_q.get() for _ in range(worker.msg_q.qsize())]

    return SimpleNamespace(model=model, worker=worker, st=st, run=run, folder=tmp_path)


def test_collisions_progress_and_preview(job):
    old = job.folder / "同名.srt"
    old.write_text("保留", encoding="utf-8")
    msgs = job.run()
    assert msgs[-1] == ("all_done", 2, 0)
    results = [m for m in msgs if m[0] == "file_done"]
    assert [m[1] for m in msgs if m[0] == "progress"] == [1, 2]
    assert [m[2] for m in msgs if m[0] == "asr" and m[1] == 0] == [0., 1., 2.]
    assert [m[1]["stage"] for m in msgs if m[0] == "device"] == ["loaded", "verified", "verified"]
    assert old.read_text(encoding="utf-8") == "保留"
    for i, result in enumerate(results, 2):
        files = {Path(p).suffix: Path(p) for p in result[3]}
        assert len(files) == 6
        assert {p.stem for p in files.values()} == {f"同名 ({i})"}
        assert ET.parse(files[".xml"]).getroot().tag == "xmeml"
        assert json.loads(files[".json"].read_text(encoding="utf-8")) == sample()
        assert "说话人3" in files[".srt"].read_text(encoding="utf-8")
        meta = result[4]
        assert meta["order"] == ["说话人3", "说话人1"] and meta["labels"] == 2
        assert meta["duration"] == 2. and meta["asr_seconds"] >= 0
        assert "说话人3" in meta["preview"]["text"]
        assert "00:00:01" in meta["preview"]["timestamps"]
        assert "第二句" in meta["preview"]["subtitles"]
        assert meta["recovery"] is None


def test_partial_write_and_retry_only_missing(job, monkeypatch):
    original = export.writers.write

    def flaky(fmt, result, name):
        if fmt == "vtt":
            Path(name).write_bytes(b"partial")
            raise PermissionError("D:/Secret")
        original(fmt, result, name)

    monkeypatch.setattr(export.writers, "write", flaky)
    msgs = job.run()
    assert msgs[-1] == ("stopped", 0, 1)
    failed, = [m for m in msgs if m[0] == "file_fail"]
    assert "Secret" not in failed[3] and len(failed[4]) == 5
    assert not list(job.folder.glob("*.tmp")) and not list(job.folder.glob("*.vtt"))
    recovery = failed[-1]["recovery"]
    assert recovery.remaining == ("vtt",)
    assert job.model.runs == 1
    monkeypatch.setattr(export.writers, "write", original)
    job.st["formats"].clear()
    new = job.folder / "另存"
    new.mkdir()
    protected = new / "同名.vtt"
    protected.write_bytes(b"keep")
    outputs, recovery, error = bw.retry_write(recovery, new)
    assert len(outputs) == 6 and not recovery and not error
    assert job.model.runs == 1 and Path(outputs[-1]).parent == new
    assert protected.read_bytes() == b"keep"
    assert Path(outputs[-1]).read_text(encoding="utf-8").startswith("WEBVTT")


def test_commit_race(job, monkeypatch):
    job.st["formats"] = ["json"]
    original = export._commit

    def collide(tmp, dest):
        dest.write_bytes(b"external")
        original(tmp, dest)
    monkeypatch.setattr(export, "_commit", collide)
    msgs = job.run()
    assert msgs[-1] == ("stopped", 0, 1)
    assert (job.folder / "同名.json").read_bytes() == b"external"


def test_unwritable_folder_keeps_all(job):
    blocked = job.folder / "occupied"
    blocked.write_text("existing")
    job.st["outdir"] = str(blocked)
    failure = next(m for m in job.run() if m[0] == "file_fail")
    assert failure[4] == [] and len(failure[5]["recovery"].remaining) == 6
    assert blocked.read_text() == "existing"


def test_stop_after_file_and_resume(job):
    original = job.model.transcribe

    def stop(*a, **k):
        job.worker.stop_event.set()
        return original(*a, **k)
    job.model.transcribe = stop
    msgs = job.run()
    assert msgs[-1] == ("stopped", 1, 0) and job.model.runs == 1
    job.model.transcribe = original
    job.worker.stop_event.clear()
    bw.work(job.worker, job.st, [(1, "B/同名.mp4")], 1)
    assert list(job.worker.msg_q.queue)[-1] == ("all_done", 1, 0)
    assert job.model.runs == 2 and len(list(job.folder.glob("*.txt"))) == 2


def test_cancel_before_write_is_not_failed(job):
    original = job.model.transcribe

    def stop(*a, **k):
        job.worker.cancel_event.set()
        return original(*a, **k)
    job.model.transcribe = stop
    msgs = job.run()
    assert msgs[-2][0] == "file_cancel" and msgs[-1] == ("stopped", 0, 0)
    assert not list(job.folder.iterdir())


def test_strict_mode_and_cpu_fallback(job):
    job.model.provider = "cpu"
    job.st["strict_gpu"] = True
    msgs = job.run()
    assert msgs[-1][0] == "model_fail" and job.model.runs == 0
    assert job.worker.model is None
    job.st["strict_gpu"] = False
    msgs = job.run()
    assert msgs[-1] == ("all_done", 2, 0)
    assert all(m[1]["reason_code"] == "dll_missing" for m in msgs if m[0] == "device")


def test_gpu_midstream_failure_requires_new_context(job):
    def fail(*a, **kw):
        raise ae.EngineError("inference", "gpu_oom", "显存不足")
    job.model.transcribe = fail
    msgs = job.run()
    assert msgs[-1] == ("stopped", 0, 1)
    assert job.worker.model is None and not list(job.folder.iterdir())


def test_missing_diarization_not_downloaded_offline(job, monkeypatch):
    job.st.update(diarize=True, allow_download=False)
    monkeypatch.setattr(bw.diarize, "downloaded", lambda: False)
    monkeypatch.setattr(bw.diarize, "ensure_models", lambda *a: pytest.fail("network"))
    assert job.run()[-1][0] == "model_fail"
    assert not job.model.runs


def test_sample_clip_is_independent(job, monkeypatch):
    seen = []

    def decode(path, *, cancel_event, limit_seconds):
        seen.append(limit_seconds)
        return np.zeros(32000)
    monkeypatch.setattr(ae, "_decode_audio", decode)
    job.st.update(clip_seconds=20, prompt="")
    assert job.run()[-1] == ("all_done", 2, 0)
    assert seen == [20, 20]
    assert all("试跑 20s" in p.name for p in job.folder.iterdir())

