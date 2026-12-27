"""桌面分离进程的通信、取消和资源回收，不加载真实模型。"""
from multiprocessing.shared_memory import SharedMemory
import threading
import time

import numpy as np
import pytest

import asr_engine as ae
import split_process


def _fixture_child(sender, name, count, model_dir, speakers):
    with sender:
        if speakers == 4:
            return  # 未发送结果就退出
        block = SharedMemory(name=name)
        try:
            assert np.frombuffer(block.buf, np.float32, count).tolist() == [0., .25, -.5]
            sender.send(("progress", 1, 2))
            if speakers == 2:
                time.sleep(15)  # 模拟在原生代码中长时间不返回
            elif speakers == 3:
                sender.send(("error", "load", "model_missing", "缺少模型"))
            else:
                sender.send(("result", [dict(start=0., end=1., speaker=0)]))
        finally:
            block.close()


@pytest.mark.parametrize("speakers", [None, 2, 3, 4])
def test_isolated_split(monkeypatch, speakers):
    names, updates = [], []
    cancel = threading.Event()

    def allocate(**kwargs):
        block = SharedMemory(**kwargs)
        names.append(block.name)
        return block

    def progress(done, total):
        updates.append((done, total))
        if speakers == 2 and total:
            cancel.set()

    monkeypatch.setattr(split_process, "SharedMemory", allocate)
    monkeypatch.setattr(split_process, "_child", _fixture_child)

    def run():
        samples = np.array([0., .25, -.5], dtype=np.float32)
        return split_process.run_isolated(samples, speakers, progress, cancel)

    if speakers is None:
        assert run() == [dict(start=0., end=1., speaker=0)]
    elif speakers == 2:
        started = time.monotonic()
        with pytest.raises(ae.DownloadCancelled):
            run()
        assert time.monotonic() - started < 10
    else:
        with pytest.raises(ae.EngineError) as err:
            run()
        assert err.value.reason_code == ("model_missing" if speakers == 3 else "speaker_worker")
    assert updates == ([(0, 0)] if speakers == 4 else [(0, 0), (1, 2)])
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=names[0])
