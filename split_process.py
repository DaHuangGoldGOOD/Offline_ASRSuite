"""桌面端将说话人分离放入独立进程。原生分段阶段可能长时间占用解释器。"""
from __future__ import annotations

import multiprocessing
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys

import numpy as np

import asr_engine as ae


def _child(sender, name, count, model_dir, speakers):
    """子进程只读取本地模型和已解码的单声道 PCM。不加载 UI、Whisper 或下载模型。"""
    import diarize

    ae.MODEL_DIR = Path(model_dir)
    if sys.stdout is None and getattr(sys, "frozen", False):
        sys.stdout = open(ae.ROOT / "gui.log", "a", encoding="utf8", buffering=1)

    def report(done, total):
        sender.send(("progress", done, total))

    with sender:
        try:
            memory = SharedMemory(name=name)
            try:
                audio = np.ndarray((count,), dtype=np.float32, buffer=memory.buf)
                audio.flags.writeable = False
                turns = diarize.run(audio, speakers, report)
                del audio
            finally:
                memory.close()
            sender.send(("result", turns))
        except ae.EngineError as exc:
            sender.send(("error", exc.stage, exc.reason_code, exc.reason))
        except (BrokenPipeError, EOFError):
            return
        except Exception:
            sender.send(("error", "inference", "speaker_worker", "说话人分离进程执行失败。"))


def _receive(receiver, process, progress_cb, cancel_event):
    while True:
        ae._check_cancel(cancel_event)
        if not receiver.poll(.1):
            if not process.is_alive() and not receiver.poll():
                break
            continue
        try:
            message = receiver.recv()
        except EOFError:
            break
        ae._check_cancel(cancel_event)
        if message[0] == "progress":
            if progress_cb:
                progress_cb(*message[1:])
        elif message[0] == "result":
            return message[1]
        elif message[0] == "error":
            raise ae.EngineError(*message[1:])
        else:
            break
    ae._check_cancel(cancel_event)
    raise ae.EngineError("inference", "speaker_worker", "说话人分离进程意外退出，请重试。")


def run_isolated(samples, num_speakers=None, progress_cb=None, cancel_event=None):
    """只传共享内存名称和少量消息，避免将整段音频序列化或写入临时录音。"""
    ae._check_cancel(cancel_event)
    if not samples.size:
        return []
    if progress_cb:
        progress_cb(0, 0)  # 原生层要先跑完语音活动检测，才能报告第一个有效分块
    with ae._error_boundary("inference", component="说话人分离"):
        ctx = multiprocessing.get_context("spawn")
        memory = SharedMemory(create=True, size=samples.size * 4)
        try:
            view = np.ndarray(samples.shape, dtype=np.float32, buffer=memory.buf)
            np.copyto(view, samples)
            del view
            ae._check_cancel(cancel_event)
            receiver, sender = ctx.Pipe(duplex=False)
            with receiver, sender:
                proc = ctx.Process(target=_child, name="SpeakerDiarization", daemon=True,
                                   args=(sender, memory.name, samples.size, str(ae.MODEL_DIR),
                                         num_speakers))
                proc.start()
                try:
                    sender.close()
                    result = _receive(receiver, proc, progress_cb, cancel_event)
                    proc.join(timeout=2.)
                    ae._check_cancel(cancel_event)
                    return result
                finally:
                    # 首个回调之前也可以中止。仅停止本次分离子进程，不结束转写主进程。
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=2.)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
                    proc.close()
        finally:
            memory.close()
            memory.unlink()
