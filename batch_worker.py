"""文件转写后台。仅操作批次快照、模型、事件与消息队列，不接触 Tk。"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import asr_engine as ae
import diarize
from split_process import run_isolated
from batch_export import Recovery, preview, retry_write


def _download_meter(q, name):
    next_update = 0.

    def report(done, total):
        nonlocal next_update
        now = time.monotonic()
        if now >= next_update or (total and done == total):
            next_update = now + .15
            q.put(("download_progress", done, total, name))
    return report


def _device(model, requested):
    return dict(getattr(model, "device_info", None) or
                dict(requested=requested, actual=model.provider, stage="loaded",
                     reason_code="", reason="", compute_type=getattr(model, "compute_type", "")))


def _prepare(worker, st, cancel):
    engine, key = st["engine"], st["model"]
    requested = st.get("device", "cuda") if engine == "whisper" else "cpu"
    q = worker.msg_q
    allow = st.get("allow_download", True)
    # 在启动识别前将所有下载完成。CPU 串行模式也不会在识别成功后才发现分离模型缺失。
    new_key = (engine, key, requested)
    if worker.model is None or worker.loaded_model_name != new_key:
        worker.model = worker.loaded_model_name = None
        caption = f"{ae.engine_label(engine)} {key}"
        action = "正在检查显卡加速" if requested == "cuda" else "正在加载模型"
        q.put(("status", f"{action} · {caption}"))
        start = time.perf_counter()
        worker.model = ae.load(engine, key, device=requested,
                               progress_cb=_download_meter(q, caption),
                               cancel_event=cancel, initial_prompt=st.get("prompt"),
                               allow_download=allow)
        worker.loaded_model_name = new_key
        worker.load_seconds = time.perf_counter() - start
        q.put(("download_end",))
    model = worker.model
    info = _device(model, requested)
    q.put(("device", info, getattr(worker, "load_seconds", 0.)))
    print(f"[gui] {engine} {key} provider={model.provider} "
          f"compute_type={info['compute_type'] or '-'} stage={info['stage']} "
          f"reason={info['reason_code'] or '-'}", flush=True)
    if requested == "cuda" and st.get("strict_gpu") and model.provider != "cuda":
        worker.model = worker.loaded_model_name = None
        raise ae.EngineError("load", "gpu_required", "仅用 GPU 已开启，本批未开始。" + info["reason"])
    if st.get("diarize") and not diarize.downloaded():
        if not allow:
            raise ae.EngineError("load", "model_missing", "缺少说话人分离模型，请先补齐。")
        q.put(("status", "正在准备说话人分离模型"))
        diarize.ensure_models(_download_meter(q, "说话人分离模型"), cancel)
        q.put(("download_end",))
    return requested


def _file(worker, st, idx, path, cancel, meta, requested):
    """音频数组只保留到识别完成，消息、预览和写出缓存均不引用音频。"""
    q, model = worker.msg_q, worker.model
    q.put(("status", "正在解码音频"))
    limit = float(st.get("clip_seconds") or 0)
    audio = ae._decode_audio(path, cancel_event=cancel, limit_seconds=limit)
    meta["duration"] = audio.size / 16000.
    q.put(("duration", idx, meta["duration"]))
    start = time.perf_counter()
    began = finished = None

    def asr(done, total):
        nonlocal began, finished
        if began is None:
            began = time.perf_counter()
        if done == total:
            finished = time.perf_counter()
            q.put(("device", _device(model, requested), getattr(worker, "load_seconds", 0.)))
        q.put(("asr", idx, done, total))

    def split(done, total):
        q.put(("split", idx, done, total))

    q.put(("status", "正在识别"))
    options = dict(language=st.get("language") or None, task=st.get("task", "transcribe"),
                   initial_prompt=st.get("prompt") or None, progress_cb=asr, cancel_event=cancel)
    try:
        if st.get("diarize"):
            result, detected = diarize.transcribe_with_speakers(
                model, audio, options, num_speakers=st.get("diarize_speakers") or None,
                chunk_progress=split, cancel_event=cancel, split_runner=run_isolated)
            meta["detected"] = detected
        else:
            result = model.transcribe(audio, **options)
    finally:
        del audio
        meta["asr_seconds"] = (finished or time.perf_counter()) - (began or start)
        meta["device"] = _device(model, requested)
    ae._check_cancel(cancel)
    q.put(("status", "正在写出 · 已完成的格式会保留"))
    # 开始写出后不在半个格式中打断。到达此边界的取消只停止后续文件。
    stem = Path(path).stem
    if limit > 0:
        stem += f" (试跑 {limit:g}s)"
    saved = Recovery(result, st, stem, tuple(st["formats"]))
    outputs, meta["recovery"], error = retry_write(saved, st["outdir"])
    try:
        order, meta["preview"] = preview(result, st)
        meta["order"] = order
        meta["labels"] = len(order)
    except Exception as exc:
        # 预览是可选功能。即使第三方模型产生异常时间戳也不能丢失已落盘路径。
        print(f"[gui] preview skipped ({type(exc).__name__})", flush=True)
        meta["preview"]["text"] = "预览生成失败，请检查已写出的文件。"
    return outputs, error


def work(worker, st, pending, total):
    """stop_event 只在文件间检查，cancel_event 可中止当前解码、推理和下载。"""
    q = worker.msg_q
    cancel = getattr(worker, "cancel_event", None) or threading.Event()
    ok = fail = 0
    try:
        # 外部入口也可使用此工作函数，不要求传入完整 App。
        st = dict(st, formats=list(st["formats"]))
        if not st["formats"]:
            q.put(("fatal", "请至少选中一种输出格式。"))
            return
        if worker.stop_event.is_set() or cancel.is_set() or not pending:
            q.put(("stopped", ok, fail))
            return
        try:
            requested = _prepare(worker, st, cancel)
        except ae.DownloadCancelled:
            q.put(("download_end",))
            q.put(("download_cancelled",))
            return
        except Exception as exc:
            q.put(("download_end",))
            q.put(("model_fail", ae.describe_error(exc, "load")))
            return
        for done, (idx, path) in enumerate(pending, 1):
            if worker.stop_event.is_set() or cancel.is_set():
                q.put(("stopped", ok, fail))
                return
            q.put(("file_start", idx))
            started = time.perf_counter()
            meta = dict(duration=0., detected=0, labels=0, order=[], asr_seconds=0.,
                        device=_device(worker.model, requested), recovery=None,
                        preview={"text": "", "timestamps": "", "subtitles": ""})
            outputs = []
            stop = False
            try:
                outputs, error = _file(worker, st, idx, path, cancel, meta, requested)
                stop = bool(meta["recovery"])
            except ae.DownloadCancelled:
                q.put(("file_cancel", idx, time.perf_counter() - started))
                q.put(("stopped", ok, fail))
                return
            except Exception as exc:
                error = ae.describe_error(exc, "inference")
                # GPU 中途失败不能继续复用出错的上下文，也不应在 CPU 上重跑本文件。
                if (not isinstance(exc, ae.AudioDecodeError)
                        and (worker.model.provider == "cuda"
                             or getattr(exc, "stage", "") == "load")):
                    worker.model = worker.loaded_model_name = None
                    stop = True
            elapsed = time.perf_counter() - started
            if error:
                fail += 1
                q.put(("file_fail", idx, elapsed, error, outputs, meta))
            else:
                ok += 1
                q.put(("file_done", idx, elapsed, outputs, meta))
            q.put(("progress", done, total))
            if stop:
                q.put(("stopped", ok, fail))
                return
        q.put(("all_done", ok, fail))
    except Exception as exc:
        q.put(("fatal", ae.describe_error(exc, "inference")))

