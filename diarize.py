"""说话人分离（speaker diarization）：判断"哪句话是谁说的"。

基于 sherpa-onnx 2.0.1 自带的离线 diarization 管线（零 torch、纯 CPU）：
pyannote segmentation 3.0（逐帧说话人活动检测，含重叠语音）→ CAM++ 声纹提取
→ FastClustering 初步聚类 → 按独立发言复核同一文件内的声纹 → 说话人时间片。

作为可与 ASR 独立运行的处理步骤，引擎无关（Whisper/SenseVoice/Paraformer/
Qwen3 通用）：只消费解码后的 16kHz float32 音频，不消费识别文本。两个专用
模型（共约 34MB）首次使用自动下载，复用 asr_engine 的下载器基础设施。

输出约定：segments 里注入整数 "speaker" 字段（0 起、按首次出现顺序重编号），
下游按"segments 是否含 speaker 字段"决定输出格式——无语音/模型缺失时自动
回退无说话人的原格式，不打扰既有行为。

已知边界：
- 自动聚类的人数是估计值，已知人数时可手动指定；
- 重叠抢话时 diarization 能检测到重叠，但 ASR 文字无法拆给两个人，
  整段归主导说话人；
- Whisper 长 segment 跨说话人时整段标主导说话人（不做 turn 边界重切）。
"""
from __future__ import annotations

import os
import threading
import time
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import asr_engine
from asr_engine import (_GH_RELEASE, _HF_MIRROR, DownloadCancelled,
                        _check_cancel, _decode_audio, _ensure_package, _error_boundary,
                        _join_texts, _package_ready)
# MODEL_DIR 经 asr_engine.MODEL_DIR 调用时取值（测试以 asr_engine.MODEL_DIR =
# Path(tmp) 补丁重定向模型目录，导入期快照会让补丁失效——与 _ensure_package
# 内部读取方式保持一致）

# ---------- 模型条目（照 _VAD_ENTRY/_PUNCT_ENTRY 形态，复用 _ensure_package） ----------

# pyannote segmentation 3.0：HF 官方镜像为主源，GitHub Releases tarball 备源
# （tarball 6.6MB，成员 model.onnx 按 basename 提取，无顶层目录映射需求）
_SEGM_ENTRY = {
    "dir": "diarize/pyannote-segmentation-3-0",
    "files": ["model.onnx"],
    "sources": [
        {"base": f"{_HF_MIRROR}/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
                 "/resolve/main/",
         "files": ["model.onnx"]},
        {"tarball": f"{_GH_RELEASE}/speaker-segmentation-models/"
                    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
         "members": {"model.onnx": "model.onnx"}},
    ],
}

# CAM++ 声纹（3D-Speaker 中英 200k 说话人训练）：HF 无官方镜像，GitHub
# Releases 单源（同 Qwen3 先例）。保留原文件名落盘。
_EMBED_ENTRY = {
    "dir": "diarize/campplus-zh-cn-16k-common",
    "files": ["3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"],
    "sources": [
        {"base": f"{_GH_RELEASE}/speaker-recongition-models/",
         "files": ["3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"]},
    ],
}

# 自动聚类阈值（FastClustering num_clusters<=0 时按 cosine 距离切分，越大
# 越倾向合并）。官方默认 0.5 在短语句素材上严重过拆（四人样音拆出 7 簇）；
# 0.75 在 samples/four_speakers_zh.wav（4 人，宿主+三段旁白）精确归簇、
# 单说话人 jfk.flac 归 1 簇，比 0.8 少一分过度合并的风险，取 0.75。
_AUTO_THRESHOLD = 0.75


def downloaded() -> bool:
    """两个 diarization 模型是否都已就绪（GUI/服务端可据此提示首次下载）。"""
    return all(_package_ready(entry) for entry in (_SEGM_ENTRY, _EMBED_ENTRY))


def ensure_models(progress_cb=None, cancel_event=None) -> None:
    """确保两个 diarization 模型齐备（首次使用自动下载，进度经 progress_cb）。"""
    with _error_boundary("load", component="说话人分离"):
        _ensure_package(_SEGM_ENTRY, progress_cb, cancel_event)
        _ensure_package(_EMBED_ENTRY, progress_cb, cancel_event)


# ---------- 推理 ----------

# HTTP 接口允许手动指定的人数上限。原生自动聚类不受此限制。
MAX_SPEAKERS = 7

_pipeline_cache: dict[int, object] = {}
_cache_lock = threading.Lock()


def _build_pipeline(num_speakers: int | None):
    """构造（并缓存）OfflineSpeakerDiarization。num_speakers 是聚类参数，
    只能构造时给定（2.0.1 的 process 不收人数），故按人数缓存实例。"""
    import sherpa_onnx

    segm = str(asr_engine.MODEL_DIR / _SEGM_ENTRY["dir"] / "model.onnx")
    embed = str(asr_engine.MODEL_DIR / _EMBED_ENTRY["dir"]
                / _EMBED_ENTRY["files"][0])
    # 两个阶段依次运行。四人样音上 4/4 比 2/1 快约三成，继续增加反而变慢。
    threads = min(4, max(1, (os.cpu_count() or 2) // 2))
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        # num_threads/provider 在外层 SegmentationModelConfig 上；
        # 内层 PyannoteModelConfig 只收 model 与 window_shift_ratio
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=segm),
            num_threads=threads),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=embed, num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers if num_speakers else -1,
            threshold=_AUTO_THRESHOLD),
        min_duration_on=0.3,
        min_duration_off=0.5)
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def _get_pipeline(num_speakers: int | None):
    key = int(num_speakers or 0)
    with _cache_lock:
        pipe = _pipeline_cache.get(key)
        if pipe is None:
            pipe = _pipeline_cache[key] = _build_pipeline(num_speakers)
        return pipe


# 只在同一文件内比较声纹。限制匹配矩阵大小，避免长录音按发言数量平方增长。
_PROFILE_LIMIT = 384
_PROFILE_SIMILARITY = .48
_MATCH_SIMILARITY = .32


def _turn_vectors(samples, turns, progress, cancel_event):
    """从每段发言中截取最多 6 秒独立语音，跳过太短、重叠或无有效声纹的片段。"""
    import sherpa_onnx

    path = asr_engine.MODEL_DIR / _EMBED_ENTRY["dir"] / _EMBED_ENTRY["files"][0]
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2))
    indices, vectors, lengths = [], [], []
    last_end = 0.
    for i, t in enumerate(turns):
        _check_cancel(cancel_event)
        start = max(last_end, t["start"])
        end = min(t["end"], turns[i + 1]["start"]) if i + 1 < len(turns) else t["end"]
        last_end = max(last_end, t["end"])
        a, b = int(start * 16000), min(len(samples), int(end * 16000))
        if b - a > 96000:
            a = (a + b) // 2 - 48000
            b = a + 96000
        if b - a >= 8800:  # 不足 0.55 秒时交给同组和相邻发言判断
            stream = extractor.create_stream()
            stream.accept_waveform(16000, samples[a:b])
            stream.input_finished()
            if extractor.is_ready(stream):
                vec = np.asarray(extractor.compute(stream), dtype=np.float32)
                norm = np.linalg.norm(vec)
                if np.isfinite(norm) and norm > 1e-6:
                    vectors.append(vec / norm)
                    indices.append(i)
                    lengths.append((b - a) / 16000)
        if progress:
            progress(i + 1, len(turns))
    return np.asarray(indices, dtype=int), np.asarray(vectors), np.asarray(lengths)


def _profiles(vectors, lengths, requested):
    """平均连接聚类。按发言时长加权，避免把音色偶尔相似的两组串起来。"""
    ids = np.flatnonzero(lengths >= .95)
    if len(ids) < max(4, requested):
        return None
    if len(ids) > _PROFILE_LIMIT:
        ids = ids[np.linspace(0, len(ids) - 1, _PROFILE_LIMIT, dtype=int)]
    weights = np.minimum(lengths[ids], 5.)
    means = vectors[ids].astype(np.float64)
    # 保留未归一化的组均值，两组均值的点积就是跨组片段的加权平均相似度。
    sims = means @ means.T
    np.fill_diagonal(sims, -1.)
    alive = np.ones(len(ids), dtype=bool)
    for _ in range(len(ids) - max(1, requested)):
        i, j = divmod(int(sims.argmax()), len(ids))
        if sims[i, j] < _PROFILE_SIMILARITY:
            break
        total = weights[i] + weights[j]
        means[i] = (means[i] * weights[i] + means[j] * weights[j]) / total
        scores = (sims[i] * weights[i] + sims[j] * weights[j]) / total
        weights[i] = total
        alive[j] = False
        sims[j, :] = sims[:, j] = -1.
        scores[~alive] = -1.
        scores[i] = -1.
        sims[i, :] = sims[:, i] = scores
    keep = np.flatnonzero(alive)
    keep = keep[np.argsort(-weights[keep], kind="stable")]
    if requested:
        keep = keep[:requested]
    else:
        # 短促的孤立声响不足以单独建立身份。按抽样量调整，避免长节目淹没嘉宾。
        minimum = min(10., max(2.4, .012 * weights[keep].sum()))
        keep = keep[weights[keep] >= minimum]
    if not len(keep):
        return None
    centers = means[keep]
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    if requested or len(centers) == 1:
        return centers
    # 少量短句可能是来宾，也可能是抢话、远场或杂音。对不足抽样权重 2% 的组，
    # 再用全场片段（包括未参与建组的片段）核对。反复匹配稳定的短连麦仍保留。
    reliable = weights[keep] >= .02 * weights[alive].sum()
    if not reliable.all():
        scores = vectors @ centers.T
        nearest = scores.argmax(axis=1)
        for k in np.flatnonzero(~reliable):
            matched = scores[nearest == k, k]
            reliable[k] = len(matched) >= 2 and np.median(matched) >= .60
    return centers[reliable] if reliable.any() else None


def _match_profiles(turns, indices, vectors, lengths, centers):
    """逐段匹配。声纹不足时优先用原组可靠发言的投票，再参考时间上最近的发言。"""
    scores = vectors @ centers.T
    votes = {}
    labels = [None] * len(turns)
    for i, row, length in zip(indices, scores, lengths):
        best = int(row.argmax())
        if row[best] < _MATCH_SIMILARITY:
            continue
        key = turns[i]["speaker"]
        if key not in votes:
            votes[key] = np.zeros(len(centers))
        votes[key][best] += length * row[best] ** 2
        labels[i] = best
    dominant = {key: int(value.argmax()) for key, value in votes.items()}
    for i, t in enumerate(turns):
        if labels[i] is None:
            labels[i] = dominant.get(t["speaker"])
    known = [i for i, label in enumerate(labels) if label is not None]
    if not known:
        return
    for i, t in enumerate(turns):
        if labels[i] is not None:
            t["speaker"] = labels[i]
            continue
        j = bisect_left(known, i)
        prev = known[max(0, j - 1)]
        after = known[min(j, len(known) - 1)]
        closest = prev if t["start"] - turns[prev]["end"] <= turns[after]["start"] - t["end"] else after
        t["speaker"] = labels[closest]


def _refine_turns(samples, turns, requested, progress=None, cancel_event=None):
    raw_count = len({t["speaker"] for t in turns})
    if raw_count < 2 or len(turns) < 12:
        return
    indices, vectors, lengths = _turn_vectors(samples, turns, progress, cancel_event)
    _check_cancel(cancel_event)
    centers = _profiles(vectors, lengths, requested)
    if centers is None or len(centers) > raw_count:
        return
    _match_profiles(turns, indices, vectors, lengths, centers)
    print(f"[diarize] raw={raw_count} requested={requested} "
          f"refined={len({t['speaker'] for t in turns})}", flush=True)


def run(samples: np.ndarray, num_speakers: int | None = None,
        progress_cb=None, cancel_event=None) -> list[dict]:
    """对 16kHz float32 单声道音频做说话人分离。

    返回说话人时间片 [{"start", "end", "speaker"}]（秒；speaker 已按首次
    出现顺序重编号为 0 起）。取消经 cancel_event：process 回调里置位即中止，
    抛 DownloadCancelled（与下载取消同一异常，上层统一处理）。
    """
    _check_cancel(cancel_event)
    if samples.size == 0:
        return []

    next_update = 0.
    native_total = 0

    def _on_progress(processed: int, total: int) -> int:
        # sherpa 回调：返回非零值中止处理。取消语义与下载链路一致。
        nonlocal next_update, native_total
        if cancel_event is not None and cancel_event.is_set():
            return 1
        if (progress_cb and 0 <= processed <= total and total > 0
                and (processed == total or time.monotonic() >= next_update)):
            next_update = time.monotonic() + .12
            native_total = total
            progress_cb(processed, total + max(1, total // 8))
        return int(cancel_event is not None and cancel_event.is_set())

    def _on_refine(done, count):
        nonlocal next_update
        if progress_cb and native_total and time.monotonic() >= next_update:
            next_update = time.monotonic() + .12
            extra = max(1, native_total // 8)
            progress_cb(native_total + extra * done // count, native_total + extra)

    with _error_boundary("load", component="说话人分离"):
        pipe = _get_pipeline(num_speakers)
    _check_cancel(cancel_event)
    with _error_boundary("inference", component="说话人分离"):
        try:
            result = pipe.process(samples, _on_progress)
        finally:
            # 部分版本原生层会在回调请求停止时直接抛异常，仍按主动取消处理。
            _check_cancel(cancel_event)

    # OfflineSpeakerDiarizationResult：sort_by_start_time() → segment 列表，
    # start/end 为秒、speaker 为聚类原始编号
    turns = [{"start": float(seg.start), "end": float(seg.end),
              "speaker": int(seg.speaker)}
             for seg in result.sort_by_start_time()]
    turns.sort(key=lambda t: t["start"])
    with _error_boundary("inference", component="说话人声纹复核"):
        _refine_turns(samples, turns, max(0, int(num_speakers or 0)), _on_refine, cancel_event)
    if progress_cb and native_total:
        total = native_total + max(1, native_total // 8)
        progress_cb(total, total)
    _check_cancel(cancel_event)
    _renumber(turns)
    return turns


def _renumber(turns: list[dict]) -> None:
    """聚类输出的说话人编号是任意的，按首次出现顺序重编号为 0,1,2..."""
    mapping: dict[int, int] = {}
    for t in turns:
        raw = t["speaker"]
        if raw not in mapping:
            mapping[raw] = len(mapping)
        t["speaker"] = mapping[raw]


# ---------- 说话人绑定（纯函数） ----------

def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def bind_speakers(segments: list[dict], turns: list[dict]) -> None:
    """给每个 ASR segment 就地写入 "speaker" 字段。

    取时间重叠最长的说话人（主导说话人）；与所有时间片都无重叠的 segment
    （如静音段误识别）按中点就近归入说话人。turns 为空时不做任何修改。
    """
    if not turns or not segments:
        return
    # 长访谈按时间推进窗口。保留输入序号，重叠时长或距离相同时仍取原先第一条。
    ordered = sorted(enumerate(turns), key=lambda pair: pair[1]["start"])
    nearest = {}
    for i, t in enumerate(turns):
        nearest.setdefault((t["start"] + t["end"]) / 2, i)
    mids = sorted(nearest)
    first = 0
    for seg in sorted(segments, key=lambda s: float(s["start"])):
        start, end = float(seg["start"]), float(seg["end"])
        while first < len(ordered) and ordered[first][1]["end"] <= start:
            first += 1
        best, best_ov = len(turns), 0.0
        for pos in range(first, len(ordered)):
            i, t = ordered[pos]
            if t["start"] >= end:
                break
            ov = _overlap(start, end, t["start"], t["end"])
            if ov > best_ov or (ov == best_ov and ov > 0 and i < best):
                best, best_ov = i, ov
        if best_ov == 0:  # 零重叠：中点就近
            mid = (start + end) / 2
            j = bisect_left(mids, mid)
            best = min((abs(m - mid), nearest[m])
                       for m in mids[max(0, j - 1):j + 1])[1]
        seg["speaker"] = turns[best]["speaker"]


def attach(result: dict, audio, num_speakers: int | None = None,
           progress_cb=None, chunk_progress=None, cancel_event=None, *, split_runner=None) -> int:
    """转写结果就地注入说话人：result["segments"][i]["speaker"]。

    audio 为文件路径或已解码的 16kHz float32 数组；返回说话人数（无有效
    语音时间片时返回 0 且不注入任何字段，下游据此回退无说话人输出）。
    模型缺失时经 ensure_models 自动下载（进度/取消透传）。两个进度回调
    语义不同：progress_cb 报下载字节（done, total），chunk_progress 报
    推理分块进度（processed, total）。
    """
    ensure_models(progress_cb, cancel_event)
    if isinstance(audio, np.ndarray):
        samples = audio
    elif cancel_event is not None:
        samples = _decode_audio(audio, cancel_event=cancel_event)
    else:
        samples = _decode_audio(audio)
    split = split_runner or run
    turns = split(samples, num_speakers, chunk_progress, cancel_event)
    return _attach_turns(result, turns)


def _attach_turns(result, turns):
    if not turns:
        return 0
    bind_speakers(result.get("segments", []), turns)
    # 音频里检测到的说话人数（含未被任何 ASR 段覆盖的说话人）
    return len({t["speaker"] for t in turns})


def transcribe_with_speakers(model, samples, options, num_speakers=None,
                             progress_cb=None, chunk_progress=None, cancel_event=None,
                             *, split_runner=None):
    """一份 PCM 两次推理。仅 GPU Whisper 同时跑 CPU 分离，CPU 引擎避免争抢线程。

    options 内的 progress_cb 报已识别音频秒数，外层两个回调仍分别报下载字节和分离块数。
    """
    _check_cancel(cancel_event)
    if cancel_event is not None and "cancel_event" not in options and isinstance(
            model, (asr_engine.WhisperEngine, asr_engine.SherpaEngine)):
        options = dict(options, cancel_event=cancel_event)
    if (getattr(model, "engine", None) != "whisper"
            or getattr(model, "provider", None) != "cuda"):
        result = model.transcribe(samples, **options)
        _check_cancel(cancel_event)
        return result, attach(result, samples, num_speakers, progress_cb,
                              chunk_progress, cancel_event, split_runner=split_runner)

    ensure_models(progress_cb, cancel_event)
    # 本次识别报错时只停止对应的分离任务，不影响批队列中的后续文件。
    abort = threading.Event()

    class Stop:
        @staticmethod
        def is_set():
            return abort.is_set() or (cancel_event is not None and cancel_event.is_set())

    if Stop.is_set():
        raise DownloadCancelled()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="diarize") as pool:
        future = pool.submit(split_runner or run, samples, num_speakers, chunk_progress, Stop)
        try:
            result = model.transcribe(samples, **options)
            turns = future.result()
            if Stop.is_set():
                raise DownloadCancelled()
        finally:
            abort.set()
    return result, _attach_turns(result, turns)


# ---------- 输出格式（纯函数） ----------

def speaker_label(speaker: int) -> str:
    """说话人编号 → 展示标签（0 起 → 说话人1 起）。"""
    return f"说话人{speaker + 1}"


def subtitle_prefix(speaker: int) -> str:
    """字幕条目的说话人前缀（srt/vtt 文本前拼接）。"""
    return f"{speaker_label(speaker)}: "


def dialogue_text(result: dict) -> str:
    """对话合并式文稿：同一说话人的连续 segment 合并为一段「说话人N: 正文」。

    segments 无 speaker 字段时回退为不带标签的全文拼接（与 result["text"]
    同语义，段间换行）。"""
    out: list[str] = []
    buf_speaker: int | None = None
    buf_texts: list[str] = []
    for seg in result.get("segments", []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = seg.get("speaker")
        if speaker is None:
            # 无说话人信息：逐行输出即可
            out.append(text)
            continue
        if speaker != buf_speaker and buf_texts:
            out.append(_flush(buf_speaker, buf_texts))
            buf_texts = []
        buf_speaker = speaker
        buf_texts.append(text)
    if buf_texts:
        out.append(_flush(buf_speaker, buf_texts))
    return "\n".join(out)


def _flush(speaker: int | None, texts: list[str]) -> str:
    body = _join_texts(texts)
    return f"{speaker_label(speaker)}: {body}" if speaker is not None else body


def has_speaker(result: dict) -> bool:
    """转写结果是否携带说话人信息（输出层据此决定是否启用说话人格式）。"""
    segments = result.get("segments", [])
    return bool(segments) and all("speaker" in s for s in segments)
