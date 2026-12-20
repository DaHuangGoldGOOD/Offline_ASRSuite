"""转写产物逐项提交。仅在写出失败时保留本文件的文本和时间戳，不缓存 PCM。"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import diarize
import pr_xml
import sub_split
import writers


@dataclass(frozen=True)
class Recovery:
    result: dict
    settings: dict
    stem: str
    remaining: tuple[str, ...]
    outputs: tuple[str, ...] = ()


def _prefix(segment):
    if "speaker" in segment:
        return diarize.subtitle_prefix(segment["speaker"]) + segment["text"]
    return segment["text"]


def _subtitles(result, settings):
    return sub_split.split_for_subtitles(result["segments"], max_chars=int(settings.get("sub_max", 16)))


def _timed(segments):
    for segment in segments:
        start = writers._format_timestamp(max(0, segment["start"]), True, ".")
        end = writers._format_timestamp(max(0, segment["end"]), True, ".")
        yield f"{start} → {end}  {_prefix(segment)}"


def _limited(lines, limit=6000):
    parts = []
    for line in lines:
        if len(line) >= limit:
            parts.extend((line[:max(0, limit)], "… 预览已截断，完整内容请打开产物。"))
            break
        parts.append(line)
        limit -= len(line) + 1
    return "\n".join(parts)


def preview(result, settings):
    """对队列中已完成项只存限长预览。时间戳按原始段，字幕按断句设置。"""
    segments = result["segments"]
    order = list(dict.fromkeys(diarize.speaker_label(s["speaker"]) for s in segments
                               if "speaker" in s and s["text"].strip()))
    # 预览只需足够填满一屏及后续滚动。正式写出不截断。
    sample = dict(result, segments=segments[:6001])
    text = diarize.dialogue_text(sample)
    if len(segments) > 6001:
        text += "\n… 预览已截断，完整内容请打开产物。"
    try:
        subtitles = _limited(_timed(_subtitles(sample, settings)))
    except (ValueError, TypeError, KeyError):
        subtitles = "无法生成字幕预览，请检查断句参数。"
    return order, {"text": _limited([text]), "timestamps": _limited(_timed(segments)),
                   "subtitles": subtitles}


def _write(fmt, target, stem, result, st, cache):
    if fmt in ("srt", "vtt", "prxml"):
        if "segments" not in cache:
            cache["segments"] = _subtitles(result, st)
        if fmt == "prxml":
            pr_xml.write_premiere_xml(
                dict(result, segments=cache["segments"]), str(target), stem,
                fps=int(st.get("prfps", 25)), width=int(st.get("prwidth", 1920)),
                height=int(st.get("prheight", 1080)), font=st.get("prfont", "Microsoft YaHei"),
                font_size=int(st.get("prfontsize", 72)), stroke_width=int(st.get("prstroke", 5)))
            return
        if "prefixed" not in cache:
            cache["prefixed"] = [dict(s, text=_prefix(s)) for s in cache["segments"]]
        result = dict(result, segments=cache["prefixed"])
    if fmt == "txt" and diarize.has_speaker(result):
        target.write_text(diarize.dialogue_text(result) + "\n", encoding="utf-8")
    else:
        writers.write(fmt, result, str(target))


def _commit(source: Path, target: Path):
    """仅在目标不存在时发布，兼顾两个窗口同时输出到同一目录。"""
    if os.name == "nt":
        source.rename(target)  # Windows 的 rename 默认不替换已有文件。
    else:
        os.link(source, target)


def _write_cause(exc):
    if getattr(exc, "errno", None) == 28 or getattr(exc, "winerror", None) == 112:
        return "磁盘空间不足"
    if isinstance(exc, PermissionError):
        return "目录无写入权限或文件被占用"
    if isinstance(exc, FileExistsError):
        return "文件名已被占用"
    if isinstance(exc, OSError):
        return "目录或文件名不可用"
    return "格式生成失败"


def retry_write(recovery: Recovery, new_directory):
    """返回累计成功路径、仍未写出的结果或 None、可安全显示的错误。"""
    result, st = recovery.result, recovery.settings
    outdir = Path(new_directory)
    outputs = list(recovery.outputs)
    exts = {fmt: "xml" if fmt == "prxml" else fmt for fmt in recovery.remaining}
    if not exts or not all(f in (*writers.WRITER_FORMATS, "prxml") for f in exts):
        return outputs, recovery, "请检查导出格式。"
    stem = recovery.stem
    try:
        outdir.mkdir(parents=True, exist_ok=True)
        number = 1
        while any(os.path.lexists(outdir / f"{stem}.{ext}") for ext in exts.values()):
            number += 1
            stem = f"{recovery.stem} ({number})"
    except (OSError, ValueError) as exc:
        return outputs, recovery, _write_cause(exc) + "。本项已暂存，可换目录重试。"
    failed, cache = {}, {}
    for fmt, ext in exts.items():
        target = outdir / f"{stem}.{ext}"
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=outdir, prefix=".asr-", suffix=".tmp",
                                             delete=False) as stream:
                tmp = Path(stream.name)
            _write(fmt, tmp, stem, result, st, cache)
            _commit(tmp, target)
            outputs.append(str(target))
        except Exception as exc:
            failed[fmt] = _write_cause(exc)
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
    if not failed:
        return outputs, None, ""
    pending = Recovery(result, st, stem, tuple(failed), tuple(outputs))
    detail = "，".join(f"{fmt.upper()} {cause}" for fmt, cause in failed.items())
    return outputs, pending, f"写出未完成 · {detail}。文稿仅暂存在内存，请换目录重试。"

