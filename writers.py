"""转写结果写出器：逐字节复刻 openai-whisper utils.py 的输出格式。

whisper 包依赖 torch（import whisper 就会拉起 torch），轻量版构建不打包
whisper/torch，因此 txt/srt/vtt/tsv/json 五种格式在这里独立实现，
格式与 whisper 官方写出器完全一致（有对照测试 test_writers.py 锁定）。
结果结构：{"text": str, "segments": [{"start","end","text"}], "language": str}
（词级时间戳 "words" 本项目不使用，不复刻对应分支。）
"""
import json

__all__ = ["write", "WRITER_FORMATS"]

WRITER_FORMATS = ("txt", "srt", "vtt", "tsv", "json")


def _format_timestamp(seconds: float, always_include_hours: bool,
                      decimal_marker: str) -> str:
    """与 whisper.utils.format_timestamp 一致：毫秒四舍五入后逐级借位。"""
    assert seconds >= 0, "non-negative timestamp expected"
    milliseconds = round(seconds * 1000.0)
    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000
    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000
    seconds = milliseconds // 1_000
    milliseconds -= seconds * 1_000
    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return (f"{hours_marker}{minutes:02d}:{seconds:02d}"
            f"{decimal_marker}{milliseconds:03d}")


def _write_txt(result: dict, file) -> None:
    for segment in result["segments"]:
        print(segment["text"].strip(), file=file, flush=True)


def _write_srt(result: dict, file) -> None:
    for i, segment in enumerate(result["segments"], start=1):
        start = _format_timestamp(segment["start"], True, ",")
        end = _format_timestamp(segment["end"], True, ",")
        text = segment["text"].strip().replace("-->", "->")
        print(f"{i}\n{start} --> {end}\n{text}\n", file=file, flush=True)


def _write_vtt(result: dict, file) -> None:
    print("WEBVTT\n", file=file)
    for segment in result["segments"]:
        start = _format_timestamp(segment["start"], False, ".")
        end = _format_timestamp(segment["end"], False, ".")
        text = segment["text"].strip().replace("-->", "->")
        print(f"{start} --> {end}\n{text}\n", file=file, flush=True)


def _write_tsv(result: dict, file) -> None:
    print("start", "end", "text", sep="\t", file=file)
    for segment in result["segments"]:
        print(round(1000 * segment["start"]), file=file, end="\t")
        print(round(1000 * segment["end"]), file=file, end="\t")
        print(segment["text"].strip().replace("\t", " "), file=file, flush=True)


def _write_json(result: dict, file) -> None:
    # whisper 官方用 json.dump(result, file)：默认分隔符的紧凑格式
    json.dump(result, file)


_WRITERS = {"txt": _write_txt, "srt": _write_srt, "vtt": _write_vtt,
            "tsv": _write_tsv, "json": _write_json}


def write(fmt: str, result: dict, output_path: str) -> None:
    """把结果以指定格式写入 output_path（fmt: txt/srt/vtt/tsv/json）。"""
    try:
        writer = _WRITERS[fmt]
    except KeyError:
        raise ValueError(f"不支持的输出格式: {fmt}（可选 {', '.join(WRITER_FORMATS)}）")
    with open(output_path, "w", encoding="utf-8") as f:
        writer(result, f)
