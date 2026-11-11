"""writers.py 与 whisper 官方写出器的逐字节格式对照测试。

需要 whisper 包（全量 venv）做对照；轻量环境里自动跳过对照部分，
只保留格式属性检查。
运行: .venv\\Scripts\\python -m pytest test_writers.py -q
      （未装 pytest 时可直接 python test_writers.py）
"""
import importlib.util
import json

import writers

_RESULT = {
    "text": "大家好。 Hello world, this is a test.",
    "segments": [
        {"start": 0.0, "end": 1.234, "text": " 大家好。"},
        {"start": 1.5, "end": 36.678, "text": " Hello world, this is a test."},
    ],
    "language": "zh",
}


def _has_whisper() -> bool:
    return importlib.util.find_spec("whisper") is not None


def _whisper_output(fmt: str) -> str:
    from whisper.utils import get_writer
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "seg.wav")  # 任意文件名，写出器只取 basename 去后缀
        get_writer(fmt, tmp)(_RESULT, path)
        out = os.path.join(tmp, "seg." + fmt)
        with open(out, encoding="utf-8") as f:
            return f.read()


def _own_output(fmt: str) -> str:
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "seg." + fmt)
        writers.write(fmt, _RESULT, out)
        with open(out, encoding="utf-8") as f:
            return f.read()


# ---------- 与官方逐字节一致 ----------

def test_txt_matches_whisper():
    if _has_whisper():
        assert _own_output("txt") == _whisper_output("txt")


def test_srt_matches_whisper():
    if _has_whisper():
        assert _own_output("srt") == _whisper_output("srt")


def test_vtt_matches_whisper():
    if _has_whisper():
        assert _own_output("vtt") == _whisper_output("vtt")


def test_tsv_matches_whisper():
    if _has_whisper():
        assert _own_output("tsv") == _whisper_output("tsv")


def test_json_matches_whisper():
    if _has_whisper():
        assert _own_output("json") == _whisper_output("json")


# ---------- 格式属性（轻量环境也有意义） ----------

def test_srt_format_details():
    srt = _own_output("srt")
    assert "00:00:00,000 --> 00:00:01,234" in srt  # 小时位强制 + 逗号毫秒
    assert "00:00:01,500 --> 00:00:36,678" in srt
    assert srt.splitlines()[0] == "1"  # 序号开头


def test_vtt_format_details():
    vtt = _own_output("vtt")
    assert vtt.startswith("WEBVTT\n")  # 头部
    assert "00:01.500 --> 00:36.678" in vtt  # 小时为 0 时省略 + 点毫秒


def test_tsv_format_details():
    tsv = _own_output("tsv")
    lines = tsv.splitlines()
    assert lines[0] == "start\tend\ttext"
    assert lines[1] == "0\t1234\t大家好。"
    assert lines[2].startswith("1500\t36678\t")


def test_json_roundtrip():
    data = json.loads(_own_output("json"))
    assert data["text"] == _RESULT["text"]
    assert data["segments"][1]["end"] == 36.678


def test_unknown_format_rejected():
    try:
        writers.write("xlsx", _RESULT, "out.xlsx")
        assert False, "应当抛 ValueError"
    except ValueError as e:
        assert "xlsx" in str(e)


if __name__ == "__main__":
    _tests = [(n, f) for n, f in list(globals().items())
              if n.startswith("test_") and callable(f)]
    _failed = 0
    for _name, _fn in _tests:
        try:
            _fn()
            print(f"PASS {_name}")
        except AssertionError as _e:
            _failed += 1
            print(f"FAIL {_name}: {_e}")
    print(f"\n{len(_tests) - _failed}/{len(_tests)} passed")
    raise SystemExit(1 if _failed else 0)
