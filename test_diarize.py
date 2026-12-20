"""diarize 单元测试（纯函数 + 模型条目完整性，不触发模型下载/加载/推理）。

运行: .venv\\Scripts\\python -m pytest test_diarize.py -q
      （未装 pytest 时可直接 python test_diarize.py，内置简易 runner）
"""
from pathlib import Path

import diarize
from diarize import (_AUTO_THRESHOLD, MAX_SPEAKERS, _renumber, attach,
                     bind_speakers, dialogue_text, downloaded, has_speaker,
                     run, speaker_label, subtitle_prefix)


# ---------- bind_speakers：按时间重叠绑定主导说话人 ----------

def _turns(*specs):
    return [{"start": s, "end": e, "speaker": n} for s, e, n in specs]


def test_bind_dominant_overlap():
    # segment 跨两个说话人：重叠时间长者胜（4s 对 6s → 说话人 1）
    segs = [{"start": 0.0, "end": 10.0, "text": "一句话跨了两个人"}]
    bind_speakers(segs, _turns((0.0, 4.0, 0), (4.0, 10.0, 1)))
    assert segs[0]["speaker"] == 1


def test_bind_clear_overlap():
    segs = [{"start": 1.0, "end": 3.0, "text": "甲说"}, {"start": 5.0, "end": 7.0, "text": "乙说"}]
    bind_speakers(segs, _turns((0.0, 4.0, 0), (4.5, 8.0, 1)))
    assert [s["speaker"] for s in segs] == [0, 1]


def test_bind_zero_overlap_nearest_midpoint():
    # 与所有时间片都无重叠（静音误识别）：中点就近归入
    segs = [{"start": 9.8, "end": 10.2, "text": "夹缝里的字"}]
    bind_speakers(segs, _turns((0.0, 4.0, 0), (11.0, 15.0, 1)))
    assert segs[0]["speaker"] == 1  # 中点 10.0 离后一片更近


def test_bind_empty_turns_noop():
    segs = [{"start": 0.0, "end": 1.0, "text": "x"}]
    bind_speakers(segs, [])
    assert "speaker" not in segs[0]


def test_renumber_by_first_appearance():
    # 聚类输出编号任意，按时间片首次出现顺序重编号 0,1,...
    turns = _turns((5.0, 6.0, 3), (0.0, 1.0, 7), (7.0, 8.0, 3))
    _renumber(turns)
    assert [t["speaker"] for t in turns] == [0, 1, 0]


# ---------- dialogue_text：对话合并式文稿 ----------

def test_dialogue_merges_consecutive_same_speaker():
    result = {"segments": [
        {"start": 0.0, "end": 2.0, "text": "大家好，", "speaker": 0},
        {"start": 2.0, "end": 4.0, "text": "今天讨论三件事。", "speaker": 0},
        {"start": 4.0, "end": 6.0, "text": "请讲。", "speaker": 1},
    ]}
    assert dialogue_text(result) == "说话人1: 大家好，今天讨论三件事。\n说话人2: 请讲。"


def test_dialogue_english_gets_space():
    # 同说话人跨 segment 的英文边界补空格（沿用 _join_texts 规则）
    result = {"segments": [
        {"start": 0.0, "end": 1.0, "text": "Hello world.", "speaker": 0},
        {"start": 1.0, "end": 2.0, "text": "Ask not.", "speaker": 0},
    ]}
    assert dialogue_text(result) == "说话人1: Hello world. Ask not."


def test_dialogue_without_speaker_falls_back_plain():
    # 无 speaker 字段：回退为不带标签的全文拼接
    result = {"segments": [{"start": 0.0, "end": 1.0, "text": "一句。"},
                           {"start": 1.0, "end": 2.0, "text": "两句。"}]}
    assert dialogue_text(result) == "一句。\n两句。"


def test_dialogue_skips_empty_text():
    result = {"segments": [
        {"start": 0.0, "end": 1.0, "text": "", "speaker": 0},
        {"start": 1.0, "end": 2.0, "text": "  ", "speaker": 0},
        {"start": 2.0, "end": 3.0, "text": "有效。", "speaker": 1},
    ]}
    assert dialogue_text(result) == "说话人2: 有效。"


def test_dialogue_empty_segments():
    assert dialogue_text({"segments": []}) == ""
    assert dialogue_text({}) == ""


# ---------- 标签与格式判定 ----------

def test_labels():
    assert speaker_label(0) == "说话人1"
    assert subtitle_prefix(2) == "说话人3: "


def test_has_speaker():
    assert not has_speaker({"segments": []})
    assert not has_speaker({})
    assert not has_speaker({"segments": [{"start": 0, "end": 1, "text": "x"}]})
    assert has_speaker({"segments": [{"start": 0, "end": 1, "text": "x", "speaker": 0}]})


# ---------- 模型条目完整性与 downloaded 判定 ----------

def test_model_entries_shape():
    # 与 ENGINES 模型条目同约定：sources 里 tarball 必带 members、base 必带 files
    for entry in (diarize._SEGM_ENTRY, diarize._EMBED_ENTRY):
        assert entry["dir"] and entry["files"] and entry["sources"]
        for src in entry["sources"]:
            if "tarball" in src:
                assert "members" in src
                assert set(src["members"].values()) <= set(entry["files"])
            else:
                assert "base" in src and "files" in src
                assert set(src["files"]) == set(entry["files"]) \
                    or set(src["files"]) <= set(entry["files"])


def test_downloaded_flips_with_files():
    # 照 test_is_downloaded_* 样板：补丁 asr_engine.MODEL_DIR 重定向模型目录
    import tempfile
    import asr_engine

    orig = asr_engine.MODEL_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            asr_engine.MODEL_DIR = Path(tmp)
            assert not downloaded()
            for entry in (diarize._SEGM_ENTRY, diarize._EMBED_ENTRY):
                d = Path(tmp) / entry["dir"]
                d.mkdir(parents=True)
                for f in entry["files"]:
                    # onnx 有 100KB 体积门槛，写 300KB 放行
                    (d / f).write_bytes(b"\0" * (300 * 1024))
            assert downloaded()
    finally:
        asr_engine.MODEL_DIR = orig


def test_constants_sane():
    # pyannote 3.0 类别上限；自动聚类阈值（0~1 的 cosine 相似度）
    assert MAX_SPEAKERS == 7
    assert 0.0 < _AUTO_THRESHOLD < 1.0


def test_run_empty_samples():
    import numpy as np
    assert run(np.zeros(0, dtype=np.float32)) == []


def test_attach_no_turns_leaves_result_untouched():
    # 无有效语音（turns 为空）：不注入 speaker 字段、返回 0
    import numpy as np

    orig_run = diarize.run
    orig_ensure = diarize.ensure_models
    orig_decode = diarize._decode_audio
    try:
        diarize.ensure_models = lambda *a, **k: None
        diarize.run = lambda samples, num_speakers=None, progress_cb=None, \
            cancel_event=None: []
        diarize._decode_audio = lambda p: np.zeros(1, dtype=np.float32)
        result = {"segments": [{"start": 0.0, "end": 1.0, "text": "x"}]}
        assert attach(result, "fake.wav") == 0
        assert "speaker" not in result["segments"][0]
    finally:
        diarize.run = orig_run
        diarize.ensure_models = orig_ensure
        diarize._decode_audio = orig_decode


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
