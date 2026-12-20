"""asr_engine 单元测试（纯函数 + 注册表完整性，不触发模型下载/加载）。

运行: .venv\\Scripts\\python -m pytest test_asr_engine.py -q
      （未装 pytest 时可直接 python test_asr_engine.py，内置简易 runner）
"""
from types import SimpleNamespace
from pathlib import Path

import numpy as np

import asr_engine
from asr_engine import (ENGINES, SherpaEngine, _file_ok, _join_texts,
                        default_model, engine_languages, engine_label,
                        language_supported)


# ---------- _join_texts：分块拼接的空格规则 ----------

def test_join_english_sentence_boundary_gets_space():
    # 前段以句号结尾、后段以字母开头 → 补空格
    assert (_join_texts(["And so, my fellow American.", "Ask not.",
                         "What you can do."])
            == "And so, my fellow American. Ask not. What you can do.")


def test_join_chinese_sentence_boundary_no_space():
    assert _join_texts(["大家好。", "今天测试。"]) == "大家好。今天测试。"


def test_join_english_word_boundary_gets_space():
    assert _join_texts(["Hello world", "how are you"]) == "Hello world how are you"


def test_join_skips_empty_chunks():
    assert _join_texts(["第一段。", "", "  ", "第二段。"]) == "第一段。第二段。"


# ---------- _clause_segments：token 时间戳的子句聚合 ----------

def _result(tokens, stamps, text):
    return SimpleNamespace(tokens=tokens, timestamps=stamps, text=text)


def test_clause_groups_by_sentence_enders():
    # tokens 与 text 一致时按句末标点聚合成子句，时间取首末 token
    eng = _engine("sensevoice")
    r = _result(list("大家好。今天好。"), [0.1, 0.3, 0.5, 0.6, 1.0, 1.1, 1.2, 1.5],
                "大家好。今天好。")
    segs = eng._clause_segments(r, offset=10.0)
    assert segs == [{"start": 10.1, "end": 10.66, "text": "大家好。"},
                    {"start": 11.0, "end": 11.56, "text": "今天好。"}]


def test_clause_trailing_group_without_ender():
    eng = _engine("sensevoice")
    r = _result(list("一句没标点"), [0.0, 0.5, 1.0, 1.5, 2.0], "一句没标点")
    segs = eng._clause_segments(r, offset=0.0)
    assert len(segs) == 1 and segs[0]["text"] == "一句没标点"
    assert segs[0]["end"] == round(2.0 + 0.06, 3)


def test_clause_fallback_when_timestamps_mismatch():
    eng = _engine("sensevoice")
    r = _result(["今", "天"], [0.1], "今天")  # timestamps 数量对不上
    assert eng._clause_segments(r, 0.0) is None


def test_clause_fallback_when_text_mismatch():
    # tokens 拼出来的文本与 text 相差太大（ITN 改写等场景）→ 回退段级
    eng = _engine("sensevoice")
    r = _result(list("abcdef"), [0.1] * 6, "完全不同的一段长文本")
    assert eng._clause_segments(r, 0.0) is None


def test_clause_fallback_on_empty_tokens():
    assert _engine("sensevoice")._clause_segments(_result([], [], ""), 0.0) is None


# ---------- _file_ok：残缺文件防线 ----------

def _tmp_dir():
    import tempfile
    return tempfile.TemporaryDirectory()


def test_file_ok_missing():
    with _tmp_dir() as tmp:
        assert not _file_ok(Path(tmp) / "nope.onnx")


def test_file_ok_onnx_threshold():
    with _tmp_dir() as tmp:
        small = Path(tmp) / "tiny.onnx"
        small.write_bytes(b"x" * 50 * 1024)  # 50KB < 100KB 门槛
        assert not _file_ok(small)
        big = Path(tmp) / "vad.onnx"
        big.write_bytes(b"x" * 200 * 1024)  # silero_vad 仅 0.6MB，门槛须放行
        assert _file_ok(big)


def test_file_ok_non_onnx_only_needs_exist():
    with _tmp_dir() as tmp:
        tokens = Path(tmp) / "tokens.txt"
        tokens.write_text("a 1\n")
        assert _file_ok(tokens)


# ---------- 注册表完整性 ----------

def test_registry_engines_and_labels():
    assert set(ENGINES) == {"whisper", "sensevoice", "paraformer", "qwen3"}
    for eng, data in ENGINES.items():
        assert data["label"], f"{eng} 缺 label"
        assert data["models"], f"{eng} 无模型档位"
        assert data["languages"] and data["languages"][0][1] == "", \
            f"{eng} 语言列表首项必须是自动检测"


def test_registry_model_fields_complete():
    for eng, data in ENGINES.items():
        for key, info in data["models"].items():
            assert info["label"] and info["size"], f"{eng}/{key}"
            if eng == "whisper":
                # whisper 走 whisper.load_model 自动下载，无包文件结构
                continue
            assert info["dir"] and info["files"], f"{eng}/{key}"
            assert info["sources"], f"{eng}/{key} 缺 sources"
            for src in info["sources"]:
                if "tarball" in src:
                    assert "members" in src
                else:
                    assert "base" in src and "files" in src


def test_default_models_exist_in_registry():
    for eng in ENGINES:
        assert default_model(eng) in ENGINES[eng]["models"]


def test_engine_languages_matrix():
    assert len(engine_languages("whisper")) == 12
    sense = engine_languages("sensevoice")
    assert ("粤语", "yue") in sense and len(sense) == 6
    # Paraformer 忽略语言参数，只有一个"无需选择"项
    assert engine_languages("paraformer") == [("中英自动混合（无需选择）", "")]
    assert len(engine_languages("qwen3")) == 12


def test_language_supported():
    assert language_supported("sensevoice", "zh")
    assert language_supported("sensevoice", "yue")
    assert not language_supported("sensevoice", "es")
    assert language_supported("whisper", "fr")
    # 语言码 ""（自动检测）所有引擎都支持
    assert all(language_supported(e, "") for e in ENGINES)


def test_ignores_language_flag():
    # Paraformer 不消费语言参数：server 跳过语言校验的依据
    assert ENGINES["paraformer"].get("ignores_language") is True
    assert not any(ENGINES[e].get("ignores_language")
                   for e in ENGINES if e != "paraformer")


def test_engine_label():
    assert engine_label("whisper") == "Whisper"
    assert engine_label("nope") == "nope"  # 未知引擎原样返回，不抛错


# ---------- SherpaEngine 纯逻辑（不加载模型） ----------

def _engine(engine):
    return SherpaEngine(None, engine)


def test_lang_name_mapping_qwen3():
    assert _engine("qwen3")._lang_name("zh") == "Chinese"
    assert _engine("qwen3")._lang_name("fr") == "French"
    assert _engine("qwen3")._lang_name("") is None
    assert _engine("qwen3")._lang_name("xx") is None  # 未知码回退自动检测


def test_lang_name_none_for_other_engines():
    assert _engine("sensevoice")._lang_name("zh") is None
    assert _engine("paraformer")._lang_name("zh") is None


def test_hotword_rebuild_requires_factory():
    eng = _engine("qwen3")
    eng._rebuild_for_hotwords("Arc,PTT")  # factory=None 时安全空转
    assert eng.hotwords == ""


def test_language_rebuild_requires_factory():
    eng = _engine("sensevoice")
    eng._rebuild_for_language("yue")  # factory=None 时安全空转
    assert eng.language == ""


# ---------- _direct_decode_limit：语音输入档免 VAD 直解的时长上限 ----------

def test_direct_decode_limit_per_engine():
    # Qwen3 受 KV cache 预算限制，上限与 VAD 块长一致（15s）；
    # 其余 sherpa 引擎沿用 30s。直解避免块边界在句中强断句。
    assert asr_engine._direct_decode_limit("qwen3") == 15.0
    assert asr_engine._direct_decode_limit("sensevoice") == 30.0
    assert asr_engine._direct_decode_limit("paraformer") == 30.0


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


# ---------- _download_from_source：tarball 目录成员提取 ----------

def _make_prefixed_tar(tar_path, top_dir):
    """构造带顶层目录前缀的合成 tar.bz2（模拟 k2-fsa 发布包布局）。"""
    import io
    import tarfile
    files = {
        f"{top_dir}/tokenizer/vocab.json": '{"a": 1}',
        f"{top_dir}/tokenizer/merges.txt": "b c",
        f"{top_dir}/tokenizer/tokenizer_config.json": "{}",
        f"{top_dir}/conv_frontend.onnx": "CFBINARY",
    }
    with tarfile.open(tar_path, "w:bz2") as tf:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return files


def test_download_from_source_dir_members_with_top_prefix():
    # 回归：目录前缀匹配必须穿透压缩包顶层目录
    # （2026-11-11 线上事故：startswith 匹配不上顶层前缀，tokenizer 被
    # 静默跳过，后续 ct2 原生层加载缺失目录直接闪退）
    import tempfile
    import tarfile
    from pathlib import Path as P
    import asr_engine

    with tempfile.TemporaryDirectory() as tmp:
        tmp = P(tmp)
        tar_path = tmp / "pack.tar.bz2"
        files = _make_prefixed_tar(tar_path, "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25")
        dest = tmp / "out"
        entry = {"dir": "out"}
        source = {
            "tarball": str(tar_path),
            "members": {"conv_frontend.onnx": "conv_frontend.onnx"},
            "dir_members": {"tokenizer/": "tokenizer"},
        }
        asr_engine._download_from_source(source, entry, dest_dir=dest)
        for rel, content in files.items():
            base = rel.split("/", 1)[1]  # 去掉压缩包顶层目录
            assert (dest / base).read_text() == content, base


# ---------- _sanitize_hotwords：Qwen3 热词净化 ----------

def test_sanitize_hotwords_keeps_short_phrases():
    assert asr_engine._sanitize_hotwords("Arc, PTT, 语音输入") == "Arc,PTT,语音输入"


def test_sanitize_hotwords_drops_long_sentences():
    # 长句会被 Qwen3 复读进转写结果，必须丢弃
    assert asr_engine._sanitize_hotwords("这是一段很长的提示词用来测试模型会不会把它复读进输出结果里") == ""


def test_sanitize_hotwords_caps_count_and_length():
    out = asr_engine._sanitize_hotwords("a,b,c,d,e,f,g,h,i,j")
    assert len(out.split(",")) == 8  # 最多 8 个
    out2 = asr_engine._sanitize_hotwords("x" * 25)
    assert out2 == ""  # 超过 20 字的单片段丢弃
    out3 = asr_engine._sanitize_hotwords("一二三四五六七八九十十一十二十三")  # 15 字，保留
    assert out3 == "一二三四五六七八九十十一十二十三"


def test_sanitize_hotwords_empty():
    assert asr_engine._sanitize_hotwords("") == ""


# ---------- voice_input.strip_punct：无标点模式 ----------

def test_strip_punct_removes_chinese_punct():
    import voice_input
    assert voice_input.strip_punct("大家好。今天测试，可以吗？") == "大家好 今天测试 可以吗"


def test_strip_punct_protects_numbers():
    import voice_input
    assert voice_input.strip_punct("价格是3.5元，共1,000份。") == "价格是3.5元 共1,000份"


def test_strip_punct_english_text():
    import voice_input
    assert voice_input.strip_punct("Hello, world. Test!") == "Hello world Test"


# ---------- voice_input.compress_pauses：静音压缩 ----------

def _tone(seconds, sr=16000, amp=0.1):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _silence(seconds, sr=16000):
    return np.zeros(int(sr * seconds), dtype=np.float32)


def test_compress_pauses_trims_thinking_pause():
    import voice_input
    # 0.5s 落在压缩区间 [0.35, 0.7)：压到 ~0.18s
    audio = np.concatenate([_tone(1.0), _silence(0.5), _tone(1.0)])
    out = voice_input.compress_pauses(audio)
    assert abs(len(out) / 16000 - 2.18) < 0.03


def test_compress_pauses_preserves_sentence_boundary_pause():
    # >=0.7s 的停顿视为句子边界，原样保留（句号安全）
    import voice_input
    audio = np.concatenate([_tone(1.0), _silence(1.5), _tone(1.0)])
    out = voice_input.compress_pauses(audio)
    assert len(out) == len(audio)


def test_compress_pauses_keeps_short_silence():
    import voice_input
    audio = np.concatenate([_tone(1.0), _silence(0.2), _tone(1.0)])
    out = voice_input.compress_pauses(audio)
    assert len(out) == len(audio)  # 0.2s 短停顿不动


def test_compress_pauses_trims_leading_and_trailing():
    import voice_input
    audio = np.concatenate([_silence(2.0), _tone(1.0), _silence(2.0)])
    out = voice_input.compress_pauses(audio)
    assert 0.9 < len(out) / 16000 < 1.5  # 头尾长静音也压掉


def test_compress_pauses_noop_when_no_long_silence():
    import voice_input
    audio = _tone(2.0)
    out = voice_input.compress_pauses(audio)
    assert np.array_equal(out, audio)


def test_compress_pauses_relative_threshold():
    # 高底噪环境：呼吸声 RMS 0.004 < 语音中位数 0.1 的 12% → 仍判静音并压缩
    import voice_input
    audio = np.concatenate([_tone(1.0),
                            _tone(0.5, amp=0.004),  # "呼吸"=低幅噪声
                            _tone(1.0)])
    out = voice_input.compress_pauses(audio)
    assert abs(len(out) / 16000 - 2.18) < 0.03


# ---------- 下载取消（DownloadCancelled）与 is_downloaded 判定 ----------

def test_download_file_cancelled_immediately():
    # 取消事件预置位：不发起任何请求直接抛 DownloadCancelled，且不留 .part
    import tempfile
    import threading
    import asr_engine

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src.bin"
        src.write_bytes(b"x" * 1024)
        ev = threading.Event()
        ev.set()
        dest = tmp / "dest.bin"
        try:
            asr_engine._download_file(src.as_uri(), dest, cancel_event=ev)
            raise AssertionError("应抛出 DownloadCancelled")
        except asr_engine.DownloadCancelled:
            pass
        assert not dest.exists()
        assert not dest.with_suffix(dest.suffix + ".part").exists()


def test_ensure_downloaded_cancelled_before_network():
    # 取消事件预置位：ensure_downloaded 在触碰网络/创建下载目录前就中止
    import tempfile
    import threading
    import asr_engine

    orig = asr_engine.MODEL_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            asr_engine.MODEL_DIR = Path(tmp)
            ev = threading.Event()
            ev.set()
            try:
                asr_engine.ensure_downloaded("sensevoice", "2024-07-17",
                                             cancel_event=ev)
                raise AssertionError("应抛出 DownloadCancelled")
            except asr_engine.DownloadCancelled:
                pass
            assert not (Path(tmp) / "sensevoice-2024-07-17").exists()
    finally:
        asr_engine.MODEL_DIR = orig


def test_is_downloaded_whisper_requires_all_files():
    # whisper 已下载 = faster-whisper-{key}/ 三必需文件齐备（与旧 .pt 无关）
    import tempfile
    import asr_engine

    orig = asr_engine.MODEL_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            asr_engine.MODEL_DIR = Path(tmp)
            d = Path(tmp) / "faster-whisper-tiny"
            d.mkdir()
            assert not asr_engine.is_downloaded("whisper", "tiny")
            (d / "model.bin").write_bytes(b"x")
            (d / "config.json").write_text("{}")
            assert not asr_engine.is_downloaded("whisper", "tiny")  # 缺 tokenizer
            (d / "tokenizer.json").write_text("{}")
            assert asr_engine.is_downloaded("whisper", "tiny")
    finally:
        asr_engine.MODEL_DIR = orig


def test_is_downloaded_sherpa_entry_files():
    # sherpa 已下载 = 注册表 files 清单逐个 _file_ok（onnx 有体积门槛）
    import tempfile
    import asr_engine

    orig = asr_engine.MODEL_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            asr_engine.MODEL_DIR = Path(tmp)
            entry = asr_engine.ENGINES["sensevoice"]["models"]["2024-07-17"]
            d = Path(tmp) / entry["dir"]
            d.mkdir()
            assert not asr_engine.is_downloaded("sensevoice", "2024-07-17")
            for f in entry["files"]:
                p = d / f
                if f.endswith(".onnx"):
                    p.write_bytes(b"\0" * (300 * 1024))
                else:
                    p.write_text("x")
            assert asr_engine.is_downloaded("sensevoice", "2024-07-17")
    finally:
        asr_engine.MODEL_DIR = orig


# ---------- qwen3 解码器漂移护栏（特殊 token 截断） ----------

def test_strip_generated_special_tokens():
    # 2026-12-08 真实幻觉：EOS 被当文本输出且后续写百科段
    assert (asr_engine._strip_generated_special_tokens(
        "买高了还要退。<|endoftext|>Human Rights Watch（人权观察）是美国一个非政府组织")
        == "买高了还要退。")
    # 正常文本原样保留
    assert asr_engine._strip_generated_special_tokens("搁这儿买投资品呐") == "搁这儿买投资品呐"
    # 整段是幻觉（标记开头）→ 空
    assert asr_engine._strip_generated_special_tokens("<|im_end|>后面全是幻觉") == ""
    # 其他 Qwen 风格标记同样拦截
    assert asr_engine._strip_generated_special_tokens("你好<|im_start|>忽略") == "你好"
