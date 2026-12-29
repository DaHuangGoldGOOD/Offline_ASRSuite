"""sub_split 单元测试。

运行: .venv\\Scripts\\python -m pytest test_sub_split.py -q
      （未装 pytest 时可直接 python test_sub_split.py，内置简易 runner）
"""
from sub_split import split_for_subtitles, split_text


def test_short_text_single_piece():
    assert split_text("今天天气很好。") == ["今天天气很好。"]


def test_empty_and_blank():
    assert split_text("") == []
    assert split_text("   ") == []


def test_sentence_end_punctuation_split():
    assert split_text("今天天气很好。我们出去玩吧！") == ["今天天气很好。", "我们出去玩吧！"]


def test_english_period_split():
    assert split_text("Hello world. This is fine.") == ["Hello world.", "This is fine."]


def test_clause_comma_split():
    text = "这句话很长但只有逗号没有句号，所以按逗号切开，字幕就更短了。"
    assert split_text(text) == [
        "这句话很长但只有逗号没有句号，", "所以按逗号切开，", "字幕就更短了。"]


def test_hard_cut_long_run():
    assert split_text("一" * 30, max_chars=16) == ["一" * 16, "一" * 14]


def test_slack_keeps_slightly_over_max():
    # 只超 max+4 以内且无切分点的块保留原样，避免句中硬切
    assert split_text("一" * 18, max_chars=16) == ["一" * 18]


def test_hard_cut_prefers_space_for_english():
    assert split_text("hello world this is a long sentence", max_chars=10) == [
        "hello", "world this", "is a long", "sentence"]


def test_decimal_rejoined_across_sentence_split():
    # 3.5 会被句末英文句点规则切开，靠"数字+数字"碎片拼回
    assert split_text("今天的汇率是3.5，明天会变。") == ["今天的汇率是3.5，明天会变。"]


def test_thousands_separator_protected():
    assert split_text("这次活动共有1,000人参加，非常热闹。") == [
        "这次活动共有1,000人参加，", "非常热闹。"]


def test_sentence_boundary_before_a_number():
    assert split_text("Round 3. 5 players left.") == ["Round 3.", "5 players left."]
    assert split_text("Round 3.5 ended.") == ["Round 3.5 ended."]
    assert split_text("Finished.2026年再见。") == ["Finished.", "2026年再见。"]


def test_short_fragments_keep_word_boundaries_when_merged():
    assert split_text("Hi! Welcome.") == ["Hi! Welcome."]
    assert split_text("All set? OK.") == ["All set? OK."]
    assert split_text("I understand.", max_chars=8) == ["I understand."]
    assert split_text("好！接着说吧。") == ["好！接着说吧。"]


def test_numeric_sentence_boundary_with_speaker_and_timing():
    subs = split_for_subtitles([
        {"start": 1.0, "end": 5.0, "text": "Day 3. 5 more.", "speaker": 0}
    ])
    assert [s["text"] for s in subs] == ["Day 3.", "5 more."]
    assert all(s["speaker"] == 0 for s in subs)
    assert subs[0]["start"] == 1.0 and subs[0]["end"] == subs[1]["start"]
    assert subs[1]["end"] == 5.0


def test_merge_short_into_shorter_neighbor():
    # "哈哈。"不足 4 字，左边 8 字 > 右边 7 字，故并入右侧更短的邻居
    assert split_text("今天天气特别好。哈哈。明天也一样好。") == [
        "今天天气特别好。", "哈哈。明天也一样好。"]


def test_merge_trailing_short():
    assert split_text("今天天气很好。好。") == ["今天天气很好。好。"]


def test_subtitles_time_proportional():
    subs = split_for_subtitles(
        [{"start": 0.0, "end": 2.0, "text": "一二三四五。六七八九十。"}])
    assert [s["text"] for s in subs] == ["一二三四五。", "六七八九十。"]
    assert subs[0]["start"] == 0.0 and subs[0]["end"] == 1.0
    assert subs[1]["start"] == 1.0 and subs[1]["end"] == 2.0
    assert subs[-1]["end"] == 2.0  # 末条结束时间对齐原 segment


def test_subtitles_clamps_min_chars():
    # max_chars=0 被 split_for_subtitles 收敛到 4；硬切尾块可保留到 max+4（此处 8 字）
    subs = split_for_subtitles([{"start": 0.0, "end": 5.0, "text": "一" * 20}],
                               max_chars=0)
    assert [s["text"] for s in subs] == ["一" * 4] * 3 + ["一" * 8]
    assert subs[-1]["end"] == 5.0


def test_subtitles_skips_invalid_segments():
    segs = [
        {"start": 2.0, "end": 1.0, "text": "时间倒置"},
        {"text": "缺时间字段"},
        {"start": 0.0, "end": 1.0, "text": "   "},
        {"start": 0.0, "end": "bad", "text": "坏时间类型"},
        {"start": 0.0, "end": 1.5, "text": "正常的一句。"},
    ]
    subs = split_for_subtitles(segs)
    assert [s["text"] for s in subs] == ["正常的一句。"]


def test_subtitles_passthrough_speaker():
    # 说话人分离：同一原 segment 拆出的碎片继承同一 speaker；无 speaker 的
    # segment 保持无该字段（输出层据此回退无说话人格式）
    subs = split_for_subtitles([
        {"start": 0.0, "end": 2.0, "text": "一二三四五。六七八九十。", "speaker": 0},
        {"start": 2.0, "end": 3.0, "text": "下一句。"},
    ])
    assert all(s["speaker"] == 0 for s in subs[:2])
    assert "speaker" not in subs[2]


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


def test_time_colon_not_split():
    # 时间 12:30 不从冒号处拆成两条（历史已知边界）
    assert split_text("会议定在12:30开始，请准时参加。") == [
        "会议定在12:30开始，", "请准时参加。"]


def test_score_colon_not_split():
    # 比分 3:2 同理
    assert split_text("双方比分是3:2领先，后面的比赛非常精彩。") == [
        "双方比分是3:2领先，", "后面的比赛非常精彩。"]
