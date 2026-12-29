"""字幕断句：把 Whisper 的长 segment 拆成适合字幕的短句单元。

Whisper 经常把两三句话拼进同一个 segment（可长达十几秒），直接出字幕
就得一句句手动拆。这里按标点把长句切短：句末标点（。！？…；.）优先，
超长再按逗号等次级标点切，仍超长按空格/定长硬切；每条的时间按字数比例
从原 segment 时间段里分配。

只用于字幕类输出（srt/vtt/prxml）；txt/json/tsv 保持原始分段。
"""
import re

_SENT_END = "。！？!?…；;."
_SENT_SPLIT = re.compile(rf"[^{_SENT_END}]*[{_SENT_END}]+|[^{_SENT_END}]+$")
# 逗号切分层只把次级标点当边界——句末标点在此处是普通字符，
# 否则"以句号结尾的尾巴"两个分支都匹配不上，会被静默丢弃
_CLAUSE_SPLIT = re.compile(r"[^，,、：:]*[，,、：:]+|[^，,、：:]+$")

_MIN_PIECE = 4  # 短于这个字数的碎片并入相邻句，避免一两个字单独成条
_CUT_SLACK = 4  # 硬切容忍度：超过 max+4 才硬切，略微超长但在标点处断开的保留


def _pieces(text: str, pattern: re.Pattern) -> list[str]:
    return [m.group(0) for m in pattern.finditer(text) if m.group(0).strip()]


def _protect_numbers(parts: list[str]) -> list[str]:
    """标点夹在数字中间时（1,000 / 3.5 / 12:30 / 3:2）不拆，把碎片拼回去。"""
    out = []
    for p in parts:
        if (out and p[:1].isdigit() and out[-1][-1:] in (".", ",", ":", "：")
                and out[-1][-2:-1].isdigit()):
            out[-1] += p  # 3.5 / 1,000 / 12:30 的前半
        elif out and out[-1][-1:].isdigit() and p[:1].isdigit():
            out[-1] += p
        else:
            out.append(p)
    return out


def _hard_cut(p: str, max_chars: int) -> list[str]:
    """无切分点的兜底：按空格/定长硬切，只对显著超长（> max+4）的块执行。"""
    out = []
    while len(p) > max_chars + _CUT_SLACK:
        cut = p.rfind(" ", 0, max_chars + 1)  # 有空格优先在空格断
        cut = max_chars if cut <= 0 else cut
        # 短片段可能还会合并，先保留原有的单词边界。
        out.append(p[:cut + 1] if p[cut] == " " else p[:cut])
        p = p[cut:].lstrip(" ")
    out.append(p)
    return [x for x in out if x]


def _split_long(piece: str, max_chars: int) -> list[str]:
    """按逗号等次级标点切分；没有切分点且显著超长的块再硬切。
    略微超长（≤ max+4）且已落在标点/词边的保留原样，避免句中硬切。"""
    if len(piece) <= max_chars:
        return [piece]
    parts = _protect_numbers(_pieces(piece, _CLAUSE_SPLIT))
    if len(parts) <= 1:
        return _hard_cut(piece, max_chars)
    out = []
    for p in parts:
        out += _hard_cut(p, max_chars)
    return [p for p in out if p]


def _merge_short(pieces: list[str], max_chars: int) -> list[str]:
    """过短碎片并入相邻条目：优先并入更短的邻居，避免拼出超长条。"""
    pieces = list(pieces)
    i = 0
    while i < len(pieces) and len(pieces) > 1:
        if len(pieces[i].strip()) >= _MIN_PIECE:
            i += 1
            continue
        if i == 0:
            pieces[1] = pieces[0] + pieces[1]
            pieces.pop(0)
        elif i == len(pieces) - 1 or len(pieces[i - 1].strip()) <= len(pieces[i + 1].strip()):
            pieces[i - 1] += pieces[i]
            pieces.pop(i)
            i -= 1
        else:
            pieces[i + 1] = pieces[i] + pieces[i + 1]
            pieces.pop(i)
    # 收尾：最后一条仍是碎片时并入前一条（罕见超长也胜过一两个字单独成条）
    if len(pieces) >= 2 and len(pieces[-1].strip()) < _MIN_PIECE:
        pieces[-2] += pieces[-1]
        pieces.pop()
    return [p.strip() for p in pieces if p.strip()]


def split_text(text: str, max_chars: int = 16) -> list[str]:
    """把一段文本切成若干条字幕文本（不带时间）。"""
    text = text.strip()
    if not text:
        return []
    raw: list[str] = []
    for sent in _pieces(text, _SENT_SPLIT):
        # 句间有空白时不能把 "3. 5" 拼成 "3.5"。合并完短句再去掉字幕首尾空白。
        if raw and sent[0].isspace():
            raw[-1] += " "
        raw += _split_long(sent.strip().strip("，,、：:"), max_chars)
    # 句末英文句点会把 3.5 这类小数切开，只拼回原本相连的数字。
    return _merge_short(_protect_numbers([p for p in raw if p]), max_chars)


def split_for_subtitles(segments: list[dict], max_chars: int = 16) -> list[dict]:
    """输入 whisper 的 segments，输出断句后的字幕条目列表。

    每条为 {"start", "end", "text"}；时间按各条字数占原 segment 字数的
    比例分配，最后一条的结束时间对齐原 segment 结束时间。
    说话人分离时 segment 携带的 "speaker" 字段原样透传（同一原 segment
    拆出的碎片继承同一说话人）。
    """
    subs: list[dict] = []
    max_chars = max(4, int(max_chars))
    for seg in segments:
        text = (seg.get("text") or "").strip()
        try:
            start, end = float(seg["start"]), float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start or not text:
            continue
        pieces = [p for p in split_text(text, max_chars) if p]
        if not pieces:
            continue
        total = sum(len(p) for p in pieces)
        dur = end - start
        acc = start
        for p in pieces:
            piece_end = min(acc + dur * len(p) / total, end)
            piece = {"start": round(acc, 3), "end": round(piece_end, 3), "text": p}
            if "speaker" in seg:
                piece["speaker"] = seg["speaker"]
            subs.append(piece)
            acc = piece_end
        if subs:
            subs[-1]["end"] = round(end, 3)
    return subs
