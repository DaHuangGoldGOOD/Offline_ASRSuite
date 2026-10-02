"""把 Whisper 转写结果生成 Premiere Pro 序列 XML（xmeml v5）。

生成的 .xml 在 PR 里通过 文件 > 导入 后会得到一个序列：每条字幕是轨道上
一个独立的文本图形剪辑（GraphicAndType），可以像视频素材一样拖动、裁剪、
双击改字。

结构与内嵌"源文本"参数（UTF-16LE JSON）逐字节复刻自 PR 实际生成的字幕
工程文件。默认样式：微软雅黑 72 号、白字黑描边带阴影、1080p、底部居中；
字体/字号/描边/分辨率/帧率均可由调用方指定。
"""
import base64
import copy
import json
from xml.sax.saxutils import escape

# PR 源文本参数的固定 8 字节头（所有剪辑一致，为反序列化器要求的常量）
_TEXT_PARAM_MAGIC = (0xA92).to_bytes(8, "little")

# 与 PR 实际文件逐字节一致的样式模板；mText 与尺寸/字体等由调用方覆盖
_TEMPLATE_JSON = (
    '{"mTextParam":{"mAlignment":2,"mDefaultRun":[],"mHeight":1080,'
    '"mHindiDigits":false,"mIndic":false,"mIsVerticalText":false,'
    '"mLeading":0,"mLigatures":false,"mRTL":false,"mShadowAngle":135,'
    '"mShadowBlur":0,"mShadowColor":5592405,"mShadowOffset":0,'
    '"mShadowOpacity":100,"mShadowVisible":true,"mStyleSheet":{'
    '"mBaselineShift":{"mParamValues":[[0,0]]},'
    '"mFauxBold":{"mParamValues":[[0,false]]},'
    '"mFauxItalic":{"mParamValues":[[0,false]]},'
    '"mUnderline":{"mParamValues":[[0,false]]},'
    '"mFillColor":{"mParamValues":[[0,16777215]]},'
    '"mFillOverStroke":{"mParamValues":[[0,false]]},'
    '"mFillVisible":{"mParamValues":[[0,true]]},'
    '"mFontName":{"mParamValues":[[0,"Microsoft YaHei"]]},'
    '"mFontSize":{"mParamValues":[[0,72]]},'
    '"mKerning":{"mParamValues":[[0,0]]},'
    '"mStrokeColor":{"mParamValues":[[0,0]]},'
    '"mStrokeVisible":{"mParamValues":[[0,true]]},'
    '"mStrokeWidth":{"mParamValues":[[0,5]]},'
    '"mText":"<TEXT>",'
    '"mTracking":{"mParamValues":[[0,0]]},'
    '"mTsumi":{"mParamValues":[[0,0]]}},'
    '"mTabWidth":400,"mWidth":1536},"mVersion":1}'
)
_TEMPLATE = json.loads(_TEMPLATE_JSON)

_POSITION_VALUE = "-91445760000000000,0.1:0.7466666666666666,0,0,0,0,0,0,5,4,0,0,0,0"


def _source_text_param(text: str, font: str, font_size: int, stroke_width: int,
                       height: int, box_width: int) -> str:
    obj = copy.deepcopy(_TEMPLATE)
    tp = obj["mTextParam"]
    ss = tp["mStyleSheet"]
    tp["mHeight"] = height
    tp["mWidth"] = box_width  # 文本框宽度，默认取帧宽的 80%
    ss["mFontName"]["mParamValues"][0][1] = font
    ss["mFontSize"]["mParamValues"][0][1] = font_size
    ss["mStrokeWidth"]["mParamValues"][0][1] = stroke_width
    ss["mStrokeVisible"]["mParamValues"][0][1] = stroke_width > 0
    ss["mText"] = text
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-16-le"
    )
    return base64.b64encode(_TEXT_PARAM_MAGIC + payload).decode("ascii")


def _rate(tb: int) -> str:
    return f"<rate>\n<ntsc>FALSE</ntsc>\n<timebase>{tb}</timebase>\n</rate>"


def _timecode(tb: int) -> str:
    return (
        "<timecode>\n"
        f"{_rate(tb)}\n<string>00:00:00:00</string>\n<frame>0</frame>\n"
        "<displayformat>NDF</displayformat>\n</timecode>"
    )


def _sample_chars(tb: int, width: int, height: int) -> str:
    return (
        "<samplecharacteristics>\n"
        f"{_rate(tb)}\n<width>{width}</width>\n<height>{height}</height>\n"
        "<pixelaspectratio>Square</pixelaspectratio>\n<anamorphic>FALSE</anamorphic>\n"
        "<fielddominance>none</fielddominance>\n</samplecharacteristics>"
    )


def _clipitem(idx: int, text: str, start: int, end: int, tb: int,
              font: str, font_size: int, stroke_width: int,
              width: int, height: int) -> str:
    dur = end - start
    cid = f"Subtitle_TEXT_{idx}"
    box_width = round(width * 0.8)
    return f"""<clipitem id="{cid}">
<name>{escape(text)}</name>
<enabled>TRUE</enabled>
{_rate(tb)}
<in>1500</in>
<out>{1500 + dur}</out>
<start>{start}</start>
<end>{end}</end>
<pixelaspectratio>Square</pixelaspectratio>
<stillframe>TRUE</stillframe>
<anamorphic>FALSE</anamorphic>
<alphatype>straight</alphatype>
<masterclipid>{cid}-1</masterclipid>
<file id="{cid}">
<name>{cid}</name>
<mediaSource>GraphicAndType</mediaSource>
{_rate(tb)}
{_timecode(tb)}
<media>
<video>
{_sample_chars(tb, width, height)}
</video>
</media>
</file>
<filter>
<effect>
<name>{cid}</name>
<effectid>GraphicAndType</effectid>
<effectcategory>graphic</effectcategory>
<effecttype>filter</effecttype>
<mediatype>video</mediatype>
<pproBypass>false</pproBypass>
<parameter authoringApp="PremierePro">
<parameterid>1</parameterid>
<name>源文本</name>
<value>{_source_text_param(text, font, font_size, stroke_width, height, box_width)}</value>
</parameter>
<parameter authoringApp="PremierePro">
<parameterid>3</parameterid>
<name>Position</name>
<IsTimeVarying>false</IsTimeVarying>
<value>{_POSITION_VALUE}</value>
</parameter>
</effect>
</filter>
</clipitem>"""


def build_premiere_xml(
    segments: list[dict], sequence_name: str = "Whisper字幕",
    fps: int = 25, width: int = 1920, height: int = 1080,
    font: str = "Microsoft YaHei", font_size: int = 72, stroke_width: int = 5,
) -> str:
    tb = int(fps)
    clips = []
    prev_end = 0
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start = max(prev_end, round(seg["start"] * tb))
        end = max(start + 1, round(seg["end"] * tb))
        prev_end = end
        clips.append(_clipitem(len(clips), text, start, end, tb,
                               font, font_size, stroke_width, width, height))

    duration = prev_end
    seq_name = escape(sequence_name, {'"': "&quot;"})
    body = "\n".join(clips)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="5">
<sequence id="{seq_name}">
<updatebehavior>add</updatebehavior>
<name>{seq_name}</name>
<duration>{duration}</duration>
{_rate(tb)}
{_timecode(tb)}
<in>0</in>
<out>{duration}</out>
<width>{width}</width>
<height>{height}</height>
<media>
<video>
<format>
{_sample_chars(tb, width, height)}
</format>
<track>
<enabled>TRUE</enabled>
<locked>FALSE</locked>
</track>
<track>
{body}
<enabled>TRUE</enabled>
<locked>FALSE</locked>
</track>
</video>
</media>
<ismasterclip>FALSE</ismasterclip>
</sequence>
</xmeml>
"""


def write_premiere_xml(
    result: dict, output_path: str, sequence_name: str = "Whisper字幕",
    fps: int = 25, width: int = 1920, height: int = 1080,
    font: str = "Microsoft YaHei", font_size: int = 72, stroke_width: int = 5,
) -> None:
    xml = build_premiere_xml(
        result.get("segments", []), sequence_name, fps, width, height,
        font, font_size, stroke_width,
    )
    with open(output_path, "w", encoding="utf-8-sig") as f:  # BOM 与 PR 实际文件一致
        f.write(xml)
