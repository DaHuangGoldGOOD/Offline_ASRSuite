"""离线 ASR HTTP 服务。

启动: python server.py [--engine whisper] [--model medium] [--host 127.0.0.1] [--port 8000]
引擎可选 whisper / sensevoice / paraformer，加载与转写统一走 asr_engine 适配层。
详见 README.md。
"""
import argparse
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse

import asr_engine  # 本地模块：引擎适配层（下载/加载/统一转写接口）
import writers  # 本地模块：转写结果写出（复刻 whisper 格式，lite 构建零 whisper 依赖）
import pr_xml  # 本地模块：生成 Premiere 轨道字幕 XML
import sub_split  # 本地模块：字幕断句

ROOT = Path(__file__).parent
MODEL_DIR = asr_engine.MODEL_DIR
TEXT_FORMATS = ("txt", "srt", "vtt", "tsv")

state = {
    "model": None,
    "engine": os.environ.get("ASR_ENGINE", "whisper"),
    "model_name": os.environ.get("WHISPER_MODEL", ""),
    "device": "cuda" if asr_engine.whisper_cuda_available() else "cpu",
    "lock": threading.Lock(),  # 模型不支持并发推理，串行处理请求
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine = state["engine"] if state["engine"] in asr_engine.ENGINES else "whisper"
    state["engine"] = engine
    if not state["model_name"]:
        state["model_name"] = asr_engine.default_model(engine)
    if engine == "whisper":
        if not asr_engine.whisper_cuda_available():
            state["device"] = "cpu"
    else:
        # sherpa 系固定 CPU（其 CUDA EP 有正确性问题，见 README「GPU 加速」）
        state["device"] = "cpu"
    print(f"Loading {asr_engine.engine_label(engine)} model "
          f"'{state['model_name']}' on {state['device']} ...")
    state["model"] = asr_engine.load(
        engine, state["model_name"], device=state["device"],
        progress_cb=lambda done, total: print(
            f"downloading {done / (1 << 20):.0f}MB"
            + (f" / {total / (1 << 20):.0f}MB" if total else ""))
    )
    print("Model ready. Interactive API docs at /docs")
    # 实际生效的后端（sherpa 系请求 cuda 失败会回退 cpu）
    state["device"] = getattr(state["model"], "provider", state["device"])
    yield


app = FastAPI(title="Offline ASR API", version="1.1.0", lifespan=lifespan)


def _run_transcribe(audio_path: str, language, task, initial_prompt) -> dict:
    try:
        with state["lock"]:
            # fp16 / 提示词 / 设备差异均由适配层处理；非 Whisper 引擎请求
            # translate 会在适配层抛错，端点层已提前拦截
            return state["model"].transcribe(
                audio_path,
                language=language,
                task=task,
                initial_prompt=initial_prompt,
            )
    except RuntimeError as e:
        msg = str(e)
        if "Failed to load audio" in msg:
            raise HTTPException(400, "无法解码音频文件，请确认文件完整且为受支持的格式") from e
        if "translate" in msg:
            raise HTTPException(400, "translate 任务仅 Whisper 引擎支持") from e
        if "out of memory" in msg:
            if asr_engine.torch_available():
                import torch
                torch.cuda.empty_cache()
            raise HTTPException(503, "GPU 显存不足，请换更小的模型（如 small）或关闭占用显存的程序") from e
        raise


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": state["engine"],
        "model": state["model_name"],
        "device": state["device"],
        "gpu_name": (torch.cuda.get_device_name(0)
                     if asr_engine.torch_available()
                     and asr_engine.whisper_cuda_available()
                     else None),
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(..., description="音频/视频文件"),
    language: str | None = Form(None, description="语言代码，如 zh/en/ja；留空则自动检测"),
    task: str = Form("transcribe", description="transcribe=转写原文, translate=翻译成英语"),
    response_format: str = Form(
        "json", description="json / verbose_json / txt / srt / vtt / tsv / prxml(Premiere轨道XML)"),
    initial_prompt: str | None = Form(None, description="提示词，可引导专有名词/标点风格"),
    fps: int = Form(25, description="prxml 格式的帧率（24/25/30/60）"),
    pr_width: int = Form(1920, description="prxml 视频宽度"),
    pr_height: int = Form(1080, description="prxml 视频高度"),
    pr_font: str = Form("Microsoft YaHei", description="prxml 字体内部名，如 Microsoft YaHei / SimHei"),
    pr_font_size: int = Form(72, description="prxml 字号"),
    pr_stroke_width: int = Form(5, description="prxml 描边宽度，0 为关闭描边"),
    sub_max_chars: int = Form(16, description="字幕单条最大字数（srt/vtt/prxml 断句用）"),
):
    if task not in ("transcribe", "translate"):
        raise HTTPException(400, "task 只能为 transcribe 或 translate")
    if task == "translate" and state["engine"] != "whisper":
        raise HTTPException(400, "translate 任务仅 Whisper 引擎支持，"
                                 "请改用 --engine whisper 启动服务")
    if language and not asr_engine.ENGINES[state["engine"]].get("ignores_language") \
            and not asr_engine.language_supported(state["engine"], language):
        # 各引擎支持的语言不同（如 SenseVoice 只有中英日韩粤），不支持就明确报错，
        # 避免适配层静默回退自动检测产出乱码结果；
        # Paraformer 这类忽略语言参数的引擎不做校验（保持对 Whisper API 客户端兼容）
        supported = [c for _, c in asr_engine.engine_languages(state["engine"]) if c]
        raise HTTPException(
            400,
            f"引擎 {asr_engine.engine_label(state['engine'])} 不支持语言 {language}，"
            "支持: " + ("、".join(supported) if supported else "中英自动混合（无需指定语言）"),
        )
    if response_format not in ("json", "verbose_json", *TEXT_FORMATS, "prxml"):
        raise HTTPException(
            400,
            f"response_format 只能为 {'、'.join(['json', 'verbose_json', *TEXT_FORMATS, 'prxml'])}",
        )

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    tmp_dir = Path(tempfile.mkdtemp(prefix="whisper_api_"))
    tmp_path = tmp_dir / f"input{suffix}"
    try:
        tmp_path.write_bytes(await file.read())
        start = time.time()
        result = await run_in_threadpool(
            _run_transcribe, str(tmp_path), language, task, initial_prompt
        )
        elapsed = time.time() - start

        sub_segs = None
        if response_format in ("srt", "vtt", "prxml"):
            sub_segs = sub_split.split_for_subtitles(
                result.get("segments", []),
                max_chars=max(8, min(200, sub_max_chars)))
        write_result = dict(result, segments=sub_segs) if sub_segs is not None else result
        if response_format == "prxml":
            out_path = tmp_dir / "out.xml"
            pr_xml.write_premiere_xml(
                write_result, str(out_path), Path(file.filename or "subtitle").stem,
                fps=fps, width=pr_width, height=pr_height, font=pr_font,
                font_size=pr_font_size, stroke_width=pr_stroke_width,
            )
            text = out_path.read_text(encoding="utf-8-sig")
        elif response_format in TEXT_FORMATS:
            # 写到独立输出文件再读回（不再依赖 whisper writer 的命名约定）
            out_path = tmp_dir / f"input.{response_format}"
            writers.write(response_format, write_result, str(out_path))
            text = out_path.read_text(encoding="utf-8")
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()

    if response_format in TEXT_FORMATS or response_format == "prxml":
        return PlainTextResponse(text, media_type="text/plain; charset=utf-8")
    if response_format == "json":
        return JSONResponse({"text": result["text"], "elapsed_seconds": round(elapsed, 2)})
    return JSONResponse(
        {
            "text": result["text"],
            "language": result["language"],
            "segments": result["segments"],
            "elapsed_seconds": round(elapsed, 2),
        }
    )


def main():
    parser = argparse.ArgumentParser(description="离线 ASR HTTP 服务")
    parser.add_argument(
        "--engine",
        default=os.environ.get("ASR_ENGINE", "whisper"),
        help=f"识别引擎: {'/'.join(asr_engine.ENGINES)}，默认 whisper（env: ASR_ENGINE）",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("WHISPER_MODEL", ""),
        help="模型名: whisper 为 tiny/base/small/medium 等，"
             "其他引擎见托盘/README；留空用引擎默认档",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.engine not in asr_engine.ENGINES:
        parser.error(f"未知引擎 {args.engine}，可选: {' / '.join(asr_engine.ENGINES)}")
    state["engine"] = args.engine
    state["model_name"] = args.model  # 留空时 lifespan 里取引擎默认档
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
