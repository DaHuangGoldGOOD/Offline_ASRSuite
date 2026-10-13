"""Whisper ASR HTTP 服务。

启动: python server.py [--model medium] [--host 127.0.0.1] [--port 8000]
详见 README.md。
"""
import argparse
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse

import whisper
from whisper.utils import get_writer

import pr_xml  # 本地模块：生成 Premiere 轨道字幕 XML
import sub_split  # 本地模块：字幕断句

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
TEXT_FORMATS = ("txt", "srt", "vtt", "tsv")

state = {
    "model": None,
    "model_name": os.environ.get("WHISPER_MODEL", "medium"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "lock": threading.Lock(),  # whisper 模型不支持并发推理，串行处理请求
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    print(f"Loading Whisper model '{state['model_name']}' on {state['device']} ...")
    state["model"] = whisper.load_model(
        state["model_name"], device=state["device"], download_root=str(MODEL_DIR)
    )
    print("Model ready. Interactive API docs at /docs")
    yield


app = FastAPI(title="Whisper ASR API", version="1.0.0", lifespan=lifespan)


def _run_transcribe(audio_path: str, language, task, initial_prompt) -> dict:
    fp16 = state["device"] == "cuda"
    try:
        with state["lock"]:
            return state["model"].transcribe(
                audio_path,
                language=language,
                task=task,
                fp16=fp16,
                initial_prompt=initial_prompt,
                verbose=None,
            )
    except RuntimeError as e:
        msg = str(e)
        if "Failed to load audio" in msg:
            raise HTTPException(400, "无法解码音频文件，请确认文件完整且为受支持的格式") from e
        if "out of memory" in msg:
            torch.cuda.empty_cache()
            raise HTTPException(503, "GPU 显存不足，请换更小的模型（如 small）或关闭占用显存的程序") from e
        raise


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": state["model_name"],
        "device": state["device"],
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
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
            # 临时输入文件名为 input.*，输出即 tmp_dir/input.{txt|srt|vtt|tsv}
            get_writer(response_format, str(tmp_dir))(write_result, str(tmp_path))
            text = (tmp_dir / f"input.{response_format}").read_text(encoding="utf-8")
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
    parser = argparse.ArgumentParser(description="Whisper ASR HTTP 服务")
    parser.add_argument(
        "--model",
        default=os.environ.get("WHISPER_MODEL", "medium"),
        help="模型名: tiny/base/small/medium/large-v3 及变体，默认 medium",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    state["model_name"] = args.model
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
