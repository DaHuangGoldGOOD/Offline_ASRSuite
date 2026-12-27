"""打包验收。以临时配置和输出目录驱动真正的 Tk 队列，不修改日常偏好。"""
import json
from pathlib import Path
import sys
import tempfile
import time


def run(gui, args):
    try:
        if len(args) not in (1, 2) or (len(args) == 2 and args[1] != "--expect-fallback"):
            raise ValueError("--self-test AUDIO [--expect-fallback]")
        with tempfile.TemporaryDirectory(prefix="batch-check-") as tmp:
            _exercise(gui, Path(args[0]), Path(tmp), "--expect-fallback" in args)
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)


def _exercise(gui, audio, tmp, expect_fallback):
    import hashlib
    import xml.etree.ElementTree as ET

    if (not audio.is_file() or not gui.diarize.downloaded()
            or gui.asr_engine.missing_components("whisper", "medium")):
        raise RuntimeError("请先准备本地样音、Whisper Medium、运行库和分离模型。")
    gui.SETTINGS_FILE = tmp / "gui_settings.json"
    gui.SETTINGS_FILE.write_text(json.dumps(dict(engine="whisper", model="medium", language="",
        task="transcribe", formats=["txt", "vtt", "srt", "json", "tsv", "prxml"],
        prompt="", outdir=str(tmp), diarize=True, diarize_speakers=0, device="cuda",
        strict_gpu=False)), encoding="utf-8")

    def unexpected(*a, **kw):
        raise RuntimeError("自检过程中出现了未预期的交互窗口")

    for api in ("showinfo", "showwarning", "showerror", "askyesno", "askokcancel"):
        setattr(gui.messagebox, api, unexpected)
    root = gui.TkinterDnD.Tk() if gui.TkinterDnD else gui.tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda kind, value, tb: errors.append(kind.__name__)
    try:
        app = gui.App(root)

        def pump(seconds):
            start = time.monotonic()
            while time.monotonic() - start < seconds:
                root.update()
                time.sleep(.01)
            if errors:
                raise RuntimeError(f"Tk 回调发生错误 {errors}")

        for phase in ("idle", "queued"):
            if phase == "queued":
                app._add_paths([str(audio)])
            print(f"[batch-check] {phase} count={len(app.files)}", flush=True)
            pump(2.)
            if app.model is not None or any(m in sys.modules for m in (
                    "sherpa_onnx", "faster_whisper", "voice_input", "keyboard", "sounddevice", "pystray")):
                raise RuntimeError("批量端启动时意外加载模型后端或输入模块")
        app._start()
        started = time.monotonic()
        last_tick, max_gap = started, 0.
        while app.worker is not None:
            if time.monotonic() - started > 180:
                app.cancel_event.set()
                raise TimeoutError("队列自检超时")
            pump(.03)
            now = time.monotonic()
            if app.files[0].get("split_began") is not None:
                max_gap = max(max_gap, now - last_tick)
            last_tick = now
        print(f"[batch-check] split_ui_max_gap={max_gap:.3f}s", flush=True)
        pump(.2)
        row = app.files[0]
        paths = {Path(p).suffix: Path(p) for p in row["outputs"]}
        if (row["status"] != gui.ST_DONE or len(paths) != 6 or
                any(p.parent != tmp or not p.stat().st_size for p in paths.values())):
            raise RuntimeError("队列未生成六种有效产物")
        if (ET.parse(paths[".xml"]).getroot().tag != "xmeml"
                or not json.loads(paths[".json"].read_text(encoding="utf-8"))["segments"]):
            raise RuntimeError("XML 或 JSON 无效")
        info = app.model.device_info
        if (info["stage"] != "verified" or info["requested"] != "cuda"
                or info["actual"] != ("cpu" if expect_fallback else "cuda")
                or bool(info["reason"]) != expect_fallback):
            raise RuntimeError(f"实际设备与自检预期不符 {info}")
        if float(app.progress.cget("value")) != 1.:
            raise RuntimeError("完成后文件计数未保留")
        if expect_fallback and "CPU" not in app.lbl_warning.cget("text"):
            raise RuntimeError("回退提示未保留到完成")
        print(f"[batch-check] verified provider={info['actual']} reason={info['reason_code'] or '-'} "
              f"formats={len(paths)} detected={row.get('detected')} labels={row.get('labels')} "
              f"txt_sha256={hashlib.sha256(paths['.txt'].read_bytes()).hexdigest()}", flush=True)
    finally:
        root.destroy()
    print("[batch-check] ok", flush=True)

