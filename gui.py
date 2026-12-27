"""离线语音批量转写 GUI 工具。

启动: ASRWrite.exe 或 .venv\\Scripts\\python.exe gui.py
功能: 添加音频/视频文件或整个文件夹 -> 选择引擎/模型/语言/输出格式/输出目录 -> 批量转写，
每个文件的结果（txt/srt/vtt/tsv/json）写入输出目录，列表中实时显示状态与耗时。
支持引擎见 asr_engine.ENGINES：Whisper / SenseVoice / Paraformer / Qwen3-ASR，输出结构统一由
适配层转换为 whisper 风格，字幕断句与 PR XML 导出对所有引擎生效。
"""
if __name__ == "__main__":
    # PyInstaller 子进程必须先分流，避免重新启动 Tk 窗口或重复初始化模型。
    from multiprocessing import freeze_support
    freeze_support()

import json
import os

# 只限制本进程 NumPy 音频预处理的 OpenBLAS 线程。各推理后端另行设定，保留用户覆盖。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # 未安装 tkinterdnd2 时一切照常，只是没有拖拽
    DND_FILES = TkinterDnD = None

# pythonw 启动时 stdout/stderr 为 None，重定向到日志文件，避免模型下载进度条报错
# 打包成 exe 后以 exe 所在目录为根；源码运行时为脚本目录
ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
if sys.stdout is None or sys.stderr is None:
    _log = open(ROOT / "gui.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

# whisper 解码音频依赖 ffmpeg，且要求 PATH 里的可执行文件恰好叫 ffmpeg.exe：
# 源码运行用项目内便携版；打包运行把 imageio_ffmpeg 自带的 exe 复制改名后加入 PATH
try:
    import imageio_ffmpeg
    import shutil
    _ff = Path(imageio_ffmpeg.get_ffmpeg_exe())
    _named = _ff.parent / "ffmpeg.exe"
    if not _named.exists():
        shutil.copy2(_ff, _named)
    os.environ["PATH"] = str(_named.parent) + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass
os.environ["PATH"] = str(ROOT / "ffmpeg" / "bin") + os.pathsep + os.environ.get("PATH", "")

import asr_engine  # 本地模块：ASR 引擎适配层（模型下载/加载/统一转写接口）
import diarize  # 本地模块：说话人分离（转写后处理，引擎无关）
import batch_worker
import batch_widgets as ui

SETTINGS_FILE = ROOT / "gui_settings.json"

MODEL_DIR = asr_engine.MODEL_DIR

PR_FONTS = {"微软雅黑": "Microsoft YaHei", "黑体": "SimHei", "宋体": "SimSun",
            "楷体": "KaiTi", "仿宋": "FangSong"}
# 语言列表按引擎不同，见 asr_engine.ENGINES[engine]["languages"]（切换引擎时联动刷新）
FORMATS = [("txt", "txt 纯文本"), ("srt", "srt 字幕"), ("vtt", "vtt 字幕"),
           ("tsv", "tsv 表格"), ("json", "json"), ("prxml", "PR XML (Premiere轨道)")]
# 说话人分离的人数选项（下拉显示文案 → 人数；0 = 自动聚类）
SPEAKER_CHOICES = [("自动", 0), ("2 人", 2), ("3 人", 3), ("4 人", 4),
                   ("5 人", 5), ("6 人", 6)]
_SPEAKER_COUNTS = dict(SPEAKER_CHOICES)
MEDIA_EXTS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff",
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts", ".wmv",
}

ST_PENDING = "待处理"
ST_RUNNING = "转写中"
ST_DONE = "完成"
ST_FAILED = "失败"
ST_SKIPPED = "已跳过"


ST_CANCELLED = "已取消"


def defaults():
    return dict(engine="sensevoice", model="", language="", task="transcribe",
                formats=["txt", "srt"], outdir=str(ROOT / "outputs"), prompt="",
                prfps=25, prfont="Microsoft YaHei", prfontsize=72, prstroke=5,
                prwidth=1920, prheight=1080, sub_max=16, diarize=False,
                diarize_speakers=0, device="cuda", strict_gpu=False)


def load_settings() -> dict:
    cfg = defaults()
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8-sig"))
        if isinstance(saved, dict):
            # 保留未知字段，坏字段独立回退，避免一个损坏的布尔值阻断整个程序。
            for key, value in saved.items():
                if key not in cfg or type(value) is type(cfg[key]):
                    cfg[key] = value
            cfg["formats"] = [k for k, _ in FORMATS if k in cfg["formats"]] or ["txt"]
            if cfg["task"] not in ("transcribe", "translate"):
                cfg["task"] = "transcribe"
    except (OSError, ValueError):
        pass
    return cfg


def _clock(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}:" if hours else "") + f"{minutes:02}:{seconds:02}"


def _preference(st):
    if st["engine"] != "whisper":
        return "CPU · 引擎默认"
    if st.get("device") == "cpu":
        return "CPU · 按设置"
    return "仅用 GPU" if st.get("strict_gpu") else "优先 GPU"


def _device_text(info, st):
    if not info:
        return _preference(st) + " · 尚未验证"
    if info["actual"] == "cuda":
        device = "GPU"
    elif info.get("reason_code") or info.get("reason"):
        if st.get("strict_gpu") and st.get("device") == "cuda":
            return "GPU 不可用 · 本批暂停"
        device = "CPU · 显卡回退"
    else:
        device = "CPU · " + ("按设置" if st["engine"] == "whisper" else "引擎默认")
    return device + (" · 推理已验证" if info.get("stage") == "verified" else " · 等待首次推理")


def _summary(st):
    who = (f"{st['diarize_speakers']} 人" if st["diarize_speakers"] else "自动区分说话人")
    action = "英译" if st["task"] == "translate" else "原文"
    formats = " + ".join(x.upper() for x in st["formats"]) or "未选格式"
    return "  ·  ".join((action, who if st["diarize"] else "不分说话人", formats))


def _record(st):
    if not st:
        return "尚未开始"
    language = st["language"] or "自动"
    prompt = st["prompt"] or "无"
    lines = [f'{asr_engine.engine_label(st["engine"])}  {st["model"]} · {language} · {_preference(st)}',
             _summary(st), f"提示词 / 热词  {prompt}", f'输出目录  {st["outdir"]}']
    if st.get("clip_seconds"):
        lines.append(f'只转写开头 {st["clip_seconds"]} 秒')
    if any(fmt in st["formats"] for fmt in ("srt", "vtt", "prxml")):
        lines.append(f'字幕上限  {st["sub_max"]} 字')
    if "prxml" in st["formats"]:
        lines.append(f'PR  {st["prwidth"]} × {st["prheight"]} · {st["prfps"]} fps · '
                     f'{st["prfont"]} {st["prfontsize"]} · 描边 {st["prstroke"]}')
    return "\n".join(lines)


def _missing(st):
    missing = list(asr_engine.missing_components(st["engine"], st["model"]))
    if st.get("diarize") and not diarize.downloaded():
        missing.append("说话人分离模型")
    return missing


def _new_file(path):
    return dict(path=path, status=ST_PENDING, elapsed="", outputs=[], error="",
                recovery=None, preview={}, settings={}, duration=0., detected=0, labels=0,
                order=[], asr_seconds=0.)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("离线语音转写  2.0  ·  ASRWrite")
        self.model = self.loaded_model_name = self.worker = None
        self.stop_event = threading.Event()
        self.cancel_event = threading.Event()
        self.msg_q = queue.Queue()
        self.files = []
        self.running = self._retrying = self._closing = False
        self._selected = self._active = None
        self._downloading = self._writing = False
        self._phase = self._last_error = ""
        self._device_info = {}
        self._last_load = self._last_asr = 0.
        self._batch = {}
        self._loading_settings = True
        self._layout = None
        self.settings = s = {**defaults(), **load_settings()}
        if s["engine"] not in asr_engine.ENGINES:
            s["engine"] = "whisper"
        if s["device"] not in ("cuda", "cpu"):
            s["device"] = "cuda"
        if not isinstance(s["formats"], list):
            s["formats"] = ["txt"]
        self._engine_key = s["engine"]
        ui.build(self, s, FORMATS, PR_FONTS, _SPEAKER_COUNTS,
                 {asr_engine.engine_label(k): k for k in asr_engine.ENGINES})
        self._load_controls(s)
        for var in (self.var_device, self.var_strict, self.var_task, self.var_diarize,
                    *self.var_fmt.values()):
            var.trace_add("write", self._options_changed)
        self._loading_settings = False
        self._set_running_ui(False)
        self._render()
        self._enable_drag_drop()
        self.root.bind("<Control-o>", lambda _: self._add_files_dlg())
        self.root.bind("<Control-Return>", lambda _: self._start())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._poll)

    def _resize(self, _event=None):
        narrow = self.workspace.winfo_width() < ui.px(self.root, 846)
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        content_h = max(height, ui.px(self.root, 440 if narrow else 230))
        self.canvas.itemconfigure(self.span, width=width, height=content_h)
        self.canvas.configure(scrollregion=(0, 0, width, content_h))
        if content_h > height:
            self.scroll.pack(side="right", fill="y", before=self.canvas)
        else:
            self.scroll.pack_forget()
            self.canvas.yview_moveto(0)
        if narrow == self._layout:
            return
        self._layout = narrow
        self.content.columnconfigure(0, weight=1, uniform="cols")
        self.content.columnconfigure(1, weight=0 if narrow else 1, uniform="cols" if not narrow else "")
        self.content.rowconfigure(0, weight=1, uniform="rows")
        self.content.rowconfigure(1, weight=1 if narrow else 0, uniform="rows" if narrow else "")
        self.queue_pane.grid(row=0, column=0, sticky="nsew", padx=(0, 0 if narrow else 9))
        self.detail_pane.grid(row=int(narrow), column=int(not narrow), sticky="nsew",
                              padx=(0 if narrow else 9, 0), pady=(5 if narrow else 0, 0))

    def _on_wheel(self, event):
        if str(event.widget).startswith(str(self.content)) and not isinstance(
                event.widget, (tk.Text, ttk.Treeview)):
            self.canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")

    def _scroll_to_focus(self, event):
        if not self.scroll.winfo_manager() or not str(event.widget).startswith(str(self.content)):
            return
        target = event.widget
        y = target.winfo_rooty() - self.canvas.winfo_rooty()
        if y < 0 or y + target.winfo_height() > self.canvas.winfo_height():
            top = target.winfo_rooty() - self.content.winfo_rooty()
            self.canvas.yview_moveto(max(0, top - 12) / max(1, self.content.winfo_height()))

    def _settings(self):
        self.options.transient(self.root)
        self.options.deiconify()
        self.options.lift()
        self.options.focus_set()

    def _load_controls(self, st):
        self._loading_settings = True
        self._engine_key = st["engine"]
        self.var_engine.set(asr_engine.engine_label(self._engine_key))
        self._refresh_model_labels()
        self._select_model_key(st["model"] or asr_engine.default_model(self._engine_key))
        langs = asr_engine.engine_languages(self._engine_key)
        self.cmb_lang["values"] = [d for d, _ in langs]
        self.cmb_lang.set(next((d for d, c in langs if c == st["language"]), langs[0][0]))
        self.var_device.set(st["device"])
        self.var_strict.set(st["strict_gpu"])
        self.var_task.set(st["task"])
        self.var_prompt.set(st["prompt"])
        self.var_outdir.set(st["outdir"])
        self.var_diarize.set(st["diarize"])
        self.cmb_speakers.set(next((d for d, n in SPEAKER_CHOICES
                                    if n == st["diarize_speakers"]), "自动"))
        for key, var in self.var_fmt.items():
            var.set(key in st["formats"])
        self.var_prfont.set(next((k for k, v in PR_FONTS.items()

                                  if v == st["prfont"]), "微软雅黑"))
        self.var_prsize.set(st["prfontsize"])
        self.var_prstroke.set(st["prstroke"])
        self.var_prwidth.set(st["prwidth"])
        self.var_prheight.set(st["prheight"])
        self.var_prpreset.set(f'{st["prwidth"]} × {st["prheight"]}')
        self.cmb_prfps.set(str(st["prfps"]))
        self.var_submax.set(st["sub_max"])
        self._loading_settings = False
        self._options_changed()

    def _preset(self, name):
        if self.running:
            return
        self._loading_settings = True
        self.var_diarize.set(name == "多人访谈")
        for key, var in self.var_fmt.items():
            var.set(key == ("srt" if name == "视频字幕" else "txt"))
        self._loading_settings = False
        self._options_changed()

    def _model_changed(self, _event=None):
        self._select_model_key(self._selected_model_key())
        self._options_changed()

    def _options_changed(self, *_):
        if self._loading_settings or self.running:
            return
        self._loading_settings = True
        try:
            self._apply_engine_capabilities()
            whisper = self._engine_key == "whisper"
            self.lbl_pref.config(text="GPU 未通过加载时，默认改用 CPU 并提醒。" if whisper
                                 else "此引擎使用 CPU，保留 Whisper 的设备偏好。")
            for w in (self.rbtn_cpu, self.rbtn_gpu):
                w.config(state="normal" if whisper else "disabled")
            self.chk_strict.config(state="normal" if whisper and self.var_device.get() == "cuda"
                                   else "disabled")
            self.cmb_speakers.config(state="readonly" if self.var_diarize.get() else "disabled")
            self._toggle_panels()
            st = self._current_settings()
            missing = _missing(st)
            summary = "  ·  ".join(("缺少" + "、".join(missing) if missing else "模型齐备",
                                    _preference(st), _summary(st)))
            self.lbl_config.config(text=summary, foreground=ui.WARN if missing else ui.MUTED)
            if self._batch:
                self.lbl_device.config(text="上批  " + _device_text(self._device_info, self._batch))
            else:
                self.lbl_device.config(text=_device_text({}, st))
        finally:
            self._loading_settings = False

    def _toggle_panels(self):
        for pane in (self.prompt_panel, self.sub_panel, self.pr_panel):
            pane.pack_forget()
        if asr_engine.ENGINES[self._engine_key]["supports_prompt"]:
            self.prompt_panel.pack(fill="x")
        if any(self.var_fmt[k].get() for k in ("srt", "vtt", "prxml")):
            self.sub_panel.pack(fill="x")
        if self.var_fmt["prxml"].get():
            self.pr_panel.pack(fill="x")

    def _enable_drag_drop(self):
        """整个窗口都可拖入文件/文件夹；未安装 tkinterdnd2 时静默跳过。"""
        if TkinterDnD is None:
            return

        def register(widget):
            try:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_drop)
            except (tk.TclError, AttributeError):
                return  # 该环境不支持 tkdnd（如混用普通 Tk root）
            for child in widget.winfo_children():
                register(child)

        register(self.root)

    def _on_drop(self, event):
        if self.running:
            return
        try:
            paths = [Path(p) for p in self.root.tk.splitlist(event.data)]
        except Exception:
            return
        files: list[str] = []
        skipped = 0
        for p in paths:
            if p.is_dir():
                files += self._media_in_dir(str(p))
            elif p.suffix.lower() in MEDIA_EXTS:
                files.append(str(p))
            else:
                skipped += 1
        before = len(self.files)
        self._add_paths(files)
        added = len(self.files) - before
        if skipped and not added and not self._batch:
            self.lbl_status.config(text=f"忽略 {skipped} 个非音视频文件")

    def _media_in_dir(self, d: str) -> list[str]:
        return sorted(str(p) for p in Path(d).rglob("*")
                      if p.suffix.lower() in MEDIA_EXTS and p.is_file())

    # ---------------- 引擎与模型下拉框 ----------------

    def _on_engine_changed(self, _event=None):
        self._engine_key = self._engine_map.get(self.var_engine.get(), "whisper")
        self._refresh_model_labels()
        self._select_model_key(asr_engine.default_model(self._engine_key))
        # 语言列表随引擎联动：原语言不被新引擎支持时回退自动检测
        langs = asr_engine.engine_languages(self._engine_key)
        self.cmb_lang["values"] = [d for d, _ in langs]
        if self.cmb_lang.get() not in [d for d, _ in langs]:
            self.cmb_lang.set(langs[0][0])
        self._options_changed()

    def _apply_engine_capabilities(self):
        """按引擎注册表的能力标志置灰：提示词引导（Whisper/Qwen3 热词）与英译（仅 Whisper）。"""
        caps = asr_engine.ENGINES[self._engine_key]
        self.rbtn_translate.config(
            state="normal" if caps["supports_translate"] else "disabled")
        self.ent_prompt.config(
            state="normal" if caps["supports_prompt"] else "disabled")
        if not caps["supports_translate"]:
            self.var_task.set("transcribe")
        if not caps["supports_prompt"]:
            self.lbl_prompt_hint.config(text="Whisper 支持提示词，Qwen3 支持热词")
        elif self._engine_key == "qwen3":
            self.lbl_prompt_hint.config(text="Qwen3 引擎：逗号分隔热词（如：Arc,PTT）")
        else:
            self.lbl_prompt_hint.config(text="可引导专有名词/标点风格")

    def _select_model_key(self, key: str):
        models = asr_engine.ENGINES[self._engine_key]["models"]
        self.model_key = key if key in models else asr_engine.default_model(self._engine_key)
        for display, k in self._model_map.items():
            if k == self.model_key:
                self.var_model.set(display)
                return

    def _selected_model_key(self) -> str:
        return self._model_map.get(self.var_model.get(), self.model_key)

    def _refresh_model_labels(self):
        """按当前引擎重建模型下拉项，标出哪些已下载；下载完成后再次调用以刷新标记。"""
        engine = self._engine_key
        key = self._model_map.get(self.var_model.get())
        if key not in asr_engine.ENGINES[engine]["models"]:
            key = asr_engine.default_model(engine)
        self._model_map = {model_display(engine, m): m
                           for m in asr_engine.ENGINES[engine]["models"]}
        self.cmb_model["values"] = list(self._model_map)
        self._select_model_key(key)

    # ---------------- PR XML 参数面板 ----------------

    def _pr_preset_chosen(self, _event=None):
        v = self.var_prpreset.get()
        if "×" in v:
            w, h = v.split("×")
            self.var_prwidth.set(w.strip())
            self.var_prheight.set(h.strip())

    def _pr_style(self) -> dict:
        def num(var, lo, hi, default):
            try:
                v = int(float(str(var.get()).strip()))
            except (TypeError, ValueError, OverflowError):
                return default
            return max(lo, min(hi, v))

        return {
            "prfont": PR_FONTS.get(self.var_prfont.get(), "Microsoft YaHei"),
            "prfontsize": num(self.var_prsize, 8, 500, 72),
            "prstroke": num(self.var_prstroke, 0, 100, 5),
            "prwidth": num(self.var_prwidth, 16, 8192, 1920) // 2 * 2,
            "prheight": num(self.var_prheight, 16, 8192, 1080) // 2 * 2,
            "prfps": num(self.cmb_prfps, 1, 120, 25),
            "sub_max": num(self.var_submax, 8, 200, 16),
        }

    # ---------------- 文件列表 ----------------

    def _add_paths(self, paths: list[str]):
        if self.running:
            return
        before = len(self.files)
        known = {f["path"].casefold() for f in self.files}
        for path in paths:
            path = str(path)
            if path.casefold() not in known:
                self.files.append(_new_file(path))
                known.add(path.casefold())
        if len(self.files) > before:
            self._reindex(before)

    def _add_files_dlg(self):
        if self.running:
            return
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTS))
        paths = filedialog.askopenfilenames(
            title="选择音频/视频文件",
            filetypes=[("音视频文件", exts), ("所有文件", "*.*")])
        self._add_paths(list(paths))

    def _add_dir_dlg(self):
        if self.running:
            return
        d = filedialog.askdirectory(title="选择文件夹（递归扫描其中的音视频文件）")
        if not d:
            return
        found = self._media_in_dir(d)
        if not found:
            messagebox.showinfo("提示", "该文件夹（含子目录）里没有找到常见音视频文件。")
            return
        self._add_paths(found)

    def _pick_outdir(self):
        d = filedialog.askdirectory(title="选择输出目录", initialdir=self.var_outdir.get())
        if d:
            self.var_outdir.set(d)

    def _current_settings(self) -> dict:
        st = {
            "engine": self._engine_key,
            "device": self.var_device.get(),
            "strict_gpu": self.var_strict.get(),
            "model": self._selected_model_key(),
            "language": dict(asr_engine.engine_languages(self._engine_key)).get(
                self.cmb_lang.get(), ""),
            "task": self.var_task.get(),
            "formats": [k for k, v in self.var_fmt.items() if v.get()],
            "outdir": self.var_outdir.get(),
            "prompt": self.var_prompt.get().strip(),
            "diarize": bool(self.var_diarize.get()),
            "diarize_speakers": _SPEAKER_COUNTS.get(self.cmb_speakers.get(), 0),
        }
        st.update(self._pr_style())
        return st


    def _held(self):
        return next((i for i, f in enumerate(self.files) if f.get("recovery")), None)

    def _discard(self, ids):
        held = self._held()
        if held is None or held not in ids:
            return True
        return messagebox.askyesno(
            "放弃暂存文稿？", "有一项写出未完成。继续将丢失内存中的文稿，已写出的文件会保留。"
            "\n返回后可选择「换目录重试写出」。", parent=self.root)

    def _remove_selected(self):
        ids = {int(iid) for iid in self.tree.selection()}
        if not self.running and ids and self._discard(ids):
            self.files[:] = [f for i, f in enumerate(self.files) if i not in ids]
            self._reindex()

    def _clear_list(self):
        if not self.running and self._discard(range(len(self.files))):
            self.files.clear()
            self._reindex()

    def _reindex(self, select=0):
        self.tree.delete(*self.tree.get_children())
        for i, f in enumerate(self.files):
            self.tree.insert("", "end", iid=str(i))
            self._paint_row(i)
        if self.files:
            self._focus(select)
        else:
            self._selected = None
        self._render()

    def _paint_row(self, i):
        f = self.files[i]
        name = Path(f["path"]).name
        if f.get("version"):
            name = f'[{f["version"]}]  {name}'
        status = "写出失败" if f.get("recovery") else f["status"]
        self.tree.item(str(i), values=(name, f["elapsed"], status), tags=(f["status"],))

    def _focus(self, i):
        self._selected = i
        self.tree.selection_set(str(i))
        self.tree.focus(str(i))
        self.tree.see(str(i))
        self._show()

    def _selection_changed(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            self._selected = None
        else:
            self._selected = int(self.tree.focus() if self.tree.focus() in sel else sel[0])
        self._show()
        self._buttons()

    def _on_row_open(self, _event=None):
        if self._selected is not None:
            self.tabs.select(3)
            self._show()
            self.views["details"].focus_set()

    def _context(self, event):
        iid = self.tree.identify_row(event.y)
        if iid:
            self._focus(int(iid))
            self._more(event)

    def _more(self, event=None):
        if self._selected is None:
            return
        f = self.files[self._selected]
        m = tk.Menu(self.root, tearoff=False)
        if f["outputs"]:
            for path in f["outputs"]:
                m.add_command(label=f"定位  {Path(path).suffix[1:].upper()}",
                              command=lambda p=path: self._locate(p))
            m.add_separator()
        m.add_command(label="查看参数与文件", command=self._on_row_open)
        if not self.running and f["settings"]:
            m.add_command(label="沿用此项参数", command=lambda: self._load_controls(f["settings"]))
            if self._held() is None:
                m.add_separator()
                m.add_command(label="按原参数试跑前 30 秒",
                              command=lambda: self._rerun(clip=True))
                if asr_engine.ENGINES[f["settings"]["engine"]]["supports_prompt"]:
                    m.add_command(label="清空提示词试跑前 30 秒",
                                  command=lambda: self._rerun(clip=True, blank=True))
        if not self.running and f.get("recovery"):
            m.add_command(label="换目录重试写出", command=self._recover)
        try:
            if event:
                m.tk_popup(event.x_root, event.y_root)
            else:
                m.tk_popup(self.btn_more.winfo_rootx(),
                           self.btn_more.winfo_rooty() + self.btn_more.winfo_height())
        finally:
            m.destroy()

    def _locate(self, path):
        try:
            if not Path(path).exists():
                raise OSError
            subprocess.Popen(["explorer", "/select,", str(Path(path).absolute())])
        except OSError:
            messagebox.showerror("无法定位", "文件已移动，或无法打开资源管理器。", parent=self.root)

    def _open_outdir(self):
        if self.running:
            path = self._batch["outdir"]
        elif self._selected is not None and self.files[self._selected]["outputs"]:
            path = Path(self.files[self._selected]["outputs"][-1]).parent
        else:
            path = self.var_outdir.get()
        try:
            outdir = Path(path)
            outdir.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["explorer", str(outdir.absolute())])
        except (OSError, ValueError):
            messagebox.showerror("无法打开目录", "请检查目录和写入权限。", parent=self.root)

    def _show(self):
        if self._selected is None:
            self.lbl_name.configure(text="文件详情")
            self.lbl_detail.configure(text="选择文件后查看进度、参数或结果。")
            self.tabs.pack_forget()
            self.live.pack_forget()
            return
        f = self.files[self._selected]
        st = f["settings"]
        self.lbl_name.configure(text=Path(f["path"]).name)
        if f["status"] == ST_RUNNING:
            self.tabs.pack_forget()
            self.live.pack(fill="both", expand=True)
            self.lbl_detail.configure(text=_summary(st))
            self._live_progress()
            return
        self.live.pack_forget()
        self.tabs.pack(fill="both", expand=True)
        self.lbl_detail.configure(text=self._metadata(f))
        lines = [f["error"], _record(st), f'源文件  {f["path"]}']
        if f["outputs"]:
            lines.append("已写出 · 更多操作可定位文件\n" + "\n".join(f["outputs"]))
        if f.get("device"):
            lines.append(_device_text(f["device"], st) + f' · 识别耗时 {f["asr_seconds"]:.2f} 秒')
        if f["order"]:
            lines.append("首次出现  " + " → ".join(f["order"]))
        if f.get("previous"):
            lines.append("上次参数\n" + _record(f["previous"]))
        ui.set_text(self.views["details"], "\n\n".join(x for x in lines if x))
        empty = "未检测到可显示的文字。" if f["status"] == ST_DONE else "暂无预览"
        for key in ("text", "timestamps", "subtitles"):
            ui.set_text(self.views[key], f["preview"].get(key) or empty)
        if f["error"] or not f["preview"]:
            self.tabs.select(3)

    @staticmethod
    def _metadata(f):
        fields = [f["status"] if not f.get("recovery") else "写出失败"]
        if f["duration"]:
            fields.append("时长 " + _clock(f["duration"]))
        if f["elapsed"]:
            fields.append("用时 " + f["elapsed"])
        if f["settings"].get("diarize") and f["preview"]:
            fields.append(f'检测 {f["detected"]} 人 · 文稿 {f["labels"]} 人')
        return "  ·  ".join(fields)

    def _render(self):
        for status, color in ((ST_DONE, ui.TEAL), (ST_RUNNING, "#246694"),
                              (ST_FAILED, ui.RED), (ST_CANCELLED, ui.WARN)):
            self.tree.tag_configure(status, foreground=color)
        if self.files:
            self.empty.place_forget()
        else:
            self.empty.place(relx=0, rely=0, y=ui.px(self.root, 30), relwidth=1,
                             relheight=1, height=-ui.px(self.root, 30))
        states = [f["status"] for f in self.files]
        self.lbl_counts.config(text=f"队列 {len(states)}    完成 {states.count(ST_DONE)}    "
                               f"失败 {states.count(ST_FAILED)}    等待 {states.count(ST_PENDING)}    "
                               f"取消 {states.count(ST_CANCELLED)}")
        self._show()
        self._buttons()

    def _buttons(self):
        held = self._held() is not None
        run = self.running
        selected = self._selected is not None
        self.btn_more.config(state="normal" if selected else "disabled")
        self.btn_again.config(state="normal" if selected and not run and not held else "disabled")
        for btn in (self.btn_cancel, self.btn_stop, self.btn_retry, self.btn_recover):
            btn.pack_forget()
        if run and not self._retrying:
            self.btn_stop.pack(side="left", padx=(0, 6))
            self.btn_cancel.pack(side="left")
        elif held:
            self.btn_recover.pack(side="left")
            self.btn_recover.config(state="disabled" if run else "normal")
        else:
            self.btn_retry.pack(side="left")
            self.btn_retry.config(state="normal" if not run and any(
                f["status"] == ST_FAILED for f in self.files) else "disabled")
        self.btn_start.config(state="disabled" if run or held else "normal")

    def _start(self):
        self._begin([i for i, f in enumerate(self.files)
                     if f["status"] in (ST_PENDING, ST_CANCELLED, ST_SKIPPED)])

    def _retry_failed(self):
        self._begin([i for i, f in enumerate(self.files) if f["status"] == ST_FAILED])

    def _rerun(self, clip=False, blank=False):
        if self._selected is None or self.running:
            return
        old = self.files[self._selected]
        st = self._current_settings()
        if clip:
            st = dict(old["settings"], clip_seconds=30)
            if blank:
                st["prompt"] = ""
        self._begin([self._selected], st, rerun=True)

    def _begin(self, ids, st=None, rerun=False):
        if self.running or self._held() is not None:
            return
        if not ids:
            messagebox.showinfo("没有待处理文件", "请添加文件、重新转写选中项，或选择仅重试失败项。",
                                parent=self.root)
            return
        st = dict(st or self._current_settings())
        if not st["formats"] or not st["outdir"].strip():
            messagebox.showwarning("检查转写设置", "请指定保存位置并至少选择一种输出格式。",
                                   parent=self.root)
            return
        missing = _missing(st)
        if missing and not messagebox.askyesno(

                "缺少模型或运行库", "还需补齐" + "、".join(missing) +
                "。是否联网下载这些组件并继续？\n音频和转写内容留在本机。", parent=self.root):
            return
        st["allow_download"] = bool(missing)
        if not asr_engine.ENGINES[st["engine"]]["supports_prompt"]:
            st["prompt"] = ""
        self._warning("")
        self._save_settings(self._current_settings())
        pending = []
        for i in ids:
            f = self.files[i]
            if rerun and (st.get("clip_seconds") or f["status"] == ST_DONE):
                new = _new_file(f["path"])
                new["version"] = "试跑" if st.get("clip_seconds") else "重跑"
                new["previous"] = f["settings"]
                self.files.append(new)
                i = len(self.files) - 1
                self.tree.insert("", "end", iid=str(i))
                f = new
            f.update(status=ST_PENDING, settings=st, error="", elapsed="")
            self._paint_row(i)
            pending.append((i, f["path"]))
        self._batch = st
        self._device_info = {}
        self._last_load = self._last_asr = 0.
        self._phase = "正在准备"
        self._began = self._updated = time.monotonic()
        self._downloading = self._writing = False
        self.stop_event.clear()
        self.cancel_event.clear()
        self.lbl_config.configure(text="  ·  ".join((asr_engine.engine_label(st["engine"]),
                                                    st["model"], _preference(st), _summary(st))),
                                  foreground=ui.MUTED)
        self.lbl_device.configure(text="正在检查显卡加速" if "GPU" in _preference(st) else _preference(st))
        self._focus(ids[0] if not rerun else pending[0][0])
        self._set_running_ui(True, len(pending))
        self._render()
        self.worker = threading.Thread(target=self._work, args=(st, pending, len(pending)),
                                       daemon=True)
        self.worker.start()

    def _set_running_ui(self, running: bool, total: int = 0):
        self.running = running

        def lock(w):
            if w is self.btn_settings_done:
                return
            if isinstance(w, (ttk.Checkbutton, ttk.Radiobutton, ttk.Entry, ttk.Menubutton,
                              ttk.Button)):
                state = "readonly" if isinstance(w, ttk.Combobox) else "normal"
                w.configure(state="disabled" if running else state)
            for child in w.winfo_children():
                lock(child)

        for w in (self.cmb_engine, self.cmb_model, self.cmb_lang, self.ent_outdir, self.btn_pick,
                  self.btn_add_files, self.btn_add_dir, self.btn_remove, self.btn_clear,
                  self.btn_preset, self.options):
            lock(w)
        self.btn_stop.config(state="normal" if running else "disabled")
        self.btn_cancel.config(state="normal" if running else "disabled", text="中止当前文件")
        if running and not self._retrying:
            self.progress.config(maximum=max(1, total), value=0)
            self.lbl_batch.config(text=f"本批  0 / {total}")
        elif not running:
            self._options_changed()
        self._buttons()

    def _work(self, st, pending, total):
        batch_worker.work(self, st, pending, total)

    def _stop(self):
        self.stop_event.set()
        self.btn_stop.config(state="disabled")
        self._tick()

    def _cancel(self):
        self.cancel_event.set()
        self.btn_stop.config(state="disabled")
        self.btn_cancel.config(state="disabled")
        self._tick()

    def _recover(self, directory=None):
        i = self._held()
        if self.running or i is None:
            return
        directory = directory or filedialog.askdirectory(title="选择保存目录 · 只重试未写出的格式",
                                                         parent=self.root)
        if not directory:
            return
        self._focus(i)
        recovery = self.files[i]["recovery"]

        def write():
            try:
                outputs, held, error = batch_worker.retry_write(recovery, directory)
            except Exception:
                outputs, held, error = list(recovery.outputs), recovery, "写出失败，文稿仍在内存中。"
            self.msg_q.put(("recovered", i, outputs, held, error))

        self._retrying = True
        self._set_running_ui(True)
        self.lbl_status.configure(text="正在补写未完成的格式…")
        self.worker = threading.Thread(target=write, daemon=True)
        self.worker.start()

    def _warning(self, text):
        self.lbl_warning.config(text=text)
        if text:
            self.warning.pack(fill="x", before=self.workspace, pady=(0, 5))
        else:
            self.warning.pack_forget()

    def _device(self, info):
        self._device_info = dict(info)
        self.lbl_device.config(text="本批  " + _device_text(info, self._batch))
        if info.get("reason") and not self._batch.get("strict_gpu"):
            self._warning("显卡加速未生效，已改用 CPU。耗时可能增加。")

    def _live_progress(self):
        if self._selected != self._active or self._active is None:
            return
        f = self.files[self._active]
        done, total = f.get("asr", (0, 0))
        asr = self._phase if not total else (
            f"{_clock(done)} / {_clock(total)}   ·   {int(done * 100 / total)}%")
        self.lbl_asr.config(text="语音识别    " + asr)
        self.asr_progress.config(maximum=total or 1, value=done)
        done_chunks, chunks = f.get("split", (0, 0))
        if chunks:
            split = f"CPU  {int(100 * done_chunks / chunks)}%"
        elif not self._batch.get("diarize"):
            split = "未开启"
        elif f.get("split_began") is not None:
            elapsed = _clock(time.monotonic() - f["split_began"])
            split = f"CPU  检测语音区间  {elapsed}  ·  长录音可能需数分钟"
        elif not f.get("duration"):
            split = "等待音频解码"
        else:
            split = "等待语音识别完成"
        self.lbl_split.config(text="说话人分离    " + split)
        self.split_progress.config(maximum=chunks or 1, value=done_chunks)
        now = time.monotonic()
        self.lbl_elapsed.config(text=f"已用 {_clock(now - self._began)}   ·   "
                                f"距上次进展 {int(now - self._updated)} 秒")

    def _tick(self):
        if not self.running or self._retrying:
            return
        phase = self._phase
        if self.cancel_event.is_set():
            if self._downloading:
                phase = "正在取消下载，等待网络分块结束"
            elif self._writing:
                phase = "正在完成写出，之后停止"
            else:
                phase = "正在中止，等待加载或当前片段结束"
        elif self.stop_event.is_set():
            phase = "本文件完成后停止" if self._active is not None else "准备结束后停止"
        self.lbl_status.configure(text=phase + "  ·  " + _clock(time.monotonic() - self._began))
        self._live_progress()

    def _poll(self):
        try:
            while True:
                self._message(self.msg_q.get_nowait())
        except queue.Empty:
            pass
        self._tick()
        if self._closing and not self.running:
            self._closing = False
            if self._on_close():
                return
        self.root.after(80, self._poll)

    def _message(self, msg):
        kind = msg[0]
        self._updated = time.monotonic()
        if kind == "status":
            self._phase = msg[1]
            self._writing = "写出" in msg[1]
            if self._writing:
                self.btn_cancel.config(state="disabled")
        elif kind == "device":
            self._device(msg[1])
            self._last_load = msg[2]
        elif kind == "download_progress":
            self._downloading = True
            detail = f" / {msg[2]/1048576:.1f} MB" if msg[2] else ""
            self._phase = f"下载 {msg[3]} · {msg[1]/1048576:.1f} MB{detail}"
            self.btn_cancel.config(text="取消下载")
        elif kind == "download_end":
            self._downloading = False
            self.btn_cancel.config(text="中止当前文件")
        elif kind == "file_start":
            self._active = i = msg[1]
            self.files[i].update(status=ST_RUNNING, elapsed="", asr=(0, 0), split=(0, 0),
                                 split_began=None, duration=0.)
            self._began = self._updated
            self._writing = False
            if not self.cancel_event.is_set():
                self.btn_cancel.config(state="normal")
            self._paint_row(i)
            self._focus(i)
            self._render()
        elif kind in ("asr", "split"):
            self.files[msg[1]][kind] = msg[2:4]
            if kind == "split" and msg[3] == 0:
                self.files[msg[1]]["split_began"] = self._updated
            if kind == "asr" and msg[2] == msg[3] and self._batch.get("diarize"):
                self._phase = "正在分离说话人"
        elif kind == "duration":
            self.files[msg[1]]["duration"] = msg[2]
        elif kind in ("file_done", "file_fail", "file_cancel"):
            i = msg[1]
            f = self.files[i]
            f["elapsed"] = elapsed_text(msg[2]) if isinstance(msg[2], (float, int)) else msg[2]
            self._active = None
            if kind == "file_cancel":
                f["status"] = ST_CANCELLED
            else:
                failed = kind == "file_fail"
                f.update(msg[4 + failed] if len(msg) > 4 + failed else {})
                f.update(status=ST_FAILED if failed else ST_DONE, error=msg[3] if failed else "",
                         outputs=msg[3 + failed] if len(msg) > 3 + failed else [])
                self._last_asr = f["asr_seconds"]
                if f.get("device"):
                    self._device(f["device"])
                if failed:
                    self._last_error = f["error"]
                    if not f.get("recovery") and self._device_info.get("actual") == "cuda":
                        self._warning("文件转写失败  ·  " + f["error"])
                if self._selected == i:
                    self.tabs.select(3 if failed else 0)
            self._paint_row(i)
            self._render()
        elif kind == "progress":
            self.progress.config(value=msg[1], maximum=msg[2])
            self.lbl_batch.config(text=f"本批  {msg[1]} / {msg[2]}")
        elif kind == "recovered":
            _, i, outputs, recovery, error = msg
            self.files[i].update(outputs=outputs, recovery=recovery, error=error,
                                 status=ST_FAILED if recovery else ST_DONE)
            if error:
                self._last_error = error
            self._paint_row(i)
            self._finish("仍有文件未写出，请查看详情。" if recovery else "所有格式已补写，原文件已保留。")
        elif kind in ("model_fail", "fatal"):
            self._last_error = msg[1]
            label = "模型加载失败" if kind == "model_fail" else "转写中断"
            self._warning(msg[1] if label in msg[1] else f"{label} · {msg[1]}")
            self._finish("本批已停止，请查看原因。")
        elif kind == "download_cancelled":
            self._finish("已取消准备，本批未开始。")
        elif kind in ("stopped", "all_done"):
            title = "已停止" if kind == "stopped" else "本批结束"
            if self._held() is not None:
                title = "写出失败，文稿仅暂存在内存"
            device = " · 已回退 CPU" if self._device_info.get("reason") else ""
            self._finish(f"{title} · 成功 {msg[1]} / 失败 {msg[2]}{device}")

    def _finish(self, text):
        self.lbl_status.config(text=text)
        self.worker = self._active = None
        self._retrying = False
        self._refresh_model_labels()
        self._set_running_ui(False)
        self._render()

    def _diagnostic_text(self):
        st = self._current_settings()
        missing = _missing(st)
        lines = ["ASRWrite 2.0  ·  离线诊断", "",
                 f'当前选择    {asr_engine.engine_label(st["engine"])} {st["model"]}',
                 f"设备偏好    {_preference(st)}",
                 "本地模型    " + ("缺少" + "、".join(missing) if missing else "齐备")]
        if self._batch:
            lines.extend(["", f'最近一批    {self._batch["engine"]} {self._batch["model"]}',
                          f"实际设备    {_device_text(self._device_info, self._batch)}",
                          f"加载用时    {self._last_load:.2f} 秒",
                          f"最近识别    {self._last_asr:.2f} 秒"])
        reason = self._device_info.get("reason")
        if reason:
            lines.extend(["", "设备原因", reason])
            if self._device_info.get("reason_code", "").startswith("dll_"):
                lines.append("补齐配套依赖后，重启程序并用样音验证。")
        if self._last_error:
            lines.extend(["", "最近错误", self._last_error])
        return "\n".join(lines)

    def _diagnose(self):
        win = tk.Toplevel(self.root)
        win.title("本地诊断 · 导出预览")
        win.transient(self.root)
        shell = ttk.Frame(win, padding=12)
        shell.pack(fill="both", expand=True)
        doc = self._diagnostic_text()

        def save():
            target = filedialog.asksaveasfilename(parent=win, defaultextension=".txt",
                                                  initialfile="ASRWrite-诊断.txt")
            if target:
                try:
                    Path(target).write_text(doc, encoding="utf-8")
                except OSError:
                    messagebox.showerror("无法导出", "请换一个目录重试。", parent=win)

        def check():
            if self.running:
                return
            self.model = self.loaded_model_name = None
            self._refresh_model_labels()
            self._options_changed()
            win.destroy()
            self._diagnose()

        foot = ui.row(shell)
        ui.button(foot, "导出这份诊断", save, "right")
        ui.button(foot, "重新检测", check, state="disabled" if self.running else "normal")
        ui.note(shell, text="此处只检查本地文件。下次转写时会重新加载模型、验证设备。").pack(pady=6)
        view = ui.reader(shell, lines=16)
        ui.set_text(view, doc)

    def _save_settings(self, st):
        import tempfile
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=SETTINGS_FILE.parent, delete=False,
                                             mode="w", encoding="utf-8") as output:
                tmp = Path(output.name)
                json.dump({**self.settings, **st}, output, ensure_ascii=False, indent=2)
            tmp.replace(SETTINGS_FILE)
        except OSError:
            self._last_error = "设置保存失败，请检查程序目录的写入权限。"
            self._warning(self._last_error)
            if tmp:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _on_close(self):
        if self.running:
            if not self._closing and messagebox.askokcancel(
                    "退出文件转写", "正在处理。中止当前任务，等待安全停止后退出？"
                    "\n已写出的文件将保留。", parent=self.root):
                self._closing = True
                self._cancel()
            return False
        if not self._discard(range(len(self.files))):
            return False
        self._save_settings(self._current_settings())
        self.root.destroy()
        return True


def elapsed_text(seconds: float) -> str:
    if seconds >= 60:
        return f"{int(seconds // 60)}m{seconds % 60:.0f}s"
    return f"{seconds:.1f}s"


def model_display(engine: str, key: str) -> str:
    """模型在下拉框里的显示文案：标出是否已下载及大小。"""
    info = asr_engine.ENGINES[engine]["models"].get(key, {})
    label = info.get("label", key)
    if asr_engine.is_downloaded(engine, key):
        # 大小统一用注册表标注（whisper 已是 ctranslate2 格式，无 .pt 可 stat）
        return f"✓ {label}  已下载（{info.get('size', '')}）"
    return (f"{label}  未下载（约{info.get('size', '?')}，"
            "开始前确认下载）")


def _benchmark(args):
    """打包验收用。走批量转写的同一条路径，记录冷、热耗时，不保存文稿或改设置。"""
    import tempfile
    from types import SimpleNamespace

    if (len(args) not in (2, 3) or args[0] not in ("whisper", "qwen3")
            or (len(args) == 3 and args[2] != "--diarize")):
        raise ValueError("--benchmark whisper|qwen3 AUDIO [--diarize]")
    engine, path = args[:2]
    key = asr_engine.default_model(engine)
    speakers = "--diarize" in args
    if (not Path(path).is_file() or not asr_engine.is_downloaded(engine, key)
            or (speakers and not diarize.downloaded())
            or (engine == "whisper" and not asr_engine.whisper_backend_available()
                and not asr_engine._runtime_ready())):
        raise RuntimeError("请先准备本地样音、运行库和对应模型。")
    worker = SimpleNamespace(msg_q=queue.Queue(), stop_event=threading.Event(),
                             loaded_model_name=None, model=None)
    with tempfile.TemporaryDirectory() as tmp:
        settings = dict(engine=engine, model=key, language="", task="transcribe",
                        prompt="", formats=["txt"], outdir=tmp, diarize=speakers)
        for mode in ("cold", "warm"):
            start = time.perf_counter()
            App._work(worker, settings, [(0, path)], 1)
            elapsed = time.perf_counter() - start
            while not worker.msg_q.empty():
                msg = worker.msg_q.get_nowait()
                if msg[0] in ("file_fail", "model_fail", "fatal"):
                    raise RuntimeError(msg[3] if msg[0] == "file_fail" else msg[-1])
                if msg[0] == "file_done":
                    size = Path(msg[3][0]).stat().st_size
                    print(f"[benchmark] {engine} {worker.model.provider} {mode} "
                          f"diarize={speakers} total={elapsed:.3f}s file={msg[2]:.3f}s "
                          f"txt_bytes={size}", flush=True)
                    break
            else:
                raise RuntimeError("转写未完成")


def main():
    if sys.argv[1:2] == ["--self-test"]:
        import batch_selftest
        return batch_selftest.run(sys.modules[__name__], sys.argv[2:])
    if sys.argv[1:2] == ["--benchmark"]:
        try:
            _benchmark(sys.argv[2:])
        except Exception as exc:
            print(f"[benchmark] {type(exc).__name__}: {exc}", flush=True)
            raise SystemExit(1)
        return
    if TkinterDnD:
        try:
            root = TkinterDnD.Tk()
        except Exception:  # tkdnd 库缺失/加载失败时降级为普通窗口（只损失拖拽）
            print("[gui] tkdnd 加载失败，拖拽不可用，改用普通窗口")
            root = tk.Tk()
    else:
        root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
