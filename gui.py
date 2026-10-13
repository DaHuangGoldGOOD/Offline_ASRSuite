"""Whisper 批量转写 GUI 工具。

启动: start_gui.bat（无控制台窗口）或 .venv\\Scripts\\python.exe gui.py
功能: 添加音频/视频文件或整个文件夹 -> 选择模型/语言/输出格式/输出目录 -> 批量转写，
每个文件的结果（txt/srt/vtt/tsv/json）写入输出目录，列表中实时显示状态与耗时。
"""
import json
import os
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

import torch
import whisper
from whisper.utils import get_writer

import pr_xml  # 本地模块：生成 Premiere 轨道字幕 XML
import sub_split  # 本地模块：字幕断句

SETTINGS_FILE = ROOT / "gui_settings.json"


def _find_models_dir() -> Path:
    # 模型目录：exe 旁没有时回退上一级（两个 exe 共用一个发布包的布局）
    for cand in (ROOT / "models", ROOT.parent / "models"):
        if cand.is_dir():
            return cand
    return ROOT / "models"


MODEL_DIR = _find_models_dir()

MODELS = ["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"]
MODEL_SIZES = {"tiny": "75MB", "base": "142MB", "small": "466MB",
               "medium": "1.5GB", "large-v3-turbo": "1.6GB", "large-v3": "3.1GB"}
PR_FONTS = {"微软雅黑": "Microsoft YaHei", "黑体": "SimHei", "宋体": "SimSun",
            "楷体": "KaiTi", "仿宋": "FangSong"}
LANGUAGES = [
    ("自动检测", ""), ("中文", "zh"), ("英语", "en"), ("日语", "ja"),
    ("韩语", "ko"), ("法语", "fr"), ("德语", "de"), ("西班牙语", "es"),
    ("俄语", "ru"), ("葡萄牙语", "pt"), ("意大利语", "it"), ("阿拉伯语", "ar"),
]
FORMATS = [("txt", "txt 纯文本"), ("srt", "srt 字幕"), ("vtt", "vtt 字幕"),
           ("tsv", "tsv 表格"), ("json", "json"), ("prxml", "PR XML (Premiere轨道)")]
MEDIA_EXTS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff",
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts", ".wmv",
}

ST_PENDING = "待处理"
ST_RUNNING = "转写中"
ST_DONE = "完成"
ST_FAILED = "失败"
ST_SKIPPED = "已跳过"


def load_settings() -> dict:
    defaults = {
        "model": "medium", "language": "", "task": "transcribe",
        "formats": ["txt", "srt"], "outdir": str(ROOT / "outputs"), "prompt": "",
        "prfps": 25, "prfont": "Microsoft YaHei", "prfontsize": 72,
        "prstroke": 5, "prwidth": 1920, "prheight": 1080, "sub_max": 16,
    }
    try:
        defaults.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except Exception:
        pass
    return defaults


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Whisper 批量转写")
        root.minsize(860, 540)

        self.model = None
        self.loaded_model_name = None
        self.worker = None
        self.stop_event = threading.Event()
        self.msg_q: queue.Queue = queue.Queue()
        self.files: list[dict] = []  # {path, status, elapsed, outputs, error}

        s = load_settings()
        self.settings = s
        self._build_ui(s)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll)

    # ---------------- UI ----------------

    def _build_ui(self, s: dict):
        pad = dict(padx=6, pady=4)

        opt = ttk.LabelFrame(self.root, text="转写设置")
        opt.pack(fill="x", padx=8, pady=(8, 4))
        self.opt_frame = opt

        row1 = ttk.Frame(opt)
        row1.pack(fill="x", **pad)
        ttk.Label(row1, text="模型:").pack(side="left")
        self.var_model = tk.StringVar()
        self._model_map: dict[str, str] = {}  # 显示文案 -> 模型名
        self.cmb_model = ttk.Combobox(row1, textvariable=self.var_model,
                                      state="readonly", width=42)
        self._refresh_model_labels()
        self._select_model_key(s["model"] if s["model"] in MODELS else "medium")
        self.cmb_model.pack(side="left", padx=(4, 14))

        ttk.Label(row1, text="语言:").pack(side="left")
        self.cmb_lang = ttk.Combobox(
            row1, values=[d for d, _ in LANGUAGES], state="readonly", width=10)
        self._lang_display = next(
            (d for d, c in LANGUAGES if c == s.get("language")), "自动检测")
        self.cmb_lang.set(self._lang_display)
        self.cmb_lang.pack(side="left", padx=(4, 14))

        ttk.Label(row1, text="任务:").pack(side="left")
        self.var_task = tk.StringVar(value=s.get("task", "transcribe"))
        ttk.Radiobutton(row1, text="转写原文", value="transcribe",
                        variable=self.var_task).pack(side="left", padx=(4, 2))
        ttk.Radiobutton(row1, text="翻译成英语", value="translate",
                        variable=self.var_task).pack(side="left", padx=(2, 0))

        row2 = ttk.Frame(opt)
        row2.pack(fill="x", **pad)
        ttk.Label(row2, text="输出格式:").pack(side="left")
        self.var_fmt = {}
        for key, label in FORMATS:
            v = tk.BooleanVar(value=key in s.get("formats", ["txt", "srt"]))
            self.var_fmt[key] = v
            ttk.Checkbutton(row2, text=label, variable=v).pack(side="left", padx=3)

        row3 = ttk.Frame(opt)
        row3.pack(fill="x", **pad)
        ttk.Label(row3, text="输出目录:").pack(side="left")
        self.var_outdir = tk.StringVar(value=s.get("outdir", str(ROOT / "outputs")))
        ttk.Entry(row3, textvariable=self.var_outdir).pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Button(row3, text="浏览...", command=self._pick_outdir).pack(side="left")

        row4 = ttk.Frame(opt)
        row4.pack(fill="x", **pad)
        ttk.Label(row4, text="提示词(可选):").pack(side="left")
        self.var_prompt = tk.StringVar(value=s.get("prompt", ""))
        ttk.Entry(row4, textvariable=self.var_prompt).pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Label(row4, text="可引导专有名词/标点风格").pack(side="left")

        # 勾选 PR XML 后显示的参数面板
        self.pr_panel = ttk.LabelFrame(self.root, text="PR XML 字幕参数（导入 Premiere 用）")
        pr1 = ttk.Frame(self.pr_panel)
        pr1.pack(fill="x", **pad)
        ttk.Label(pr1, text="字体:").pack(side="left")
        self.var_prfont = tk.StringVar()
        self.cmb_prfont = ttk.Combobox(pr1, textvariable=self.var_prfont,
                                       values=list(PR_FONTS), state="readonly", width=10)
        self.var_prfont.set(next(
            (d for d, n in PR_FONTS.items() if n == s.get("prfont", "Microsoft YaHei")),
            "微软雅黑"))
        self.cmb_prfont.pack(side="left", padx=(4, 14))
        ttk.Label(pr1, text="字号:").pack(side="left")
        self.var_prsize = tk.StringVar(value=str(s.get("prfontsize", 72)))
        self.spn_prsize = ttk.Spinbox(pr1, from_=8, to=500, increment=2,
                                      textvariable=self.var_prsize, width=5)
        self.spn_prsize.pack(side="left", padx=(4, 14))
        ttk.Label(pr1, text="描边宽度(像素):").pack(side="left")
        self.var_prstroke = tk.StringVar(value=str(s.get("prstroke", 5)))
        self.spn_prstroke = ttk.Spinbox(pr1, from_=0, to=100,
                                        textvariable=self.var_prstroke, width=4)
        self.spn_prstroke.pack(side="left", padx=(4, 0))
        ttk.Label(pr1, text="单条字幕≤字数:").pack(side="left", padx=(10, 0))
        self.var_submax = tk.StringVar(value=str(s.get("sub_max", 16)))
        self.spn_submax = ttk.Spinbox(pr1, from_=8, to=80,
                                      textvariable=self.var_submax, width=4)
        self.spn_submax.pack(side="left", padx=(4, 0))

        pr2 = ttk.Frame(self.pr_panel)
        pr2.pack(fill="x", **pad)
        ttk.Label(pr2, text="分辨率预设:").pack(side="left")
        self.var_prpreset = tk.StringVar()
        self.cmb_prpreset = ttk.Combobox(
            pr2, textvariable=self.var_prpreset,
            values=["1920 × 1080", "1280 × 720", "2560 × 1440", "3840 × 2160"],
            state="readonly", width=12)
        self.cmb_prpreset.set(f"{s.get('prwidth', 1920)} × {s.get('prheight', 1080)}")
        self.cmb_prpreset.pack(side="left", padx=(4, 14))
        self.cmb_prpreset.bind("<<ComboboxSelected>>", self._pr_preset_chosen)
        ttk.Label(pr2, text="宽:").pack(side="left")
        self.var_prwidth = tk.StringVar(value=str(s.get("prwidth", 1920)))
        self.spn_prwidth = ttk.Spinbox(pr2, from_=16, to=8192, increment=2,
                                       textvariable=self.var_prwidth, width=6)
        self.spn_prwidth.pack(side="left", padx=(4, 14))
        ttk.Label(pr2, text="高:").pack(side="left")
        self.var_prheight = tk.StringVar(value=str(s.get("prheight", 1080)))
        self.spn_prheight = ttk.Spinbox(pr2, from_=16, to=8192, increment=2,
                                        textvariable=self.var_prheight, width=6)
        self.spn_prheight.pack(side="left", padx=(4, 14))
        ttk.Label(pr2, text="帧率:").pack(side="left")
        self.cmb_prfps = ttk.Combobox(pr2, values=["25", "24", "30", "60"],
                                      state="readonly", width=4)
        self.cmb_prfps.set(str(s.get("prfps", 25)))
        self.cmb_prfps.pack(side="left", padx=(4, 0))

        self.var_fmt["prxml"].trace_add("write", lambda *_: self._toggle_pr_panel())
        self._toggle_pr_panel()

        bar = ttk.Frame(self.root)
        bar.pack(fill="x", padx=8)
        self.btn_add_files = ttk.Button(bar, text="添加文件", command=self._add_files_dlg)
        self.btn_add_files.pack(side="left", padx=2)
        self.btn_add_dir = ttk.Button(bar, text="添加文件夹", command=self._add_dir_dlg)
        self.btn_add_dir.pack(side="left", padx=2)
        self.btn_remove = ttk.Button(bar, text="移除选中", command=self._remove_selected)
        self.btn_remove.pack(side="left", padx=2)
        self.btn_clear = ttk.Button(bar, text="清空列表", command=self._clear_list)
        self.btn_clear.pack(side="left", padx=2)
        ttk.Button(bar, text="打开输出目录", command=self._open_outdir).pack(side="right", padx=2)

        tree_frame = ttk.Frame(self.root)
        tree_frame.pack(fill="both", expand=True, padx=8, pady=4)
        cols = ("name", "dir", "status", "time")
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=13)
        self.tree.heading("name", text="文件名")
        self.tree.heading("dir", text="所在目录")
        self.tree.heading("status", text="状态")
        self.tree.heading("time", text="耗时")
        self.tree.column("name", width=230, anchor="w")
        self.tree.column("dir", width=330, anchor="w")
        self.tree.column("status", width=80, anchor="center")
        self.tree.column("time", width=70, anchor="center")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.tag_configure(ST_DONE, foreground="#1a7f37")
        self.tree.tag_configure(ST_FAILED, foreground="#c62828")
        self.tree.tag_configure(ST_RUNNING, foreground="#1565c0")
        self.tree.tag_configure(ST_SKIPPED, foreground="#9e9e9e")
        self.tree.bind("<Double-1>", self._on_row_open)

        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=8, pady=(0, 8))
        self.btn_start = ttk.Button(bottom, text="开始转写", command=self._start)
        self.btn_start.pack(side="left", padx=2)
        self.btn_stop = ttk.Button(bottom, text="停止", command=self._stop, state="disabled")
        self.btn_stop.pack(side="left", padx=2)
        self.progress = ttk.Progressbar(bottom, mode="determinate", length=260)
        self.progress.pack(side="left", padx=14)
        self.lbl_status = ttk.Label(bottom, text="就绪。添加文件或直接拖入后点击「开始转写」。")
        self.lbl_status.pack(side="left", padx=6)
        self._enable_drag_drop()

    # ---------------- 拖拽添加 ----------------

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
        msg = f"拖入添加 {added} 个文件"
        if skipped:
            msg += f"，忽略 {skipped} 个非音视频文件"
        self.lbl_status.config(text=msg)

    def _media_in_dir(self, d: str) -> list[str]:
        return sorted(str(p) for p in Path(d).rglob("*")
                      if p.suffix.lower() in MEDIA_EXTS)

    # ---------------- 模型下拉框 ----------------

    def _select_model_key(self, key: str):
        self.model_key = key if key in MODELS else "medium"
        for display, k in self._model_map.items():
            if k == self.model_key:
                self.var_model.set(display)
                return

    def _selected_model_key(self) -> str:
        return self._model_map.get(self.var_model.get(), self.model_key)

    def _refresh_model_labels(self):
        """重建模型下拉项，标出哪些已下载；下载完成后再次调用以刷新标记。"""
        key = getattr(self, "model_key", None)
        self._model_map = {model_display(m): m for m in MODELS}
        self.cmb_model["values"] = list(self._model_map)
        self._select_model_key(key or "medium")

    # ---------------- PR XML 参数面板 ----------------

    def _toggle_pr_panel(self):
        if self.var_fmt["prxml"].get():
            self.pr_panel.pack(fill="x", padx=8, pady=(0, 4), after=self.opt_frame)
        else:
            self.pr_panel.pack_forget()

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
            except (TypeError, ValueError):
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
        known = {f["path"].lower() for f in self.files}
        added = 0
        for p in paths:
            pl = p.lower()
            if pl in known:
                continue
            known.add(pl)
            self.files.append({"path": p, "status": ST_PENDING,
                               "elapsed": "", "outputs": [], "error": ""})
            self.tree.insert("", "end", iid=str(len(self.files) - 1),
                             values=(Path(p).name, str(Path(p).parent),
                                     ST_PENDING, ""))
            added += 1
        if added:
            self.lbl_status.config(text=f"已添加 {added} 个文件，共 {len(self.files)} 个待转写。")

    def _add_files_dlg(self):
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTS))
        paths = filedialog.askopenfilenames(
            title="选择音频/视频文件",
            filetypes=[("音视频文件", exts), ("所有文件", "*.*")])
        self._add_paths(list(paths))

    def _add_dir_dlg(self):
        d = filedialog.askdirectory(title="选择文件夹（递归扫描其中的音视频文件）")
        if not d:
            return
        found = self._media_in_dir(d)
        if not found:
            messagebox.showinfo("提示", "该文件夹（含子目录）里没有找到常见音视频文件。")
            return
        self._add_paths(found)

    def _remove_selected(self):
        for iid in reversed(self.tree.selection()):
            self.files.pop(int(iid))
            self.tree.delete(iid)
        self._reindex()

    def _clear_list(self):
        self.files.clear()
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.progress.config(value=0)
        self.lbl_status.config(text="已清空列表。")

    def _reindex(self):
        # iid 必须等于 self.files 下标，直接整体重建最稳妥
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for i, f in enumerate(self.files):
            self.tree.insert("", "end", iid=str(i), values=(
                Path(f["path"]).name, str(Path(f["path"]).parent),
                f["status"], f["elapsed"]), tags=(f["status"],))

    def _on_row_open(self, _event):
        sel = self.tree.focus()
        if not sel:
            return
        info = self.files[int(sel)]
        if info["status"] == ST_FAILED and info["error"]:
            messagebox.showerror("错误详情", info["error"], parent=self.root)
            return
        for out in info.get("outputs", []):
            if Path(out).exists():
                subprocess.Popen(["explorer", "/select,", str(Path(out))])
                return
        outdir = Path(self.var_outdir.get())
        if outdir.exists():
            subprocess.Popen(["explorer", str(outdir)])

    # ---------------- 开始/停止 ----------------

    def _pick_outdir(self):
        d = filedialog.askdirectory(title="选择输出目录", initialdir=self.var_outdir.get())
        if d:
            self.var_outdir.set(d)

    def _current_settings(self) -> dict:
        st = {
            "model": self._selected_model_key(),
            "language": dict(LANGUAGES).get(self.cmb_lang.get(), ""),
            "task": self.var_task.get(),
            "formats": [k for k, v in self.var_fmt.items() if v.get()],
            "outdir": self.var_outdir.get(),
            "prompt": self.var_prompt.get().strip(),
        }
        st.update(self._pr_style())
        return st

    def _start(self):
        if self.worker and self.worker.is_alive():
            return
        st = self._current_settings()
        if not st["formats"]:
            messagebox.showwarning("提示", "请至少勾选一种输出格式。", parent=self.root)
            return
        pending = [(i, f["path"]) for i, f in enumerate(self.files)
                   if f["status"] != ST_DONE]
        if not pending:
            messagebox.showinfo("提示", "列表里没有待转写的文件（已完成的不会被重复转写，"
                                        "如需重跑请先移除再添加）。", parent=self.root)
            return
        try:
            Path(st["outdir"]).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            messagebox.showerror("错误", f"输出目录不可用:\n{e}", parent=self.root)
            return

        self.settings = st
        self._save_settings(st)
        for i, _ in pending:
            self._set_row(i, status=ST_PENDING)
        self.stop_event.clear()
        self._set_running_ui(True, len(pending))
        self.lbl_status.config(
            text="准备中..." if torch.cuda.is_available() else "警告: 未检测到 CUDA，将使用 CPU（速度慢）。")
        self.worker = threading.Thread(
            target=self._work, args=(st, pending, len(pending)), daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_event.set()
        self.lbl_status.config(text="停止中（当前文件完成后生效）...")

    def _set_running_ui(self, running: bool, total: int = 0):
        state = "disabled" if running else "normal"
        for b in (self.btn_add_files, self.btn_add_dir, self.btn_remove,
                  self.btn_clear, self.btn_start):
            b.config(state=state)
        self.btn_stop.config(state="normal" if running else "disabled")
        for w in (self.cmb_model, self.cmb_lang, self.cmb_prfps,
                  self.cmb_prfont, self.cmb_prpreset):
            w.config(state="disabled" if running else "readonly")
        for w in (self.spn_prsize, self.spn_prstroke, self.spn_prwidth,
                  self.spn_prheight, self.spn_submax):
            w.config(state="disabled" if running else "normal")
        self.progress.config(maximum=max(total, 1), value=0)

    def _set_row(self, idx: int, status: str | None = None,
                 elapsed: str | None = None):
        f = self.files[idx]
        if status is not None:
            f["status"] = status
        if elapsed is not None:
            f["elapsed"] = elapsed
        self.tree.item(str(idx), values=(
            Path(f["path"]).name, str(Path(f["path"]).parent),
            f["status"], f["elapsed"]), tags=(f["status"],))

    # ---------------- 后台转写线程 ----------------

    def _work(self, st: dict, pending: list[tuple[int, str]], total: int):
        q = self.msg_q
        device = "cuda" if torch.cuda.is_available() else "cpu"
        done = 0
        try:
            if self.loaded_model_name != st["model"] or self.model is None:
                q.put(("status", f"正在加载模型 {st['model']}（首次使用需下载，请耐心等待）..."))
                self.model = None
                if device == "cuda":
                    torch.cuda.empty_cache()
                try:
                    self.model = whisper.load_model(
                        st["model"], device=device, download_root=str(MODEL_DIR))
                except Exception as e:
                    q.put(("model_fail", str(e)))
                    return
                self.loaded_model_name = st["model"]
                q.put(("status", f"模型 {st['model']} 加载完成（{device}），开始转写..."))

            outdir = Path(st["outdir"])
            used_bases: set[str] = set()
            ok = fail = 0
            for idx, path in pending:
                if self.stop_event.is_set():
                    for j, _ in pending[done:]:
                        q.put(("file_skip", j))
                    q.put(("stopped", ok, fail))
                    return
                q.put(("file_start", idx))
                t0 = time.time()
                try:
                    result = self.model.transcribe(
                        path,
                        language=st["language"] or None,
                        task=st["task"],
                        fp16=(device == "cuda"),
                        initial_prompt=st["prompt"] or None,
                        verbose=None,
                    )
                    base = Path(path).stem
                    exts = ["xml" if f == "prxml" else f for f in st["formats"]]
                    n = 1
                    while base in used_bases or any(
                            (outdir / f"{base}.{ext}").exists() for ext in exts):
                        n += 1
                        base = f"{Path(path).stem} ({n})"
                    used_bases.add(base)
                    outputs = []
                    # 字幕类输出（srt/vtt/prxml）先做断句；txt/json/tsv 保持原始分段
                    if any(f in ("srt", "vtt", "prxml") for f in st["formats"]):
                        sub_segs = sub_split.split_for_subtitles(
                            result.get("segments", []),
                            max_chars=int(st.get("sub_max", 16)))
                        write_result = dict(result, segments=sub_segs)
                    else:
                        write_result = result
                    for fmt, ext in zip(st["formats"], exts):
                        target = outdir / f"{base}{Path(path).suffix}"
                        if fmt == "prxml":
                            pr_xml.write_premiere_xml(
                                write_result, str(outdir / f"{base}.xml"), base,
                                fps=int(st.get("prfps", 25)),
                                width=int(st.get("prwidth", 1920)),
                                height=int(st.get("prheight", 1080)),
                                font=st.get("prfont", "Microsoft YaHei"),
                                font_size=int(st.get("prfontsize", 72)),
                                stroke_width=int(st.get("prstroke", 5)))
                        elif fmt in ("srt", "vtt"):
                            get_writer(fmt, str(outdir))(write_result, str(target))
                        else:
                            get_writer(fmt, str(outdir))(result, str(target))
                        outputs.append(str(outdir / f"{base}.{ext}"))
                    elapsed = time.time() - t0
                    q.put(("file_done", idx, elapsed, outputs))
                    ok += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    fail += 1
                    q.put(("file_fail", idx, elapsed_text(time.time() - t0),
                           "GPU 显存不足（CUDA out of memory）。请换更小的模型或关闭占用显存的程序。"))
                except Exception as e:
                    fail += 1
                    q.put(("file_fail", idx, elapsed_text(time.time() - t0),
                           f"{type(e).__name__}: {e}"))
                done += 1
                q.put(("progress", done, total))
            q.put(("all_done", ok, fail))
        except Exception as e:  # 兜底：任何线程级异常都要让 UI 解锁
            q.put(("fatal", f"{type(e).__name__}: {e}"))

    # ---------------- 消息轮询 ----------------

    def _poll(self):
        try:
            while True:
                msg = self.msg_q.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self.lbl_status.config(text=msg[1])
                elif kind == "file_start":
                    self._set_row(msg[1], status=ST_RUNNING, elapsed="")
                elif kind == "file_done":
                    self._set_row(msg[1], status=ST_DONE, elapsed=elapsed_text(msg[2]))
                    self.files[msg[1]]["outputs"] = msg[3]
                elif kind == "file_fail":
                    self._set_row(msg[1], status=ST_FAILED, elapsed=msg[2])
                    self.files[msg[1]]["error"] = msg[3]
                    self.lbl_status.config(text=f"转写失败: {msg[3][:80]}")
                elif kind == "file_skip":
                    self._set_row(msg[1], status=ST_SKIPPED)
                elif kind == "progress":
                    self.progress.config(value=msg[1])
                elif kind == "model_fail":
                    self._finish(f"模型加载失败: {msg[1]}")
                elif kind == "stopped":
                    self._finish(f"已停止（完成 {msg[1]} / 失败 {msg[2]}）。"
                                 "再次点击「开始转写」会跳过已完成的文件。")
                elif kind == "all_done":
                    self._finish(f"全部完成：成功 {msg[1]} / 失败 {msg[2]}。结果在输出目录里。")
                elif kind == "fatal":
                    self._finish(f"发生异常: {msg[1]}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _finish(self, text: str):
        self.lbl_status.config(text=text)
        self._set_running_ui(False)
        self._refresh_model_labels()  # 若本次运行期间下载了新模型，刷新 ✓ 标记
        self.worker = None

    def _open_outdir(self):
        outdir = Path(self.var_outdir.get())
        outdir.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer", str(outdir)])

    def _save_settings(self, st: dict):
        try:
            SETTINGS_FILE.write_text(
                json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _on_close(self):
        self._save_settings(self._current_settings())
        if self.worker and self.worker.is_alive():
            if not messagebox.askokcancel(
                    "退出", "转写还在进行中，确定要退出吗？（当前文件会中断）", parent=self.root):
                return
            self.stop_event.set()
        self.root.destroy()


def elapsed_text(seconds: float) -> str:
    if seconds >= 60:
        return f"{int(seconds // 60)}m{seconds % 60:.0f}s"
    return f"{seconds:.1f}s"


def human_size(n: float) -> str:
    return f"{n / (1 << 30):.1f}GB" if n >= (1 << 30) else f"{n / (1 << 20):.0f}MB"


def model_display(key: str) -> str:
    """模型在下拉框里的显示文案：标出是否已下载及大小。"""
    path = MODEL_DIR / f"{key}.pt"
    # whisper 下载时直接写最终文件名（无 .part），用 10MB 门槛排除下载到一半的残缺文件
    if path.exists() and path.stat().st_size > 10 * (1 << 20):
        return f"✓ {key}  已下载（{human_size(path.stat().st_size)}）"
    return f"{key}  未下载（约{MODEL_SIZES.get(key, '?')}，选中后首次使用时自动下载）"


def main():
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
