"""离线语音批量转写 GUI 工具。

启动: start_gui.bat（无控制台窗口）或 .venv\\Scripts\\python.exe gui.py
功能: 添加音频/视频文件或整个文件夹 -> 选择引擎/模型/语言/输出格式/输出目录 -> 批量转写，
每个文件的结果（txt/srt/vtt/tsv/json）写入输出目录，列表中实时显示状态与耗时。
支持引擎见 asr_engine.ENGINES：Whisper / SenseVoice / Paraformer，输出结构统一由
适配层转换为 whisper 风格，字幕断句与 PR XML 导出对所有引擎生效。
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

import asr_engine  # 本地模块：ASR 引擎适配层（模型下载/加载/统一转写接口）
import pr_xml  # 本地模块：生成 Premiere 轨道字幕 XML
import sub_split  # 本地模块：字幕断句
import writers  # 本地模块：转写结果写出（复刻 whisper 格式，lite 构建零 whisper 依赖）

SETTINGS_FILE = ROOT / "gui_settings.json"

MODEL_DIR = asr_engine.MODEL_DIR

PR_FONTS = {"微软雅黑": "Microsoft YaHei", "黑体": "SimHei", "宋体": "SimSun",
            "楷体": "KaiTi", "仿宋": "FangSong"}
# 语言列表按引擎不同，见 asr_engine.ENGINES[engine]["languages"]（切换引擎时联动刷新）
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
        # 默认引擎与发布包内置模型一致（SenseVoice）：开箱即用、离线可用；
        # model 留空 = 取该引擎的默认档（见 _build_ui / asr_engine.default_model）
        "engine": "sensevoice", "model": "", "language": "", "task": "transcribe",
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
        root.title("离线语音批量转写")
        root.minsize(860, 540)

        self.model = None
        self.loaded_model_name = None
        self.worker = None
        self.stop_event = threading.Event()
        self._dl_win = None  # 首次下载的进度窗口（Toplevel），仅 UI 线程触碰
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
        ttk.Label(row1, text="引擎:").pack(side="left")
        self._engine_keys = list(asr_engine.ENGINES)
        self._engine_map = {asr_engine.engine_label(k): k for k in self._engine_keys}
        self.var_engine = tk.StringVar()
        self.cmb_engine = ttk.Combobox(row1, textvariable=self.var_engine,
                                       state="readonly", width=12)
        self.cmb_engine["values"] = list(self._engine_map)
        engine = s.get("engine") if s.get("engine") in self._engine_keys else "whisper"
        self._engine_key = engine
        self.var_engine.set(asr_engine.engine_label(engine))
        self.cmb_engine.pack(side="left", padx=(4, 14))
        self.cmb_engine.bind("<<ComboboxSelected>>", self._on_engine_changed)

        ttk.Label(row1, text="模型:").pack(side="left")
        self.var_model = tk.StringVar()
        self._model_map: dict[str, str] = {}  # 显示文案 -> 模型名
        self.cmb_model = ttk.Combobox(row1, textvariable=self.var_model,
                                      state="readonly", width=42)
        self._refresh_model_labels()
        self._select_model_key(s["model"] if s["model"] else
                               asr_engine.default_model(engine))
        self.cmb_model.pack(side="left", padx=(4, 14))

        ttk.Label(row1, text="语言:").pack(side="left")
        self.cmb_lang = ttk.Combobox(row1, state="readonly", width=12)
        langs = asr_engine.engine_languages(self._engine_key)
        self.cmb_lang["values"] = [d for d, _ in langs]
        self._lang_display = next(
            (d for d, c in langs if c == s.get("language")), langs[0][0])
        self.cmb_lang.set(self._lang_display)
        self.cmb_lang.pack(side="left", padx=(4, 14))

        ttk.Label(row1, text="任务:").pack(side="left")
        self.var_task = tk.StringVar(value=s.get("task", "transcribe"))
        self.rbtn_transcribe = ttk.Radiobutton(
            row1, text="转写原文", value="transcribe", variable=self.var_task)
        self.rbtn_transcribe.pack(side="left", padx=(4, 2))
        self.rbtn_translate = ttk.Radiobutton(
            row1, text="翻译成英语", value="translate", variable=self.var_task)
        self.rbtn_translate.pack(side="left", padx=(2, 0))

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
        self.ent_prompt = ttk.Entry(row4, textvariable=self.var_prompt)
        self.ent_prompt.pack(side="left", fill="x", expand=True, padx=4)
        self.lbl_prompt_hint = ttk.Label(row4, text="可引导专有名词/标点风格")
        self.lbl_prompt_hint.pack(side="left")
        self._apply_engine_capabilities()  # 非 Whisper 引擎置灰提示词与翻译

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

    # ---------------- 引擎与模型下拉框 ----------------

    def _on_engine_changed(self, _event=None):
        self._engine_key = self._engine_map.get(self.var_engine.get(), "whisper")
        self._refresh_model_labels()
        self._select_model_key(asr_engine.default_model(self._engine_key))
        # 语言列表随引擎联动：原语言不被新引擎支持时回退自动检测
        langs = asr_engine.engine_languages(self._engine_key)
        self.cmb_lang["values"] = [d for d, _ in langs]
        lang_reset = False
        if self.cmb_lang.get() not in [d for d, _ in langs]:
            self.cmb_lang.set(langs[0][0])
            lang_reset = True
        self._apply_engine_capabilities()
        if self._engine_key == "whisper":
            note = "（原语言设置已回退自动检测）" if lang_reset else ""
            self.lbl_status.config(text=f"已切换到 Whisper 引擎{note}。")
        else:
            note = "；原语言设置已回退" if lang_reset else ""
            self.lbl_status.config(
                text=f"已切换到 {asr_engine.engine_label(self._engine_key)} 引擎（CPU 转写，"
                     f"提示词与英译功能仅 Whisper 支持）{note}。")

    def _apply_engine_capabilities(self):
        """按引擎注册表的能力标志置灰：提示词引导（Whisper/Qwen3 热词）与英译（仅 Whisper）。"""
        caps = asr_engine.ENGINES[self._engine_key]
        self.rbtn_translate.config(
            state="normal" if caps["supports_translate"] else "disabled")
        self.ent_prompt.config(
            state="normal" if caps["supports_prompt"] else "disabled")
        if not caps["supports_prompt"]:
            self.var_task.set("transcribe")
            self.lbl_prompt_hint.config(text="仅 Whisper 引擎支持提示词")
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
        key = getattr(self, "model_key", None)
        if key not in asr_engine.ENGINES[engine]["models"]:
            key = asr_engine.default_model(engine)
        self._model_map = {model_display(engine, m): m
                           for m in asr_engine.ENGINES[engine]["models"]}
        self.cmb_model["values"] = list(self._model_map)
        self._select_model_key(key)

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
            "engine": self._engine_key,
            "model": self._selected_model_key(),
            "language": dict(asr_engine.engine_languages(self._engine_key)).get(
                self.cmb_lang.get(), ""),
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
        if st["engine"] == "whisper":
            status = "准备中..." if asr_engine.whisper_cuda_available() else \
                "警告: 未检测到 CUDA，将使用 CPU（速度慢）。"
        else:
            status = f"准备中（{asr_engine.engine_label(st['engine'])}，CPU 转写）..."
        self.lbl_status.config(text=status)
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
        for w in (self.cmb_engine, self.cmb_model, self.cmb_lang, self.cmb_prfps,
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
        engine = st["engine"]
        done = 0
        try:
            model_key = st["model"]
            if self.loaded_model_name != (engine, model_key) or self.model is None:
                # 下载进度走独立进度窗口（download_progress 消息驱动），
                # 状态栏保持一句"正在加载"即可，不再重复提示首次需下载
                q.put(("status", f"正在加载 {asr_engine.engine_label(engine)} "
                                 f"模型 {model_key}..."))
                self.model = None
                dl_name = f"{asr_engine.engine_label(engine)} {model_key}"

                def download_progress(done_bytes: int, total_bytes: int):
                    q.put(("download_progress", done_bytes, total_bytes, dl_name))

                try:
                    if engine == "whisper":
                        device = "cuda" if asr_engine.whisper_cuda_available() else "cpu"
                        self.model = asr_engine.load(
                            engine, model_key, device=device,
                            progress_cb=download_progress,
                            cancel_event=self.stop_event)
                    else:
                        # sherpa 系固定 CPU：实测其 CUDA EP 对这三个模型有
                        # 正确性/性能问题（见 README「GPU 加速」），不启用
                        device = "cpu"
                        self.model = asr_engine.load(
                            engine, model_key, device=device,
                            progress_cb=download_progress,
                            cancel_event=self.stop_event)
                except asr_engine.DownloadCancelled:
                    # 取消下载 = 连本次转写一起终止（未开始转写，无产物残留）
                    q.put(("download_cancelled",))
                    return
                except Exception as e:
                    q.put(("model_fail", str(e)))
                    return
                q.put(("download_end",))
                self.loaded_model_name = (engine, model_key)
                q.put(("status", f"{asr_engine.engine_label(engine)} 模型 {model_key} "
                                 "加载完成，开始转写..."))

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
                    # 适配层统一输出 whisper 风格 result（text/segments/language），
                    # fp16、提示词、CPU 回退等引擎差异都在 asr_engine 内部处理
                    result = self.model.transcribe(
                        path,
                        language=st["language"] or None,
                        task=st["task"],
                        initial_prompt=st["prompt"] or None,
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
                        # 输出名用格式扩展名（base.txt/base.srt）——曾误拼源音频
                        # 后缀（base.mp3），txt/srt 互覆、outputs 列表指向不存在的
                        # 文件，且输出目录=源目录时会覆盖源音频（V1.0 起的老 bug）
                        target = outdir / f"{base}.{ext}"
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
                            writers.write(fmt, write_result, str(target))
                        else:
                            writers.write(fmt, result, str(target))  # txt/tsv/json 保持原始分段
                        outputs.append(str(outdir / f"{base}.{ext}"))
                    elapsed = time.time() - t0
                    q.put(("file_done", idx, elapsed, outputs))
                    ok += 1
                except RuntimeError as e:
                    if engine == "whisper" and "out of memory" in str(e).lower():
                        fail += 1
                        q.put(("file_fail", idx, elapsed_text(time.time() - t0),
                               "GPU 显存不足（CUDA out of memory）。请换更小的模型或关闭占用显存的程序。"))
                    else:
                        fail += 1
                        q.put(("file_fail", idx, elapsed_text(time.time() - t0),
                               f"{type(e).__name__}: {e}"))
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
                elif kind == "download_progress":
                    self._show_dl_progress(msg[1], msg[2], msg[3])
                elif kind == "download_end":
                    self._close_dl_dialog()
                elif kind == "download_cancelled":
                    self._finish("已取消下载，本次转写已终止。")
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

    def _show_dl_progress(self, done: int, total: int, name: str):
        """首次下载的进度窗口（worker 只投递消息，本方法仅 UI 线程执行）。"""
        if self._dl_win is None or not self._dl_win.winfo_exists():
            self._dl_win = tk.Toplevel(self.root)
            self._dl_win.title("正在下载模型")
            self._dl_win.transient(self.root)
            self._dl_win.attributes("-topmost", True)
            self._dl_win.resizable(False, False)
            tk.Label(self._dl_win,
                     text=f"首次使用 {name}，正在下载所需文件（模型/运行库）…").pack(
                padx=16, pady=(14, 6))
            self._dl_bar = ttk.Progressbar(self._dl_win, length=320)
            self._dl_bar.pack(padx=16, pady=4)
            self._dl_lbl = tk.Label(self._dl_win, text="")
            self._dl_lbl.pack(padx=16, pady=(0, 6))
            self._dl_btn = tk.Button(self._dl_win, text="取消下载",
                                     command=self._cancel_dl)
            self._dl_btn.pack(pady=(0, 12))
            # 关窗 X 等价于取消：直接销毁窗口不会中止 worker，孤儿下载比
            # 误取消更糟（用户会以为"停止不工作"）
            self._dl_win.protocol("WM_DELETE_WINDOW", self._cancel_dl)
        mb = f"{done / (1 << 20):.0f}MB"
        if total:
            if self._dl_bar.cget("mode") != "determinate":
                self._dl_bar.stop()
                self._dl_bar.config(mode="determinate")
            self._dl_bar.config(maximum=total, value=done)
            self._dl_lbl.config(text=f"{mb} / {total / (1 << 20):.0f}MB")
        else:
            if self._dl_bar.cget("mode") != "indeterminate":
                self._dl_bar.config(mode="indeterminate")
                self._dl_bar.start(50)
            self._dl_lbl.config(text=f"已下载 {mb}")

    def _cancel_dl(self):
        """取消下载（按钮或关窗 X）：先给即时反馈再置位，当前网络分块结束后中止。"""
        try:
            self._dl_btn.config(state="disabled", text="正在取消…")
            self._dl_lbl.config(text="正在取消（等待当前网络分块结束，通常几秒）…")
        except Exception:
            pass
        self.stop_event.set()

    def _close_dl_dialog(self):
        if getattr(self, "_dl_win", None) is not None \
                and self._dl_win.winfo_exists():
            self._dl_win.destroy()
        self._dl_win = None

    def _finish(self, text: str):
        self.lbl_status.config(text=text)
        self._set_running_ui(False)
        self._close_dl_dialog()  # 加载失败/终止时进度窗口可能还开着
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


def model_display(engine: str, key: str) -> str:
    """模型在下拉框里的显示文案：标出是否已下载及大小。"""
    info = asr_engine.ENGINES[engine]["models"].get(key, {})
    label = info.get("label", key)
    if asr_engine.is_downloaded(engine, key):
        # 大小统一用注册表标注（whisper 已是 ctranslate2 格式，无 .pt 可 stat）
        return f"✓ {label}  已下载（{info.get('size', '')}）"
    return (f"{label}  未下载（约{info.get('size', '?')}，"
            "选中后首次使用时自动下载）")


def main():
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
