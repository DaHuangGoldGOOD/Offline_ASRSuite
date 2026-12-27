"""ASRWrite 的 Tk 视图。只创建控件，不加载模型或读取媒体。"""
import tkinter as tk
from tkinter import ttk

INK = "#192934"
MUTED = "#526873"
TEAL = "#126459"
LIGHT = "#e6f4ee"
LINE = "#d7e2e3"
HAZE = "#f5f8f8"
WARN = "#894804"
RED = "#ab342c"


def px(root, value):
    return round(value * float(root.tk.call("tk", "scaling")) * .75)


def style(root):
    ui = ttk.Style(root)
    ui.theme_use("clam")
    # 统一字号和内边距，避免 Win32 在高 DPI 下将表头和行高截断。
    normal = ("Microsoft YaHei UI", 10)
    strong = (*normal, "bold")
    root.option_add("*TCombobox*Listbox.font", normal)
    ui.configure(".", background="white", foreground=INK, font=normal,
                 bordercolor=LINE, darkcolor=LINE, lightcolor="white",
                 selectbackground=TEAL, selectforeground="white")
    ui.configure("Title.TLabel", font=("Microsoft YaHei UI", 14, "bold"))
    ui.configure("Strong.TLabel", font=strong)
    ui.configure("Note.TLabel", font=("Microsoft YaHei UI", 9), foreground=MUTED)
    ui.configure("Chip.TLabel", foreground=TEAL, background=LIGHT, padding=(8, 4))
    ui.configure("Warning.TLabel", foreground=WARN, background="#fff4dc", padding=(10, 4))
    ui.configure("TButton", padding=(9, 5), width=0, background="white",
                 bordercolor=LINE, darkcolor=LINE, lightcolor="white")
    ui.map("TButton", foreground=[("disabled", "#88989d"), ("active", TEAL)],
           background=[("disabled", HAZE), ("pressed", LIGHT), ("active", HAZE)],
           bordercolor=[("focus", TEAL), ("active", "#89b3aa")])
    ui.configure("Primary.TButton", background=TEAL, foreground="white",
                 bordercolor=TEAL, lightcolor=TEAL, darkcolor=TEAL, font=strong)
    ui.map("Primary.TButton", foreground=[("disabled", "#e7eff0"), ("!disabled", "white")],
           background=[("disabled", "#879e9d"), ("active", "#094f46")],
           bordercolor=[("focus", "#23a78e")])
    ui.configure("TEntry", padding=5, fieldbackground="white")
    ui.configure("TCombobox", padding=4, arrowsize=px(root, 13))
    ui.map("TCombobox", fieldbackground=[("readonly", "white"), ("disabled", HAZE)],
           foreground=[("disabled", "#5e7280"), ("readonly", INK)])
    ui.configure("TSpinbox", padding=(4, 3))
    ui.configure("Treeview", background="white", fieldbackground="white",
                 rowheight=px(root, 34), borderwidth=0)
    ui.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9), background=HAZE,
                 foreground=MUTED, padding=(3, 5), relief="flat")
    ui.map("Treeview", background=[("selected", LIGHT)], foreground=[("selected", TEAL)])
    ui.configure("Horizontal.TProgressbar", background="#187d6d", troughcolor="#e4edeb",
                 bordercolor="#e4edeb", lightcolor="#187d6d", darkcolor="#187d6d",
                 thickness=px(root, 6))
    ui.configure("TNotebook", borderwidth=0)
    ui.configure("TNotebook.Tab", padding=(10, 5), background=HAZE)
    ui.map("TNotebook.Tab", background=[("selected", LIGHT)],
           foreground=[("selected", TEAL)])
    root.configure(background="white")


def button(parent, text, command, side="left", primary=False, **kwargs):
    btn = ttk.Button(parent, text=text, command=command,
                     style="Primary.TButton" if primary else "TButton", **kwargs)
    btn.pack(side=side, padx=(0, 6) if side == "left" else (6, 0))
    return btn


def row(parent, pady=4):
    frame = ttk.Frame(parent)
    frame.pack(fill="x", pady=pady)
    return frame


def note(parent, **kw):
    return ttk.Label(parent, style="Note.TLabel", anchor="w", **kw)


def reader(parent, *, lines=4):
    pane = ttk.Frame(parent)
    pane.pack(fill="both", expand=True)
    view = tk.Text(pane, font=("Microsoft YaHei UI", 10), wrap="char", relief="flat",
                   padx=8, pady=6, highlightthickness=1, highlightbackground=LINE,
                   highlightcolor=TEAL, foreground=INK, state="disabled",
                   width=1, height=lines, spacing3=4, takefocus=True)
    bar = ttk.Scrollbar(pane, orient="vertical", command=view.yview)
    bar.pack(side="right", fill="y")
    view.configure(yscrollcommand=bar.set)
    view.pack(fill="both", expand=True)
    view.bind("<Tab>", lambda e: _advance(e.widget, False))
    view.bind("<Shift-Tab>", lambda e: _advance(e.widget, True))
    return view


def _advance(widget, backward):
    (widget.tk_focusPrev() if backward else widget.tk_focusNext()).focus_set()
    return "break"


def set_text(view, text):
    view.config(state="normal")
    view.delete("1.0", "end")
    view.insert("1.0", text)
    view.config(state="disabled")


def build(app, settings, formats, fonts, speakers, engine_map):
    root = app.root
    style(root)
    root.minsize(620, 500)
    width = min(px(root, 1100), root.winfo_screenwidth() - 48)
    height = min(px(root, 720), root.winfo_screenheight() - 96)
    root.geometry(f"{width}x{height}")
    shell = ttk.Frame(root, padding=(14, 8))
    shell.pack(fill="both", expand=True)
    heading = row(shell, 3)
    mark = tk.Canvas(heading, width=30, height=30, bg=TEAL, highlightthickness=0)
    mark.pack(side="left", padx=(0, 9))
    for x, h in zip((6, 12, 18, 24), (4, 9, 6, 11)):
        mark.create_line(x, 15 - h, x, 15 + h, fill="white", width=3)
    ttk.Label(heading, text="文件转写", style="Title.TLabel").pack(side="left")
    button(heading, "本地诊断", app._diagnose, "right")
    app.btn_settings = button(heading, "转写设置", app._settings, "right")
    app.lbl_device = ttk.Label(heading, style="Chip.TLabel", width=1, anchor="w")
    app.lbl_device.pack(side="left", padx=(14, 2), fill="x", expand=True)
    options = row(shell)
    app._engine_map = engine_map
    app.var_engine = tk.StringVar(root)
    app.cmb_engine = ttk.Combobox(options, values=list(engine_map), width=12,
                                  textvariable=app.var_engine, state="readonly")
    app.cmb_engine.pack(side="left")
    app.cmb_engine.bind("<<ComboboxSelected>>", app._on_engine_changed)
    app.var_model = tk.StringVar(root)
    app._model_map = {}
    app.cmb_model = ttk.Combobox(options, textvariable=app.var_model, state="readonly", width=6)
    app.cmb_model.pack(side="left", fill="x", expand=True, padx=8)
    app.cmb_model.bind("<<ComboboxSelected>>", app._model_changed)
    app.cmb_lang = ttk.Combobox(options, width=10, state="readonly")
    app.cmb_lang.pack(side="left")
    app.cmb_lang.bind("<<ComboboxSelected>>", app._options_changed)
    output = row(shell)
    ttk.Label(output, text="保存到").pack(side="left", padx=(0, 8))
    app.var_outdir = tk.StringVar(root, settings["outdir"])
    app.ent_outdir = ttk.Entry(output, textvariable=app.var_outdir, width=10)
    app.ent_outdir.pack(side="left", fill="x", expand=True)
    button(output, "打开目录", app._open_outdir, "right")
    app.btn_pick = button(output, "更改", app._pick_outdir, "right")
    summary = row(shell, (2, 5))
    app.btn_preset = ttk.Menubutton(summary, text="应用预设")
    menu = tk.Menu(app.btn_preset, tearoff=False)
    for label in ("单人课程", "多人访谈", "视频字幕"):
        menu.add_command(label=label, command=lambda k=label: app._preset(k))
    app.btn_preset.configure(menu=menu)
    app.btn_preset.pack(side="left")
    app.lbl_config = note(summary, width=1)
    app.lbl_config.pack(side="left", fill="x", expand=True, padx=(10, 0))
    app.warning = ttk.Frame(shell)
    button(app.warning, "查看原因", app._diagnose, "right")
    app.lbl_warning = ttk.Label(app.warning, style="Warning.TLabel", width=1)
    app.lbl_warning.pack(fill="both", expand=True)
    app.workspace = ttk.Frame(shell)
    # 底栏独立于队列和预览，窗口较窄时仍可直接停止任务。
    footer = ttk.Frame(shell)
    footer.pack(side="bottom", fill="x")
    status = row(footer, (7, 4))
    app.lbl_batch = ttk.Label(status, text="本批  0 / 0", style="Strong.TLabel")
    app.lbl_batch.pack(side="left", padx=(0, 10))
    app.progress = ttk.Progressbar(status, maximum=1, length=100)
    app.progress.pack(side="left")
    app.lbl_status = note(status, width=1, text="拖入音视频文件或文件夹，即可开始转写。")
    app.lbl_status.pack(side="left", fill="x", expand=True, padx=(10, 0))
    actions = row(footer, 2)
    app.btn_start = button(actions, "开始转写", app._start, "right", primary=True)
    app.btn_stop = button(actions, "完成本文件后停止", app._stop)
    app.btn_cancel = button(actions, "中止当前文件", app._cancel)
    app.btn_retry = button(actions, "仅重试失败项", app._retry_failed)
    app.btn_recover = ttk.Button(actions, text="换目录重试写出", command=app._recover,
                                  style="Primary.TButton")
    # 让底栏先取得实际所需高度。窄屏只滚动队列及详情，开始和停止始终可用。
    app.workspace.pack(fill="both", expand=True)
    app.canvas = tk.Canvas(app.workspace, bg="white", highlightthickness=0,
                           width=1, height=1, yscrollincrement=14)
    app.scroll = ttk.Scrollbar(app.workspace, orient="vertical", command=app.canvas.yview)
    app.canvas.configure(yscrollcommand=app.scroll.set)
    app.canvas.pack(side="left", fill="both", expand=True)
    app.content = ttk.Frame(app.canvas)
    app.span = app.canvas.create_window(0, 0, anchor="nw", window=app.content)
    _queue(app)
    _details(app)
    _options(app, settings, formats, fonts, speakers)
    app.canvas.bind("<Configure>", app._resize)
    root.bind("<MouseWheel>", app._on_wheel, add=True)
    root.bind("<FocusIn>", app._scroll_to_focus, add=True)
    app._resize()


def _queue(app):
    section = app.queue_pane = ttk.Frame(app.content)
    tools = row(section, (2, 5))
    app.btn_add_files = button(tools, "添加文件", app._add_files_dlg)
    app.btn_add_dir = button(tools, "添加文件夹", app._add_dir_dlg)
    app.btn_clear = button(tools, "清空", app._clear_list, "right")
    app.btn_remove = button(tools, "移除", app._remove_selected, "right")
    app.lbl_counts = note(section, width=1)
    app.lbl_counts.pack(fill="x", pady=(0, 4))
    frame = ttk.Frame(section)
    frame.pack(fill="both", expand=True)
    tree = app.tree = ttk.Treeview(frame, columns=("name", "time", "status"),
                                    show="headings", height=1)
    for key, title, width, anchor in (("name", "文件名", 90, "w"),
                                      ("time", "耗时", 62, "center"),
                                      ("status", "状态", 84, "center")):
        tree.heading(key, text=title, anchor=anchor)
        tree.column(key, width=px(app.root, width), anchor=anchor, stretch=key == "name",
                    minwidth=40)
    bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    tree.pack(fill="both", expand=True)
    tree.bind("<<TreeviewSelect>>", app._selection_changed)
    tree.bind("<Double-1>", app._on_row_open)
    tree.bind("<Return>", app._on_row_open)
    tree.bind("<Delete>", lambda _: app._remove_selected())
    tree.bind("<Button-3>", app._context)
    app.empty = ttk.Label(tree, text="把音视频或文件夹拖到这里\n\n双击选择文件  ·  Ctrl + O",
                           justify="center", style="Note.TLabel", background=HAZE)
    app.empty.bind("<Double-1>", lambda _: app._add_files_dlg())


def _details(app):
    detail = app.detail_pane = ttk.Frame(app.content)
    line = row(detail, (2, 5))
    app.btn_again = button(line, "重新转写", app._rerun, "right")
    app.btn_more = button(line, "更多操作", app._more, "right")
    app.lbl_name = ttk.Label(line, width=1, style="Strong.TLabel")
    app.lbl_name.pack(side="left", fill="x", expand=True)
    app.lbl_detail = note(detail, width=1)
    app.lbl_detail.pack(fill="x", pady=(0, 4))
    app.live = ttk.Frame(detail)
    for key in ("asr", "split"):
        label = ttk.Label(app.live, width=1)
        label.pack(fill="x", pady=(4, 3))
        progress = ttk.Progressbar(app.live, maximum=1, length=80)
        progress.pack(fill="x", pady=(0, 4))
        setattr(app, "lbl_" + key, label)
        setattr(app, key + "_progress", progress)
    app.lbl_elapsed = note(app.live, width=1)
    app.lbl_elapsed.pack(fill="x", pady=(4, 0))
    app.tabs = ttk.Notebook(detail)
    app.views = {}
    for key, name in (("text", "文稿"), ("timestamps", "时间轴"), ("subtitles", "字幕"),
                      ("details", "参数与文件")):
        pane = ttk.Frame(app.tabs)
        app.tabs.add(pane, text=name)
        app.views[key] = reader(pane, lines=1)


def _options(app, settings, formats, fonts, speakers):
    win = app.options = tk.Toplevel(app.root)
    win.withdraw()
    win.title("转写设置")
    win.protocol("WM_DELETE_WINDOW", win.withdraw)
    win.bind("<Escape>", lambda _: win.withdraw())
    shell = ttk.Frame(win, padding=14)
    shell.pack(fill="both", expand=True)
    pages = ttk.Notebook(shell)
    pages.pack(fill="both", expand=True)
    main = app.opt_frame = ttk.Frame(pages, padding=12)
    pages.add(main, text="识别与说话人")
    export = ttk.Frame(pages, padding=12)
    pages.add(export, text="输出与字幕")
    app.var_device = tk.StringVar(win, settings["device"])
    app.var_strict = tk.BooleanVar(win, settings["strict_gpu"])
    dev = row(main)
    app.rbtn_gpu = ttk.Radiobutton(dev, text="优先 GPU", variable=app.var_device, value="cuda")
    app.rbtn_gpu.pack(side="left")
    app.rbtn_cpu = ttk.Radiobutton(dev, text="只用 CPU", variable=app.var_device, value="cpu")
    app.rbtn_cpu.pack(side="left", padx=10)
    app.chk_strict = ttk.Checkbutton(dev, text="GPU 失败时暂停", variable=app.var_strict)
    app.chk_strict.pack(side="left")
    app.lbl_pref = note(main)
    app.lbl_pref.pack(anchor="w", pady=(0, 7))
    task = row(main)
    app.var_task = tk.StringVar(win, settings["task"])
    app.rbtn_transcribe = ttk.Radiobutton(task, text="转写原文", value="transcribe",
                                          variable=app.var_task)
    app.rbtn_transcribe.pack(side="left")
    app.rbtn_translate = ttk.Radiobutton(task, text="翻译成英语", value="translate",
                                         variable=app.var_task)
    app.rbtn_translate.pack(side="left", padx=10)
    who = row(main)
    app.var_diarize = tk.BooleanVar(win, settings["diarize"])
    app.chk_diarize = ttk.Checkbutton(who, text="区分说话人", variable=app.var_diarize)
    app.chk_diarize.pack(side="left")
    app.cmb_speakers = ttk.Combobox(who, state="readonly", width=8, values=list(speakers))
    want = settings["diarize_speakers"]
    app.cmb_speakers.set(next((name for name, n in speakers.items() if n == want), "自动"))
    app.cmb_speakers.pack(side="left", padx=(8, 0))
    note(who, text="已知人数时建议直接指定").pack(side="left", padx=(8, 0))
    app.cmb_speakers.bind("<<ComboboxSelected>>", app._options_changed)
    app.prompt_panel = ttk.Frame(main)
    app.lbl_prompt_hint = ttk.Label(app.prompt_panel)
    app.lbl_prompt_hint.pack(anchor="w", pady=(4, 6))
    app.var_prompt = tk.StringVar(win, settings["prompt"])
    app.ent_prompt = ttk.Entry(app.prompt_panel, textvariable=app.var_prompt, width=12)
    app.ent_prompt.pack(fill="x", expand=True)
    app.var_fmt = {}
    fmt = row(export)
    for i, (key, _) in enumerate(formats):
        var = app.var_fmt[key] = tk.BooleanVar(win, key in settings["formats"])
        label = ["TXT 文稿", "SRT 字幕", "VTT 字幕", "TSV 表格", "JSON", "PR XML"][i]
        ttk.Checkbutton(fmt, text=label, variable=var).grid(
            row=i // 3, column=i % 3, padx=(0, 14), sticky="w", pady=2)
    app.sub_panel = ttk.Frame(export)
    app.pr_panel = ttk.Frame(export)
    fields = (("submax", "sub_max", "字幕字数上限", 8, 200),
              ("prsize", "prfontsize", "字号", 8, 500),
              ("prstroke", "prstroke", "描边", 0, 100),
              ("prwidth", "prwidth", "宽", 16, 8192),
              ("prheight", "prheight", "高", 16, 8192))
    for i, (name, key, label, low, high) in enumerate(fields):
        parent = app.sub_panel if not i else app.pr_panel
        r, c = (0, 0) if not i else (1 + (i - 1) // 2, 2 * ((i - 1) % 2))
        ttk.Label(parent, text=label).grid(row=r, column=c, sticky="w", pady=4, padx=(0, 6))
        var = tk.StringVar(win, str(settings[key]))
        field = ttk.Spinbox(parent, from_=low, to=high, width=7, textvariable=var)
        field.grid(row=r, column=c + 1, padx=(0, 14), sticky="w")
        setattr(app, "var_" + name, var)
        setattr(app, "spn_" + name, field)
    app.var_prfont = tk.StringVar(win)
    app.cmb_prfont = ttk.Combobox(app.pr_panel, textvariable=app.var_prfont,
                                   values=list(fonts), width=10, state="readonly")
    app.cmb_prfont.set(next((k for k, v in fonts.items() if v == settings["prfont"]), "微软雅黑"))
    app.cmb_prfont.grid(row=0, column=1, padx=(0, 14), sticky="w")
    ttk.Label(app.pr_panel, text="字体").grid(row=0, column=0, sticky="w")
    app.cmb_prfps = ttk.Combobox(app.pr_panel, values=["25", "24", "30", "60"],
                                  state="readonly", width=7)
    app.cmb_prfps.set(str(settings["prfps"]))
    app.cmb_prfps.grid(row=0, column=3, sticky="w")
    ttk.Label(app.pr_panel, text="帧率").grid(row=0, column=2, sticky="w")
    app.var_prpreset = tk.StringVar(win, f'{settings["prwidth"]} × {settings["prheight"]}')
    app.cmb_prpreset = ttk.Combobox(app.pr_panel, textvariable=app.var_prpreset,
                                     values=["1920 × 1080", "1280 × 720",
                                             "2560 × 1440", "3840 × 2160"],
                                     state="readonly", width=14)
    app.cmb_prpreset.grid(row=3, column=1, columnspan=3, sticky="w", pady=4)
    app.cmb_prpreset.bind("<<ComboboxSelected>>", app._pr_preset_chosen)
    ttk.Label(app.pr_panel, text="画幅").grid(row=3, column=0, sticky="w")
    foot = row(shell, (12, 0))
    app.btn_settings_done = button(foot, "完成", win.withdraw, "right", True)
    note(foot, text="运行期间锁定本批设置").pack(side="left")
