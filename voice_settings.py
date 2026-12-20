"""按需打开的小型设置窗口。仅使用语音输入的状态，不创建第二个 Tk 解释器。"""
import ctypes
import math
import time
import tkinter as tk
from tkinter import ttk

import asr_engine

FG, MUTED, BRAND = "#192934", "#516870", "#126459"
WARN, HAZE = "#924a03", "#f4f8f8"
FONT = ("Microsoft YaHei UI", 9)


def _set_enabled(widget, enabled):
    widget.state(["!disabled"] if enabled else ["disabled"])


class VoiceSettings:
    def __init__(self, app, hidden=False):
        self.app = app
        self.hidden = hidden
        self.window = w = tk.Toplevel(app.fw.root)
        w.withdraw()
        w.title("语音输入设置 · VoiceInput 2.0")
        w.configure(bg=HAZE)
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Escape>", lambda _: self.close())
        w.bind("<Control-s>", self.save)
        scale = max(1.0, w.winfo_fpixels("1i") / 96)
        self.px = lambda x: round(x * scale)
        pad = self.px(14)
        self._snapshot = None
        self._closed = False
        self._notice_until = 0
        self._forms = {}
        self._flags = {}
        saved_prompts = app.settings.get("engine_prompts")
        self._engine_prompt = dict(saved_prompts) if isinstance(saved_prompts, dict) else {}
        self._previous_engine = app.settings["engine"]
        self._engine_prompt[self._previous_engine] = app.settings.get("prompt", "")
        self._setup_styles()

        header = tk.Frame(w, bg=HAZE)
        header.pack(fill="x", padx=pad, pady=(pad, self.px(9)))
        self.summary = tk.Label(header, fg=FG, bg=HAZE, font=("Microsoft YaHei UI", 11, "bold"))
        self.summary.pack(side="left")
        self.device = tk.Label(header, bg="#deefe9", fg=BRAND, font=FONT, padx=self.px(8),
                               pady=self.px(3))
        self.device.pack(side="right")

        footer = tk.Frame(w, bg=HAZE)
        footer.pack(side="bottom", fill="x", padx=pad, pady=self.px(10))
        self.save_button = tk.Button(footer, text="保存设置", command=self.save, fg="white",
                                     bg=BRAND, activebackground="#0b4f47", activeforeground="white",
                                     font=FONT, relief="flat", padx=pad, pady=self.px(5))
        self.save_button.pack(side="right")
        ttk.Button(footer, text="关闭", command=self.close, width=7,
                   style="Voice.TButton").pack(side="right", padx=self.px(7))
        self.message = tk.Label(footer, text="", font=FONT, fg=MUTED, anchor="w",
                                wraplength=self.px(305), justify="left", bg=HAZE)
        self.message.pack(side="left", fill="x", expand=True)

        self.tabs = ttk.Notebook(w, style="Voice.TNotebook")
        self.tabs.pack(fill="both", expand=True, padx=pad)
        self.model_tab = self._tab("识别模型")
        self.input_tab = self._tab("录音与输入")
        self.diag_tab = self._tab("诊断与恢复")
        self._model_form()
        self._input_form()
        self._diag_form()
        self.refresh(time.monotonic())
        if app.model_error or app.mic_error or app.hotkey_error or app._recover_text:
            self.tabs.select(self.diag_tab)
        w.update_idletasks()
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        width = min(sw-24, max(self.px(530), w.winfo_reqwidth()))
        height = min(sh-80, max(self.px(446), w.winfo_reqheight()))
        w.minsize(width, height)
        w.geometry(f"{width}x{height}+{max(0, (sw-width)//2)}+{max(0, (sh-height)//2-32)}")
        if not hidden:
            w.deiconify()
            w.lift()
            w.update_idletasks()
        u = ctypes.windll.user32
        u.GetAncestor.restype = ctypes.c_void_p
        self.hwnd = u.GetAncestor(ctypes.c_void_p(w.winfo_id()), 2) or w.winfo_id()

    def _setup_styles(self):
        style = ttk.Style(self.window)
        style.configure("Voice.TNotebook.Tab", font=FONT, padding=(self.px(12), self.px(5)))
        style.configure("Voice.TCheckbutton", font=FONT, background="white", foreground=FG)
        style.configure("Voice.TButton", font=FONT, padding=(self.px(4), self.px(3)))

    def _tab(self, title):
        frame = tk.Frame(self.tabs, bg="white", padx=self.px(16), pady=self.px(11))
        frame.columnconfigure(1, weight=1)
        self.tabs.add(frame, text=title)
        return frame

    def _label(self, tab, row, caption):
        label = tk.Label(tab, text=caption, font=FONT, fg=MUTED, bg="white", anchor="w")
        label.grid(row=row, column=0, padx=(0, self.px(12)), sticky="w")
        return label

    def _combo(self, tab, row, title, field, items, selected):
        self._label(tab, row, title)
        box = ttk.Combobox(tab, state="readonly", font=FONT, width=26)
        box.grid(row=row, column=1, sticky="ew", pady=self.px(5))
        self._choices(field, box, items, selected)
        return box

    def _choices(self, name, box, items, selected):
        keys = [key for label, key in items]
        box.configure(values=[label for label, key in items])
        box.current(keys.index(selected) if selected in keys else 0)
        self._forms[name] = (box, keys)

    def _value(self, field):
        box, keys = self._forms[field]
        return keys[box.current()]

    def _check(self, parent, title, key, default=None):
        value = self.app.settings[key] if default is None else default
        var = self._flags[key] = tk.BooleanVar(self.window, value=value)
        widget = ttk.Checkbutton(parent, text=title, variable=var, style="Voice.TCheckbutton")
        widget.pack(side="left", padx=(0, self.px(10)), pady=self.px(3))
        return widget

    def _row(self, tab, row, title):
        self._label(tab, row, title)
        frame = tk.Frame(tab, bg="white")
        frame.grid(row=row, column=1, sticky="ew", pady=self.px(4))
        return frame

    def _model_form(self):
        tab, cfg = self.model_tab, self.app.settings
        engines = [(asr_engine.engine_label(k), k) for k in asr_engine.ENGINES]
        engine = cfg["engine"]
        self._combo(tab, 0, "识别引擎", "engine", engines, engine).bind(
            "<<ComboboxSelected>>", self._engine_changed)
        self.models = self._combo(tab, 1, "模型大小", "voice_model", self.app.models[engine],
                                  cfg["voice_model"])
        self.models.bind("<<ComboboxSelected>>", self._component_status)
        self.components = tk.Label(tab, fg=BRAND, bg="white", font=FONT,
                                   justify="left", wraplength=self.px(360))
        self.components.grid(row=2, column=1, sticky="w")
        self.lang = self._combo(tab, 3, "识别语言", "language",
                                asr_engine.engine_languages(engine), cfg["language"])
        self.preferred = self._combo(tab, 4, "设备偏好", "device",
                                     [("优先 GPU，失败时改用 CPU", "cuda"),
                                      ("仅用 CPU", "cpu")], cfg["device"])
        self._whisper_device = cfg["device"]
        self.prompt_title = self._label(tab, 5, "提示词")
        self.prompt = ttk.Entry(tab, font=FONT)
        self.prompt.grid(row=5, column=1, sticky="ew", pady=self.px(5))
        self.help = tk.Label(tab, fg=MUTED, bg="white", font=FONT, justify="left",
                             wraplength=self.px(360))
        self.help.grid(row=6, column=1, sticky="w", pady=(0, self.px(4)))
        self.prefetch = self._check(self._row(tab, 7, "长句处理"), "录音中预识别（Qwen3）",
                                    "qwen_prefetch")
        self._engine_changed()

    def _engine_changed(self, event=None):
        engine = self._value("engine")
        if event is not None:
            self._engine_prompt[self._previous_engine] = self.prompt.get()
            if self._previous_engine == "whisper":
                self._whisper_device = self._value("device")
            self._previous_engine = engine
            cfg = self.app.settings
            key = cfg["voice_model"] if engine == cfg["engine"] else asr_engine.default_model(engine)
            self._choices("voice_model", self.models, self.app.models[engine], key)
            self._choices("language", self.lang, asr_engine.engine_languages(engine),
                          self._value("language"))
        whisper, qwen = engine == "whisper", engine == "qwen3"
        self.preferred.configure(state="readonly")
        self._choices("device", self.preferred,
                      [("优先 GPU，失败时改用 CPU", "cuda"), ("仅用 CPU", "cpu")] if whisper
                      else [("CPU · 引擎默认", "cpu")], self._whisper_device)
        _set_enabled(self.preferred, whisper)
        _set_enabled(self.prefetch, qwen)
        self.prompt_title.configure(text="热词" if qwen else "提示词")
        self.prompt.configure(state="normal")
        self.prompt.delete(0, "end")
        self.prompt.insert(0, self._engine_prompt.get(engine, ""))
        _set_enabled(self.prompt, whisper or qwen)
        self.help.configure(text=("多个词用逗号隔开，修改后会重新加载模型。" if qwen else
                                  "中文留空时，自动引导简体中文和中文标点。" if whisper else
                                  "该引擎无需提示词。"))
        self._component_status()

    def _component_status(self, event=None):
        missing = self.app.missing_components(self._value("engine"), self._value("voice_model"))
        if missing:
            self.components.configure(text=f"缺少{'、'.join(missing)}，保存后在诊断页下载。", fg=WARN)
        else:
            self.components.configure(text="本地组件已齐备", fg=BRAND)

    def _input_form(self):
        tab, cfg = self.input_tab, self.app.settings
        mics = [("跟随系统默认麦克风", None)]
        if not self.hidden:
            try:
                mics += [(name, name) for name in self.app.microphone_choices()]
            except Exception:
                self.notice("未能列出输入设备，请检查麦克风权限")
        if cfg["microphone"] and cfg["microphone"] not in [i[1] for i in mics]:
            mics.append(("设备未连接 · " + cfg["microphone"], cfg["microphone"]))
        self._combo(tab, 0, "麦克风", "microphone", mics, cfg["microphone"])
        self._combo(tab, 1, "送入文字", "insert_mode", [
            ("粘贴（切换窗口后只复制）", "paste"),
            ("逐字键入（切换窗口后只复制）", "type"), ("仅复制到剪贴板", "copy")],
            cfg["insert_mode"])
        keys = [f"f{i}" for i in range(1, 13)]
        if cfg["hotkey"] not in keys:
            keys.append(cfg["hotkey"])
        row = self._row(tab, 2, "录音快捷键")
        self._check(row, "启用", "hotkey_enabled")
        key_box = ttk.Combobox(row, state="readonly", width=7, font=FONT)
        key_box.pack(side="left", padx=(0, self.px(12)))
        self._choices("hotkey", key_box, [(k.upper(), k) for k in keys], cfg["hotkey"])
        self._check(row, "提示音", "beep")
        self._numbers = {}
        for i, (key, title, hint) in enumerate([
                ("silence", "静音停录", "秒，停顿达到此时长后停止"),
                ("max_seconds", "口述上限", "秒，达到上限后停录并识别"),
                ("rms_threshold", "声音阈值", "RMS，越小越灵敏，默认 0.012")], start=3):
            row = self._row(tab, i, title)
            value = self._numbers[key] = ttk.Entry(row, font=FONT, width=8)
            value.insert(0, f"{cfg[key]:g}")
            value.pack(side="left", padx=(0, self.px(8)))
            tk.Label(row, text=hint, fg=MUTED, bg="white", font=FONT).pack(side="left")
        options = self._row(tab, 6, "文字处理")
        self._check(options, "保留标点", "punct_mode", cfg["punct_mode"] == "on")
        self._check(options, "压缩短暂停顿", "compress_pauses")
        if self.app.can_keep_recordings:
            self._check(self._row(tab, 7, "本地留存"), "保留最近 30 条原始录音", "keep_recordings")

    def _diag_form(self):
        tab = self.diag_tab
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=0)
        tab.rowconfigure(0, weight=1)
        self.preview = tk.Text(tab, font=FONT, wrap="char", width=38, height=8, relief="flat",
                               bg=HAZE, fg=FG, padx=self.px(9), pady=self.px(6), spacing3=2)
        scroll = ttk.Scrollbar(tab, orient="vertical", command=self.preview.yview)
        self.preview.configure(yscrollcommand=scroll.set, state="disabled")
        self.preview.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        actions = tk.Frame(tab, bg="white")
        actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(self.px(8), 0))

        def button(text, command, index):
            b = ttk.Button(actions, style="Voice.TButton", text=text, command=command)
            b.grid(row=index // 3, column=index % 3, sticky="ew", padx=2, pady=2)
            actions.columnconfigure(index % 3, weight=1)
            return b

        self.load = button("重新加载模型", self._reload, 0)
        self.mic = button("重连麦克风", self.app.reconnect_mic, 1)
        self.key = button("重试快捷键", self.app._register_hotkey, 2)
        self.cancel = button("取消下载", self.app._load_cancel.set, 3)
        self.retry = button("重试复制口述", self.app.retry_copy, 4)
        button("复制诊断信息", self._copy_diag, 5)

    def _copy_diag(self):
        info = self.preview.get("1.0", "end-1c")
        outcome = self.app._copy_only(info, "复制本地诊断")
        self.notice("已复制以上诊断信息" if outcome.status == "copied" else "复制失败，请稍后再试")

    def _reload(self):
        self.app.reload_model(allow_download=self.load.cget("text") == "下载并加载模型")

    def notice(self, text):
        self._notice_until = time.monotonic() + 5
        self.message.configure(text=text, fg=WARN)

    def save(self, event=None):
        changes = {k: self._value(k) for k in self._forms}
        if changes["engine"] != "whisper":
            changes["device"] = self._whisper_device
        changes.update({k: v.get() for k, v in self._flags.items()})
        changes["punct_mode"] = "on" if changes["punct_mode"] else "off"
        changes["prompt"] = self.prompt.get().strip()
        # 切换到其他引擎时保留此前的 Whisper 提示词或 Qwen3 热词。
        self._engine_prompt[changes["engine"]] = changes["prompt"]
        changes["engine_prompts"] = dict(self._engine_prompt)
        for key, lo, hi, label in (("silence", 0.1, 3600, "静音停录"),
                                   ("max_seconds", 1, 3600, "口述上限"),
                                   ("rms_threshold", 0.0001, 1, "声音阈值")):
            try:
                n = float(self._numbers[key].get())
                if not math.isfinite(n) or not lo <= n <= hi:
                    raise ValueError
            except ValueError:
                self.tabs.select(self.input_tab)
                self.notice(f"{label}应在 {lo} 至 {hi} 之间")
                return
            changes[key] = n
        error = self.app.apply_settings(changes)
        if error:
            self.notice(error)
        elif self.app.missing_components():
            self.tabs.select(self.diag_tab)
            self.notice("已保存，点击“下载并加载模型”后联网补齐")
        else:
            self.notice("已保存设置")
            self.message.configure(fg=BRAND)
        self.refresh(time.monotonic())

    def refresh(self, now):
        app = self.app
        state = app.state()
        snapshot = (app.device_text, state, app.model_error, app.mic_error, app.hotkey_error,
                    app.last_result_text, app.last_error, app.load_seconds, app.asr_seconds,
                    app._download_active, app._hotkey_registered, app.status_text)
        if now >= self._notice_until:
            message = {"loading": app.status_text, "busy": "识别完成后可以保存",
                       "rec": "录音结束后可以保存", "paused": "已暂停监听",
                       "model_error": "模型不可用，请查看诊断与恢复",
                       "mic_error": "麦克风不可用，请查看诊断与恢复"}.get(state)
            if not message and app.device_info.get("reason"):
                message = "已回退到 CPU，请查看诊断与恢复"
            if not message and app.hotkey_error:
                message = "快捷键不可用，请查看诊断与恢复"
            self.message.configure(text=message or "保存后生效 · Ctrl+S",
                                   fg=WARN if message else MUTED)
        if self._snapshot == snapshot:
            return
        self._snapshot = snapshot
        self.summary.configure(text=f"{asr_engine.engine_label(app.settings['engine'])}"
                                    f"  {app.settings['voice_model']}")
        warning = app.device_info.get("reason") or app.model_error
        self.device.configure(text=app.device_text, bg="#fff2d4" if warning else "#deefe9",
                              fg=WARN if warning else BRAND)
        self._component_status()
        locked = app.recording or app.busy or app.loading
        self.save_button.configure(state="disabled" if locked else "normal")
        self.load.configure(text="下载并加载模型" if app.missing_components() else "重新加载模型")
        _set_enabled(self.load, not locked)
        _set_enabled(self.mic, not app.recording and not app.settings.get("paused"))
        _set_enabled(self.key, app.settings["hotkey_enabled"] and not app._hotkey_registered)
        _set_enabled(self.cancel, app.loading and app._download_active)
        _set_enabled(self.retry, bool(app._recover_text) and not locked)
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert("1.0", app.diagnostics())
        self.preview.configure(state="disabled")

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.app.settings_window = None
        self.window.destroy()
