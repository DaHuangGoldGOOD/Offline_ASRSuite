"""不激活目标窗口的口述悬浮窗。操作、实际设备和上次输入结果分别呈现。"""
import ctypes
import math
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont

from PIL import Image, ImageChops, ImageTk

WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
GWL_EXSTYLE = -20
SWP_TOPMOST_FLAGS = 0x0001 | 0x0002 | 0x0010  # NOSIZE | NOMOVE | NOACTIVATE
BG = "#1b292f"
TEXT = "#f4fbfa"
MUTED = "#c9d7de"
WARN = "#ffd08c"
GREEN = "#7be1c5"
STATE_COLOR = {"loading": "#476373", "idle": "#1d866c", "rec": "#bd3d42",
               "busy": "#3669a1", "paused": "#536673",
               "model_error": "#9d550c", "mic_error": "#9d550c"}


def _fit(text, font, width):
    if font.measure(text) <= width:
        return text
    end = min(72, len(text))
    while end and font.measure(text[:end] + "…") > width:
        end -= 1
    return text[:end] + "…"


def _clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


class FloatingBar:
    def __init__(self, app, hidden=False):
        self.app = app
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("离线语音输入")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=BG)
        scale = max(1, self.root.winfo_fpixels("1i") / 96)
        self.px = lambda x: round(x * scale)
        px = self.px
        self.heading = tkfont.Font(root=self.root, family="Microsoft YaHei UI",
                                   size=10, weight="bold")
        self.small = tkfont.Font(root=self.root, family="Microsoft YaHei UI", size=9)
        self.badge = tkfont.Font(root=self.root, family="Segoe UI", size=9, weight="bold")
        self.button_size = px(42)
        self.text_w = max(px(188), self.small.measure("上限停录 · 仅复制，请按 Ctrl+V"))
        self.width = self.button_size + self.text_w + px(42)
        self.height = max(self.button_size + px(18), self.heading.metrics("linespace")
                          + self.small.metrics("linespace") + px(22))
        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()

        def pos(key, fallback, limit):
            try:
                value = int(app.settings.get(key))
            except (ValueError, TypeError, OverflowError):
                value = fallback
            return max(0, min(value, limit))

        x = pos("fx", self.screen_w - self.width - px(40), self.screen_w - self.width)
        y = pos("fy", self.screen_h - self.height - px(90), self.screen_h - self.height)
        self.root.geometry(f"{self.width}x{self.height}+{x}+{y}")
        self.canvas = tk.Canvas(self.root, width=self.button_size, height=self.button_size,
                                bg=BG, highlightthickness=0, cursor="hand2", takefocus=0)
        self.canvas.place(x=px(9), rely=0.5, anchor="w")
        self.canvas.bind("<Button-1>", self._on_click)
        self._photos = {}
        self._make_photos()
        self._img_item = self.canvas.create_image(0, 0, anchor="nw", image=self._photos["loading"])
        left = px(19) + self.button_size
        self.label = tk.Label(self.root, font=self.heading, anchor="w", bg=BG, fg=TEXT,
                              padx=0, pady=0, bd=0)
        self.label.place(x=left, rely=0.32, anchor="w")
        self.device_label = tk.Label(self.root, font=self.badge, bg=BG, fg=GREEN, bd=0,
                                     padx=0, pady=0)
        self.device_label.place(x=left + self.text_w, rely=0.32, anchor="e")
        self.detail = tk.Label(self.root, font=self.small, anchor="w", bg=BG, fg=MUTED,
                               padx=0, pady=0, bd=0)
        self.detail.place(x=left, rely=0.70, anchor="w", width=self.text_w)
        self.tools = tk.Label(self.root, text="⋮", font=("Segoe UI", 14, "bold"),
                              cursor="hand2", fg=MUTED, bg=BG, bd=0, padx=0)
        self.tools.place(relx=1, x=-px(2), rely=0.5, anchor="e", width=px(20))
        self.tools.bind("<Button-1>", self._settings)
        self.tools.bind("<Enter>", lambda e: self.tools.configure(fg=GREEN))
        self.tools.bind("<Leave>", lambda e: self.tools.configure(fg=MUTED))
        self.root.bind("<Button-3>", self._settings)
        self.meter = tk.Canvas(self.root, height=px(4), width=self.text_w,
                               bg=BG, bd=0, highlightthickness=0)
        self.meter.place(x=left, rely=1, y=-px(3), anchor="sw")
        self.bars = [self.meter.create_rectangle(i*self.text_w/20, 0,
                     (i+1)*self.text_w/20-px(2), px(4), fill=BG, outline="") for i in range(20)]
        self._last_level = None
        self._drag_offset = None
        self._state = "loading"
        self._last_display = None
        self.hwnd = 0
        self._sample_job = None
        self._last_fg = 0
        self._focus_target = 0
        self._status = ""
        self.root.bind("<ButtonPress-1>", self._drag_start)
        self.root.bind("<B1-Motion>", self._drag_move)
        self.root.bind("<ButtonRelease-1>", self._drag_end)
        self.set_state("loading")
        self.label.configure(text="正在启动")
        self.detail.configure(text="准备识别模型与麦克风")
        if not hidden:
            self.root.update_idletasks()
            self._ensure_noactivate()
            self.root.deiconify()
            self._sample_fg()

    def _make_photos(self):
        size = self.button_size
        root = Path(__file__).parent
        try:
            with Image.open(root / "background.png") as source:
                bg = source.convert("RGBA").resize((size, size), Image.LANCZOS)
            with Image.open(root / "mic.png") as source:
                h = self.px(26)
                mic = source.convert("RGBA").resize((round(source.width*h/source.height), h),
                                                     Image.LANCZOS)
        except OSError:
            from PIL import ImageDraw
            bg = Image.new("RGBA", (size, size))
            ImageDraw.Draw(bg).ellipse((0, 0, size-1, size-1), fill="white")
            mic = Image.new("RGBA", (size, size))
            pen = ImageDraw.Draw(mic)
            pen.rounded_rectangle((size*.39, size*.2, size*.61, size*.6), radius=size*.1,
                                  fill="white")
            pen.arc((size*.30, size*.35, size*.7, size*.7), 0, 180, fill="white",
                    width=self.px(2))
            pen.line((size*.5, size*.7, size*.5, size*.8), fill="white", width=self.px(2))
        for state, color in STATE_COLOR.items():
            frame = ImageChops.multiply(bg, Image.new("RGBA", bg.size, color))
            if state == "rec":
                from PIL import ImageDraw
                ImageDraw.Draw(frame).rounded_rectangle(
                    (size*.32, size*.32, size*.68, size*.68), self.px(2), fill="white")
            else:
                frame.alpha_composite(mic, ((size-mic.width)//2, (size-mic.height)//2))
            self._photos[state] = ImageTk.PhotoImage(frame, master=self.canvas)

    def set_state(self, state):
        self._state = state
        self.canvas.itemconfigure(self._img_item, image=self._photos.get(state, self._photos["idle"]))

    def set_status(self, text):
        self._status = text

    def _lines(self, now):
        app, state = self.app, self._state
        if state == "rec":
            elapsed = max(0, now - app.record_start, app.samples / 16000)
            remaining = app.settings["max_seconds"] - elapsed
            title = "录音中  " + _clock(elapsed)
            if remaining <= 5:
                return title, f"{max(1, math.ceil(remaining))} 秒后到达上限，停录并识别", WARN
            quiet = max(0, now - app.last_voice_time)
            silence = app.settings["silence"]
            if quiet >= 0.35:
                verb = "停录" if app.speech_started else "取消"
                return title, f"持续静音 {max(0, silence-quiet):.1f} 秒后{verb}", WARN
            return title, f"点击停止 · 静音 {silence:g} 秒停录", MUTED
        if state == "busy":
            detail = {"limit": "已到上限", "disconnect": "麦克风断开"}.get(app.stop_reason, "已停录")
            return "正在识别", f"{detail} · 已等待 {now-app.stopped_at:.1f} 秒", MUTED
        if state == "paused":
            return "已暂停", "已释放麦克风 · 点击恢复", MUTED
        if state == "loading":
            return "加载模型", self._status or "请稍候", MUTED
        if state == "model_error":
            if app._missing:
                return "模型组件缺失", "点击检查并下载", WARN
            return "模型加载失败", "点击重试加载", WARN
        if state == "mic_error":
            return "麦克风不可用", "点击重新连接", WARN
        title = "点击说话"
        if app._hotkey_registered:
            title += " · " + app.settings["hotkey"].upper()
        outcome = app.last_result
        if outcome:
            if outcome.status == "copied":
                partial = "已发送" in outcome.reason
                if partial:
                    return title, "部分键入 · 已复制全文", WARN
                if app.stop_reason == "limit":
                    return title, "上限停录 · 仅复制，请按 Ctrl+V", WARN
                if "切换" in outcome.reason:
                    return title, "窗口已切换 · 仅复制，请按 Ctrl+V", WARN
                return title, "仅复制到剪贴板 · 请按 Ctrl+V", WARN
            if outcome.status == "failed":
                return title, "输入失败 · 设置中重试复制", WARN
        if app.last_result_text and app.last_result_text == app.last_error:
            return title, "识别中断 · 设置中查看原因", WARN
        if app.last_result_text and now - app.last_result_time < 7:
            return title, app.last_result_text, GREEN if outcome else WARN
        if app.hotkey_error:
            return title, "快捷键不可用 · 设置中重试", WARN
        if app.device_info.get("reason"):
            return title, "显卡加速未生效 · 设置中查看", WARN
        return title, f"静音 {app.settings['silence']:g} 秒停录 · 右键设置", MUTED

    def refresh(self, now):
        state = self.app.state()
        if self._state != state:
            self.set_state(state)
        title, hint, color = self._lines(now)
        info = self.app.device_info
        device = info.get("actual") or self.app.device
        badge = {"cuda": "GPU" if info.get("stage") == "verified" else "GPU 待验",
                 "cpu": "CPU"}.get(device, "")
        warn = bool(info.get("reason"))
        if warn:
            badge = "CPU 回退"
        display = (title, hint, color, badge, warn)
        if self._last_display != display:
            self._last_display = display
            self.device_label.configure(text=badge, fg=WARN if warn else GREEN)
            room = self.text_w - self.badge.measure(badge) - self.px(4)
            self.label.configure(text=_fit(title, self.heading, room))
            self.detail.configure(text=_fit(hint, self.small, self.text_w), fg=color)
        level = -1
        if state == "rec":
            db = 20 * math.log10(max(1e-5, self.app.level))
            level = min(20, max(0, round((db + 60)/3)))
        if level != self._last_level:
            self._last_level = level
            for i, bar in enumerate(self.bars):
                ink = (GREEN if i < 17 else WARN) if i < level else "#384e54"
                self.meter.itemconfigure(bar, fill=BG if level < 0 else ink)

    def _settings(self, event):
        self.app._show_settings()
        return "break"

    def _on_click(self, event):
        u = ctypes.windll.user32
        fg = u.GetForegroundWindow()
        self._focus_target = fg if fg and fg not in (self.hwnd, self.root.winfo_id()) else self._last_fg
        self.app.primary_action()
        self.after(120, self._restore_focus)
        return "break"

    def _restore_focus(self):
        target, self._focus_target = self._focus_target, 0
        u = ctypes.windll.user32
        if target and u.GetForegroundWindow() in (self.hwnd, self.root.winfo_id()):
            u.SetForegroundWindow(ctypes.c_void_p(target))

    def _sample_fg(self):
        try:
            self._ensure_noactivate()
            u = ctypes.windll.user32
            u.SetWindowPos(ctypes.c_void_p(self.hwnd), ctypes.c_void_p(-1),
                           0, 0, 0, 0, SWP_TOPMOST_FLAGS)
            fg = u.GetForegroundWindow()
            if fg and fg not in (self.hwnd, self.root.winfo_id()):
                self._last_fg = fg
        except OSError:
            pass
        self._sample_job = self.after(750, self._sample_fg)

    def _ensure_noactivate(self):
        u = ctypes.windll.user32
        u.GetForegroundWindow.restype = ctypes.c_void_p
        u.GetAncestor.restype = ctypes.c_void_p
        u.GetWindowLongPtrW.restype = ctypes.c_void_p
        raw = self.root.winfo_id()
        self.hwnd = u.GetAncestor(ctypes.c_void_p(raw), 2) or raw
        hwnd = ctypes.c_void_p(self.hwnd)
        style = u.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) or 0
        flags = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        if style & flags != flags:
            u.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ctypes.c_void_p(style | flags))

    def _drag_start(self, event):
        self._drag_offset = (event.x_root, event.y_root, self.root.winfo_x(), self.root.winfo_y())

    def _drag_move(self, event):
        if not self._drag_offset:
            return
        start_x, start_y, old_x, old_y = self._drag_offset
        x = min(old_x + event.x_root-start_x, self.screen_w-self.width)
        y = min(old_y + event.y_root-start_y, self.screen_h-self.height)
        self.root.geometry(f"+{max(0, x)}+{max(0, y)}")

    def _drag_end(self, event):
        if self._drag_offset and self._drag_offset[2:] != (self.root.winfo_x(), self.root.winfo_y()):
            self.app.save_position(self.root.winfo_x(), self.root.winfo_y())
        self._drag_offset = None

    def after(self, ms, fn):
        return self.root.after(ms, fn)

    def run(self):
        self.root.mainloop()

    def quit(self):
        try:
            # 该解释器仅由输入端使用，清除轮询和未触发的焦点还原任务。
            for job in self.root.tk.call("after", "info"):
                self.root.after_cancel(job)
            self.root.quit()
            self.root.destroy()
        except tk.TclError:
            pass
