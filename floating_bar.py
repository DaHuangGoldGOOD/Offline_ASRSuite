"""悬浮置顶小窗：麦克风按钮（用户绘制的 PNG 素材）+ 状态文字。

- 置顶、无边框、不抢焦点（WS_EX_NOACTIVATE）：点击它时当前窗口保持前台，
  识别结果才能粘贴到正确的输入框里；点击后若前台仍被系统抢走，会把焦点
  还给之前的窗口。
- 左键点圆形按钮 = 开始/停止录音；右侧文字区域可按住拖动（位置自动记住）。
- 按钮素材: background.png（纯白圆形，按状态染色）+ mic.png（白色麦克风），
  文件缺失时退回内置图形按钮。
"""
import ctypes
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageChops, ImageTk

WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080  # 不出现在任务栏/Alt+Tab
GWL_EXSTYLE = -20
HWND_TOPMOST = -1  # 置顶带；作为 HWND 参数传 -1
# SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE：只改 z 序，不动位置也不抢焦点
SWP_TOPMOST_FLAGS = 0x0001 | 0x0002 | 0x0010

BUTTON_SIZE = 40
STATE_TEXT = {"loading": "加载模型...", "idle": "点击说话",
              "rec": "录音中，点击停止", "busy": "识别中...", "paused": "已暂停"}
STATE_COLOR = {"loading": "#5f6368", "idle": "#2ea043", "rec": "#da3633",
               "busy": "#f0821e", "paused": "#5f6368", "rec_dim": "#7a1e1c"}


def _hex_rgb(h: str) -> tuple:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _load_pngs() -> tuple:
    root = Path(__file__).parent
    bg = Image.open(root / "background.png").convert("RGBA").resize(
        (BUTTON_SIZE, BUTTON_SIZE), Image.LANCZOS)
    mic = Image.open(root / "mic.png").convert("RGBA")
    w, h = mic.size
    mic = mic.resize((round(w * 26 / h), 26), Image.LANCZOS)
    return bg, mic


def _tint(bg: Image.Image, color: tuple) -> Image.Image:
    # 纯白底乘以目标色 = 目标色，透明边缘保持透明
    solid = Image.new("RGBA", bg.size, color + (255,))
    return ImageChops.multiply(bg, solid)


class FloatingBar:
    def __init__(self, app):
        self.app = app
        s = app.settings
        self.root = tk.Tk()
        self.root.title("Whisper语音输入")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.93)
        self.root.configure(bg="#1e1f24")

        W, H = 186, 52
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = s.get("fx") if s.get("fx") is not None else sw - W - 40
        y = s.get("fy") if s.get("fy") is not None else sh - H - 90
        x = max(0, min(int(x), sw - W))
        y = max(0, min(int(y), sh - H))
        self.root.geometry(f"{W}x{H}+{x}+{y}")

        pad = tk.Frame(self.root, bg="#1e1f24")
        pad.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas = tk.Canvas(pad, width=BUTTON_SIZE, height=BUTTON_SIZE,
                                bg="#1e1f24", highlightthickness=0, cursor="hand2",
                                takefocus=0)
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>", self._on_click)
        self.label = tk.Label(pad, text=STATE_TEXT["loading"], bg="#1e1f24",
                              fg="#bdc1c6", font=("Microsoft YaHei UI", 9),
                              anchor="w", takefocus=0)
        self.label.pack(side="left", fill="both", expand=True, padx=(9, 0))
        for w in (self.label, pad):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
            w.bind("<ButtonRelease-1>", self._drag_end)

        self._state = "loading"
        self._pulse_on = False
        self._pulse_job = None
        self._drag_dx = self._drag_dy = 0
        self._focus_target = 0
        self._last_fg = 0

        self._photos = {}
        self._img_item = None
        try:
            self._make_photos()
            self._img_item = self.canvas.create_image(
                0, 0, anchor="nw", image=self._photos["loading"])
        except FileNotFoundError:
            self._has_imgs = False
            self._draw_button(STATE_COLOR["loading"])  # 素材缺失时的内置图形
        else:
            self._has_imgs = True
        # 顶层 TkTopLevel 包装窗口要等首次映射后才存在，且映射时 Tk 会重写
        # 扩展样式——一次性设置会输给时序竞态，改为周期性自愈式补设（幂等）
        self.hwnd = 0
        self.root.after(50, self._ensure_noactivate)
        self._sample_fg()

    # ---------- 按钮渲染 ----------

    def _make_photos(self):
        bg, mic = _load_pngs()
        mx = (BUTTON_SIZE - mic.width) // 2
        my = (BUTTON_SIZE - mic.height) // 2
        for key, color in STATE_COLOR.items():
            frame = Image.new("RGBA", (BUTTON_SIZE, BUTTON_SIZE), (0, 0, 0, 0))
            frame.alpha_composite(_tint(bg, _hex_rgb(color)))
            frame.alpha_composite(mic, (mx, my))
            # master 必须绑定本窗口的解释器，多解释器场景下默认 root 会串
            self._photos[key] = ImageTk.PhotoImage(frame, master=self.canvas)

    def _set_button(self, key: str):
        if self._has_imgs:
            self.canvas.itemconfig(self._img_item, image=self._photos[key])
        else:
            self._draw_button(STATE_COLOR.get(key, STATE_COLOR["idle"]))

    def _draw_button(self, color: str):
        """素材缺失时的兜底：内置图形按钮。"""
        c = self.canvas
        c.delete("all")
        c.create_oval(2, 2, 38, 38, fill=color, outline="")
        c.create_rectangle(15, 8, 25, 22, fill="white", outline="")
        c.create_arc(11, 15, 29, 29, start=0, extent=180, style="arc",
                     outline="white", width=2)
        c.create_line(20, 29, 20, 33, fill="white", width=2)
        c.create_line(14, 33, 26, 33, fill="white", width=2)

    def set_state(self, state: str):
        self._state = state
        if self._pulse_job is not None:
            self.root.after_cancel(self._pulse_job)
            self._pulse_job = None
        if state == "rec":
            self._pulse()
        else:
            self._set_button(state)
        self.label.config(text=STATE_TEXT.get(state, state))

    def _pulse(self):
        self._pulse_on = not self._pulse_on
        self._set_button("rec" if self._pulse_on else "rec_dim")
        self._pulse_job = self.root.after(450, self._pulse)

    def set_status(self, text: str):
        self.label.config(text=text)

    # ---------- 焦点保护 ----------

    def _on_click(self, _event=None):
        u = ctypes.windll.user32
        fg = u.GetForegroundWindow()
        # 点击瞬间可能正处于前台切换中间态（fg=0 或是自己），用最近采样兜底
        if fg and fg != self.hwnd and fg != self.root.winfo_id():
            self._focus_target = fg
        else:
            self._focus_target = self._last_fg
        self.app.toggle_record()
        self.root.after(120, self._restore_focus)

    def _restore_focus(self):
        """NOACTIVATE 正常时前台不变（此调用为空转）；若系统仍抢了焦点，
        说明用户之前正在打字的窗口被切走，把它还回去。"""
        target = self._focus_target
        self._focus_target = 0
        if not target:
            return
        u = ctypes.windll.user32
        fg = u.GetForegroundWindow()
        if fg == self.hwnd or fg == self.root.winfo_id():
            u.SetForegroundWindow(target)

    # ---------- 不抢焦点 ----------

    def _sample_fg(self):
        """每 0.5s：补齐 NOACTIVATE 样式与置顶（自愈）+ 记录最近的前台窗口，
        作为点击后还原焦点的目标。"""
        try:
            self._ensure_noactivate()
            self._ensure_topmost()
            fg = ctypes.windll.user32.GetForegroundWindow()
            if fg and fg != self.hwnd and fg != self.root.winfo_id():
                self._last_fg = fg
        except Exception:
            pass
        self.root.after(500, self._sample_fg)

    def _ensure_noactivate(self):
        """确保当前顶层窗口带 NOACTIVATE；幂等，窗口重建后也能自动补上。"""
        u = ctypes.windll.user32
        u.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        u.GetAncestor.restype = ctypes.c_void_p
        u.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
        u.GetWindowLongPtrW.restype = ctypes.c_void_p
        u.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        u.SetWindowLongPtrW.restype = ctypes.c_void_p
        raw_id = self.root.winfo_id()
        # winfo_id 是 TkChild；真正的顶层窗口要沿祖先链找（GetParent 对
        # Tk 的窗口层级会返回 0）
        GA_ROOT = 2
        hwnd = u.GetAncestor(raw_id, GA_ROOT) or raw_id
        style = u.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) or 0
        if not (style & WS_EX_NOACTIVATE):
            u.SetWindowLongPtrW(hwnd, GWL_EXSTYLE,
                                style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        self.hwnd = hwnd

    def _ensure_topmost(self):
        """置顶会被系统降级（其他 topmost 窗口后来居上、UAC 提升边界、窗口
        重建等），与 NOACTIVATE 一样周期性补设；SWP_NOACTIVATE 保证不抢焦点。"""
        u = ctypes.windll.user32
        u.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        u.SetWindowPos.restype = ctypes.c_bool
        u.SetWindowPos(self.hwnd, ctypes.c_void_p(HWND_TOPMOST & 0xFFFFFFFFFFFFFFFF),
                       0, 0, 0, 0, SWP_TOPMOST_FLAGS)

    # ---------- 拖动 ----------

    def _drag_start(self, e):
        self._drag_dx, self._drag_dy = e.x, e.y

    def _drag_move(self, e):
        x = self.root.winfo_x() + e.x - self._drag_dx
        y = self.root.winfo_y() + e.y - self._drag_dy
        self.root.geometry(f"+{max(0, x)}+{max(0, y)}")

    def _drag_end(self, e):
        from voice_input import save_settings
        self.app.settings["fx"] = self.root.winfo_x()
        self.app.settings["fy"] = self.root.winfo_y()
        save_settings(self.app.settings)

    # ---------- 生命周期 ----------

    def after(self, ms, fn):
        self.root.after(ms, fn)

    def run(self):
        self.root.mainloop()

    def quit(self):
        try:
            self.root.quit()
            self.root.destroy()
        except tk.TclError:
            pass
