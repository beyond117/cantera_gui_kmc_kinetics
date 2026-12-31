#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-KMC —— 基于 Cantera 机理文件的气相反应动力学蒙特卡洛模拟器（图形界面）
====================================================================================

功能
----
* 读取任意 Cantera YAML 机理文件（默认自带 ``data/gri30.yaml``，GRI-Mech 3.0）；
* 手工选择参与反应的化合物并逐个指定分子个数；
* 设定温度 T、压力 P、最大事件数、最大模拟时间等条件；
* 采用 Gillespie 直接法（SSA）时钟推进，输出各物种分子数/摩尔分数随时间的变化；
* 输出反应通道（基元反应）事件通量统计；
* 一键把全部计算结果保存为文本文件（也可导出 CSV 与图片）。

运行
----
    python kmc_gui.py

依赖：``cantera``、``numpy``、``matplotlib`` 以及 Python 自带的 ``tkinter``。
"""

from __future__ import annotations

import datetime
import os
import sys
import threading
import time
import traceback

import numpy as np

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

# --------------------------------------------------------------------------
# 让脚本在任意工作目录下都能导入同目录下的 kmc 包
# --------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import matplotlib                                   # noqa: E402

# TkAgg 后端需要 matplotlib 的 C 扩展 _tkagg。少数 Python 发行版
# （例如 python-build-standalone 自带的解释器）无法加载它，此时自动退回到
# “Agg 渲染 + Tk 图片显示”的方案，界面与功能保持一致。
try:                                                # pragma: no cover
    import matplotlib.backends._tkagg  # noqa: F401
    TKAGG_OK = True
except Exception:                                   # pragma: no cover
    TKAGG_OK = False

matplotlib.use("TkAgg" if TKAGG_OK else "Agg")

from matplotlib.figure import Figure                # noqa: E402

if TKAGG_OK:                                        # pragma: no cover
    from matplotlib.backends.backend_tkagg import (  # noqa: E402
        FigureCanvasTkAgg, NavigationToolbar2Tk,
    )
else:
    FigureCanvasTkAgg = None                        # type: ignore
    NavigationToolbar2Tk = None                     # type: ignore

from kmc import (                                   # noqa: E402
    Mechanism, MechanismError, KMCEngine, KMCConfig,
    build_text_report, save_text_report, save_csv,
)

DEFAULT_YAML = os.path.join(APP_DIR, "data", "gri30.yaml")
RESULT_DIR = os.path.join(APP_DIR, "results")

APP_TITLE = "Cantera-KMC · Gas-Phase KMC Simulator"

#: 常用反应物体系的预设配比（摩尔比）
PRESETS = {
    "— Custom —": None,
    "CH4 / Air (stoich.)": {"CH4": 1, "O2": 2, "N2": 7.52},
    "H2 / Air (stoich.)": {"H2": 2, "O2": 1, "N2": 3.76},
    "CO / Air (stoich.)": {"CO": 2, "O2": 1, "N2": 3.76},
    "C3H8 / Air (stoich.)": {"C3H8": 1, "O2": 5, "N2": 18.8},
    "CH3OH / Air (stoich.)": {"CH3OH": 2, "O2": 3, "N2": 11.28},
    "CH4 / Pure O2": {"CH4": 1, "O2": 2},
    "H2 / Pure O2": {"H2": 2, "O2": 1},
    "CH4 fuel-rich (partial oxidation)": {"CH4": 1, "O2": 1, "N2": 3.76},
    "Pure CH4 (pyrolysis)": {"CH4": 1},
}


# ==========================================================================
# 中文字体
# ==========================================================================
def setup_matplotlib_fonts() -> bool:
    """为 matplotlib 挑选可用的中文字体，返回是否找到。"""
    from matplotlib import font_manager
    preferred = [
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans SC",
        "Source Han Sans SC", "Source Han Sans CN",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
        "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC",
        "Droid Sans Fallback", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in preferred if name in available]
    matplotlib.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["font.size"] = 9
    return bool(chosen)


CJK_OK = setup_matplotlib_fonts()


def L(zh: str, en: str) -> str:
    """没有中文字体时退回英文标签，避免图上出现方框。"""
    return zh if CJK_OK else en


# ==========================================================================
# 可滚动容器
# ==========================================================================
class ScrollFrame(ttk.Frame):
    """带垂直滚动条的容器，内容放在 ``.inner`` 中。"""

    def __init__(self, master, width: int = 330, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0,
                                width=width)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        for widget in (self.canvas, self.inner):
            widget.bind("<Enter>", self._bind_wheel)
            widget.bind("<Leave>", self._unbind_wheel)

    def _on_inner(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, event):
        self.canvas.itemconfigure(self._win, width=event.width)

    def _bind_wheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _on_wheel(self, event):
        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(delta, "units")


# ==========================================================================
# matplotlib 画布
# ==========================================================================
class AggTkCanvas(ttk.Frame):
    """TkAgg 不可用时的备用画布。

    用 matplotlib 的 Agg 后端把 Figure 渲染成 PNG，再交给 Tk 8.6 原生的
    PNG 支持显示（不依赖 Pillow）。对外提供与 ``FigureCanvasTkAgg`` 相同的
    ``figure`` / ``draw`` / ``draw_idle`` / ``get_tk_widget`` 接口。
    """

    def __init__(self, figure: Figure, master, dpi: int = 100, **kw):
        super().__init__(master, **kw)
        self.figure = figure
        self._dpi = dpi
        self._photo = None
        self._pending = None
        self._size = (0, 0)

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(figure)

        self.label = ttk.Label(self, anchor="center", background="#ffffff")
        self.label.pack(fill="both", expand=True)
        self.label.bind("<Configure>", self._on_resize)

    def get_tk_widget(self):
        return self

    def _on_resize(self, event):
        if (event.width, event.height) == self._size:
            return
        self._size = (event.width, event.height)
        if self._pending is not None:
            try:
                self.after_cancel(self._pending)
            except Exception:
                pass
        self._pending = self.after(180, self.draw)

    def draw(self):
        import base64
        import io

        self._pending = None
        w, h = self._size
        if w < 50 or h < 50:
            return
        w = min(w, 4000)
        h = min(h, 4000)
        self.figure.set_size_inches(w / self._dpi, h / self._dpi)
        buf = io.BytesIO()
        self.figure.savefig(buf, format="png", dpi=self._dpi,
                            facecolor=self.figure.get_facecolor())
        buf.seek(0)
        try:
            self._photo = tk.PhotoImage(data=base64.b64encode(buf.read()))
            self.label.configure(image=self._photo)
        except Exception:
            pass

    def draw_idle(self):
        if self._pending is None:
            self._pending = self.after(30, self.draw)


class DummyCanvas(ttk.Frame):
    """既不支持 TkAgg、也不支持 Tk 图片显示时的占位画布。

    图像本身仍然完整地保存在 ``figure`` 对象里：界面上的数据表、文本报告、
    保存 PNG/文本/CSV 全部照常可用，只是不在窗口内实时绘制曲线。
    """

    def __init__(self, figure: Figure, master, **kw):
        super().__init__(master, **kw)
        self.figure = figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(figure)
        ttk.Label(self, anchor="center", foreground="#888", justify="center",
                  text="This environment cannot display the figure in a window.\n"
                       "Results, data table and text report still work;\n"
                       "the figure can be exported via Save current figure (PNG).").pack(fill="both", expand=True)

    def get_tk_widget(self):
        return self

    def draw(self, *a, **k):
        return None

    def draw_idle(self, *a, **k):
        return None


def _canvas_kind():
    mode = os.environ.get("KMC_CANVAS", "auto").strip().lower()
    if mode in ("tkagg", "image", "none"):
        return mode
    return "tkagg" if TKAGG_OK else "image"


CANVAS_KIND = _canvas_kind()


def make_canvas(figure: Figure, master, toolbar_parent=None):
    """创建画布：优先 TkAgg（可缩放/拖动），其次 Agg 图片回退，最后占位画布。"""
    if CANVAS_KIND == "tkagg":
        canvas = FigureCanvasTkAgg(figure, master=master)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        if toolbar_parent is not None:
            NavigationToolbar2Tk(canvas, toolbar_parent).update()
        return canvas
    if CANVAS_KIND == "image":
        canvas = AggTkCanvas(figure, master)
    else:
        canvas = DummyCanvas(figure, master)
    canvas.pack(fill="both", expand=True)
    return canvas


# ==========================================================================
# 主窗口
# ==========================================================================
class KMCApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1500x920")
        self.minsize(1180, 720)

        # ---- 运行时状态 ----
        self.mech: Mechanism | None = None
        self.result = None
        self.mixture: dict[str, int] = {}          # 物种名 -> 分子数
        self._species_view: list[int] = []         # 列表框中显示的物种下标
        self.engine: KMCEngine | None = None
        self.running = False
        self.chunk = 800
        self._t0 = 0.0
        self.stop_event = threading.Event()   # 仅作为“停止请求”标志使用，不创建线程

        # ---- 变量 ----
        self.var_yaml = tk.StringVar(value=DEFAULT_YAML)
        self.var_filter = tk.StringVar()
        self.var_count = tk.StringVar(value="1000")
        self.var_target = tk.StringVar(value="10000")
        self.var_preset = tk.StringVar(value="— Custom —")
        self.var_T = tk.StringVar(value="1500")
        self.var_P = tk.StringVar(value="1.0")
        self.var_events = tk.StringVar(value="100000")
        self.var_maxtime = tk.StringVar(value="0")
        self.var_seed = tk.StringVar(value="12345")
        self.var_refresh = tk.StringVar(value="1")
        self.var_mech_info = tk.StringVar(value="No mechanism loaded")
        self.var_mix_info = tk.StringVar(value="Total molecules: 0")
        self.var_status = tk.StringVar(value="Ready")
        self.var_xscale = tk.StringVar(value="Log")
        self.var_yquantity = tk.StringVar(value="Mole fraction")
        self.var_tunit = tk.StringVar(value="Auto")
        self.var_topflux = tk.StringVar(value="15")

        # 极少数环境（例如某些精简发行版自带的 Tk 在无头 X 服务器上）创建
        # 原生菜单栏会导致进程直接崩溃。可用环境变量 KMC_NO_MENUBAR=1 关闭
        # 菜单栏；所有菜单功能在左侧面板与“帮助”按钮中同样可用。
        self.use_menubar = os.environ.get("KMC_NO_MENUBAR", "") not in ("1", "true", "yes", "on")
        if self.use_menubar:
            self._build_menu()
        self._build_layout()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(60, lambda: self._load_mechanism(self.var_yaml.get(), silent=False))

    # ------------------------------------------------------------------
    # 菜单
    # ------------------------------------------------------------------
    def _build_menu(self):
        menubar = tk.Menu(self)
        m_file = tk.Menu(menubar, tearoff=0)
        m_file.add_command(label="Select mechanism...", command=self._choose_yaml)
        m_file.add_separator()
        m_file.add_command(label="Save results (text file)...", command=self._save_text)
        m_file.add_command(label="Export data (CSV)...", command=self._save_csv)
        m_file.add_command(label="Save current figure (PNG)...", command=self._save_figure)
        m_file.add_separator()
        m_file.add_command(label="Quit", command=self._on_close)
        menubar.add_cascade(label="File", menu=m_file)

        m_run = tk.Menu(menubar, tearoff=0)
        m_run.add_command(label="Start simulation", command=self._on_run)
        m_run.add_command(label="Stop simulation", command=self._on_stop)
        menubar.add_cascade(label="Run", menu=m_run)

        m_help = tk.Menu(menubar, tearoff=0)
        m_help.add_command(label="Help", command=self._show_help)
        m_help.add_command(label="About", command=self._show_about)
        menubar.add_cascade(label="Help", menu=m_help)
        self.config(menu=menubar)

    # ------------------------------------------------------------------
    # 总体布局
    # ------------------------------------------------------------------
    def _build_layout(self):
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=6, pady=6)

        self.left = ScrollFrame(paned, width=350)
        paned.add(self.left, weight=0)
        self._build_left(self.left.inner)

        self.right = ttk.Frame(paned)
        paned.add(self.right, weight=1)
        self._build_right(self.right)

        bar = ttk.Frame(self)
        bar.pack(fill="x", side="bottom")
        ttk.Separator(bar, orient="horizontal").pack(fill="x")
        ttk.Label(bar, textvariable=self.var_status, anchor="w",
                  padding=(8, 3)).pack(side="left", fill="x", expand=True)
        ttk.Button(bar, text="Help", width=10,
                   command=self._show_help).pack(side="right", padx=4, pady=2)
        ttk.Button(bar, text="About", width=6,
                   command=self._show_about).pack(side="right", padx=(0, 2), pady=2)

    # ------------------------------------------------------------------
    # 左侧控制面板
    # ------------------------------------------------------------------
    def _build_left(self, root):
        # ---------------- 1. 机理文件 ----------------
        f1 = ttk.LabelFrame(root, text=" 1. Mechanism ", padding=8)
        f1.pack(fill="x", padx=4, pady=(4, 6))

        row = ttk.Frame(f1)
        row.pack(fill="x")
        self.ent_yaml = ttk.Entry(row, textvariable=self.var_yaml)
        self.ent_yaml.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="…", width=3, command=self._choose_yaml).pack(side="left", padx=(4, 0))

        row2 = ttk.Frame(f1)
        row2.pack(fill="x", pady=(5, 0))
        ttk.Button(row2, text="Load mechanism", command=self._reload_mechanism).pack(side="left")
        ttk.Label(row2, text="  Cantera built-in: ").pack(side="left")
        self.cmb_builtin = ttk.Combobox(row2, state="readonly", width=18, values=[])
        self.cmb_builtin.pack(side="left", fill="x", expand=True)
        self.cmb_builtin.bind("<<ComboboxSelected>>", self._on_builtin_selected)
        self._populate_builtin_mechanisms()

        ttk.Label(f1, textvariable=self.var_mech_info, foreground="#0a5",
                  wraplength=310, justify="left").pack(fill="x", pady=(6, 0))

        # ---------------- 2. 反应物体系 ----------------
        f2 = ttk.LabelFrame(root, text=" 2. Mixture (select species and molecule counts) ", padding=8)
        f2.pack(fill="both", expand=True, padx=4, pady=6)

        rowp = ttk.Frame(f2)
        rowp.pack(fill="x")
        ttk.Label(rowp, text="Preset: ").pack(side="left")
        cmb = ttk.Combobox(rowp, textvariable=self.var_preset, state="readonly",
                           values=list(PRESETS.keys()), width=22)
        cmb.pack(side="left", fill="x", expand=True)
        cmb.bind("<<ComboboxSelected>>", self._on_preset)

        rows = ttk.Frame(f2)
        rows.pack(fill="x", pady=(6, 0))
        ttk.Label(rows, text="Search species: ").pack(side="left")
        ent = ttk.Entry(rows, textvariable=self.var_filter)
        ent.pack(side="left", fill="x", expand=True)
        ent.bind("<KeyRelease>", lambda e: self._refresh_species_list())

        listwrap = ttk.Frame(f2)
        listwrap.pack(fill="both", expand=True, pady=(4, 0))
        sb = ttk.Scrollbar(listwrap, orient="vertical")
        self.lst_species = tk.Listbox(listwrap, selectmode="extended", height=8,
                                      exportselection=False, activestyle="none",
                                      yscrollcommand=sb.set)
        sb.config(command=self.lst_species.yview)
        sb.pack(side="right", fill="y")
        self.lst_species.pack(side="left", fill="both", expand=True)
        self.lst_species.bind("<Double-Button-1>", lambda e: self._add_selected_species())

        rowb = ttk.Frame(f2)
        rowb.pack(fill="x", pady=(4, 0))
        ttk.Button(rowb, text="Add →", command=self._add_selected_species).pack(side="left")
        ttk.Button(rowb, text="Add all", command=self._add_all_species).pack(side="left", padx=3)
        ttk.Label(rowb, text="  Molecules: ").pack(side="left")
        ttk.Entry(rowb, textvariable=self.var_count, width=9).pack(side="left")

        ttk.Separator(f2, orient="horizontal").pack(fill="x", pady=6)

        ttk.Label(f2, text="Selected reactants (double-click to edit count)").pack(anchor="w")
        twrap = ttk.Frame(f2)
        twrap.pack(fill="both", expand=True)
        sb2 = ttk.Scrollbar(twrap, orient="vertical")
        self.tree_mix = ttk.Treeview(twrap, columns=("sp", "cnt"), show="headings",
                                     height=7, yscrollcommand=sb2.set)
        self.tree_mix.heading("sp", text="Species")
        self.tree_mix.heading("cnt", text="Molecules")
        self.tree_mix.column("sp", width=110, anchor="w")
        self.tree_mix.column("cnt", width=80, anchor="e")
        sb2.config(command=self.tree_mix.yview)
        sb2.pack(side="right", fill="y")
        self.tree_mix.pack(side="left", fill="both", expand=True)
        self.tree_mix.bind("<Double-Button-1>", self._edit_mixture_row)

        rowc = ttk.Frame(f2)
        rowc.pack(fill="x", pady=(4, 0))
        ttk.Button(rowc, text="Set count for selected", command=self._apply_count).pack(side="left")
        ttk.Button(rowc, text="Remove selected", command=self._remove_mixture_rows).pack(side="left", padx=3)
        ttk.Button(rowc, text="Clear", command=self._clear_mixture).pack(side="left")

        rowt = ttk.Frame(f2)
        rowt.pack(fill="x", pady=(5, 0))
        ttk.Label(rowt, text="Target total molecules: ").pack(side="left")
        ttk.Entry(rowt, textvariable=self.var_target, width=10).pack(side="left")
        ttk.Button(rowt, text="Scale proportionally", command=self._scale_mixture).pack(side="left", padx=4)
        ttk.Label(f2, textvariable=self.var_mix_info, foreground="#06c").pack(anchor="w", pady=(5, 0))

        # ---------------- 3. 模拟条件 ----------------
        f3 = ttk.LabelFrame(root, text=" 3. Simulation conditions ", padding=8)
        f3.pack(fill="x", padx=4, pady=6)

        def add_field(parent, label, var, unit, row, tip=""):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(parent, textvariable=var, width=12).grid(row=row, column=1, sticky="we", padx=4)
            ttk.Label(parent, text=unit).grid(row=row, column=2, sticky="w")
            return row + 1

        f3.columnconfigure(1, weight=1)
        r = 0
        r = add_field(f3, "Temperature T", self.var_T, "K", r)
        r = add_field(f3, "Pressure P", self.var_P, "atm", r)
        r = add_field(f3, "Max events", self.var_events, "events", r)
        r = add_field(f3, "Max simulation time", self.var_maxtime, "s (0=unlimited)", r)
        r = add_field(f3, "Random seed", self.var_seed, "(empty=random)", r)
        r = add_field(f3, "Rate-constant refresh interval", self.var_refresh, "events/step", r)

        rowr = ttk.Frame(f3)
        rowr.grid(row=r, column=0, columnspan=3, sticky="we", pady=(2, 0))
        ttk.Button(rowr, text="Random seed", width=10,
                   command=lambda: self.var_seed.set(str(np.random.randint(1, 10 ** 8)))
                   ).pack(side="left")
        ttk.Label(rowr, text="  (1 = recomputed by Cantera every step, recommended)",
                  foreground="#666").pack(side="left")

        ttk.Label(f3, text="Note: the simulation is a constant-volume, isothermal ensemble; "
                           "P sets the cell volume\n"
                           "V = N·R·T /(N_A·P); more molecules give smaller statistical noise.",
                  foreground="#666", justify="left").grid(row=r + 1, column=0, columnspan=3,
                                                          sticky="w", pady=(6, 0))

        # ---------------- 4. 运行 ----------------
        f4 = ttk.LabelFrame(root, text=" 4. Run ", padding=8)
        f4.pack(fill="x", padx=4, pady=(6, 12))

        self.btn_run = ttk.Button(f4, text="▶  Start simulation", command=self._on_run)
        self.btn_run.pack(fill="x")
        self.btn_stop = ttk.Button(f4, text="■  Stop", command=self._on_stop, state="disabled")
        self.btn_stop.pack(fill="x", pady=(4, 0))
        self.prog = ttk.Progressbar(f4, mode="determinate", maximum=1000)
        self.prog.pack(fill="x", pady=(6, 4))
        self.lbl_prog = ttk.Label(f4, text="—", foreground="#333")
        self.lbl_prog.pack(anchor="w")

        ttk.Separator(f4, orient="horizontal").pack(fill="x", pady=8)
        ttk.Button(f4, text="Save results (text file)", command=self._save_text).pack(fill="x")
        ttk.Button(f4, text="Export data (CSV)", command=self._save_csv).pack(fill="x", pady=(4, 0))
        ttk.Button(f4, text="Save current figure (PNG)", command=self._save_figure).pack(fill="x", pady=(4, 0))

    # ------------------------------------------------------------------
    # 右侧显示区
    # ------------------------------------------------------------------
    def _build_right(self, root):
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True)

        self._build_plot_tab()
        self._build_flux_tab()
        self._build_table_tab()
        self._build_report_tab()

    # ---------------- 页1：物种分布-时间 ----------------
    def _build_plot_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="  Species vs time  ")

        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(bar, text="X axis: ").pack(side="left")
        ttk.Combobox(bar, textvariable=self.var_xscale, state="readonly", width=6,
                     values=["Log", "Linear"]).pack(side="left")
        ttk.Label(bar, text="   Y axis: ").pack(side="left")
        c = ttk.Combobox(bar, textvariable=self.var_yquantity, state="readonly", width=10,
                         values=["Molecules", "Mole fraction", "Mole fraction (%)"])
        c.pack(side="left")
        c.bind("<<ComboboxSelected>>", lambda e: self._redraw_plot())
        ttk.Label(bar, text="   Time unit: ").pack(side="left")
        c2 = ttk.Combobox(bar, textvariable=self.var_tunit, state="readonly", width=6,
                          values=["Auto", "s", "ms", "µs"])
        c2.pack(side="left")
        c2.bind("<<ComboboxSelected>>", lambda e: self._redraw_plot())
        ttk.Button(bar, text="Redraw", command=self._redraw_plot).pack(side="left", padx=8)

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True)

        side = ttk.Frame(body, width=170)
        side.pack(side="left", fill="y", padx=(6, 0))
        ttk.Label(side, text="Plotted species").pack(anchor="w")
        sb = ttk.Scrollbar(side, orient="vertical")
        self.lst_plot = tk.Listbox(side, selectmode="extended", width=16,
                                   exportselection=False, activestyle="none",
                                   yscrollcommand=sb.set)
        sb.config(command=self.lst_plot.yview)
        sb.pack(side="right", fill="y")
        self.lst_plot.pack(side="left", fill="both", expand=True)
        self.lst_plot.bind("<<ListboxSelect>>", lambda e: self._redraw_plot())
        ttk.Button(side, text="Auto-pick main products", command=self._auto_plot_species).pack(fill="x", pady=(4, 0))
        ttk.Button(side, text="Select all", command=lambda: self._plot_select_all(True)).pack(fill="x", pady=(2, 0))
        ttk.Button(side, text="Clear", command=lambda: self._plot_select_all(False)).pack(fill="x", pady=(2, 0))

        cwrap = ttk.Frame(body)
        cwrap.pack(side="left", fill="both", expand=True, padx=6)
        self.fig1 = Figure(figsize=(8.6, 6.0), dpi=100)
        self.ax1 = self.fig1.add_subplot(111)
        self.canvas1 = make_canvas(self.fig1, cwrap, toolbar_parent=cwrap)
        self._draw_placeholder(self.ax1, "Select species, T, P and molecule counts, then click Start simulation")
        self.canvas1.draw_idle()

    # ---------------- 页2：反应通量 ----------------
    def _build_flux_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="  Reaction flux  ")

        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=6, pady=6)
        ttk.Label(bar, text="Top").pack(side="left")
        ttk.Entry(bar, textvariable=self.var_topflux, width=6).pack(side="left", padx=3)
        ttk.Label(bar, text="elementary channels by events").pack(side="left")
        ttk.Button(bar, text="Refresh", command=self._redraw_flux).pack(side="left", padx=8)

        cwrap = ttk.Frame(tab)
        cwrap.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.fig2 = Figure(figsize=(8.6, 6.0), dpi=100)
        self.ax2 = self.fig2.add_subplot(111)
        self.canvas2 = make_canvas(self.fig2, cwrap, toolbar_parent=cwrap)
        self._draw_placeholder(self.ax2, "Elementary-channel event flux appears after the run")
        self.canvas2.draw_idle()

    # ---------------- 页3：数据表 ----------------
    def _build_table_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="  Data table  ")

        info = ttk.Label(tab, text="Final product distribution (sorted by count)", padding=(6, 6))
        info.pack(anchor="w")

        wrap = ttk.Frame(tab)
        wrap.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        cols = ("sp", "n0", "nf", "xf", "xmax")
        self.tree_data = ttk.Treeview(wrap, columns=cols, show="headings")
        for key, text, width in (
            ("sp", "Species", 130), ("n0", "Initial molecules", 110),
            ("nf", "Final molecules", 110), ("xf", "Final mole fraction", 120),
            ("xmax", "Peak mole fraction", 120),
        ):
            self.tree_data.heading(key, text=text)
            self.tree_data.column(key, width=width, anchor="center")
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.tree_data.yview)
        self.tree_data.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree_data.pack(side="left", fill="both", expand=True)

    # ---------------- 页4：文本报告 ----------------
    def _build_report_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="  Text report  ")

        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=6, pady=6)
        ttk.Button(bar, text="Refresh report", command=self._refresh_report).pack(side="left")
        ttk.Button(bar, text="Save as text file...", command=self._save_text).pack(side="left", padx=6)
        ttk.Button(bar, text="Copy all to clipboard",
                   command=self._copy_report).pack(side="left")
        ttk.Label(bar, text="(Preview in window; saved file contains all samples)",
                  foreground="#666").pack(side="left", padx=6)

        wrap = ttk.Frame(tab)
        wrap.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        vsb = ttk.Scrollbar(wrap, orient="vertical")
        hsb = ttk.Scrollbar(wrap, orient="horizontal")
        # 用等宽字体的 Listbox 逐行显示报告：比多行文本控件更省资源，
        # 而且可以整行选中复制，在各类环境下都稳定。
        self.lst_report = tk.Listbox(wrap, font=("Monospace", 9), activestyle="none",
                                     selectmode="extended", borderwidth=1,
                                     yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.config(command=self.lst_report.yview)
        hsb.config(command=self.lst_report.xview)
        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")
        self.lst_report.pack(side="left", fill="both", expand=True)
        self._report_text = "The full savable text report appears here after the run."
        self._set_report_lines(self._report_text)

    # ==================================================================
    # 机理文件
    # ==================================================================
    def _populate_builtin_mechanisms(self):
        values = []
        try:
            import cantera as ct
            data_dir = os.path.join(os.path.dirname(ct.__file__), "data")
            if os.path.isdir(data_dir):
                files = sorted(f for f in os.listdir(data_dir) if f.endswith((".yaml", ".yml")))
                values = files[:60]
        except Exception:
            pass
        self.cmb_builtin.configure(values=values)
        self._cantera_data_dir = locals().get("data_dir", None)

    def _on_builtin_selected(self, _event=None):
        name = self.cmb_builtin.get()
        base = getattr(self, "_cantera_data_dir", None)
        if name and base:
            self.var_yaml.set(os.path.join(base, name))
            self._reload_mechanism()

    def _choose_yaml(self):
        path = filedialog.askopenfilename(
            title="Select Cantera mechanism file",
            initialdir=os.path.dirname(self.var_yaml.get()) or APP_DIR,
            filetypes=[("Cantera YAML", "*.yaml *.yml"), ("All files", "*.*")],
        )
        if path:
            self.var_yaml.set(path)
            self._reload_mechanism()

    def _reload_mechanism(self):
        self._load_mechanism(self.var_yaml.get(), silent=False)

    def _load_mechanism(self, path, silent=True):
        self.var_status.set("Loading mechanism: %s" % path)
        self.update_idletasks()
        try:
            mech = Mechanism(path)
        except (MechanismError, ImportError, Exception) as exc:
            self.mech = None
            self.var_mech_info.set("Load failed: %s" % exc)
            if not silent:
                messagebox.showerror("Mechanism load failed", str(exc))
            self.var_status.set("Mechanism load failed")
            return
        self.mech = mech
        s = mech.summary()
        self.var_mech_info.set(
            "Loaded: %d species / %d reactions / %d irreversible channels\n"
            "(three-body %d, falloff %d)"
            % (s["n_species"], s["n_reactions"], s["n_channels"],
               s.get("n_three_body_m", s["n_third_body"]), s["n_falloff"])
        )
        self.var_mech_info.set(self.var_mech_info.get().replace("\n", "  "))
        self._refresh_species_list()
        self._refresh_plot_species_list()
        self.var_status.set("Mechanism loaded: %s" % os.path.basename(path))

    # ==================================================================
    # 物种列表 / 反应物体系
    # ==================================================================
    def _refresh_species_list(self):
        self.lst_species.delete(0, tk.END)
        self._species_view = []
        if self.mech is None:
            return
        key = self.var_filter.get().strip().lower()
        for i, name in enumerate(self.mech.species_names):
            if key and key not in name.lower():
                continue
            self.lst_species.insert(tk.END, name)
            self._species_view.append(i)

    def _add_species(self, names):
        mech = self.mech
        if mech is None:
            return
        try:
            count = int(float(self.var_count.get()))
        except ValueError:
            messagebox.showwarning("Invalid input", "Molecule count must be an integer.")
            return
        if count < 0:
            messagebox.showwarning("Invalid input", "Molecule count cannot be negative.")
            return
        for nm in names:
            self.mixture[nm] = count
        self._refresh_mixture_tree()

    def _add_selected_species(self):
        idxs = self.lst_species.curselection()
        if not idxs:
            messagebox.showinfo("Notice", "Select species in the list first (Ctrl/Shift for multiple).")
            return
        names = [self.mech.species_names[self._species_view[i]] for i in idxs]
        self._add_species(names)

    def _add_all_species(self):
        if self.mech is None:
            return
        names = [self.mech.species_names[i] for i in self._species_view]
        self._add_species(names)

    def _refresh_mixture_tree(self):
        self.tree_mix.delete(*self.tree_mix.get_children())
        for name, count in self.mixture.items():
            self.tree_mix.insert("", tk.END, iid=name, values=(name, count))
        total = sum(self.mixture.values())
        if total > 0:
            detail = "，".join("%s=%d" % (k, v) for k, v in self.mixture.items())
            self.var_mix_info.set("Total molecules: %d   (%s)" % (total, detail))
        else:
            self.var_mix_info.set("Total molecules: 0")

    def _selected_mixture_names(self):
        return list(self.tree_mix.selection())

    def _edit_mixture_row(self, _event=None):
        sel = self._selected_mixture_names()
        if not sel:
            return
        name = sel[0]
        value = simpledialog.askinteger("Edit molecule count", "Molecule count for %s: " % name,
                                        initialvalue=int(self.mixture.get(name, 0)),
                                        minvalue=0, parent=self)
        if value is not None:
            self.mixture[name] = int(value)
            self._refresh_mixture_tree()

    def _apply_count(self):
        sel = self._selected_mixture_names()
        if not sel:
            messagebox.showinfo("Notice", "Select a species to edit first.")
            return
        try:
            count = int(float(self.var_count.get()))
        except ValueError:
            messagebox.showwarning("Invalid input", "Molecule count must be an integer.")
            return
        for name in sel:
            self.mixture[name] = count
        self._refresh_mixture_tree()

    def _remove_mixture_rows(self):
        for name in self._selected_mixture_names():
            self.mixture.pop(name, None)
        self._refresh_mixture_tree()

    def _clear_mixture(self):
        self.mixture.clear()
        self._refresh_mixture_tree()

    def _scale_mixture(self):
        total = sum(self.mixture.values())
        if total <= 0:
            messagebox.showinfo("Notice", "Add species to the mixture first.")
            return
        try:
            target = int(float(self.var_target.get()))
        except ValueError:
            messagebox.showwarning("Invalid input", "Target total molecules must be an integer.")
            return
        if target < 2:
            messagebox.showwarning("Invalid input", "Target total must be at least 2.")
            return
        scale = target / total
        new = {}
        for name, count in self.mixture.items():
            new[name] = max(1, int(round(count * scale)))
        # 用最大余数法微调，使总数尽量等于 target
        diff = target - sum(new.values())
        if diff != 0:
            order = sorted(new, key=lambda k: -new[k])
            guard = 0
            while diff != 0 and order and guard < 100000:
                k = order[guard % len(order)]
                if diff > 0:
                    new[k] += 1
                    diff -= 1
                elif new[k] > 1:
                    new[k] -= 1
                    diff += 1
                guard += 1
        self.mixture = new
        self._refresh_mixture_tree()

    def _on_preset(self, _event=None):
        recipe = PRESETS.get(self.var_preset.get())
        if not recipe or self.mech is None:
            return
        missing = [s for s in recipe if s not in self.mech.species_names]
        if missing:
            messagebox.showwarning("Mechanism unsupported",
                                   "Species not in mechanism: %s" % "、".join(missing))
            return
        base = min(recipe.values())
        self.mixture = {s: int(round(v / base * 1000)) for s, v in recipe.items()}
        self._refresh_mixture_tree()
        self._scale_mixture()
        self._auto_plot_species()

    # ==================================================================
    # 运行模拟
    # ==================================================================
    def _collect_config(self):
        if self.mech is None:
            raise ValueError("Load a mechanism first.")
        if not self.mixture:
            raise ValueError("Select reactants and set molecule counts first.")
        counts = np.zeros(self.mech.n_species, dtype=np.float64)
        for name, value in self.mixture.items():
            if name not in self.mech.species_names:
                raise ValueError("Species not in mechanism: %s" % name)
            counts[self.mech.species_names.index(name)] = float(value)
        if counts.sum() < 2:
            raise ValueError("Initial total must be at least 2.")

        try:
            T = float(self.var_T.get())
            P_atm = float(self.var_P.get())
            events = int(float(self.var_events.get()))
            maxtime = float(self.var_maxtime.get())
            refresh = int(float(self.var_refresh.get()))
        except ValueError:
            raise ValueError("Temperature, pressure and event count must be numbers.")

        if T <= 0:
            raise ValueError("Temperature must be > 0 K.")
        if P_atm <= 0:
            raise ValueError("Pressure must be > 0 atm.")
        if events < 1:
            raise ValueError("Max events must be at least 1.")
        if refresh < 1:
            refresh = 1

        seed_txt = self.var_seed.get().strip()
        seed = None if seed_txt == "" else int(float(seed_txt))

        return KMCConfig(
            T=T, P=P_atm * 101325.0, counts=counts,
            max_events=events, max_time=(None if maxtime <= 0 else maxtime),
            seed=seed, refresh_interval=refresh,
        )

    def _on_run(self):
        if self.running:
            messagebox.showinfo("Notice", "Simulation already running.")
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showwarning("Cannot start", str(exc))
            return

        self.result = None
        self.stop_event.clear()
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.prog.configure(value=0)
        self.lbl_prog.configure(text="Initializing...")
        self.var_status.set("Simulation running...")

        try:
            self.engine = KMCEngine(self.mech, cfg)
            self.engine.begin(stop_event=self.stop_event)
        except Exception as exc:
            self.engine = None
            self._on_failed("%s: %s" % (type(exc).__name__, exc))
            return

        self.running = True
        self.chunk = 800
        self._t0 = time.perf_counter()
        self.after(1, self._tick)

    def _tick(self):
        """分帧推进：每帧只算一小块事件，随后立刻交回 Tk 事件循环。

        这样界面在长时间模拟中依然可响应，而且完全不需要后台线程。
        """
        if not self.running or self.engine is None:
            return
        cfg = self.engine.cfg
        t_start = time.perf_counter()
        try:
            more = self.engine.advance(self.chunk)
        except Exception:
            self.running = False
            self._on_failed(traceback.format_exc())
            return
        elapsed = time.perf_counter() - t_start

        st = self.engine._st
        self.prog.configure(value=int(min(1.0, st["events"] / max(1, cfg.max_events)) * 1000))
        self.lbl_prog.configure(
            text="Events %s / simulated %.3e s / elapsed %.1f s"
                 % (format(st["events"], ","), st["t"], time.perf_counter() - self._t0))
        self.update_idletasks()

        if not more:
            self.running = False
            try:
                res = self.engine.finalize()
            except Exception:
                self._on_failed(traceback.format_exc())
                return
            self.engine = None
            self._on_finished(res)
            return

        # 自适应块大小：让每帧的计算量稳定在 ~40 ms 左右
        if elapsed > 1e-6:
            self.chunk = int(min(40000, max(200, self.chunk * 0.040 / elapsed)))
        self.after(1, self._tick)

    def _on_stop(self):
        if self.running:
            self.stop_event.set()
            self.var_status.set("Stop requested, finalizing...")

    def _on_failed(self, tb_text):
        self.running = False
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.prog.configure(value=0)
        self.lbl_prog.configure(text="Failed")
        self.var_status.set("Simulation failed")
        messagebox.showerror("Simulation failed", tb_text.strip().splitlines()[-1] +
                             "\n\nDetails:\n" + tb_text)

    def _on_finished(self, res):
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.prog.configure(value=1000)
        self.lbl_prog.configure(
            text="Done: %s events, time %.4e s, elapsed %.2f s (%.0f events/s)"
                 % (format(res.n_events, ","), res.final_time, res.wall_time,
                    res.n_events / max(res.wall_time, 1e-9)))
        self.var_status.set("Simulation finished (%s)" % res.stop_reason)
        self.result = res
        self._refresh_plot_species_list()
        self._auto_plot_species()
        self._refresh_table()
        self._redraw_flux()
        self._refresh_report()

    # ==================================================================
    # 绘图
    # ==================================================================
    @staticmethod
    def _draw_placeholder(ax, text):
        ax.clear()
        ax.text(0.5, 0.5, text, ha="center", va="center",
                transform=ax.transAxes, color="#888", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    def _refresh_plot_species_list(self):
        self.lst_plot.delete(0, tk.END)
        if self.mech is None:
            return
        for name in self.mech.species_names:
            self.lst_plot.insert(tk.END, name)

    def _plot_select_all(self, state: bool):
        self.lst_plot.selection_clear(0, tk.END)
        if state:
            self.lst_plot.selection_set(0, tk.END)
        self._redraw_plot()

    def _auto_plot_species(self):
        """自动勾选“值得一看”的物种。

        规则：按峰值分子数降序，只保留峰值 ≥ max(3 个分子, 初始总数的 0.2%)
        的物种（避免一堆贴着 0 的噪声曲线），最多 8 个；初始反应物始终保留。
        """
        self.lst_plot.selection_clear(0, tk.END)
        if self.mech is None:
            return
        names = self.mech.species_names
        picks = []
        if self.result is not None:
            peak_n = self.result.counts.max(axis=0)
            n0 = float(self.result.counts[0].sum())
            thresh = max(3.0, 0.002 * n0)
            picks = [int(i) for i in np.argsort(-peak_n) if peak_n[i] >= thresh][:8]
            for i in np.nonzero(self.result.counts[0] > 0)[0]:
                if int(i) not in picks:
                    picks.append(int(i))
        else:
            picks = [names.index(s) for s in self.mixture if s in names]
        for i in picks:
            if 0 <= i < len(names):
                self.lst_plot.selection_set(i)
        self._redraw_plot()

    def _plot_selected_indices(self):
        if self.mech is None:
            return []
        sel = list(self.lst_plot.curselection())
        if not sel and self.result is not None:
            peak_n = self.result.counts.max(axis=0)
            sel = [int(i) for i in np.argsort(-peak_n)[:8] if peak_n[i] > 0]
        return sel

    def _time_unit_scale(self, tmax):
        unit = self.var_tunit.get()
        if unit == "Auto":
            if tmax <= 0:
                return 1.0, "s"
            if tmax < 1e-3:
                return 1e6, "µs"
            if tmax < 1.0:
                return 1e3, "ms"
            return 1.0, "s"
        return {"s": (1.0, "s"), "ms": (1e3, "ms"), "µs": (1e6, "µs")}[unit]

    def _redraw_plot(self):
        ax = self.ax1
        res = self.result
        ax.clear()
        if res is None:
            self._draw_placeholder(ax, "No simulation yet")
            self.canvas1.draw_idle()
            return

        sel = self._plot_selected_indices()
        names = res.species_names
        t = res.times.astype(np.float64)
        scale, unit = self._time_unit_scale(float(t[-1]) if t.size else 0.0)
        ts = t * scale

        q = self.var_yquantity.get()
        if q == "Molecules":
            y = res.counts
            ylabel = "molecule count"
        elif q == "Mole fraction (%)":
            y = res.mole_fractions * 100.0
            ylabel = "mole fraction / %"
        else:
            y = res.mole_fractions
            ylabel = "mole fraction"

        plotted = 0
        for i in sel:
            if i >= len(names):
                continue
            yi = y[:, i]
            if yi.max() <= 0:
                continue
            ax.plot(ts, yi, lw=1.5, label=names[i])
            plotted += 1

        ax.set_xlabel("time / %s" % unit)
        ax.set_ylabel(ylabel)
        ax.set_title("Species evolution (kMC, %d events)" % res.n_events)
        if self.var_xscale.get() == "Log" and ts.size > 1:
            pos = ts[ts > 0]
            if pos.size:
                ax.set_xscale("log")
                left = pos.min() / 2.0
                if ts[0] <= 0:
                    ts = np.where(ts <= 0, left, ts)
                    ax.set_xlim(left=left, right=ts.max() * 1.3)
        if plotted:
            ncol = 2 if plotted > 8 else 1
            ax.legend(fontsize=7, ncol=ncol, loc="best", framealpha=0.85)
        ax.grid(True, which="both", alpha=0.25, ls=":")
        self.fig1.tight_layout()
        self.canvas1.draw_idle()

    def _redraw_flux(self):
        ax = self.ax2
        ax.clear()
        res = self.result
        if res is None:
            self._draw_placeholder(ax, "No simulation yet")
            self.canvas2.draw_idle()
            return
        try:
            top = max(1, int(float(self.var_topflux.get())))
        except ValueError:
            top = 15
        rows = res.reaction_summary(top=top)
        if not rows:
            self._draw_placeholder(ax, "no events")
            self.canvas2.draw_idle()
            return
        labels = ["%s %s" % (r["direction"], r["equation"]) for r in rows]
        counts = [r["count"] for r in rows]
        labels = [lb if len(lb) <= 46 else lb[:44] + "…" for lb in labels]
        ypos = np.arange(len(rows))[::-1]
        ax.barh(ypos, counts, color="#3b7dd8", height=0.72)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("events")
        ax.set_title("Elementary-step flux (top %d)" % len(rows))
        ax.grid(True, axis="x", alpha=0.25, ls=":")
        self.fig2.tight_layout()
        self.canvas2.draw_idle()

    def _refresh_table(self):
        self.tree_data.delete(*self.tree_data.get_children())
        res = self.result
        if res is None:
            return
        names = res.species_names
        n0 = res.initial_counts()
        nf = res.final_counts()
        xf = res.mole_fractions[-1]
        xmax = res.mole_fractions.max(axis=0)
        order = [i for i in np.argsort(-nf) if nf[i] > 0 or n0[i] > 0]
        for i in order:
            self.tree_data.insert("", tk.END, values=(
                names[i], int(round(n0[i])), int(round(nf[i])),
                "%.6e" % xf[i], "%.6e" % xmax[i]))

    def _set_report_lines(self, text: str):
        self._report_text = text
        self.lst_report.delete(0, tk.END)
        for line in text.split("\n"):
            self.lst_report.insert(tk.END, line) if line else self.lst_report.insert(tk.END, " ")

    def _refresh_report(self):
        if self.result is None:
            self._set_report_lines("The full savable text report appears here after the run.")
        else:
            self._set_report_lines(build_text_report(self.result, max_time_rows=400))

    def _copy_report(self):
        try:
            self.clipboard_clear()
            self.clipboard_append(self._report_text)
            self.var_status.set("Report copied to clipboard (%d chars)" % len(self._report_text))
        except Exception as exc:
            messagebox.showerror("Copy failed", str(exc))

    # ==================================================================
    # 保存
    # ==================================================================
    def _default_name(self, prefix, ext):
        os.makedirs(RESULT_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(RESULT_DIR, "%s_%s%s" % (prefix, stamp, ext))

    def _require_result(self):
        if self.result is None:
            messagebox.showinfo("Notice", "No results to save; run a simulation first.")
            return False
        return True

    def _save_text(self):
        if not self._require_result():
            return
        path = filedialog.asksaveasfilename(
            title="Save results (text file)",
            initialfile=os.path.basename(self._default_name("kmc_result", ".txt")),
            initialdir=RESULT_DIR, defaultextension=".txt",
            filetypes=[("Text file", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            save_text_report(self.result, path)
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.var_status.set("Saved: %s" % path)
        messagebox.showinfo("Saved", "Results saved to:\n%s" % path)

    def _save_csv(self):
        if not self._require_result():
            return
        path = filedialog.asksaveasfilename(
            title="Export data (CSV)",
            initialfile=os.path.basename(self._default_name("kmc_data", ".csv")),
            initialdir=RESULT_DIR, defaultextension=".csv",
            filetypes=[("CSV file", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            save_csv(self.result, path)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.var_status.set("Exported: %s" % path)
        messagebox.showinfo("Exported", "Data exported to:\n%s" % path)

    def _save_figure(self):
        if self.result is None:
            messagebox.showinfo("Notice", "No figure to save; run a simulation first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save figure",
            initialfile=os.path.basename(self._default_name("kmc_plot", ".png")),
            initialdir=RESULT_DIR, defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF document", "*.pdf"), ("All files", "*.*")])
        if not path:
            return
        fig = self.fig1 if self.nb.index(self.nb.select()) != 1 else self.fig2
        try:
            fig.savefig(path, dpi=200, bbox_inches="tight")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.var_status.set("Figure saved: %s" % path)

    # ==================================================================
    # 帮助
    # ==================================================================
    def _show_help(self):
        messagebox.showinfo("Help", HELP_TEXT)

    def _show_about(self):
        messagebox.showinfo("About", ABOUT_TEXT)

    def _on_close(self):
        if self.running:
            if not messagebox.askyesno("Confirm quit", "Simulation still running; quit anyway?"):
                return
            self.stop_event.set()
            self.running = False
        self.destroy()


HELP_TEXT = """\
[Steps]
1. Mechanism: the bundled GRI-Mech 3.0 (data/gri30.yaml) is the default. You can also
   pick any Cantera YAML mechanism via "..." or select a built-in Cantera mechanism.
2. Mixture: filter in the search box, select one or more species and click
   "Add →"; double-click a row on the right to edit counts, or use
   "Target total molecules" + "Scale proportionally".
3. Conditions: enter T (K), P (atm), max events, max time, random seed, etc.
   The ensemble is constant-volume and isothermal; P sets the cell volume.
4. Click "Start simulation". You can Stop anytime; completed steps are kept.
5. Results:
   · "Species vs time": species evolution vs time;
   · "Reaction flux": most frequently sampled elementary channels;
   · "Data table": final product distribution;
   · "Text report": preview of the savable full report.
6. Save results to a .txt via "Save results (text file)" or the File menu
   (CSV and PNG are also available).

[Method]
Sampling uses the Gillespie direct method (SSA). Each reversible reaction is split
into forward and reverse irreversible channels; the propensity is
a = k·∏(n_i)_ν /(N_A·V)^(m-1) (falling-factorial form, so molecule counts never
go negative). Rate constants are recomputed by Cantera at each step from the current
T and true total concentration, so three-body and Troe/Lindemann falloff reactions
are handled exactly.

[Self-check]
Element conservation and non-negative counts are checked periodically; the initial
atom counts are reported.

[Tip]
A larger total molecule count reduces statistical noise and approaches the
deterministic solution, but requires more events for the same conversion. Start
with 5000–20000 molecules for quick trials.
"""

ABOUT_TEXT = """\
Cantera-KMC v1.0
Gas-phase kinetic Monte Carlo simulator on Cantera mechanisms.

· Sampling: Gillespie direct method (SSA)
· Rate constants: provided live by Cantera (three-body and Troe/Lindemann falloff)
· Ensemble: constant-volume, isothermal closed system
· UI: Python tkinter + matplotlib

Dependencies: cantera, numpy, matplotlib
"""


def main():
    app = KMCApp()
    app.mainloop()


if __name__ == "__main__":
    main()
