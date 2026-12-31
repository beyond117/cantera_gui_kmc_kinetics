#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-Kinetics —— 基于 Cantera 机理文件的气相反应动力学计算软件（图形界面）
================================================================================

功能
----
* 读取任意 Cantera YAML 机理文件（默认自带 ``data/gri30.yaml``，GRI-Mech 3.0），
  也可以直接选用 Cantera 安装包自带的机理；
* 手工挑选参与反应的化合物，并**逐个指定温度、压力与浓度**（浓度单位可选
  mol/m³、mol/L、kmol/m³、mol/cm³；也可切换到摩尔分数、体积分数 %、ppm）；
* 反应器可选**定容 / 定压**，能量模式可选**绝热 / 等温**，共四种配置；
* 采用 Cantera 的确定性时间积分器求解，输出**反应产物分布随时间的变化**；
* 输出关键基元反应的净反应进度率，并给出与热力学平衡的独立对照；
* 一键把全部计算结果保存为**文本文件**（同时可导出 CSV 与曲线图）。

运行
----
    python kinetics_gui.py

依赖：``cantera``、``numpy``、``matplotlib`` 以及 Python 自带的 ``tkinter``。

环境变量（一般无需设置）
------------------------
``KMC_CANVAS``     ``auto`` | ``tkagg`` | ``image`` | ``none``，选择绘图后端；
                   默认 ``auto``：能用 TkAgg 就用 TkAgg，否则把图渲染成 PNG
                   交给 Tk 显示，再不行则退化为占位画布（结果仍可保存）。
``KMC_MENUBAR``    设为 ``1`` 时创建菜单栏；默认不创建（个别 Tk 构建下原生
                   菜单不可用）。菜单的全部功能在界面内都有对应按钮。
"""

from __future__ import annotations

import datetime
import os
import sys
import time
import traceback

import numpy as np

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# --------------------------------------------------------------------------
# 让脚本在任意工作目录下都能导入同目录下的 kinetics 包
# --------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import matplotlib                                   # noqa: E402

# TkAgg 后端需要 matplotlib 的 C 扩展 _tkagg。少数 Python 发行版无法加载它，
# 此时自动退回到“Agg 渲染 + Tk 图片显示”的方案，界面与功能保持一致。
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

from kinetics import (                              # noqa: E402
    Mechanism, MechanismError, StateSpec, StateError, ReactorConfig, ReactorRun,
    build_text_report, save_text_report, save_csv, save_plot,
    ATM, BAR, TORR, R_GAS, CONC_UNITS, FRAC_UNITS, P_UNITS,
    PRESETS, preset_recipe, recipe_to_values, dilution_split,
    to_pa, from_pa,
)

DEFAULT_YAML = os.path.join(APP_DIR, "data", "gri30.yaml")
RESULT_DIR = os.path.join(APP_DIR, "results")

APP_TITLE = "Cantera-Kinetics · 气相反应动力学计算器"

MODE_CONC = "温度 + 浓度"
MODE_FRAC = "温度 + 压力 + 摩尔分数"

RULE_CONC = "以浓度为准（用反算压力）"
RULE_INPUT = "以压力为准（等比缩放浓度）"

KIND_LABELS = {
    "定容（体积不变，压力随反应变化）": "const_volume",
    "定压（压力不变，体积随反应变化）": "const_pressure",
}
ENERGY_LABELS = {
    "绝热（能量守恒，温度随反应变化）": "on",
    "等温（温度保持初值）": "off",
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

    def _on_inner(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, event):
        self.canvas.itemconfigure(self._win, width=event.width)

    def bind_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_wheel)
        widget.bind("<Button-4>", self._on_wheel)
        widget.bind("<Button-5>", self._on_wheel)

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

    用 matplotlib 的 Agg 后端把 Figure 渲染成 PNG，再交给 Tk 8.6 原生的 PNG
    支持显示（不依赖 Pillow）。对外提供与 ``FigureCanvasTkAgg`` 相同的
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
                  text="当前运行环境不支持在窗口中显示图形。\n"
                       "计算结果、数据表与文本报告均正常；\n"
                       "图像可通过“保存图像（PNG）”导出。").pack(fill="both", expand=True)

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
class KineticsApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1420x940")
        self.minsize(1220, 760)

        self.mech: Mechanism | None = None
        self.mixture: dict[str, float] = {}
        self.result = None
        self.run_obj: ReactorRun | None = None
        self._ticking = False
        self._wall_start = 0.0

        self._init_vars()
        self._build_layout()
        self._populate_builtin_mechanisms()
        self._load_mechanism(DEFAULT_YAML, silent=True)
        self._on_preset()
        self._refresh_all()

    # ------------------------------------------------------------------ 变量
    def _init_vars(self):
        v = tk.StringVar
        self.var_mech = v(value=DEFAULT_YAML)
        self.var_builtin = v(value="")
        self.var_mech_info = v(value="尚未加载机理")

        self.var_T = v(value="1500")
        self.var_P = v(value="1.0")
        self.var_p_unit = v(value="atm")
        self.var_mode = v(value=MODE_CONC)
        self.var_conc_unit = v(value="mol/m^3")
        self.var_frac_unit = v(value="摩尔分数 X")
        self.var_rule = v(value=RULE_CONC)
        self.var_state_hint = v(value="尚未设定组分")

        self.var_search = v(value="")
        self.var_preset = v(value="CH₄ / 空气")
        self.var_phi = v(value="1.0")
        self.var_new_value = v(value="")

        self.var_kind = v(value=list(KIND_LABELS)[0])
        self.var_energy = v(value=list(ENERGY_LABELS)[0])
        self.var_end_mode = v(value="自动积分至平衡")
        self.var_tend = v(value="1.0e-2")
        self.var_tmax = v(value="1.0e4")
        self.var_points = v(value="400")
        self.var_grid = v(value="对数")
        self.var_rtol = v(value="1e-9")
        self.var_atol = v(value="1e-20")

        self.var_status = v(value="就绪")
        self.var_run_info = v(value="尚未计算")
        self.var_plot_qty = v(value="摩尔分数")
        self.var_plot_log = tk.BooleanVar(value=True)
        self.var_plot_ylog = tk.BooleanVar(value=False)
        self.var_plot_T = tk.BooleanVar(value=True)
        self.var_flux_state = v(value="最活跃时刻")

    # ------------------------------------------------------------------ 布局
    def _build_layout(self):
        if os.environ.get("KMC_MENUBAR", "0") == "1":
            try:
                self._build_menu()
            except Exception:                        # pragma: no cover
                pass

        root = ttk.Frame(self)
        root.pack(fill="both", expand=True)

        left = ttk.Frame(root)
        left.pack(side="left", fill="y")

        # 运行与保存固定在左下角，始终可见，不随滚动条移动
        run_box = ttk.Frame(left, relief="groove", borderwidth=1)
        run_box.pack(side="bottom", fill="x")
        self._build_run_box(run_box)

        self.scroll = ScrollFrame(left, width=556)
        self.scroll.pack(side="top", fill="both", expand=True)
        for w in (self.scroll,):
            w.bind_wheel(self.scroll.canvas)
            w.bind_wheel(self.scroll.inner)

        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)

        self._build_left(self.scroll.inner)
        self._build_right(right)

        bar = ttk.Frame(self, relief="groove", borderwidth=1)
        bar.pack(side="bottom", fill="x")
        ttk.Label(bar, textvariable=self.var_status, anchor="w").pack(
            side="left", fill="x", expand=True, padx=8, pady=3)
        ttk.Button(bar, text="使用说明", width=9, command=self._show_help).pack(
            side="right", padx=3, pady=2)
        ttk.Button(bar, text="关于", width=6, command=self._show_about).pack(
            side="right", padx=3, pady=2)

    def _build_menu(self):                              # pragma: no cover
        menubar = tk.Menu(self)
        m1 = tk.Menu(menubar, tearoff=0)
        m1.add_command(label="打开机理文件…", command=self._choose_yaml)
        m1.add_command(label="重新加载机理", command=self._load_typed)
        m1.add_separator()
        m1.add_command(label="退出", command=self.destroy)
        menubar.add_cascade(label="文件", menu=m1)
        m2 = tk.Menu(menubar, tearoff=0)
        m2.add_command(label="开始计算", command=self._on_run)
        m2.add_command(label="停止", command=self._on_stop)
        menubar.add_cascade(label="计算", menu=m2)
        m3 = tk.Menu(menubar, tearoff=0)
        m3.add_command(label="保存文本报告", command=self._save_text)
        m3.add_command(label="保存 CSV", command=self._save_csv)
        m3.add_command(label="保存图像", command=self._save_figure)
        menubar.add_cascade(label="结果", menu=m3)
        m4 = tk.Menu(menubar, tearoff=0)
        m4.add_command(label="使用说明", command=self._show_help)
        m4.add_command(label="关于", command=self._show_about)
        menubar.add_cascade(label="帮助", menu=m4)
        self.config(menu=menubar)

    # ------------------------------------------------------------------ 左侧
    def _build_left(self, root):
        pad = dict(padx=6, pady=3)

        # ---------------------------------------------------------- ① 机理
        f1 = ttk.LabelFrame(root, text="① 机理文件")
        f1.pack(fill="x", **pad)

        line1 = ttk.Frame(f1)
        line1.pack(fill="x", padx=4, pady=3)
        ttk.Label(line1, text="YAML 路径", width=10).pack(side="left")
        ttk.Entry(line1, textvariable=self.var_mech).pack(side="left", fill="x",
                                                          expand=True, padx=4)
        ttk.Button(line1, text="浏览…", width=7, command=self._choose_yaml).pack(side="left")
        ttk.Button(line1, text="加载", width=6, command=self._load_typed).pack(
            side="left", padx=4)

        line2 = ttk.Frame(f1)
        line2.pack(fill="x", padx=4, pady=3)
        ttk.Label(line2, text="Cantera 自带", width=10).pack(side="left")
        self.cmb_builtin = ttk.Combobox(line2, textvariable=self.var_builtin,
                                        values=[], state="readonly")
        self.cmb_builtin.pack(side="left", fill="x", expand=True, padx=4)
        self.cmb_builtin.bind("<<ComboboxSelected>>", self._on_builtin_selected)
        ttk.Button(line2, text="加载", width=6, command=self._load_builtin).pack(side="left")

        ttk.Label(f1, textvariable=self.var_mech_info, foreground="#0b5394",
                  wraplength=520, justify="left").pack(
            fill="x", padx=6, pady=(2, 4))

        # ---------------------------------------------------------- ② 条件
        f2 = ttk.LabelFrame(root, text="② 温度、压力与设定方式")
        f2.pack(fill="x", **pad)

        ttk.Label(f2, text="温度 T").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(f2, textvariable=self.var_T, width=10).grid(row=0, column=1,
                                                             sticky="w", padx=4)
        ttk.Label(f2, text="K").grid(row=0, column=2, sticky="w")
        ttk.Label(f2, text="压力 P").grid(row=0, column=3, sticky="e", padx=4)
        ttk.Entry(f2, textvariable=self.var_P, width=10).grid(row=0, column=4,
                                                             sticky="w", padx=4)
        ttk.Combobox(f2, textvariable=self.var_p_unit, values=list(P_UNITS),
                     state="readonly", width=6).grid(row=0, column=5, sticky="w")

        ttk.Label(f2, text="设定方式").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        cmb_mode = ttk.Combobox(f2, textvariable=self.var_mode,
                                values=[MODE_CONC, MODE_FRAC], state="readonly", width=24)
        cmb_mode.grid(row=1, column=1, columnspan=2, sticky="w", padx=4)
        cmb_mode.bind("<<ComboboxSelected>>", self._on_mode_changed)
        ttk.Label(f2, text="压力处理").grid(row=1, column=3, sticky="e", padx=4)
        self.cmb_rule = ttk.Combobox(f2, textvariable=self.var_rule,
                                     values=[RULE_CONC, RULE_INPUT],
                                     state="readonly", width=18)
        self.cmb_rule.grid(row=1, column=4, columnspan=2, sticky="w", padx=4)

        ttk.Label(f2, text="浓度单位").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        self.cmb_conc_unit = ttk.Combobox(f2, textvariable=self.var_conc_unit,
                                          values=list(CONC_UNITS), state="readonly",
                                          width=10)
        self.cmb_conc_unit.grid(row=2, column=1, sticky="w", padx=4)
        self.cmb_conc_unit.bind("<<ComboboxSelected>>", self._on_unit_changed)
        ttk.Label(f2, text="摩尔分数单位").grid(row=2, column=3, sticky="e", padx=4)
        self.cmb_frac_unit = ttk.Combobox(f2, textvariable=self.var_frac_unit,
                                          values=list(FRAC_UNITS), state="readonly",
                                          width=10)
        self.cmb_frac_unit.grid(row=2, column=4, sticky="w", padx=4)
        self.cmb_frac_unit.bind("<<ComboboxSelected>>", self._on_unit_changed)

        ttk.Label(f2, textvariable=self.var_state_hint, foreground="#7f4f00",
                  wraplength=520, justify="left").grid(
            row=3, column=0, columnspan=6, sticky="w", padx=6, pady=(2, 4))

        # ---------------------------------------------------------- ③ 组分
        f3 = ttk.LabelFrame(root, text="③ 化合物与浓度")
        f3.pack(fill="both", expand=True, **pad)
        f3.columnconfigure(0, weight=1)

        top = ttk.Frame(f3)
        top.grid(row=0, column=0, sticky="ew", padx=4, pady=3)
        ttk.Label(top, text="搜索物种").pack(side="left")
        ent = ttk.Entry(top, textvariable=self.var_search, width=14)
        ent.pack(side="left", padx=4)
        ent.bind("<KeyRelease>", lambda e: self._refresh_species_list())
        ttk.Button(top, text="清除", width=5,
                   command=lambda: (self.var_search.set(""), self._refresh_species_list())
                   ).pack(side="left")

        mid = ttk.Frame(f3)
        mid.grid(row=1, column=0, sticky="ew", padx=4)
        mid.columnconfigure(0, weight=1)
        self.lst_species = tk.Listbox(mid, selectmode="extended", height=5,
                                      exportselection=False, activestyle="none")
        self.lst_species.grid(row=0, column=0, sticky="ew")
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.lst_species.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.lst_species.configure(yscrollcommand=sb.set)
        self.scroll.bind_wheel(self.lst_species)

        btns = ttk.Frame(f3)
        btns.grid(row=2, column=0, sticky="ew", padx=4, pady=3)
        ttk.Button(btns, text="加入选中物种", width=13,
                   command=self._add_species).pack(side="left")
        ttk.Button(btns, text="全部加入", width=9,
                   command=self._add_all_species).pack(side="left", padx=4)

        pres = ttk.Frame(f3)
        pres.grid(row=3, column=0, sticky="ew", padx=4, pady=3)
        ttk.Label(pres, text="预设体系").pack(side="left")
        cmb_pre = ttk.Combobox(pres, textvariable=self.var_preset,
                               values=list(PRESETS), state="readonly", width=17)
        cmb_pre.pack(side="left", padx=4)
        ttk.Label(pres, text="当量比 φ").pack(side="left")
        ttk.Entry(pres, textvariable=self.var_phi, width=6).pack(side="left", padx=4)
        ttk.Button(pres, text="应用预设", width=9, command=self._on_preset).pack(side="left")

        cols = ("species", "value", "x", "y")
        self.tree = ttk.Treeview(f3, columns=cols, show="headings", height=6)
        for c, text, wd in (("species", "物种", 90), ("value", "数值", 130),
                            ("x", "摩尔分数", 110), ("y", "质量分数", 100)):
            self.tree.heading(c, text=text)
            self.tree.column(c, width=wd, anchor="center")
        self.tree.grid(row=4, column=0, sticky="ew", padx=(4, 0))
        sb2 = ttk.Scrollbar(f3, orient="vertical", command=self.tree.yview)
        sb2.grid(row=4, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb2.set)
        self.tree.bind("<Double-1>", self._tree_double_click)

        edit = ttk.Frame(f3)
        edit.grid(row=5, column=0, sticky="ew", padx=4, pady=3)
        ttk.Label(edit, text="选中组分的新数值").pack(side="left")
        e2 = ttk.Entry(edit, textvariable=self.var_new_value, width=13)
        e2.pack(side="left", padx=4)
        ttk.Button(edit, text="更新", width=6, command=self._apply_value).pack(side="left")
        ttk.Button(edit, text="删除选中", width=9,
                   command=self._remove_rows).pack(side="left", padx=4)

        ops = ttk.Frame(f3)
        ops.grid(row=6, column=0, sticky="ew", padx=4, pady=(0, 4))
        ttk.Button(ops, text="清空", width=7, command=self._clear_mixture).pack(side="left")
        ttk.Button(ops, text="补足 N₂ 至设定压力", width=19,
                   command=self._fill_n2).pack(side="left", padx=4)
        ttk.Button(ops, text="按比例归一化", width=13,
                   command=self._normalize).pack(side="left")

        # ---------------------------------------------------------- ④ 反应器
        f4 = ttk.LabelFrame(root, text="④ 反应器与积分设置")
        f4.pack(fill="x", **pad)

        ttk.Label(f4, text="反应器").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(f4, textvariable=self.var_kind, values=list(KIND_LABELS),
                     state="readonly", width=30).grid(row=0, column=1, columnspan=3,
                                                     sticky="w", padx=4)
        ttk.Label(f4, text="能量模式").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(f4, textvariable=self.var_energy, values=list(ENERGY_LABELS),
                     state="readonly", width=30).grid(row=1, column=1, columnspan=3,
                                                     sticky="w", padx=4)

        ttk.Label(f4, text="积分终点").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        cmb_end = ttk.Combobox(f4, textvariable=self.var_end_mode,
                               values=["指定时间", "自动积分至平衡"],
                               state="readonly", width=15)
        cmb_end.grid(row=2, column=1, sticky="w", padx=4)
        ttk.Entry(f4, textvariable=self.var_tend, width=10).grid(row=2, column=2,
                                                                 sticky="w", padx=4)
        ttk.Label(f4, text="s").grid(row=2, column=3, sticky="w")

        ttk.Label(f4, text="自动模式上限").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(f4, textvariable=self.var_tmax, width=10).grid(row=3, column=1,
                                                                 sticky="w", padx=4)
        ttk.Label(f4, text="s（超出则按上限结束）").grid(row=3, column=2, columnspan=2,
                                                       sticky="w")

        ttk.Label(f4, text="采样点数").grid(row=4, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(f4, textvariable=self.var_points, width=10).grid(row=4, column=1,
                                                                   sticky="w", padx=4)
        ttk.Label(f4, text="时间网格").grid(row=4, column=2, sticky="e", padx=4)
        ttk.Combobox(f4, textvariable=self.var_grid, values=["对数", "线性"],
                     state="readonly", width=8).grid(row=4, column=3, sticky="w", padx=4)

        ttk.Label(f4, text="积分容差 rtol / atol").grid(row=5, column=0, columnspan=2,
                                                        sticky="w", padx=4, pady=3)
        ttk.Entry(f4, textvariable=self.var_rtol, width=10).grid(row=5, column=1,
                                                                 sticky="e", padx=4)
        ttk.Entry(f4, textvariable=self.var_atol, width=10).grid(row=5, column=2,
                                                                 sticky="w", padx=4)

    # ---------------------------------------------------------- ⑤ 运行
    def _build_run_box(self, root):
        f5 = ttk.LabelFrame(root, text="⑤ 运行与保存")
        f5.pack(fill="x", padx=6, pady=3)

        row1 = ttk.Frame(f5)
        row1.pack(fill="x", padx=4, pady=3)
        self.btn_run = ttk.Button(row1, text="开始计算", width=12, command=self._on_run)
        self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(row1, text="停止", width=7, state="disabled",
                                   command=self._on_stop)
        self.btn_stop.pack(side="left", padx=4)

        self.prog = ttk.Progressbar(f5, mode="determinate", maximum=100.0)
        self.prog.pack(fill="x", padx=6, pady=3)

        row2 = ttk.Frame(f5)
        row2.pack(fill="x", padx=4, pady=3)
        self.btn_txt = ttk.Button(row2, text="保存文本报告", width=13,
                                  command=self._save_text, state="disabled")
        self.btn_txt.pack(side="left")
        self.btn_csv = ttk.Button(row2, text="保存 CSV", width=10,
                                  command=self._save_csv, state="disabled")
        self.btn_csv.pack(side="left", padx=4)
        self.btn_png = ttk.Button(row2, text="保存图像", width=10,
                                  command=self._save_figure, state="disabled")
        self.btn_png.pack(side="left")

        ttk.Label(f5, textvariable=self.var_run_info, foreground="#0b5394",
                  wraplength=520, justify="left").pack(
            fill="x", padx=6, pady=(2, 6))

    # ------------------------------------------------------------------ 右侧
    def _build_right(self, root):
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True, padx=4, pady=4)
        self._build_plot_tab()
        self._build_flux_tab()
        self._build_table_tab()
        self._build_report_tab()

    def _build_plot_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="物种分布 vs 时间")

        bar = ttk.Frame(tab)
        bar.pack(fill="x")
        ttk.Label(bar, text="纵轴").pack(side="left", padx=(6, 2))
        cmb = ttk.Combobox(bar, textvariable=self.var_plot_qty, state="readonly",
                           values=["摩尔分数", "浓度 mol/m³", "浓度 mol/L"], width=13)
        cmb.pack(side="left")
        cmb.bind("<<ComboboxSelected>>", lambda e: self._redraw_plot())
        ttk.Checkbutton(bar, text="对数时间轴", variable=self.var_plot_log,
                        command=self._redraw_plot).pack(side="left", padx=6)
        ttk.Checkbutton(bar, text="对数纵轴", variable=self.var_plot_ylog,
                        command=self._redraw_plot).pack(side="left", padx=6)
        ttk.Checkbutton(bar, text="叠加温度（右轴）", variable=self.var_plot_T,
                        command=self._redraw_plot).pack(side="left", padx=6)
        ttk.Button(bar, text="自动选主要产物", width=14,
                   command=self._auto_plot_species).pack(side="left", padx=4)
        ttk.Button(bar, text="全选", width=6,
                   command=lambda: self._plot_select_all(True)).pack(side="left")
        ttk.Button(bar, text="全不选", width=7,
                   command=lambda: self._plot_select_all(False)).pack(side="left", padx=4)

        self.var_plot_note = tk.StringVar(value="尚未计算")
        ttk.Label(tab, textvariable=self.var_plot_note,
                  foreground="#0b5394").pack(fill="x", padx=6)

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body, width=120)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="绘图物种").pack(anchor="w", padx=4)
        self.lst_plot = tk.Listbox(left, selectmode="extended", width=14,
                                   exportselection=False, activestyle="none")
        self.lst_plot.pack(fill="both", expand=True, padx=4, pady=2)
        self.lst_plot.bind("<<ListboxSelect>>", lambda e: self._redraw_plot())

        holder = ttk.Frame(body)
        holder.pack(side="left", fill="both", expand=True)
        self.fig_plot = Figure(figsize=(7.6, 4.4), dpi=100)
        self.canvas_plot = make_canvas(self.fig_plot, holder)

    def _build_flux_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="主要反应速率")
        bar = ttk.Frame(tab)
        bar.pack(fill="x")
        ttk.Label(bar, text="状态").pack(side="left", padx=(6, 2))
        self.cmb_flux = ttk.Combobox(bar, textvariable=self.var_flux_state,
                                     state="readonly", values=[], width=22)
        self.cmb_flux.pack(side="left")
        self.cmb_flux.bind("<<ComboboxSelected>>", lambda e: self._redraw_flux())
        ttk.Label(bar, text="（按 |净反应进度率| 排序的前 15 个基元反应）",
                  foreground="#666").pack(side="left", padx=8)
        self.var_flux_note = tk.StringVar(value="尚未计算")
        ttk.Label(tab, textvariable=self.var_flux_note,
                  foreground="#0b5394").pack(fill="x", padx=6)
        holder = ttk.Frame(tab)
        holder.pack(fill="both", expand=True)
        self.fig_flux = Figure(figsize=(8.0, 4.6), dpi=100)
        self.canvas_flux = make_canvas(self.fig_flux, holder)

    def _build_table_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="数据表")
        self.var_table_note = tk.StringVar(value="尚未计算")
        ttk.Label(tab, textvariable=self.var_table_note, foreground="#0b5394",
                  justify="left").pack(fill="x", padx=6, pady=4)
        cols = ("species", "x0", "xf", "dx", "c0", "cf", "peak")
        self.tbl = ttk.Treeview(tab, columns=cols, show="headings")
        for c, text, wd in (("species", "物种", 90), ("x0", "初始摩尔分数", 120),
                            ("xf", "最终摩尔分数", 120), ("dx", "变化 ΔX", 110),
                            ("c0", "初始 c/(mol/m³)", 130), ("cf", "最终 c/(mol/m³)", 130),
                            ("peak", "峰值摩尔分数", 120)):
            self.tbl.heading(c, text=text)
            self.tbl.column(c, width=wd, anchor="center")
        self.tbl.pack(fill="both", expand=True, side="left")
        sb = ttk.Scrollbar(tab, orient="vertical", command=self.tbl.yview)
        sb.pack(side="right", fill="y")
        self.tbl.configure(yscrollcommand=sb.set)

    def _build_report_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="文本报告")
        bar = ttk.Frame(tab)
        bar.pack(fill="x")
        ttk.Button(bar, text="刷新报告", width=10,
                   command=self._refresh_report).pack(side="left", padx=4, pady=3)
        ttk.Button(bar, text="保存为文本文件", width=15,
                   command=self._save_text).pack(side="left", padx=4)
        ttk.Button(bar, text="复制全文", width=9,
                   command=self._copy_report).pack(side="left", padx=4)
        ttk.Label(bar, text="（报告即保存到磁盘的 .txt 内容）",
                  foreground="#666").pack(side="left", padx=8)
        holder = ttk.Frame(tab)
        holder.pack(fill="both", expand=True)
        self.txt = tk.Text(holder, wrap="none", font=("TkFixedFont", 9))
        self.txt.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(holder, orient="vertical", command=self.txt.yview)
        sb.pack(side="right", fill="y")
        sbx = ttk.Scrollbar(tab, orient="horizontal", command=self.txt.xview)
        sbx.pack(side="bottom", fill="x")
        self.txt.configure(yscrollcommand=sb.set, xscrollcommand=sbx.set)

    # ================================================================ 机理
    def _populate_builtin_mechanisms(self):
        items = []
        try:
            import cantera as ct
            data_dir = os.path.join(os.path.dirname(ct.__file__), "data")
            if os.path.isdir(data_dir):
                for name in sorted(os.listdir(data_dir)):
                    if name.endswith((".yaml", ".yml")):
                        items.append(os.path.join(data_dir, name))
        except Exception:
            pass
        self._builtin_paths = items
        self.cmb_builtin.configure(values=items or ["（未找到）"])
        if items:
            self.var_builtin.set(items[0])

    def _on_builtin_selected(self, _event=None):
        path = self.var_builtin.get()
        if path and os.path.isfile(path):
            self.var_mech.set(path)
            self._load_mechanism(path)

    def _choose_yaml(self):
        path = filedialog.askopenfilename(
            title="选择 Cantera 机理文件",
            initialdir=os.path.dirname(self.var_mech.get()) or APP_DIR,
            filetypes=[("Cantera YAML", "*.yaml *.yml"), ("所有文件", "*.*")])
        if path:
            self.var_mech.set(path)
            self._load_mechanism(path)

    def _load_typed(self):
        """加载“YAML 路径”一栏里填写的机理文件。"""
        self._load_mechanism(self.var_mech.get())

    def _load_builtin(self):
        """加载“Cantera 自带”下拉框里选中的机理文件。"""
        path = self.var_builtin.get()
        if not path or not os.path.isfile(path):
            self._warn("请先在“Cantera 自带”下拉框中选择一个机理文件。")
            return
        self.var_mech.set(path)
        self._load_mechanism(path)

    def _load_mechanism(self, path: str, silent: bool = False) -> bool:
        try:
            mech = Mechanism(path)
        except (MechanismError, Exception) as exc:
            self.var_mech_info.set("机理加载失败：%s" % exc)
            if not silent:
                messagebox.showerror("机理加载失败", str(exc))
            return False
        self.mech = mech
        s = mech.summary()
        self.var_mech_info.set(
            "已加载：%s · %d 个物种 / %d 个反应（可逆 %d）\n元素：%s"
            % (os.path.basename(s["path"]), s["n_species"], s["n_reactions"],
               s["n_reversible"], "、".join(s["elements"])))
        self._refresh_species_list()
        self._refresh_mixture_tree()
        self.var_status.set("机理已加载：%s" % os.path.basename(s["path"]))
        return True

    # ================================================================ 物种
    def _refresh_species_list(self):
        if self.mech is None:
            return
        key = self.var_search.get().strip().lower()
        self.lst_species.delete(0, "end")
        self._species_shown = []
        for name in self.mech.species_names:
            if key and key not in name.lower():
                continue
            self.lst_species.insert("end", name)
            self._species_shown.append(name)

    def _add_species(self):
        if self.mech is None:
            self._warn("请先加载机理文件。")
            return
        sel = [self._species_shown[i] for i in self.lst_species.curselection()]
        if not sel:
            self._warn("请先在物种列表中选择至少一个化合物。")
            return
        default = self._suggest_value()
        for name in sel:
            self.mixture.setdefault(name, default)
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _add_all_species(self):
        if self.mech is None:
            self._warn("请先加载机理文件。")
            return
        if not messagebox.askyesno("确认", "把机理中的全部 %d 个物种都加入浓度表？"
                                   % self.mech.n_species):
            return
        default = self._suggest_value()
        for name in self.mech.species_names:
            self.mixture.setdefault(name, default)
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _suggest_value(self) -> float:
        """新加入物种时的默认数值（当前模式与单位下的一个合理量级）。"""
        try:
            T, P = self._TP()
        except Exception:
            T, P = 1500.0, ATM
        if self._mode() == "conc":
            unit = self._unit()
            return round((P / (R_GAS * T)) / (len(self.mixture) + 4) / CONC_UNITS[unit],
                         10) or 1.0
        return round(1.0 / (len(self.mixture) + 4) / FRAC_UNITS[self._unit()], 10)

    # ================================================================ 组分表
    def _refresh_mixture_tree(self):
        self.tree.delete(*self.tree.get_children())
        if self.mech is None:
            return
        X = self._mole_fractions()
        mw = self.mech.molecular_weights
        tot_y = float(np.dot(np.array([X.get(n, 0.0) for n in self.mech.species_names]), mw))
        for name, value in self.mixture.items():
            xi = X.get(name, 0.0)
            yi = xi * mw[self.mech.species_index(name)] / tot_y if tot_y > 0 else 0.0
            self.tree.insert("", "end", values=(name, "%.6g" % value,
                                                "%.6e" % xi, "%.6e" % yi))
        self._refresh_plot_species_list()

    def _tree_selected_names(self):
        out = []
        for iid in self.tree.selection():
            vals = self.tree.item(iid, "values")
            if vals:
                out.append(str(vals[0]))
        return out

    def _tree_double_click(self, _event=None):
        names = self._tree_selected_names()
        if names:
            self.var_new_value.set("%.8g" % self.mixture.get(names[0], 0.0))

    def _apply_value(self):
        names = self._tree_selected_names()
        if not names:
            self._warn("请先在组分表中选择一行。")
            return
        try:
            value = float(self.var_new_value.get())
        except ValueError:
            self._warn("数值无法识别：%s" % self.var_new_value.get())
            return
        if value < 0:
            self._warn("数值不能为负。")
            return
        for name in names:
            self.mixture[name] = value
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _remove_rows(self):
        names = self._tree_selected_names()
        for name in names:
            self.mixture.pop(name, None)
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _clear_mixture(self):
        self.mixture.clear()
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _fill_n2(self):
        if not self.mixture:
            self._warn("请先加入至少一个化合物。")
            return
        try:
            T, P = self._TP()
        except Exception as exc:
            self._warn(str(exc))
            return
        if "N2" not in getattr(self.mech, "species_names", []):
            self._warn("当前机理中没有 N₂，无法用它补足。")
            return
        add = dilution_split(dict(self.mixture), T, P, self._mode(), self._unit())
        extra = float(add.get("N2", 0.0))
        if extra <= 0:
            self._warn("当前组分已经达到或超过设定压力对应的总量，无需补足。")
            return
        self.mixture["N2"] = self.mixture.get("N2", 0.0) + extra
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _normalize(self):
        """按比例缩放，使总量恰好等于设定压力对应的总量（或摩尔分数之和为 1）。"""
        if not self.mixture:
            self._warn("请先加入至少一个化合物。")
            return
        if self._mode() == "conc":
            try:
                T, P = self._TP()
            except Exception as exc:
                self._warn(str(exc))
                return
            target = P / (R_GAS * T) / CONC_UNITS[self._unit()]
        else:
            target = 1.0 / FRAC_UNITS[self._unit()]
        now = float(sum(self.mixture.values()))
        if now <= 0:
            self._warn("全部组分的数值都是 0。")
            return
        k = target / now
        for name in list(self.mixture):
            self.mixture[name] *= k
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    # ================================================================ 预设
    def _on_preset(self):
        name = self.var_preset.get()
        if name not in PRESETS or PRESETS[name] is None:
            return
        if self.mech is None:
            return
        try:
            phi = float(self.var_phi.get())
        except ValueError:
            self._warn("当量比 φ 无法识别。")
            return
        try:
            recipe = preset_recipe(name, phi)
        except StateError as exc:
            self._warn(str(exc))
            return
        missing = [s for s in recipe if s not in self.mech.species_names]
        if missing:
            self._warn("当前机理缺少这些物种，无法应用该预设：%s" % "、".join(missing))
            return
        try:
            T, P = self._TP()
        except Exception as exc:
            self._warn(str(exc))
            return
        values = recipe_to_values(recipe, T, P, self._mode(), self._unit())
        self.mixture = {k: float(v) for k, v in values.items()}
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    # ================================================================ 设定换算
    def _mode(self) -> str:
        return "conc" if self.var_mode.get() == MODE_CONC else "frac"

    def _unit(self) -> str:
        return self.var_conc_unit.get() if self._mode() == "conc" else self.var_frac_unit.get()

    def _TP(self):
        try:
            T = float(self.var_T.get())
        except ValueError:
            raise StateError("温度无法识别：%s" % self.var_T.get())
        try:
            P = to_pa(float(self.var_P.get()), self.var_p_unit.get())
        except ValueError:
            raise StateError("压力无法识别：%s" % self.var_P.get())
        if T <= 0 or P <= 0:
            raise StateError("温度与压力必须大于 0。")
        return T, P

    def _mole_fractions(self) -> dict:
        """把当前组分表的数值换算成归一化摩尔分数。"""
        if not self.mixture:
            return {}
        if self._mode() == "conc":
            c = {n: v * CONC_UNITS[self._unit()] for n, v in self.mixture.items()}
        else:
            c = {n: v * FRAC_UNITS[self._unit()] for n, v in self.mixture.items()}
        tot = float(sum(c.values()))
        if tot <= 0:
            return {}
        return {n: v / tot for n, v in c.items()}

    def _x_to_values(self, X: dict) -> dict:
        try:
            T, P = self._TP()
        except Exception:
            T, P = 1500.0, ATM
        if self._mode() == "conc":
            tot = P / (R_GAS * T)
            return {n: x * tot / CONC_UNITS[self._unit()] for n, x in X.items()}
        return {n: x / FRAC_UNITS[self._unit()] for n, x in X.items()}

    def _on_mode_changed(self, _event=None):
        old_mode = getattr(self, "_last_mode", self._mode())
        new_mode = self._mode()
        if old_mode != new_mode and self.mixture:
            X = self._mole_fractions()
            self.mixture = self._x_to_values(X)
        self._last_mode = new_mode
        self._sync_unit_widgets()
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _on_unit_changed(self, _event=None):
        old_conc, old_frac = getattr(self, "_last_conc_unit", None), \
            getattr(self, "_last_frac_unit", None)
        if self.mixture:
            X = self._mole_fractions_from(old_conc, old_frac)
            self.mixture = self._x_to_values(X)
        self._last_conc_unit = self.var_conc_unit.get()
        self._last_frac_unit = self.var_frac_unit.get()
        self._refresh_mixture_tree()
        self._update_pressure_hint()

    def _mole_fractions_from(self, old_conc_unit, old_frac_unit) -> dict:
        """按“修改之前”的单位解释当前数值，得到摩尔分数（单位切换用）。"""
        if not self.mixture:
            return {}
        if self._mode() == "conc":
            unit = old_conc_unit or self.var_conc_unit.get()
            if unit not in CONC_UNITS:
                unit = self.var_conc_unit.get()
            c = {n: v * CONC_UNITS[unit] for n, v in self.mixture.items()}
        else:
            unit = old_frac_unit or self.var_frac_unit.get()
            if unit not in FRAC_UNITS:
                unit = self.var_frac_unit.get()
            c = {n: v * FRAC_UNITS[unit] for n, v in self.mixture.items()}
        tot = float(sum(c.values()))
        return {n: v / tot for n, v in c.items()} if tot > 0 else {}

    def _sync_unit_widgets(self):
        conc = self._mode() == "conc"
        self.cmb_conc_unit.configure(state="readonly" if conc else "disabled")
        self.cmb_frac_unit.configure(state="disabled" if conc else "readonly")
        self.cmb_rule.configure(state="readonly" if conc else "disabled")
        self._last_mode = self._mode()
        self._last_conc_unit = self.var_conc_unit.get()
        self._last_frac_unit = self.var_frac_unit.get()

    def _update_pressure_hint(self):
        try:
            T, P = self._TP()
        except StateError as exc:
            self.var_state_hint.set(str(exc))
            return
        if not self.mixture:
            self.var_state_hint.set("尚未设定组分：请在上方加入化合物并填写数值。")
            return
        X = self._mole_fractions()
        if not X:
            self.var_state_hint.set("全部组分的数值都是 0。")
            return
        if self._mode() == "conc":
            c_tot = float(sum(v * CONC_UNITS[self._unit()] for v in self.mixture.values()))
        else:
            c_tot = P / (R_GAS * T)
        p_calc = c_tot * R_GAS * T
        txt = ("Σc = %.6g mol/m^3（%.6g mol/L）　反算压力 = %.6g atm　设定压力 = %.6g %s"
               % (c_tot, c_tot / 1000.0, p_calc / ATM,
                  float(self.var_P.get()) if _is_float(self.var_P.get()) else float("nan"),
                  self.var_p_unit.get()))
        if self._mode() == "conc":
            if self.var_rule.get() == RULE_CONC:
                txt += "\n当前“以浓度为准”：实际使用的压力由浓度反算（填写的压力只用于“补足 N₂”等操作）。"
            else:
                k = P / p_calc if p_calc > 0 else 1.0
                txt += "\n当前“以压力为准”：浓度将整体乘以 %.6g 以匹配设定压力。" % k
        self.var_state_hint.set(txt)

    # ================================================================ 配置
    def _collect_spec(self) -> StateSpec:
        if self.mech is None:
            raise StateError("请先加载机理文件。")
        if not self.mixture:
            raise StateError("请先加入至少一个化合物并填写浓度。")
        T, P = self._TP()
        mode = self._mode()
        values = {n: float(v) for n, v in self.mixture.items() if float(v) > 0}
        if not values:
            raise StateError("至少有一个化合物的数值要大于 0。")
        rule = "conc" if self.var_rule.get() == RULE_CONC else "input"
        if mode == "frac":
            rule = "conc"      # 摩尔分数模式下不使用压力缩放
        return StateSpec(T=T, P=P, mode=mode, unit=self._unit(),
                         values=values, pressure_rule=rule)

    def _collect_config(self) -> ReactorConfig:
        kind = KIND_LABELS.get(self.var_kind.get(), "const_volume")
        energy = ENERGY_LABELS.get(self.var_energy.get(), "on")
        auto = self.var_end_mode.get() == "自动积分至平衡"
        try:
            t_end = 0.0 if auto else float(self.var_tend.get())
            t_max = float(self.var_tmax.get())
            points = int(float(self.var_points.get()))
            rtol = float(self.var_rtol.get())
            atol = float(self.var_atol.get())
        except ValueError as exc:
            raise StateError("积分参数无法识别：%s" % exc)
        if not auto and t_end <= 0:
            raise StateError("积分终点必须大于 0（或选择“自动积分至平衡”）。")
        cfg = ReactorConfig(kind=kind, energy=energy, t_end=t_end, t_max=t_max,
                            n_points=max(2, points),
                            grid="log" if self.var_grid.get() == "对数" else "linear",
                            rtol=rtol, atol=atol)
        cfg.validate()
        return cfg

    # ================================================================ 运行
    def _on_run(self):
        if self._ticking:
            return
        try:
            spec = self._collect_spec()
            cfg = self._collect_config()
        except StateError as exc:
            messagebox.showerror("参数有误", str(exc))
            return
        self._clear_result()
        self.run_obj = ReactorRun(self.mech.path, spec, cfg)
        try:
            self.run_obj.begin()
        except Exception:
            self._on_failed(traceback.format_exc())
            return
        self._ticking = True
        self._wall_start = time.time()
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.prog.configure(value=0.0)
        self.var_status.set("计算中…")
        self.after(1, self._tick)

    def _tick(self):
        if not self._ticking or self.run_obj is None:
            return
        try:
            more = self.run_obj.advance(0.035)
        except Exception:
            self._on_failed(traceback.format_exc())
            return
        self.prog.configure(value=self.run_obj.progress * 100.0)
        phase = "正在自动寻找平衡时刻" if self.run_obj.phase == "probe" else "正在积分并采样"
        self.var_status.set("%s… %.0f%%（已用 %.1f s）"
                            % (phase, self.run_obj.progress * 100.0,
                               time.time() - self._wall_start))
        if more:
            self.after(1, self._tick)
        else:
            self._finish()

    def _finish(self):
        self._ticking = False
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.prog.configure(value=100.0)
        try:
            result = self.run_obj.finalize()
        except Exception:
            self._on_failed(traceback.format_exc())
            return
        self._set_result(result)
        s = result.stats
        self.var_status.set("计算完成：%d 个采样点，终点 t=%.6g s，耗时 %.2f s"
                            % (result.n_samples, s.get("t_end", result.duration),
                               s.get("wall_time", 0.0)))

    def _on_stop(self):
        if not self._ticking:
            return
        self._ticking = False
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.var_status.set("已停止（结果按当前进度给出，可能不完整）")
        try:
            result = self.run_obj.finalize()
            self._set_result(result)
        except Exception:
            pass

    def _on_failed(self, tb_text: str):
        self._ticking = False
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.var_status.set("计算出错")
        messagebox.showerror("计算出错", tb_text[-1800:])

    # ================================================================ 结果
    def _clear_result(self):
        self.result = None
        for btn in (self.btn_txt, self.btn_csv, self.btn_png):
            btn.configure(state="disabled")
        self.var_run_info.set("尚未计算")
        self.var_plot_note.set("尚未计算")
        self.var_flux_note.set("尚未计算")
        self.var_table_note.set("尚未计算")
        self._set_report_lines("")

    def _set_result(self, result):
        self.result = result
        for btn in (self.btn_txt, self.btn_csv, self.btn_png):
            btn.configure(state="normal")

        st = result.state
        info = ("运行信息：%s / %s\n"
                "  初始 T = %.4f K，P = %.6f atm；终点 t = %.6g s\n"
                "  终态 T = %.4f K，P = %.6f atm；ΔT = %+.4f K\n"
                "  采样 %d 点；耗时 %.2f s"
                % (result.config.kind_label(), result.config.energy_label(),
                   result.T0, result.P[0] / ATM, result.stats.get("t_end", result.duration),
                   result.Tf, result.P[-1] / ATM, result.Tf - result.T0,
                   result.n_samples, result.stats.get("wall_time", 0.0)))
        if st is not None:
            info += "\n  浓度之和 Σc = %.6g mol/m^3，反算压力 %.6g atm" % (
                st.c_tot_mol_m3, st.P_calc / ATM)
        self.var_run_info.set(info)

        top = np.argsort(-result.Xf)[:5]
        self.var_plot_note.set(
            "终态主要产物：" + "，".join("%s %.3f%%" % (result.species_names[i],
                                                     result.Xf[i] * 100.0)
                                        for i in top if result.Xf[i] > 1e-6))

        # 反应速率快照的可用状态
        keys = list(result.reactions)
        self.cmb_flux.configure(values=keys)
        active_key = next((k for k in keys if k.startswith("最活跃")), keys[0] if keys else "")
        if active_key:
            self.var_flux_state.set(active_key)
        self._auto_plot_species()
        self._redraw_plot()
        self._redraw_flux()
        self._refresh_table()
        self._refresh_report()

    # -------------------------------------------------------------- 曲线
    def _refresh_plot_species_list(self):
        if self.mech is None:
            return
        prev = {self.lst_plot.get(i) for i in self.lst_plot.curselection()}
        self.lst_plot.delete(0, "end")
        for name in self.mech.species_names:
            self.lst_plot.insert("end", name)
        if prev:
            for i, name in enumerate(self.mech.species_names):
                if name in prev:
                    self.lst_plot.selection_set(i)
        elif not self.lst_plot.curselection():
            for i in range(min(6, self.lst_plot.size())):
                self.lst_plot.selection_set(i)

    def _plot_selected_indices(self):
        if self.mech is None:
            return []
        return [self.lst_plot.get(i) for i in self.lst_plot.curselection()]

    def _plot_select_all(self, state: bool):
        self.lst_plot.selection_clear(0, "end")
        if state:
            self.lst_plot.selection_set(0, "end")
        self._redraw_plot()

    def _auto_plot_species(self):
        if self.result is None:
            return
        from kinetics import select_report_species
        idx = select_report_species(self.result, max_species=10)
        want = {self.result.species_names[i] for i in idx}
        self.lst_plot.selection_clear(0, "end")
        for i in range(self.lst_plot.size()):
            if self.lst_plot.get(i) in want:
                self.lst_plot.selection_set(i)
        self._redraw_plot()

    def _redraw_plot(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._redraw_plot_impl()

    def _redraw_plot_impl(self):
        fig = self.fig_plot
        fig.clear()
        ax = fig.add_subplot(111)
        if self.result is None:
            _placeholder(ax, "尚未计算：设置好条件后点击“开始计算”。")
            self.canvas_plot.draw_idle()
            return
        res = self.result
        names = self._plot_selected_indices()
        if not names:
            idx = []
        else:
            idx = [res.species_names.index(n) for n in names]
        qty = self.var_plot_qty.get()
        if qty.startswith("浓度 mol/m"):
            key = "c"
        elif qty.startswith("浓度 mol/L"):
            key = "cL"
        else:
            key = "X"
        from kinetics.report import make_figure, select_report_species
        make_figure(res, species=idx or select_report_species(res, max_species=8),
                    quantity=key, x_log=bool(self.var_plot_log.get()),
                    y_log=bool(self.var_plot_ylog.get()),
                    show_temperature=bool(self.var_plot_T.get()), figure=fig)
        self.canvas_plot.draw_idle()

    def _redraw_flux(self):
        fig = self.fig_flux
        fig.clear()
        ax = fig.add_subplot(111)
        if self.result is None:
            _placeholder(ax, "尚未计算。")
            self.canvas_flux.draw_idle()
            return
        key = self.var_flux_state.get()
        rows = list(self.result.reactions.get(key, []))
        if not rows:
            _placeholder(ax, "该状态下所有净反应进度率都为 0。")
            self.canvas_flux.draw_idle()
            return
        eqs = [str(r["equation"]) for r in rows][::-1]
        vals = [float(r["net"]) for r in rows][::-1]
        pos = [v >= 0 for v in vals]
        colors = ["#2c7fb8" if p else "#c0392b" for p in pos]
        ax.barh(np.arange(len(vals)), vals, height=0.66, color=colors, alpha=0.9)
        ax.set_yticks(np.arange(len(vals)))
        ax.set_yticklabels([e[:44] for e in eqs], fontsize=7.5)
        ax.axvline(0.0, color="0.35", lw=0.9)
        ax.set_xlabel("净反应进度率 / (kmol·m$^{-3}$·s$^{-1}$)")
        ax.set_title("主要基元反应（%s）" % key, fontsize=10)
        ax.grid(True, axis="x", ls=":", lw=0.5, alpha=0.6)
        for k, v in enumerate(vals):
            ax.text(v, k, " %.3g" % v, va="center",
                    ha="left" if v >= 0 else "right", fontsize=7)
        lim = max(abs(min(vals)), abs(max(vals))) or 1.0
        ax.set_xlim(-1.45 * lim, 1.45 * lim)
        fig.subplots_adjust(left=0.34, right=0.98, top=0.90, bottom=0.13)
        self.var_flux_note.set("正向（蓝色，净速率为正）与逆向（红色，为负）占比一目了然；"
                               "数值单位 kmol/(m³·s)。")
        self.canvas_flux.draw_idle()

    # -------------------------------------------------------------- 数据表
    def _refresh_table(self):
        self.tbl.delete(*self.tbl.get_children())
        if self.result is None:
            self.var_table_note.set("尚未计算")
            return
        res = self.result
        peak = res.peak_X()
        order = np.argsort(-res.Xf)
        for i in order:
            if res.Xf[i] <= 0 and res.X0[i] <= 0:
                continue
            self.tbl.insert("", "end", values=(
                res.species_names[i],
                "%.6e" % res.X0[i], "%.6e" % res.Xf[i],
                "%+.6e" % (res.Xf[i] - res.X0[i]),
                "%.6e" % res.c0_mol_m3[i], "%.6e" % res.cf_mol_m3[i],
                "%.6e" % peak[i]))
        k = res.active_index()
        self.var_table_note.set(
            "温度：%.4f K → %.4f K（最高 %.4f K）；压力：%.6f atm → %.6f atm；"
            "变化最剧烈时刻 t = %.6g s。共 %d 个物种有非零含量。"
            % (res.T0, res.Tf, res.T_max, res.P[0] / ATM, res.P[-1] / ATM,
               res.t[k], len(self.tbl.get_children())))

    # -------------------------------------------------------------- 报告
    def _set_report_lines(self, text: str):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        if text:
            self.txt.insert("1.0", text)
        self.txt.configure(state="disabled")

    def _refresh_report(self):
        if self.result is None:
            self._set_report_lines("")
            return
        self._set_report_lines(build_text_report(self.result))

    def _copy_report(self):
        text = self.txt.get("1.0", "end")
        if not text.strip():
            self._warn("还没有可复制的报告。")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.var_status.set("报告全文已复制到剪贴板。")

    # -------------------------------------------------------------- 保存
    def _require_result(self):
        if self.result is None:
            self._warn("还没有计算结果，请先点击“开始计算”。")
            return False
        return True

    def _default_name(self, prefix: str, ext: str) -> str:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return "%s_%s%s" % (prefix, ts, ext)

    def _ask_path(self, prefix: str, ext: str, filetypes):
        os.makedirs(RESULT_DIR, exist_ok=True)
        return filedialog.asksaveasfilename(
            title="保存计算结果", initialdir=RESULT_DIR,
            initialfile=self._default_name(prefix, ext), filetypes=filetypes,
            defaultextension=ext)

    def _save_text(self):
        if not self._require_result():
            return
        path = self._ask_path("kinetics", ".txt", [("文本文件", "*.txt")])
        if not path:
            return
        try:
            save_text_report(self.result, path)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.var_status.set("文本报告已保存：%s" % path)
        messagebox.showinfo("保存成功", "文本报告已保存：\n%s" % path)

    def _save_csv(self):
        if not self._require_result():
            return
        path = self._ask_path("kinetics", ".csv", [("CSV 文件", "*.csv")])
        if not path:
            return
        try:
            save_csv(self.result, path)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.var_status.set("CSV 已保存：%s" % path)
        messagebox.showinfo("保存成功", "CSV 数据文件已保存：\n%s" % path)

    def _save_figure(self):
        if not self._require_result():
            return
        path = self._ask_path("kinetics", ".png", [("PNG 图像", "*.png")])
        if not path:
            return
        try:
            save_plot(self.result, path, show_temperature=bool(self.var_plot_T.get()))
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.var_status.set("图像已保存：%s" % path)
        messagebox.showinfo("保存成功", "图像已保存：\n%s" % path)

    # ================================================================ 杂项
    def _refresh_all(self):
        self._sync_unit_widgets()
        self._refresh_species_list()
        self._refresh_mixture_tree()
        self._update_pressure_hint()
        self.var_plot_note.set("尚未计算")
        self._redraw_plot()
        self._redraw_flux()
        self._refresh_table()

    def _warn(self, message: str):
        messagebox.showwarning("提示", message)

    def _show_help(self):
        messagebox.showinfo("使用说明", HELP_TEXT)

    def _show_about(self):
        from kinetics import __version__
        messagebox.showinfo("关于", ABOUT_TEXT % __version__)


def _placeholder(ax, text: str):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            color="#888", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


HELP_TEXT = """\
一、加载机理
  在“① 机理文件”里填 YAML 路径（或点“浏览…”选择），也可以直接从
  “Cantera 自带”下拉框里选一个 Cantera 安装包中自带的机理，然后点“加载”。

二、设定化合物、温度、压力与浓度
  · “② 温度、压力与设定方式”里填写温度 T、压力 P，并选择设定方式：
      温度 + 浓度              —— 逐个化合物给浓度，压力由浓度反算；
      温度 + 压力 + 摩尔分数    —— 逐个化合物给摩尔分数，与 T、P 共同确定状态。
  · 浓度单位可选 mol/m^3、mol/L、kmol/m^3、mol/cm^3；
    摩尔分数单位可选 摩尔分数 X、体积分数 %、ppm。
  · “③ 化合物与浓度”里搜索并选中化合物 → “加入选中物种”，
    再在表格里选中一行、在下方的输入框里填数值、点“更新”。
    双击表格行会把它当前的数值填进输入框。
  · 也可以用“预设体系 + 当量比 φ”一键生成常见燃料/空气配比。
  · 面板上的提示行会实时显示 Σc、由浓度反算的压力与设定压力的对照。

三、选择反应器并计算
  · 反应器：定容 / 定压；能量模式：绝热 / 等温，共四种组合。
  · 积分终点可选“指定时间”，或“自动积分至平衡”（自动找到体系达到
    平衡的时间并据此采样）。
  · 点“开始计算”。计算过程中界面保持可响应，可随时“停止”。

四、查看结果
  · “物种分布 vs 时间”：反应产物分布随时间变化的曲线（可切纵轴量、
    对数/线性时间轴、叠加温度曲线）。
  · “主要反应速率”：按净反应进度率排序的关键基元反应。
  · “数据表”：逐物种的初始值/终值/变化量与峰值。
  · “文本报告”：与保存到磁盘的 .txt 完全相同的内容。

五、保存结果
  “保存文本报告”写出 .txt，“保存 CSV”写出三张表（摩尔分数随时间、
  浓度随时间、反应速率快照），“保存图像”写出 .png。
"""

ABOUT_TEXT = """\
Cantera-Kinetics · 气相反应动力学计算器
版本 %s

基于 Cantera 的 0-D 均相气相反应器做确定性反应动力学时间积分：
定容 / 定压 × 绝热 / 等温 四种配置；
输入为温度、压力与各化合物浓度（或摩尔分数）；
输出为反应产物分布随时间的变化、关键基元反应速率，
并给出与热力学平衡（equilibrate，独立代码路径）的对照。

界面使用 Python 标准库 tkinter，绘图使用 matplotlib。
"""


def main():
    app = KineticsApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
