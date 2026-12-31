#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结果输出：文本报告、CSV 数据文件与曲线图
========================================

文本报告分为若干节，便于直接阅读与存档：

``[0] 计算条件``   机理、反应器、温度压力、设定方式与单位
``[1] 初始组成``   逐物种的摩尔分数/质量分数/浓度/分压，以及状态换算校验
``[2] 各物种随时间的分布``  反应产物分布随时间变化的完整表格
``[3] 最终产物分布``  全部物种的初始值与终值对照，按终值排序
``[4] 温度与压力历程``
``[5] 主要反应``      按净反应进度率排序的关键基元反应
``[6] 与热力学平衡的对照``
``[7] 计算统计与守恒诊断``

CSV 文件内含三张表：摩尔分数时间序列、浓度时间序列、反应速率快照。
"""

from __future__ import annotations

import io
import os
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mixture import ATM, KMOL_PER_MOL, R_GAS
from .reactor import KineticsResult, ReactorConfig

LINE = "=" * 96
SUB = "-" * 96


def dwidth(text: str) -> int:
    """字符串显示宽度（中日韩全角字符按 2 计）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(text))


def pad(text: str, width: int, right: bool = False) -> str:
    """按显示宽度对齐，避免中英文混排时列错位。"""
    text = str(text)
    gap = width - dwidth(text)
    if gap <= 0:
        return text
    return (" " * gap + text) if right else (text + " " * gap)


def row(cells, widths, rights=None) -> str:
    """按给定宽度拼一行表格。"""
    if rights is None:
        rights = [True] * len(cells)
    return "  " + " ".join(pad(c, w, r) for c, w, r in zip(cells, widths, rights))


# --------------------------------------------------------------------------
# 物种筛选与时间抽样
# --------------------------------------------------------------------------
def select_report_species(result: KineticsResult, max_species: int = 18,
                          x_min: float = 1.0e-7) -> List[int]:
    """挑选写进文本报告的物种：初始加料的物种 + 变化显著的产物。"""
    score = result.peak_X()
    forced = set(np.nonzero(result.X0 > 1.0e-9)[0].tolist())
    order = list(np.argsort(-score))
    picked: List[int] = []
    for i in order:
        if score[i] >= x_min:
            picked.append(int(i))
    for i in sorted(forced):
        if i not in picked:
            picked.append(int(i))
    # 保持按峰值含量从大到小
    picked.sort(key=lambda i: -score[i])
    return picked[:max_species]


def time_row_indices(result: KineticsResult, max_rows: int = 100) -> List[int]:
    """文本报告中时间序列的抽样行号（均匀取样，含首末行）。"""
    n = result.n_samples
    if n <= max_rows:
        return list(range(n))
    idx = np.unique(np.linspace(0, n - 1, max_rows).round().astype(int))
    return [int(i) for i in idx]


def time_scale(tmax: float) -> Tuple[float, str]:
    """根据最大时间选一个方便读的时间单位。"""
    if tmax <= 0:
        return 1.0, "s"
    if tmax < 1.0e-3:
        return 1.0e6, "µs"
    if tmax < 1.0:
        return 1.0e3, "ms"
    if tmax < 1.0e3:
        return 1.0, "s"
    return 1.0 / 60.0, "min"


# --------------------------------------------------------------------------
# 文本报告
# --------------------------------------------------------------------------
def build_text_report(result: KineticsResult) -> str:
    out = io.StringIO()
    w = out.write
    cfg: ReactorConfig = result.config
    st = result.state

    w(LINE + "\n")
    w("Cantera 反应动力学计算报告".center(80) + "\n")
    w(LINE + "\n")

    # ---------------------------------------------------------------- [0]
    w("\n[0] 计算条件\n" + SUB + "\n")
    w("  机理文件          : %s\n" % result.mech_path)
    w("  机理规模          : %d 个物种 / %d 个反应\n"
      % (len(result.species_names), result.n_reactions))
    w("  反应器类型        : %s\n" % cfg.kind_label())
    w("  能量模式          : %s\n" % cfg.energy_label())
    w("  设定方式          : %s\n"
      % ("温度 + 浓度" if st and _is_conc_mode(result) else "温度 + 压力 + 摩尔分数"))
    w("  温度 T            : %.6g K\n" % result.T0)
    w("  压力 P            : %.6g atm  (%.6g Pa)\n"
      % (st.P_used / ATM if st else result.P[0] / ATM, st.P_used if st else result.P[0]))
    if st is not None and _is_conc_mode(result):
        unit = result.stats.get("conc_unit", "")
        w("  浓度单位          : %s\n" % unit)
        w("  浓度之和 Σc       : %.6g mol/m^3  (%.6g kmol/m^3)\n"
          % (st.c_tot_mol_m3, st.c_tot_mol_m3 / KMOL_PER_MOL))
        w("  由浓度反算压力    : %.6g atm\n" % (st.P_calc / ATM))
    w("  积分终点 t_end    : %.6g s%s\n"
      % (result.stats.get("t_end", result.duration),
         "（自动积分至平衡）" if result.stats.get("t_end_auto") else ""))
    w("  采样网格          : %s 间隔，%d 个采样点（另有 t=0 初态行）\n"
      % ("对数" if cfg.grid == "log" else "线性", result.stats.get("n_grid", result.n_samples)))
    w("  积分容差          : rtol=%.3g, atol=%.3g\n" % (cfg.rtol, cfg.atol))
    if result.notices:
        w("  提示              :\n")
        for msg in result.notices:
            w("      - %s\n" % msg)

    # ---------------------------------------------------------------- [1]
    w("\n[1] 初始组成\n" + SUB + "\n")
    widths = [12, 14, 14, 18, 14, 12]
    rights = [False, True, True, True, True, True]
    w(row(["物种", "摩尔分数", "质量分数", "浓度/(mol/m^3)", "浓度/(mol/L)", "分压/atm"],
          widths, rights) + "\n")
    for i in np.nonzero(result.X0 > 0)[0]:
        w(row([result.species_names[i], "%.6e" % result.X0[i],
               "%.6e" % _mass_fraction(result, i), "%.6e" % result.c0_mol_m3[i],
               "%.6e" % (result.c0_mol_m3[i] / 1000.0),
               "%.6e" % (result.X0[i] * (st.P_used if st else result.P[0]) / ATM)],
              widths, rights) + "\n")
    w(row(["合计", "%.6e" % float(result.X0.sum()), "", "", "", ""],
          widths, rights) + "\n")
    if st is not None:
        w("\n  状态校验：\n")
        w("     摩尔分数之和            = %.12f\n" % float(result.X0.sum()))
        w("     浓度之和 Σc             = %.6e mol/m^3\n" % float(result.c0_mol_m3.sum()))
        w("     理想气体 Σc·R·T         = %.6e Pa  (设定压力 %.6e Pa)\n"
          % (float(result.c0_mol_m3.sum()) * R_GAS * result.T0,
             st.P_used))
        w("     密度 ρ                  = %.6e kg/m^3\n" % result.rho[0])
        w("     平均摩尔质量            = %.6f kg/kmol\n" % result.mean_mw[0])
        w("     体系体积 V              = %.6e m^3\n" % result.volume[0])
        for msg in st.notices:
            w("     注意：%s\n" % msg)

    # ---------------------------------------------------------------- [2]
    sel = select_report_species(result)
    rows = time_row_indices(result)
    w("\n[2] 反应产物分布随时间的变化（摩尔分数）\n" + SUB + "\n")
    w("  说明：完整时间序列（全部物种）见配套 CSV；此处抽取 %d / %d 个采样点，\n"
      % (len(rows), result.n_samples))
    w("        物种按峰值摩尔分数挑选，共 %d 个。\n\n" % len(sel))
    w("  %-14s %10s" % ("时间 t/s", "T/K"))
    for i in sel:
        w(" %12s" % result.species_names[i][:11])
    w("\n")
    w("  " + "-" * (26 + 13 * len(sel)) + "\n")
    for k in rows:
        w("  %-14.6e %10.2f" % (result.t[k], result.T[k]))
        for i in sel:
            w(" %12.5e" % result.X[k, i])
        w("\n")

    # ---------------------------------------------------------------- [3]
    w("\n[3] 最终产物分布（全部 %d 个物种，按摩尔分数终值排序）\n" % len(result.species_names)
      + SUB + "\n")
    widths = [12, 14, 14, 14, 18, 18]
    rights = [False, True, True, True, True, True]
    w(row(["物种", "初始 X", "最终 X", "变化 ΔX", "初始 c/(mol/m^3)", "最终 c/(mol/m^3)"],
          widths, rights) + "\n")
    order = np.argsort(-result.Xf)
    shown = 0
    for i in order:
        if result.Xf[i] <= 0 and result.X0[i] <= 0:
            continue
        w(row([result.species_names[i], "%.6e" % result.X0[i], "%.6e" % result.Xf[i],
               "%+.6e" % (result.Xf[i] - result.X0[i]),
               "%.6e" % result.c0_mol_m3[i], "%.6e" % result.cf_mol_m3[i]],
              widths, rights) + "\n")
        shown += 1
    w("  共 %d 个物种有非零含量（其余物种全程为 0，未列出）。\n" % shown)

    # 变化最显著的物种
    delta = result.Xf - result.X0
    big = np.argsort(-np.abs(delta))[:10]
    w("\n  变化量最大的 10 个物种：\n")
    widths = [12, 14, 14, 12]
    rights = [False, True, True, False]
    w(row(["物种", "ΔX", "相对初始", "生成/消耗"], widths, rights) + "\n")
    for i in big:
        if abs(delta[i]) <= 0:
            continue
        rel = "—" if abs(result.X0[i]) < 1e-30 else "%+.3e" % (delta[i] / result.X0[i])
        w(row([result.species_names[i], "%+.6e" % delta[i], rel,
               "生成" if delta[i] > 0 else "消耗"], widths, rights) + "\n")

    # ---------------------------------------------------------------- [4]
    w("\n[4] 温度与压力历程\n" + SUB + "\n")
    k_act = result.active_index()
    w("  温度：初始 %.4f K → 终点 %.4f K；最高 %.4f K；最低 %.4f K\n"
      % (result.T0, result.Tf, result.T.max(), result.T.min()))
    w("  压力：初始 %.6f atm → 终点 %.6f atm；最高 %.6f atm；最低 %.6f atm\n"
      % (result.P[0] / ATM, result.P[-1] / ATM, result.P.max() / ATM, result.P.min() / ATM))
    w("  体积：初始 %.6e m^3 → 终点 %.6e m^3\n" % (result.volume[0], result.volume[-1]))
    w("  变化最剧烈的时刻：t = %.6g s（T = %.4f K, P = %.6f atm）\n"
      % (result.t[k_act], result.T[k_act], result.P[k_act] / ATM))
    factor, unit = time_scale(float(result.t[-1]))
    widths = [14, 12, 12, 16]
    rights = [True, True, True, True]
    w("\n" + row(["时间/%s" % unit, "T/K", "P/atm", "dX/dt /(1/s)"], widths, rights) + "\n")
    for k in rows:
        w(row(["%.6e" % (result.t[k] * factor), "%.4f" % result.T[k],
               "%.6f" % (result.P[k] / ATM), "%.4e" % result.activity[k]],
              widths, rights) + "\n")

    # ---------------------------------------------------------------- [5]
    w("\n[5] 主要反应（按净反应进度率排序）\n" + SUB + "\n")
    w("  单位：kmol/(m^3·s)。净速率为正表示该反应整体向生成物方向进行，为负表示逆向进行。\n")
    w("  说明：净反应进度率是时间积分方程中真正起作用的量，因此用它衡量“此刻哪些反应\n")
    w("        在推动体系变化”。若某一侧反应物初始为 0，该反应会以纯逆向的形式出现在\n")
    w("        表中（正向速率为 0、逆向速率不为 0），这是正确结果。\n")
    for label in result.reactions:
        rows_r = result.reactions[label]
        if not rows_r:
            continue
        total = sum(abs(r["net"]) for r in rows_r)
        w("\n  —— %s ——\n" % label)
        widths = [6, 42, 16, 13, 13, 13]
        rights = [True, False, False, True, True, True]
        w(row(["序号", "反应", "类型", "净速率", "正向", "逆向"], widths, rights) + "\n")
        for r in rows_r:
            w(row([str(r["index"]), str(r["equation"])[:41], str(r.get("type_short", r["type"]))[:15],
                   "%.5e" % r["net"], "%.5e" % r["forward"], "%.5e" % r["reverse"]],
                  widths, rights) + "\n")
        w("  （以上 %d 个反应的 |净速率| 之和为 %.5e）\n" % (len(rows_r), total))

    # ---------------------------------------------------------------- [6]
    w("\n[6] 与热力学平衡的对照\n" + SUB + "\n")
    eq = result.equilibrium or {}
    if "error" in eq:
        w("  平衡参考计算失败：%s\n" % eq["error"])
    elif not eq:
        w("  未计算平衡参考。\n")
    else:
        w("  平衡求解模式      : equilibrate(\"%s\")  —— 与时间积分相互独立的代码路径\n"
          % eq["mode"])
        w("  平衡温度          : %.4f K   （本计算终点 %.4f K，差 %+.4f K）\n"
          % (eq["T"], result.Tf, result.Tf - eq["T"]))
        w("  平衡压力          : %.6f atm （本计算终点 %.6f atm）\n"
          % (eq["P"] / ATM, result.P[-1] / ATM))
        dX = np.abs(np.asarray(eq["X"]) - result.Xf)
        top = int(np.argmax(dX))
        w("  组成最大偏差      : %.4e（物种 %s：本计算 %.6e vs 平衡 %.6e）\n"
          % (dX.max(), result.species_names[top], result.Xf[top], eq["X"][top]))
        w("  组成偏差 > 1e-4 的物种数：%d\n" % int((dX > 1e-4).sum()))
        if dX.max() > 1e-3:
            w("  注意：终点与平衡仍有可分辨差距，可能是积分时间不足；\n"
              "        可延长积分终点（或使用“自动积分至平衡”）。\n")

    # ---------------------------------------------------------------- [7]
    w("\n[7] 计算统计与守恒诊断\n" + SUB + "\n")
    s = result.stats
    w("  采样点数            : %d（含 t=0）\n" % s.get("n_samples", result.n_samples))
    w("  积分终点            : %.6e s%s\n"
      % (s.get("t_end", result.duration), "（自动）" if s.get("t_end_auto") else ""))
    w("  墙钟耗时            : %.3f s\n" % s.get("wall_time", float("nan")))
    for key, label in (("solver_steps", "求解器步数"),
                       ("solver_rhs_evals", "右端函数求值次数"),
                       ("solver_jac_evals", "Jacobian 求值次数"),
                       ("solver_err_test_fails", "误差检验失败次数")):
        if key in s:
            w("  %-20s: %s\n" % (label, s[key]))
    cons = s.get("conservation", {})
    if cons:
        w("\n  守恒诊断（全部采样点上的最大相对漂移）：\n")
        w("     元素组成            : %.3e\n" % cons.get("max_abs_atom_drift", float("nan")))
        w("     密度 ρ              : %.3e\n" % cons.get("max_rel_density_drift", float("nan")))
        w("     %-18s: %.3e\n" % (str(cons.get("energy_quantity", "守恒量")),
                                 cons.get("max_rel_energy_drift", float("nan"))))
        if cfg.kind == "const_pressure":
            w("     压力 P（定压）      : %.3e\n" % cons.get("const_pressure_P_drift", 0.0))
        if cfg.energy == "off":
            w("     温度 T（等温）      : %.3e\n" % cons.get("isothermal_T_drift", 0.0))
    w("\n" + LINE + "\n")
    w("报告结束。\n")
    return out.getvalue()


def _is_conc_mode(result: KineticsResult) -> bool:
    return result.stats.get("state_mode", "conc") == "conc"


def _mass_fraction(result: KineticsResult, i: int) -> float:
    """由摩尔分数与摩尔质量换算质量分数（用于报告列）。"""
    mw = result.mw_species
    if mw is None or mw.size == 0:
        return float("nan")
    tot = float(np.dot(result.X0, mw))
    return float(result.X0[i] * mw[i] / tot) if tot > 0 else float("nan")


# --------------------------------------------------------------------------
# 保存
# --------------------------------------------------------------------------
def save_text_report(result: KineticsResult, path: str) -> str:
    text = build_text_report(result)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def save_csv(result: KineticsResult, path: str) -> str:
    """写出三张表：摩尔分数序列、浓度序列、反应速率快照。"""
    names = result.species_names
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("# Cantera 反应动力学计算数据文件\n")
        fh.write("# 机理文件：%s\n" % result.mech_path)
        fh.write("# 反应器：%s；能量模式：%s\n"
                 % (result.config.kind_label(), result.config.energy_label()))
        fh.write("# 初始温度：%.6g K；初始压力：%.6g atm\n"
                 % (result.T0, result.P[0] / ATM))
        fh.write("# 采样点数：%d（含 t=0）\n" % result.n_samples)

        fh.write("\n# 表 1：各物种摩尔分数随时间的变化\n")
        fh.write("time_s,T_K,P_atm," + ",".join(names) + "\n")
        for k in range(result.n_samples):
            fh.write("%.10e,%.8e,%.8e," % (result.t[k], result.T[k], result.P[k] / ATM))
            fh.write(",".join("%.10e" % v for v in result.X[k]))
            fh.write("\n")

        fh.write("\n# 表 2：各物种浓度随时间的变化（单位 mol/m^3）\n")
        fh.write("time_s,T_K,P_atm," + ",".join(names) + "\n")
        for k in range(result.n_samples):
            fh.write("%.10e,%.8e,%.8e," % (result.t[k], result.T[k], result.P[k] / ATM))
            fh.write(",".join("%.10e" % v for v in result.c_mol_m3[k]))
            fh.write("\n")

        fh.write("\n# 表 3：关键反应速率快照（净/正向/逆向，单位 kmol/(m^3·s)）\n")
        fh.write("state,reaction_index,equation,reaction_type,net_rate,forward_rate,reverse_rate\n")
        for label, rows_r in result.reactions.items():
            for r in rows_r:
                eq = str(r["equation"]).replace(",", ";")
                fh.write("%s,%d,%s,%s,%.10e,%.10e,%.10e\n"
                         % (label, r["index"], eq, r["type"],
                            r["net"], r["forward"], r["reverse"]))
    return path


# --------------------------------------------------------------------------
# 绘图
# --------------------------------------------------------------------------
def make_figure(result: KineticsResult,
                species: Optional[Sequence[int]] = None,
                quantity: str = "X",
                x_log: bool = True,
                y_log: bool = False,
                show_temperature: bool = False,
                max_species: int = 12,
                figure=None):
    """绘制「反应产物分布随时间的变化」曲线。

    ``quantity``：``X`` 摩尔分数 / ``c`` 浓度 mol/m^3 / ``cL`` 浓度 mol/L。
    ``y_log``：纵轴取对数，便于同时看清大量与痕量产物。
    ``show_temperature``：在右侧坐标轴叠加温度曲线（绝热工况很有用）。
    """
    from matplotlib.figure import Figure

    if species is None:
        species = select_report_species(result, max_species=max_species)
    species = [int(i) for i in species]

    if figure is None:
        fig = Figure(figsize=(8.2, 4.6), dpi=100)
    else:
        fig = figure
        fig.clear()
    ax = fig.add_subplot(111)

    if x_log:
        mask = result.t > 0
    else:
        mask = np.ones(result.n_samples, dtype=bool)
    t = result.t[mask]
    if t.size == 0:
        mask = np.ones(result.n_samples, dtype=bool)
        t = result.t[mask]

    if quantity == "c":
        data = result.c_mol_m3
        ylabel = "浓度 / (mol·m$^{-3}$)"
    elif quantity == "cL":
        data = result.c_mol_m3 / 1000.0
        ylabel = "浓度 / (mol·L$^{-1}$)"
    else:
        data = result.X
        ylabel = "摩尔分数"

    for i in species:
        y = data[mask, i]
        if y_log:
            y = np.where(y > 0, y, np.nan)      # 对数轴下 0 无法表示
        ax.plot(t, y, lw=1.6, label=result.species_names[i])

    factor, tunit = time_scale(float(result.t[-1]))
    ax.set_xlabel("时间 / %s" % tunit)
    ax.set_ylabel(ylabel)
    if x_log:
        ax.set_xscale("log")
    if y_log:
        ax.set_yscale("log")
    ax.set_xlim(t[0] * factor, t[-1] * factor if t.size > 1 else None)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    title = ("反应产物分布随时间的变化（%s，初始 %.4g K / %.4g atm）"
             % (result.config.kind_label().split("（")[0],
                result.T0, result.P[0] / ATM))

    lines, labels = ax.get_legend_handles_labels()
    if show_temperature:
        ax2 = ax.twinx()
        ax2.plot(result.t[mask] * factor, result.T[mask], lw=1.6, ls="--",
                 color="0.25", label="温度")
        ax2.set_ylabel("温度 / K")
        l2, lab2 = ax2.get_legend_handles_labels()
        lines += l2
        labels += lab2

    # 图例统一放在坐标区上方（避免压在曲线或右轴温度曲线上），并据其行数预留空间
    nleg = len(labels)
    head_in = 0.36
    title_pad = 6.0
    if nleg:
        ncol = 2 if nleg <= 4 else (3 if nleg <= 8 else 4)
        rows = -(-nleg // ncol)
        leg_pt = 13.5 * rows + 6.0
        ax.legend(lines, labels, fontsize=8, ncol=ncol, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.6,
                  columnspacing=1.4, borderaxespad=0.0)
        title_pad = leg_pt + 6.0
        head_in = (leg_pt + 30.0) / 72.0
    ax.set_title(title, fontsize=10, pad=title_pad)

    fig_h = max(float(fig.get_size_inches()[1]), 1.0)
    fig.subplots_adjust(left=0.10, right=0.97 if not show_temperature else 0.86,
                        top=max(0.55, 1.0 - head_in / fig_h), bottom=0.13)
    return fig


def save_plot(result: KineticsResult, path: str, **kw) -> str:
    fig = make_figure(result, **kw)
    fig.savefig(path, dpi=140)
    return path
