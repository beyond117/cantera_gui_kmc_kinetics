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
    w("Cantera Reaction Kinetics Report".center(80) + "\n")
    w(LINE + "\n")

    # ---------------------------------------------------------------- [0]
    w("\n[0] Conditions\n" + SUB + "\n")
    w("  Mechanism file     : %s\n" % result.mech_path)
    w("  Mechanism size     : %d species / %d reactions\n"
      % (len(result.species_names), result.n_reactions))
    w("  Reactor type       : %s\n" % cfg.kind_label())
    w("  Energy mode       : %s\n" % cfg.energy_label())
    w("  Input mode         : %s\n"
      % ("Temperature + concentration" if st and _is_conc_mode(result) else "Temperature + P + mole fraction"))
    w("  Temperature T     : %.6g K\n" % result.T0)
    w("  Pressure P        : %.6g atm  (%.6g Pa)\n"
      % (st.P_used / ATM if st else result.P[0] / ATM, st.P_used if st else result.P[0]))
    if st is not None and _is_conc_mode(result):
        unit = result.stats.get("conc_unit", "")
        w("  Concentration unit: %s\n" % unit)
        w("  Total Σc           : %.6g mol/m^3  (%.6g kmol/m^3)\n"
          % (st.c_tot_mol_m3, st.c_tot_mol_m3 / KMOL_PER_MOL))
        w("  Pressure back-calc.: %.6g atm\n" % (st.P_calc / ATM))
    w("  End point t_end   : %.6g s %s\n"
      % (result.stats.get("t_end", result.duration),
         "(integrated to equilibrium automatically)" if result.stats.get("t_end_auto") else ""))
    w("  Sampling grid    : %s spacing, %d samples (plus the t=0 row)\n"
      % ("Log" if cfg.grid == "log" else "Linear", result.stats.get("n_grid", result.n_samples)))
    w("  Integration tol.  : rtol=%.3g, atol=%.3g\n" % (cfg.rtol, cfg.atol))
    if result.notices:
        w("  Notes             :\n")
        for msg in result.notices:
            w("      - %s\n" % msg)

    # ---------------------------------------------------------------- [1]
    w("\n[1] Initial composition\n" + SUB + "\n")
    widths = [12, 14, 14, 18, 14, 12]
    rights = [False, True, True, True, True, True]
    w(row(["Species", "Mole frac.", "Mass frac.", "c/(mol/m^3)", "c/(mol/L)", "P/atm"],
          widths, rights) + "\n")
    for i in np.nonzero(result.X0 > 0)[0]:
        w(row([result.species_names[i], "%.6e" % result.X0[i],
               "%.6e" % _mass_fraction(result, i), "%.6e" % result.c0_mol_m3[i],
               "%.6e" % (result.c0_mol_m3[i] / 1000.0),
               "%.6e" % (result.X0[i] * (st.P_used if st else result.P[0]) / ATM)],
              widths, rights) + "\n")
    w(row(["Total", "%.6e" % float(result.X0.sum()), "", "", "", ""],
          widths, rights) + "\n")
    if st is not None:
        w("\n  State check:\n")
        w("     Sum of mole fractions  = %.12f\n" % float(result.X0.sum()))
        w("     Sum of Σc              = %.6e mol/m^3\n" % float(result.c0_mol_m3.sum()))
        w("     Ideal-gas Σc·R·T       = %.6e Pa  (target P %.6e Pa)\n"
          % (float(result.c0_mol_m3.sum()) * R_GAS * result.T0,
             st.P_used))
        w("     Density ρ              = %.6e kg/m^3\n" % result.rho[0])
        w("     Mean molar mass        = %.6f kg/kmol\n" % result.mean_mw[0])
        w("     Cell volume V          = %.6e m^3\n" % result.volume[0])
        for msg in st.notices:
            w("     Note: %s\n" % msg)

    # ---------------------------------------------------------------- [2]
    sel = select_report_species(result)
    rows = time_row_indices(result)
    w("\n[2] Species mole fractions vs time\n" + SUB + "\n")
    w("  Note: the full time series (all species) is in the accompanying CSV; here %d / %d samples are shown,\n"
      % (len(rows), result.n_samples))
    w("        species are selected by peak mole fraction (%d in total).\n\n" % len(sel))
    w("  %-14s %10s" % ("t/s", "T/K"))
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
    w("\n[3] Final product distribution (all %d species, sorted by final mole fraction)\n" % len(result.species_names)
      + SUB + "\n")
    widths = [12, 14, 14, 14, 18, 18]
    rights = [False, True, True, True, True, True]
    w(row(["Species", "Initial X", "Final X", "ΔX", "Initial c/(mol/m^3)", "Final c/(mol/m^3)"],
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
    w("  %d species have non-zero content (the rest are zero throughout and are omitted).\n" % shown)

    # 变化最显著的物种
    delta = result.Xf - result.X0
    big = np.argsort(-np.abs(delta))[:10]
    w("\n  10 species with the largest change:\n")
    widths = [12, 14, 14, 12]
    rights = [False, True, True, False]
    w(row(["Species", "ΔX", "Rel. initial", "Formed/Consumed"], widths, rights) + "\n")
    for i in big:
        if abs(delta[i]) <= 0:
            continue
        rel = "—" if abs(result.X0[i]) < 1e-30 else "%+.3e" % (delta[i] / result.X0[i])
        w(row([result.species_names[i], "%+.6e" % delta[i], rel,
               "Formed" if delta[i] > 0 else "Consumed"], widths, rights) + "\n")

    # ---------------------------------------------------------------- [4]
    w("\n[4] Temperature and pressure history\n" + SUB + "\n")
    k_act = result.active_index()
    w("  Temperature: initial %.4f K → final %.4f K; max %.4f K; min %.4f K\n"
      % (result.T0, result.Tf, result.T.max(), result.T.min()))
    w("  Pressure: initial %.6f atm → final %.6f atm; max %.6f atm; min %.6f atm\n"
      % (result.P[0] / ATM, result.P[-1] / ATM, result.P.max() / ATM, result.P.min() / ATM))
    w("  Volume: initial %.6e m^3 → final %.6e m^3\n" % (result.volume[0], result.volume[-1]))
    w("  Most active instant: t = %.6g s (T = %.4f K, P = %.6f atm)\n"
      % (result.t[k_act], result.T[k_act], result.P[k_act] / ATM))
    factor, unit = time_scale(float(result.t[-1]))
    widths = [14, 12, 12, 16]
    rights = [True, True, True, True]
    w("\n" + row(["time/%s" % unit, "T/K", "P/atm", "dX/dt /(1/s)"], widths, rights) + "\n")
    for k in rows:
        w(row(["%.6e" % (result.t[k] * factor), "%.4f" % result.T[k],
               "%.6f" % (result.P[k] / ATM), "%.4e" % result.activity[k]],
              widths, rights) + "\n")

    # ---------------------------------------------------------------- [5]
    w("\n[5] Main reactions (sorted by net rate of progress)\n" + SUB + "\n")
    w("  Unit: kmol/(m^3·s). A positive net rate means the reaction proceeds overall toward products; a negative value means reverse.\n")
    w("  Note: the net rate of progress is the quantity that actually enters the time integration, so it is used to judge which reactions\n")
    w("        drive the system here. If one side starts at 0, the reaction appears as a pure reverse step\n")
    w("        (forward rate 0, reverse rate non-zero); this is the correct result.\n")
    for label in result.reactions:
        rows_r = result.reactions[label]
        if not rows_r:
            continue
        total = sum(abs(r["net"]) for r in rows_r)
        w("\n  —— %s ——\n" % label)
        widths = [6, 42, 16, 13, 13, 13]
        rights = [True, False, False, True, True, True]
        w(row(["No.", "Reaction", "Type", "Net", "Forward", "Reverse"], widths, rights) + "\n")
        for r in rows_r:
            w(row([str(r["index"]), str(r["equation"])[:41], str(r.get("type_short", r["type"]))[:15],
                   "%.5e" % r["net"], "%.5e" % r["forward"], "%.5e" % r["reverse"]],
                  widths, rights) + "\n")
        w("  (Sum of |net rate| over these %d reactions: %.5e)\n" % (len(rows_r), total))

    # ---------------------------------------------------------------- [6]
    w("\n[6] Comparison with thermodynamic equilibrium\n" + SUB + "\n")
    eq = result.equilibrium or {}
    if "error" in eq:
        w("  Equilibrium reference failed: %s\n" % eq["error"])
    elif not eq:
        w("  No equilibrium reference computed.\n")
    else:
        w("  Equilibrium mode  : equilibrate(\"%s\")  —— code path independent of the time integration\n"
          % eq["mode"])
        w("  Equilibrium T     : %.4f K   (final T %.4f K, diff %+.4f K)\n"
          % (eq["T"], result.Tf, result.Tf - eq["T"]))
        w("  Equilibrium P     : %.6f atm (final P %.6f atm)\n"
          % (eq["P"] / ATM, result.P[-1] / ATM))
        dX = np.abs(np.asarray(eq["X"]) - result.Xf)
        top = int(np.argmax(dX))
        w("  Max composition Δ : %.4e (species %s: run %.6e vs equilibrium %.6e)\n"
          % (dX.max(), result.species_names[top], result.Xf[top], eq["X"][top]))
        w("  Species with ΔX > 1e-4: %d\n" % int((dX > 1e-4).sum()))
        if dX.max() > 1e-3:
            w("  Note: a resolvable gap to equilibrium remains, possibly due to insufficient integration time;\n"
              "        extend the end time (or use automatic integration to equilibrium).\n")

    # ---------------------------------------------------------------- [7]
    w("\n[7] Run statistics and conservation diagnostics\n" + SUB + "\n")
    s = result.stats
    w("  Samples            : %d (including t=0)\n" % s.get("n_samples", result.n_samples))
    w("  End point          : %.6e s %s\n"
      % (s.get("t_end", result.duration), "(auto)" if s.get("t_end_auto") else ""))
    w("  Wall-clock time    : %.3f s\n" % s.get("wall_time", float("nan")))
    for key, label in (("solver_steps", "Solver steps"),
                       ("solver_rhs_evals", "RHS evaluations"),
                       ("solver_jac_evals", "Jacobian evaluations"),
                       ("solver_err_test_fails", "Error-test failures")):
        if key in s:
            w("  %-20s: %s\n" % (label, s[key]))
    cons = s.get("conservation", {})
    if cons:
        w("\n  Conservation diagnostics (max relative drift over all samples):\n")
        w("     Element composition: %.3e\n" % cons.get("max_abs_atom_drift", float("nan")))
        w("     Density ρ          : %.3e\n" % cons.get("max_rel_density_drift", float("nan")))
        w("     %-18s: %.3e\n" % (str(cons.get("energy_quantity", "conserved quantity")),
                                 cons.get("max_rel_energy_drift", float("nan"))))
        if cfg.kind == "const_pressure":
            w("     Pressure P (const. P): %.3e\n" % cons.get("const_pressure_P_drift", 0.0))
        if cfg.energy == "off":
            w("     Temperature T (isothermal): %.3e\n" % cons.get("isothermal_T_drift", 0.0))
    w("\n" + LINE + "\n")
    w("End of report.\n")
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
        fh.write("# Cantera reaction kinetics data file\n")
        fh.write("# Mechanism: %s\n" % result.mech_path)
        fh.write("# Reactor: %s; energy mode: %s\n"
                 % (result.config.kind_label(), result.config.energy_label()))
        fh.write("# Initial T: %.6g K; initial P: %.6g atm\n"
                 % (result.T0, result.P[0] / ATM))
        fh.write("# Samples: %d (including t=0)\n" % result.n_samples)

        fh.write("\n# [Table 1] Species mole fractions vs time\n")
        fh.write("time_s,T_K,P_atm," + ",".join(names) + "\n")
        for k in range(result.n_samples):
            fh.write("%.10e,%.8e,%.8e," % (result.t[k], result.T[k], result.P[k] / ATM))
            fh.write(",".join("%.10e" % v for v in result.X[k]))
            fh.write("\n")

        fh.write("\n# [Table 2] Species concentrations vs time (mol/m^3)\n")
        fh.write("time_s,T_K,P_atm," + ",".join(names) + "\n")
        for k in range(result.n_samples):
            fh.write("%.10e,%.8e,%.8e," % (result.t[k], result.T[k], result.P[k] / ATM))
            fh.write(",".join("%.10e" % v for v in result.c_mol_m3[k]))
            fh.write("\n")

        fh.write("\n# [Table 3] Key reaction-rate snapshot (net/forward/reverse, kmol/(m^3·s))\n")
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
        ylabel = "c / (mol·m$^{-3}$)"
    elif quantity == "cL":
        data = result.c_mol_m3 / 1000.0
        ylabel = "c / (mol·L$^{-1}$)"
    else:
        data = result.X
        ylabel = "Mole fraction"

    for i in species:
        y = data[mask, i]
        if y_log:
            y = np.where(y > 0, y, np.nan)      # 对数轴下 0 无法表示
        ax.plot(t, y, lw=1.6, label=result.species_names[i])

    factor, tunit = time_scale(float(result.t[-1]))
    ax.set_xlabel("time / %s" % tunit)
    ax.set_ylabel(ylabel)
    if x_log:
        ax.set_xscale("log")
    if y_log:
        ax.set_yscale("log")
    ax.set_xlim(t[0] * factor, t[-1] * factor if t.size > 1 else None)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    title = ("Species mole fractions vs time (%s, initial %.4g K / %.4g atm)"
             % (result.config.kind_label().split("(")[0],
                result.T0, result.P[0] / ATM))

    lines, labels = ax.get_legend_handles_labels()
    if show_temperature:
        ax2 = ax.twinx()
        ax2.plot(result.t[mask] * factor, result.T[mask], lw=1.6, ls="--",
                 color="0.25", label="Temperature")
        ax2.set_ylabel("T / K")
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
