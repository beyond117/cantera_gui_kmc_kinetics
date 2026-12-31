# -*- coding: utf-8 -*-
"""
kmc.report
==========

把 :class:`kmc.engine.KMCResult` 格式化为可读的文本报告 / CSV 文件。

文本报告包含 4 个部分：
    [1] 初始组成
    [2] 各物种分子数随时间变化（时间序列表）
    [3] 最终产物分布
    [4] 反应事件统计（各基元通道被抽中的次数）
"""

from __future__ import annotations

import datetime as _dt
import os
from typing import List, Optional, Sequence

import numpy as np

from .engine import KMCResult

_TITLE_W = 96


def _rule(char: str = "-") -> str:
    return char * _TITLE_W


def _banner(title: str) -> str:
    return "\n".join([_rule("="), title.center(_TITLE_W), _rule("=")])


def _atm(P: float) -> float:
    return P / 101325.0


def _fmt_counts(n: float) -> str:
    return "%d" % int(round(float(n)))


# --------------------------------------------------------------------------
# 时间序列的可视物种筛选
# --------------------------------------------------------------------------
def select_report_species(result: KMCResult,
                          max_species: int = 40,
                          min_fraction: float = 0.0) -> np.ndarray:
    """挑选进入时间序列表的物种下标。

    规则：先保留整段模拟中出现过的物种；再按“最大摩尔分数”降序截断到
    ``max_species`` 个；初始物种始终保留。
    """
    counts = result.counts
    ever = counts.max(axis=0) > 0

    frac = result.mole_fractions
    peak = frac.max(axis=0)
    keep = np.nonzero(ever & (peak >= min_fraction))[0]
    keep = keep[np.argsort(-peak[keep])]

    initial = np.nonzero(result.initial_counts() > 0)[0]
    chosen = list(keep[:max_species])
    for i in initial:
        if i not in chosen:
            chosen.append(int(i))
    chosen.sort(key=lambda i: -peak[i])
    return np.asarray(chosen, dtype=np.intp)


# --------------------------------------------------------------------------
# 文本报告
# --------------------------------------------------------------------------
def build_text_report(result: KMCResult,
                      max_species: int = 40,
                      max_flux_rows: int = 200,
                      max_time_rows: Optional[int] = None,
                      digits: int = 6) -> str:
    """生成完整的文本报告字符串。

    Parameters
    ----------
    max_species : int
        时间序列表最多列出多少个物种（初始物种始终保留）。
    max_flux_rows : int
        反应事件统计最多列出多少条。
    max_time_rows : int or None
        时间序列表最多输出多少行；None 表示全部输出（写文件时使用）。
    """
    cfg = result.config
    ms = result.mechanism_summary
    names = result.species_names
    lines: List[str] = []

    # ---------------- Header ----------------
    lines.append(_banner("Kinetic Monte Carlo (kMC) Simulation Results"))
    lines.append("Generated at         : %s" % _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("Mechanism file       : %s" % ms["path"])
    lines.append("Species in mechanism : %d" % ms["n_species"])
    lines.append("Reactions in mechanism: %d" % ms["n_reactions"])
    lines.append("Irreversible channels: %d  (forward %d, reverse %d)"
                 % (ms["n_channels"], ms["n_forward"], ms["n_reverse"]))
    lines.append("   three-body channels: %d  (three-body-Arrhenius, [M] factor required)"
                 % ms.get("n_three_body_m", ms["n_third_body"]))
    lines.append("   falloff channels   : %d" % ms["n_falloff"])
    lines.append("Temperature T       : %.4f K" % cfg.T)
    lines.append("Pressure P          : %.6g Pa  (%.6f atm)" % (cfg.P, _atm(cfg.P)))
    lines.append("                      [constant-volume, isothermal ensemble: P only sets the cell volume]")
    lines.append("Cell volume V       : %.6e m^3" % result.volume)
    lines.append("Total concentration [M]_tot: %.6e mol/m^3" % (cfg.total_molecules / result.nav))
    lines.append("Initial molecules N0: %d" % cfg.total_molecules)
    lines.append("Random seed         : %s" % ("(random)" if cfg.seed is None else cfg.seed))
    lines.append("Rate refresh interval: %d events/step" % cfg.refresh_interval)
    lines.append("")
    lines.append(_rule())
    lines.append("Simulation statistics")
    lines.append(_rule())
    lines.append("Events sampled      : %d" % result.n_events)
    lines.append("Simulation time t_end: %.6e s" % result.final_time)
    lines.append("Wall-clock time     : %.3f s   (%.0f events/s)"
                 % (result.wall_time, result.n_events / max(result.wall_time, 1e-9)))
    lines.append("Stop reason         : %s" % result.stop_reason)
    if result.warnings:
        lines.append("Checks              : %d warning(s)" % len(result.warnings))
        for w in result.warnings[:20]:
            lines.append("                      ! %s" % w)
    else:
        lines.append("Checks              : element conservation and non-negative counts passed")
    if result.element_names and result.element_atoms is not None:
        lines.append("Initial atoms       : " + "  ".join(
            "%s=%d" % (e, int(round(a)))
            for e, a in zip(result.element_names, result.element_atoms)
        ))

    # ---------------- [1] Initial composition ----------------
    n0 = result.initial_counts()
    lines.append("")
    lines.append(_rule())
    lines.append("[1] Initial composition")
    lines.append(_rule())
    lines.append("%-14s %14s %16s" % ("Species", "Molecules", "Mole fraction"))
    for i in [i for i in np.argsort(-n0) if n0[i] > 0]:
        lines.append("%-14s %14s %16.8f" % (names[i], _fmt_counts(n0[i]),
                                            n0[i] / max(1.0, n0.sum())))
    lines.append("%-14s %14s %16.8f" % ("Total", _fmt_counts(n0.sum()), 1.0))

    # ---------------- [2] Time series ----------------
    sel = select_report_species(result, max_species=max_species)
    times = result.times
    counts = result.counts
    lines.append("")
    lines.append(_rule())
    lines.append("[2] Species molecule counts vs time")
    lines.append(_rule())
    lines.append("Sampling points     : %d" % len(times))
    lines.append("Species listed      : %d  (%d in mechanism; only species appearing in the run)"
                 % (len(sel), len(names)))
    lines.append("Column order        : " + "  ".join(names[i] for i in sel))
    lines.append("")
    header = "%18s" % "t(s)" + "".join("%12s" % names[i] for i in sel)
    lines.append(header)
    n_rows = len(times)
    if max_time_rows is not None and n_rows > max_time_rows:
        stride = int(np.ceil(n_rows / float(max_time_rows)))
        rows_iter = list(range(0, n_rows, stride))
        if rows_iter[-1] != n_rows - 1:
            rows_iter.append(n_rows - 1)
        lines.append("(Preview mode: %d rows total, showing 1 in every %d; save the file for the full data)"
                     % (n_rows, stride))
    else:
        rows_iter = range(n_rows)
    for k in rows_iter:
        row = "%18.8e" % times[k]
        row += "".join("%12s" % _fmt_counts(counts[k, i]) for i in sel)
        lines.append(row)

    # ---------------- [3] Final product distribution ----------------
    nf = result.final_counts()
    tot = float(nf.sum())
    lines.append("")
    lines.append(_rule())
    lines.append("[3] Final product distribution   ( t = %.6e s )" % result.final_time)
    lines.append(_rule())
    lines.append("%-14s %14s %16s %14s" % ("Species", "Molecules", "Mole fraction", "Initial molecules"))
    order = [i for i in np.argsort(-nf) if nf[i] > 0]
    for i in order:
        lines.append("%-14s %14s %16.8f %14s"
                     % (names[i], _fmt_counts(nf[i]), nf[i] / max(1.0, tot), _fmt_counts(n0[i])))
    lines.append("%-14s %14s %16.8f %14s"
                 % ("Total", _fmt_counts(tot), 1.0, _fmt_counts(n0.sum())))

    # ---------------- [4] Event statistics ----------------
    rows = result.reaction_summary()
    lines.append("")
    lines.append(_rule())
    lines.append("[4] Reaction event statistics (times each elementary channel was sampled)")
    lines.append(_rule())
    lines.append("Channels with events : %d / %d" % (len(rows), result.n_channels))
    lines.append("Total events         : %d" % result.n_events)
    if len(rows) > max_flux_rows:
        lines.append("(Showing only the top %d; export the CSV for the full data)" % max_flux_rows)
    lines.append("")
    lines.append("%6s %12s %11s %8s  %s" % ("Rank", "Events", "Share", "Dir.", "Reaction"))
    for rank, r in enumerate(rows[:max_flux_rows], 1):
        lines.append("%6d %12d %10.4f%% %8s  %s"
                     % (rank, r["count"], r["fraction"] * 100.0, r["direction"], r["equation"]))

    lines.append("")
    lines.append(_banner("-- End of file --"))
    lines.append("")
    return "\n".join(lines)


def save_text_report(result: KMCResult, path: str, **kwargs) -> str:
    """把文本报告写入文件，返回绝对路径。"""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_text_report(result, **kwargs))
    return path


# --------------------------------------------------------------------------
# CSV 报告
# --------------------------------------------------------------------------
def save_csv(result: KMCResult, path: str) -> str:
    """导出两部分 CSV：时间序列 + 反应通量（写在同一文件中，用空行分隔）。"""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # CSV 必须导出**全部**物种（文本报告才做精简），否则列数与表头不符。
    sel = list(range(len(result.species_names)))
    with open(path, "w", encoding="utf-8-sig", newline="\n") as fh:
        fh.write("# Kinetic Monte Carlo results\n")
        fh.write("# Mechanism,%s\n" % result.mechanism_summary["path"])
        fh.write("# Temperature/K,%.6f\n" % result.config.T)
        fh.write("# Pressure/Pa,%.6g\n" % result.config.P)
        fh.write("# Initial molecules,%d\n" % result.config.total_molecules)
        fh.write("# Cell volume/m^3,%.8e\n" % result.volume)
        fh.write("# Events,%d\n" % result.n_events)
        fh.write("# Simulation time/s,%.8e\n" % result.final_time)
        fh.write("# Random seed,%s\n" % result.config.seed)
        fh.write("#\n")
        fh.write("# [Table 1] Species molecule counts vs time\n")
        fh.write("time_s" + "".join(",%s" % result.species_names[i] for i in sel) + "\n")
        for k in range(len(result.times)):
            fh.write("%.10e" % result.times[k])
            fh.write("".join(",%d" % int(round(result.counts[k, i])) for i in sel))
            fh.write("\n")
        fh.write("\n# [Table 2] Channel event statistics\n")
        fh.write("rank,events,fraction,direction,reaction_index,equation\n")
        for rank, r in enumerate(result.reaction_summary(), 1):
            eq = r["equation"].replace(",", " ")
            fh.write("%d,%d,%.8f,%s,%d,%s\n"
                     % (rank, r["count"], r["fraction"], r["direction"],
                        r["reaction_index"], eq))
    return path
