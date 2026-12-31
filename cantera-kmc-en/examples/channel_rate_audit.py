#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-KMC 逐通道速率对拍
=========================

把本软件的**倾向函数**（单位：事件/秒）与 Cantera 的
``forward_rates_of_progress`` / ``reverse_rates_of_progress``（单位：kmol/m³/s）
逐通道比较，覆盖机理中的**全部不可逆反应通道**与**各种反应类型**。

这是比 ``selfcheck.py`` 的 [2] 更严格的一层检验：selfcheck 的 [2] 只比较
"向量化实现 vs 朴素实现"（两者共用同一套通道索引），而本脚本用 Cantera 自己
算出的反应进度率作独立参照，因此能发现通道分子数、``[M]`` 因子、单位换算等
系统性错误。

用法::

    python examples/channel_rate_audit.py [机理文件]

输出按 (反应类型, 方向, 反应级数之和) 分组统计最大相对偏差与样本数，
最后给出总体最大值。全部通过时打印 ``CHANNEL RATE AUDIT PASSED``。
"""

from __future__ import annotations

import os
import sys
import collections

import numpy as np

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)

from kmc import Mechanism, R_GAS, N_AVOGADRO, N_AVOGADRO_KMOL  # noqa: E402

#: 判定阈值：允许 1% 的相对偏差（含少量浮点与状态重设误差）
TOL = 1e-2


def build_states(mech: Mechanism):
    """构造用于对拍的状态集合：均匀组成 + 随机组成。"""
    rng = np.random.default_rng(3)
    states = []
    # (1) 均匀组成：保证每一个通道的反应物都非零，全部通道都能被检验到
    uniform = np.full(mech.n_species, 1.0 / mech.n_species)
    for T, P_atm in [(800, 0.5), (1000, 1.0), (1500, 1.0), (2000, 1.0),
                     (2200, 2.0), (2500, 5.0)]:
        states.append((float(T), P_atm * 101325.0, uniform.copy()))
    # (2) 随机组成：覆盖真实燃烧工况下的稀疏组成
    for _ in range(12):
        T = float(rng.uniform(700.0, 2600.0))
        P = float(10 ** rng.uniform(4.3, 6.6))
        x = np.zeros(mech.n_species)
        pick = rng.choice(mech.n_species, 8, replace=False)
        x[pick] = rng.random(pick.size) ** 2
        states.append((T, P, x / x.sum()))
    # (3) 典型燃料/空气工况
    for T, P_atm, recipe in [
        (1500, 1.0, {"CH4": 1, "O2": 2, "N2": 7.52}),
        (1800, 0.5, {"CH4": 1, "O2": 2, "N2": 7.52}),
        (2000, 1.0, {"H2": 2, "O2": 1, "N2": 3.76}),
        (900, 2.0, {"CH4": 1, "O2": 2, "N2": 7.52}),
    ]:
        x = np.zeros(mech.n_species)
        for s, v in recipe.items():
            x[mech.species_names.index(s)] = v
        states.append((float(T), P_atm * 101325.0, x / x.sum()))
    return states


def main() -> int:
    import cantera as ct

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(APP_DIR, "data", "gri30.yaml")
    mech = Mechanism(path)
    s = mech.summary()
    print("Mechanism: %s" % path)
    print("      %d species / %d reactions / %d channels"
          "(3-body %d, falloff %d)"
          % (s["n_species"], s["n_reactions"], s["n_channels"],
             s.get("n_three_body_m", s["n_third_body"]), s["n_falloff"]))

    gas = ct.Solution(path)
    N0 = 150000
    stats = collections.defaultdict(lambda: [0.0, 0, None])
    compared = 0

    for T, P, x in build_states(mech):
        gas.TPX = T, P, x
        n = x * N0
        nav = N0 * R_GAS * T / P           # N_A * V (m^3/mol)
        V = nav / N_AVOGADRO               # m^3
        k = mech.rate_constants(T, float(n.sum()) / nav, x)
        a = mech.propensities(n, k, nav)
        cf = gas.forward_rates_of_progress * V * N_AVOGADRO_KMOL
        cr = gas.reverse_rates_of_progress * V * N_AVOGADRO_KMOL
        for ch in range(mech.n_channels):
            ri = int(mech.ch_rxn[ch])
            ref = cf[ri] if mech.ch_dir[ch] > 0 else cr[ri]
            if ref <= 1e-6:
                continue
            compared += 1
            err = abs(a[ch] - ref) / ref
            key = (mech.ch_reaction_type[ch],
                   "F" if mech.ch_dir[ch] > 0 else "R",
                   int(mech.ch_molecularity[ch]))
            rec = stats[key]
            rec[1] += 1
            if err > rec[0]:
                rec[0] = err
                rec[2] = (T, P, ch, float(a[ch]), float(ref))

    print("\n%-24s %-4s %-3s %7s %14s"
          % ("Reaction type", "Dir", "m", "Samples", "Max rel. err."))
    print("-" * 64)
    for key in sorted(stats, key=lambda kk: -stats[kk][0]):
        rec = stats[key]
        print("%-24s %-4s %-3d %7d %14.3e"
              % (key[0], key[1], key[2], rec[1], rec[0]))

    worst_key = max(stats, key=lambda kk: stats[kk][0])
    worst = stats[worst_key]
    print("-" * 64)
    print("Compared %d (state × channel) pairs; max relative err. = %.3e (tol %.0e)"
          % (compared, worst[0], TOL))
    if worst[2] is not None:
        T, P, ch, am, rf = worst[2]
        print("Worst: T=%.0f K, P=%.4g atm, channel %d %s\n        "
              "this package %.6e   Cantera %.6e"
              % (T, P / 101325.0, ch, mech.ch_labels[ch], am, rf))

    ok = worst[0] < TOL and compared > 0
    print("\n" + ("CHANNEL RATE AUDIT PASSED" if ok else "CHANNEL RATE AUDIT FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
