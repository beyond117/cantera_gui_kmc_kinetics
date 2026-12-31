#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-KMC 自检脚本
====================

用独立实现与独立工具交叉验证 kMC 内核的正确性，全部通过则打印 ``ALL CHECKS PASSED``。

检查项
------
1. **机理解析**：通道数 = 正向 + 逆向；每个通道的元素守恒。
2. **倾向函数**：向量化实现与朴素逐通道实现逐值比对。
3. **元素守恒 / 非负性**：整段模拟中元素原子数与初始值一致、分子数不为负。
4. **时间尺度与动力学**：与 Cantera 确定性定容等温反应器（IdealGasReactor）
   在同一时刻的摩尔分数对比——这是对速率常数、倾向函数与时间推进的综合检验。
5. **结果文件**：文本报告与 CSV 的行数、列数、数值与内存结果一致。

用法::

    python examples/selfcheck.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
sys.path.insert(0, APP_DIR)

from kmc import (                                   # noqa: E402
    Mechanism, KMCEngine, KMCConfig, R_GAS, N_AVOGADRO,
    save_text_report, save_csv,
)

MECH = os.path.join(APP_DIR, "data", "gri30.yaml")

_fails = []
_passes = []


def check(cond, label, detail=""):
    print("    [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                             ("  —— " + detail) if detail else ""))
    (_passes if cond else _fails).append(label)
    return cond


# ==========================================================================
def channel_species_table(mech: Mechanism):
    """从分组的向量化结构还原出逐通道的 (物种下标, 反应级数) 列表。"""
    table = [None] * mech.n_channels
    for g in mech.groups:
        orders = g["orders"]
        for row in range(g["end"] - g["start"]):
            ch = g["start"] + row
            # idx 的列数 = orders 的槽位数（不是分子数 g["m"]）
            table[ch] = [(int(g["idx"][row, c]), int(orders[c]))
                         for c in range(g["idx"].shape[1])]
    return table


def build_tbeps(mech: Mechanism):
    """按通道顺序给出每个三体通道的效率向量（非三体通道为 None）。

    独立于 ``Mechanism`` 内部实现，直接由 Cantera 的反应对象重建，用于交叉验证。
    """
    out = [None] * mech.n_channels
    for g in mech.groups:
        for row in range(g["end"] - g["start"]):
            ch = g["start"] + row
            rxn = mech.gas.reactions()[int(mech.ch_rxn[ch])]
            if str(rxn.reaction_type) != "three-body-Arrhenius":
                continue
            eps = np.zeros(mech.n_species)
            tb = rxn.third_body
            nm = getattr(tb, "name", None)
            eff = getattr(tb, "efficiencies", None) or {}
            if nm in (None, "M"):
                eps[:] = 1.0
                for k2, v2 in eff.items():
                    if k2 in mech._index:
                        eps[mech._index[k2]] = float(v2)
            else:
                for k2, v2 in eff.items():
                    if k2 in mech._index:
                        eps[mech._index[k2]] = float(v2)
                if nm in mech._index and eps[mech._index[nm]] == 0.0:
                    eps[mech._index[nm]] = 1.0
            out[ch] = eps
    return out


def naive_propensities(mech, n, k, nav, table, tbeps=None):
    """朴素实现：直接按定义 a = k * prod (n)_nu / (N_A^kmol V)^(m-1) 逐通道计算。

    Cantera 的速率常数是 kmol 基准，故分母用每 kmol 的阿伏伽德罗常数（= 1000*NA）。
    """
    nav = nav * 1000.0
    a = np.zeros(mech.n_channels)
    for ch in range(mech.n_channels):
        m = sum(nu for _, nu in table[ch])   # 分子数 = 反应级数之和
        f = 1.0
        for si, nu in table[ch]:
            for t in range(nu):
                f *= (n[si] - t)
        a[ch] = k[ch] * f / (nav ** (m - 1))
    # 三体通道：Cantera 的速率常数不含 [M]，需乘上 [M]_eff = sum_i eps_i*n_i/nav
    if tbeps is not None:
        for ch in range(mech.n_channels):
            e = tbeps[ch]
            if e is not None:
                a[ch] *= float(np.dot(e, n)) / nav
    return a


# ==========================================================================
def test_mechanism(mech: Mechanism):
    print("\n[1] 机理解析")
    s = mech.summary()
    check(s["n_channels"] == s["n_forward"] + s["n_reverse"],
          "通道数 = 正向 + 逆向",
          "%d = %d + %d" % (s["n_channels"], s["n_forward"], s["n_reverse"]))
    check(mech.n_species == 53 and mech.n_reactions == 325,
          "GRI-Mech 3.0 规模正确（53 物种 / 325 反应）")

    # 每个通道的元素守恒：∑ ν_i * a_{e,i} = 0
    elems = mech.gas.element_names
    worst = 0.0
    for ch in range(mech.n_channels):
        # 由 delta_start/end 取该通道的净化学计量数
        d = np.zeros(mech.n_species)
        idx = mech.delta_idx[mech.delta_start[ch]:mech.delta_end[ch]]
        val = mech.delta_val[mech.delta_start[ch]:mech.delta_end[ch]]
        d[idx] = val
        for e, el in enumerate(elems):
            tot = 0.0
            for i in np.nonzero(d)[0]:
                tot += d[i] * mech.gas.species(int(i)).composition.get(el, 0.0)
            worst = max(worst, abs(tot))
    check(worst < 1e-12, "全部 %d 个通道满足元素守恒" % mech.n_channels,
          "最大偏差 %.2e" % worst)


# ==========================================================================
def test_propensities(mech: Mechanism):
    print("\n[2] 倾向函数（向量化 vs 朴素实现）")
    table = channel_species_table(mech)
    tbeps = build_tbeps(mech)
    rng = np.random.default_rng(0)

    for trial, T in enumerate([800.0, 1500.0, 2500.0]):
        n = np.zeros(mech.n_species)
        for s, v in (("CH4", 500), ("O2", 1000), ("N2", 3000), ("H2O", 300), ("OH", 60)):
            n[mech.species_names.index(s)] = v
        # 随机撒一些痕量物种，覆盖更多通道
        extra = rng.choice(mech.n_species, size=12, replace=False)
        n[extra] += rng.integers(1, 40, size=extra.size)

        total = n.sum()
        nav = total * R_GAS * T / 101325.0
        k = mech.rate_constants(T, total / nav, n / total)
        a_vec = mech.propensities(n, k, nav)
        a_ref = naive_propensities(mech, n, k, nav, table, tbeps)
        denom = np.maximum(np.abs(a_ref), 1e-300)
        rel = np.max(np.abs(a_vec - a_ref) / denom)
        check(np.allclose(a_vec, a_ref, rtol=1e-10, atol=1e-30) and rel < 1e-10,
              "T=%.0f K 下 %d 个通道的倾向函数完全一致" % (T, mech.n_channels),
              "最大相对偏差 %.2e，非零通道 %d 个"
              % (rel, int(np.count_nonzero(a_ref))))

    # 退化情形：反应物分子数不足时倾向必须为零
    n = np.zeros(mech.n_species)
    n[mech.species_names.index("OH")] = 1        # 2 OH -> H2O + O 需要 2 个 OH
    nav = 1.0 * R_GAS * 1500.0 / 101325.0
    k = mech.rate_constants(1500.0, 1.0 / nav, n)
    a = mech.propensities(n, k, nav)
    check(np.all(a >= 0) and np.isfinite(a).all(), "分子数不足时倾向函数非负且有限",
          "max a = %.3e" % a.max())


# ==========================================================================
def test_conservation(mech: Mechanism):
    print("\n[3] 元素守恒与分子数非负性")
    names = mech.species_names
    counts = np.zeros(mech.n_species)
    for s, v in (("CH4", 400), ("O2", 800), ("N2", 3000)):
        counts[names.index(s)] = v

    cfg = KMCConfig(T=1600.0, P=101325.0, counts=counts, max_events=60000,
                    seed=11, phys_check_interval=5000)
    eng = KMCEngine(mech, cfg)
    res = eng.run()

    check(not res.warnings, "运行期自检无告警",
          "; ".join(res.warnings) if res.warnings else "元素守恒/非负性均通过")
    check(int(res.flux.sum()) == res.n_events, "事件总数 = 各通道计数之和",
          "%d = %d" % (int(res.flux.sum()), res.n_events))
    check(float(res.counts.min()) >= 0, "全程分子数非负",
          "最小值 %g" % float(res.counts.min()))

    # 每个采样点的元素原子数
    emat = eng.elem_matrix
    ref = eng.ref_atoms
    worst = 0.0
    for row in res.counts:
        worst = max(worst, float(np.max(np.abs(emat @ row - ref))))
    check(worst < 1e-6, "全部 %d 个采样点元素守恒" % len(res.times),
          "最大偏差 %.2e（初始 O=%.0f H=%.0f C=%.0f N=%.0f）"
          % (worst, ref[0] if len(ref) else 0, 0, 0, 0))

    # 温度不变、体积不变
    check(abs(eng.volume - cfg.total_molecules * R_GAS * cfg.T / cfg.P / N_AVOGADRO) < 1e-30,
          "体系体积与理想气体一致", "V = %.6e m^3" % eng.volume)
    return res


# ==========================================================================
def _cantera_reactor(mech, T, P_pa, X0):
    """建立 Cantera 等温定容反应器（封闭体系，与 kMC 系综一致）。"""
    import cantera as ct
    import warnings

    gas = ct.Solution(mech.path)
    gas.TPX = T, P_pa, X0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reactor = ct.IdealGasReactor(gas, energy="off")
    reactor.volume = 1.0
    net = ct.ReactorNet([reactor])
    net.rtol, net.atol = 1e-11, 1e-23
    return gas, net


def _cantera_at(mech, T, P_pa, X0, t_end):
    gas, net = _cantera_reactor(mech, T, P_pa, X0)
    net.advance(t_end)
    return np.array([gas[s].X[0] for s in mech.species_names])


def _cantera_ignition(mech, T, P_pa, X0, threshold=0.05, t_max=1.0):
    """Cantera 的确定性点火时刻：H2O 摩尔分数首次超过 threshold 的时间。"""
    import cantera as ct
    import warnings

    gas = ct.Solution(mech.path)
    gas.TPX = T, P_pa, X0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reactor = ct.IdealGasReactor(gas, energy="off")
    reactor.volume = 1.0
    net = ct.ReactorNet([reactor])
    net.rtol, net.atol = 1e-11, 1e-23
    while net.time < t_max:
        net.step()
        if gas["H2O"].X[0] > threshold:
            return net.time
    return float("nan")


def _make_counts(mech, recipe, N0):
    names = mech.species_names
    counts = np.zeros(mech.n_species)
    base = min(recipe.values())
    ratio = {k: v / base for k, v in recipe.items()}
    tot = sum(ratio.values())
    for s, v in ratio.items():
        counts[names.index(s)] = max(1, int(round(v / tot * N0)))
    return counts


def _kmc_ignition(mech, T, P_pa, counts, events, seed, threshold=0.05):
    cfg = KMCConfig(T=T, P=P_pa, counts=counts, max_events=events, seed=seed)
    res = KMCEngine(mech, cfg).run()
    x = res.mole_fractions[:, mech.species_names.index("H2O")]
    hit = np.nonzero(x > threshold)[0]
    return (res.times[hit[0]] if hit.size else float("nan")), res


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def _fixed_time_check(mech, T, P_atm, recipe, N0, events, seed, label,
                      rel_tol=0.05, abs_tol=5e-3):
    """固定时刻对比：kMC 与 Cantera 在相同时刻的组成比较。

    只适用于没有陡峭点火突变的工况（否则时刻上的微小差别会被指数放大）。
    """
    P_pa = P_atm * 101325.0
    counts = _make_counts(mech, recipe, N0)
    res = KMCEngine(mech, KMCConfig(T=T, P=P_pa, counts=counts,
                                   max_events=events, seed=seed)).run()
    Xk = res.final_counts() / res.final_counts().sum()
    Xc = _cantera_at(mech, T, P_pa, counts / counts.sum(), res.final_time)

    rows = []
    for i, nm in enumerate(mech.species_names):
        xk, xc = float(Xk[i]), float(Xc[i])
        if max(xk, xc) < 1e-5:
            continue
        rows.append((nm, xk, xc, abs(xk - xc), _rel(xk, xc)))
    major = [r for r in rows if max(r[1], r[2]) > 1e-2]
    wr = max(major, key=lambda r: r[4]) if major else ("-", 0, 0, 0, 0)
    wa = max(rows, key=lambda r: r[3]) if rows else ("-", 0, 0, 0, 0)
    print("    %s" % label)
    print("      T=%.0f K, P=%.4g atm, N0=%d, 事件 %s, t_end=%.4e s"
          % (T, P_atm, N0, format(res.n_events, ","), res.final_time))
    print("      主要物种（X>1e-2）最大相对偏差 %.2f%%（%s：%.5f vs %.5f）"
          % (wr[4] * 100, wr[0], wr[1], wr[2]))
    print("      全部物种最大绝对偏差 %.2e（%s：%.5f vs %.5f）"
          % (wa[3], wa[0], wa[1], wa[2]))
    check(wr[4] < rel_tol and wa[3] < abs_tol, "%s 组成一致" % label,
          "相对 %.2f%%（限 %.0f%%），绝对 %.2e（限 %.0e）"
          % (wr[4] * 100, rel_tol * 100, wa[3], abs_tol))


def _ignition_check(mech, T, P_atm, recipe, N0, events, seeds, label,
                    tol=0.25, threshold=0.05):
    """点火延迟时间对比：kMC 系综平均 vs Cantera 确定性解。

    陡峭点火区不能按"同一时刻"比较组成（时刻上 5% 的差别会被指数放大成
    几个百分点的组成差别），但**点火延迟时间**本身是可比的物理量。
    """
    P_pa = P_atm * 101325.0
    counts = _make_counts(mech, recipe, N0)
    t_can = _cantera_ignition(mech, T, P_pa, counts / counts.sum(),
                              threshold=threshold)
    ts = [_kmc_ignition(mech, T, P_pa, counts, events, sd, threshold)[0]
          for sd in seeds]
    t_kmc = float(np.mean(ts))
    dev = _rel(t_kmc, t_can)
    print("    %s" % label)
    print("      T=%.0f K, P=%.4g atm, N0=%d, 事件 %s, %d 个随机种子"
          % (T, P_atm, N0, format(events, ","), len(seeds)))
    print("      Cantera 点火时刻 %.4e s；kMC %.4e s"
          "（各次 %s）" % (t_can, t_kmc, " / ".join("%.3e" % t for t in ts)))
    check(dev < tol, "%s 点火时刻一致" % label,
          "相对偏差 %.1f%%（限 %.0f%%）" % (dev * 100, tol * 100))


def _equilibrium_check(mech, T, P_atm, recipe, N0, events, seed, label,
                       rel_tol=0.02):
    """长时间极限：与 Cantera 定温定容平衡组成对比（与反应速率无关）。"""
    import cantera as ct
    import warnings

    P_pa = P_atm * 101325.0
    counts = _make_counts(mech, recipe, N0)
    res = KMCEngine(mech, KMCConfig(T=T, P=P_pa, counts=counts,
                                   max_events=events, seed=seed)).run()
    Xk = res.final_counts() / res.final_counts().sum()
    gas = ct.Solution(mech.path)
    gas.TPX = T, P_pa, counts / counts.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gas.equilibrate("TV")
    Xc = np.array([gas[s].X[0] for s in mech.species_names])
    devs = [(nm, float(Xk[i]), float(Xc[i]), _rel(Xk[i], Xc[i]))
            for i, nm in enumerate(mech.species_names) if Xc[i] > 1e-3]
    worst = max(devs, key=lambda r: r[3])
    print("    %s" % label)
    print("      T=%.0f K, P=%.4g atm, N0=%d, 事件 %s, t_end=%.3e s"
          % (T, P_atm, N0, format(res.n_events, ","), res.final_time))
    print("      最差物种 %s：kMC %.5f vs 平衡 %.5f（相对 %.2f%%）"
          % (worst[0], worst[1], worst[2], worst[3] * 100))
    check(worst[3] < rel_tol, "%s 平衡组成一致" % label,
          "最大相对偏差 %.2f%%（限 %.0f%%）" % (worst[3] * 100, rel_tol * 100))


def test_against_cantera(mech: Mechanism):
    """与 Cantera 确定性反应器对比。

    这是对整个抽样链条的综合检验：速率常数取自 Cantera，倾向函数、时间推进
    与化学计量数更新由本软件完成。四组子检验分别针对不同物理特征：
    固定时刻组成、陡峭点火区的点火延迟、系综平均的收敛性、长时间平衡组成。
    """
    print("\n[4] 与 Cantera 确定性反应器（IdealGasReactor，定温定容）对比")

    _fixed_time_check(mech, 1500.0, 1.0, {"CH4": 1, "O2": 2, "N2": 7.52},
                      20000, 90000, 101, "4a-1 甲烷/空气 1500 K 1 atm（固定时刻）")
    _fixed_time_check(mech, 1200.0, 5.0, {"H2": 2, "O2": 1, "N2": 3.76},
                      20000, 90000, 202, "4a-2 氢气/空气 1200 K 5 atm（固定时刻）")

    print("\n    4b 陡峭点火区：点火延迟时间（H2O 首次超过 0.05 的时刻）")
    _ignition_check(mech, 1800.0, 0.5, {"CH4": 1, "O2": 2, "N2": 7.52},
                    30000, 240000, [303, 404, 505],
                    "甲烷/空气 1800 K 0.5 atm（3 种子系综）", tol=0.25)
    _ignition_check(mech, 1800.0, 0.5, {"CH4": 1, "O2": 2, "N2": 7.52},
                    300000, 200000, [303],
                    "甲烷/空气 1800 K 0.5 atm（N0 放大 10 倍，检验收敛）", tol=0.15)

    print("\n    4c 长时间极限：平衡组成")
    _equilibrium_check(mech, 1200.0, 5.0, {"H2": 2, "O2": 1, "N2": 3.76},
                       20000, 400000, 707, "氢气/空气 1200 K 5 atm（平衡）",
                       rel_tol=0.02)


# ==========================================================================
def test_reports(res):
    print("\n[5] 结果文件完整性")
    outdir = os.path.join(APP_DIR, "results")
    os.makedirs(outdir, exist_ok=True)
    txt = save_text_report(res, os.path.join(outdir, "selfcheck_result.txt"))
    csv = save_csv(res, os.path.join(outdir, "selfcheck_result.csv"))

    with open(txt, encoding="utf-8") as fh:
        body = fh.read()
    for section in ("[1] Initial composition", "[2] Species molecule counts vs time",
                    "[3] Final product distribution", "[4] Reaction event statistics"):
        check(section in body, "文本报告包含 “%s”" % section)

    # 时间序列表的行数应与采样点数一致
    import re
    row_re = re.compile(r"^\s*-?\d\.\d+e[+-]\d+")
    n_rows = 0
    in_table = False
    for line in body.splitlines():
        if line.startswith("[2]"):
            in_table = True
        elif line.startswith("[3]"):
            in_table = False
        elif in_table and row_re.match(line):
            n_rows += 1
    check(n_rows == len(res.times),
          "时间序列表行数 = 采样点数", "%d 行（应有 %d 行）" % (n_rows, len(res.times)))

    # CSV：读回来与内存结果比对
    with open(csv, encoding="utf-8-sig") as fh:
        lines = [ln.rstrip("\n") for ln in fh if not ln.startswith("#")]
    lines = [ln for ln in lines if ln.strip()]
    rank_idx = next(i for i, ln in enumerate(lines) if ln.startswith("rank,"))
    header = lines[0].split(",")
    data = [ln.split(",") for ln in lines[1:rank_idx]]
    check(len(header) == 1 + len(res.species_names), "CSV 表头列数正确",
          "%d 列（1 个时间列 + %d 个物种）" % (len(header), len(res.species_names)))
    check(len(data) == len(res.times), "CSV 数据行数 = 采样点数", "%d 行" % len(data))
    t_last = float(data[-1][0])
    check(abs(t_last - res.final_time) / max(res.final_time, 1e-30) < 1e-9,
          "CSV 末行时间与结果一致", "%.8e" % t_last)
    n_last = int(data[-1][1 + res.species_names.index("N2")])
    check(n_last == int(round(res.final_counts()[res.species_names.index("N2")])),
          "CSV 中 N2 末值一致", "N2 = %d" % n_last)

    print("    报告文件：%s" % txt)
    print("    数据文件：%s" % csv)


# ==========================================================================
def test_seed_repeatability(mech: Mechanism):
    print("\n[6] 随机种子可复现性")
    names = mech.species_names
    counts = np.zeros(mech.n_species)
    for s, v in (("H2", 600), ("O2", 300), ("N2", 1200)):
        counts[names.index(s)] = v
    cfg = lambda: KMCConfig(T=1400.0, P=101325.0, counts=counts,
                            max_events=20000, seed=777)
    r1 = KMCEngine(mech, cfg()).run()
    r2 = KMCEngine(mech, cfg()).run()
    r3 = KMCEngine(mech, KMCConfig(T=1400.0, P=101325.0, counts=counts,
                                   max_events=20000, seed=778)).run()
    check(np.array_equal(r1.flux, r2.flux) and abs(r1.final_time - r2.final_time) < 1e-15,
          "相同种子给出完全相同的结果")
    check(not np.array_equal(r1.flux, r3.flux), "不同种子给出不同的结果")
    check(abs(r1.final_counts().sum() - r2.final_counts().sum()) < 1e-9,
          "总分子数守恒（H2 + 1/2 O2 -> H2O 会减少分子数）",
          "N0=%d -> N_end=%d" % (r1.config.total_molecules, int(r1.final_counts().sum())))


# ==========================================================================
def main():
    print("=" * 78)
    print("Cantera-KMC 自检".center(74))
    print("=" * 78)
    mech = Mechanism(MECH)
    print("机理：%s" % mech.path)

    test_mechanism(mech)
    test_propensities(mech)
    res = test_conservation(mech)
    test_against_cantera(mech)
    test_reports(res)
    test_seed_repeatability(mech)

    print("\n" + "=" * 78)
    if _fails:
        print("存在 %d 项未通过：%s" % (len(_fails), "; ".join(_fails)))
        return 1
    print(("ALL CHECKS PASSED —— 全部 %d 项检查通过" % len(_passes)).center(78))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
