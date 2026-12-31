#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-Kinetics 自检脚本
=========================

用**解析解**、**独立积分器**、**独立热力学平衡求解器**以及**守恒定律**交叉验证
反应动力学计算内核。全部通过时打印 ``ALL CHECKS PASSED``。

检查项
------
[1] **状态设定与单位换算**：四种浓度单位、摩尔分数类单位、两种压力处理规则的换算
    是否精确；非法输入是否正确报错。
[2] **解析解对拍**：用自建的单反应机理做一级反应 A→B、二级反应 2A→D、
    二级反应 A+B→D，与解析解逐点比较。
[3] **独立积分器对拍**：用 SciPy 的隐式积分器（Radau）在 GRI-Mech 上独立重算
    等温定容体系，与 Cantera 反应器的时间积分比较。
[4] **平衡极限**：四种反应器配置长时间积分后的终态，与 Cantera 独立的
    ``equilibrate()``（UV / TV / HP / TP）比较。平衡求解器与时间积分是两条
    完全不同的代码路径。
[5] **守恒律与不变量**：元素组成、密度、内能/焓（绝热）、温度（等温）、
    压力（定压）在所有采样点上的漂移；以及反应源项本身的质量与元素守恒。
[6] **结果文件完整性**：文本报告分节齐全、CSV 三张表的列数与行数、
    末行数据与内存结果一致。
[7] **可复现性与边界**：相同输入给出完全相同的结果；收紧容差结果不变；
    惰性体系不发生变化；非法物种/负值被正确处置；自动模式能找到合理终点。

用法::

    python examples/selfcheck.py [机理文件]
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)

import warnings                                   # noqa: E402
warnings.simplefilter("ignore")

import cantera as ct                              # noqa: E402

from kinetics import (                            # noqa: E402
    Mechanism, StateSpec, StateError, ReactorConfig, ReactorRun, build_state,
    build_text_report, save_text_report, save_csv,
    ATM, R_GAS, CONC_UNITS, FRAC_UNITS,
)
from kinetics.reactor import EQ_MODE              # noqa: E402

MECH = os.path.join(APP_DIR, "data", "gri30.yaml")
RESULTS = os.path.join(APP_DIR, "results")

_fails: list = []
_passes: list = []


def check(cond, label, detail=""):
    print("    [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                             ("  —— " + detail) if detail else ""))
    (_passes if cond else _fails).append(label)
    return cond


def head(text):
    print("\n" + text)


# ==========================================================================
# 工具
# ==========================================================================
def ch4_air_spec(T=1500.0, P=ATM, phi=1.0):
    """化学计量甲烷/空气在 (T, P) 下的浓度设定。"""
    c_tot = P / (R_GAS * T)
    x_ch4 = 1.0 / (1.0 + 2.0 / phi + 7.52 / phi)
    x_o2 = 2.0 / phi * x_ch4
    x_n2 = 1.0 - x_ch4 - x_o2
    return StateSpec(T=T, P=P, mode="conc", unit="mol/m^3",
                     values={"CH4": x_ch4 * c_tot, "O2": x_o2 * c_tot,
                             "N2": x_n2 * c_tot})


TEST_YAML = """\
units: {length: m, time: s, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [C, H]
  species: [A, B, C, D]
  kinetics: gas
  reactions: all
species:
- name: A
  composition: {C: 1, H: 4}
  thermo: {model: constant-cp, T0: 300.0, h0: -7.5e7, s0: 1.9e5, cp0: 3.5e4}
- name: B
  composition: {C: 1, H: 4}
  thermo: {model: constant-cp, T0: 300.0, h0: -7.4e7, s0: 1.9e5, cp0: 3.5e4}
- name: C
  composition: {C: 1, H: 4}
  thermo: {model: constant-cp, T0: 300.0, h0: -7.3e7, s0: 1.9e5, cp0: 3.5e4}
- name: D
  composition: {C: 2, H: 8}
  thermo: {model: constant-cp, T0: 300.0, h0: -1.5e8, s0: 3.8e5, cp0: 7.0e4}
reactions:
- equation: A => B
  rate-constant: {A: 1000.0, b: 0.0, Ea: 0.0}
"""


def make_test_mechanism(equation: str, rate_a: float) -> str:
    """写出一份只含指定单反应的临时机理文件，返回路径。"""
    text = TEST_YAML.replace("- equation: A => B\n  rate-constant: {A: 1000.0, b: 0.0, Ea: 0.0}\n",
                             "- equation: %s\n  rate-constant: {A: %.10g, b: 0.0, Ea: 0.0}\n"
                             % (equation, rate_a))
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="kmc_testsingle_")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def solid_state(spec_state):
    """把液体/固体的占位（本脚本不用）。"""
    return spec_state


# ==========================================================================
# [1] 状态设定与单位换算
# ==========================================================================
def test_state_setup():
    head("[1] 状态设定与单位换算")
    path = MECH
    target_mol_m3 = {"CH4": 0.7710, "O2": 1.5435, "N2": 5.8103}
    T = 1500.0

    worst = 0.0
    for unit, factor in CONC_UNITS.items():
        gas = ct.Solution(path)
        spec = StateSpec(T=T, P=ATM, mode="conc", unit=unit,
                         values={k: v / factor for k, v in target_mol_m3.items()})
        info = build_state(gas, spec)
        got = gas.concentrations * 1000.0            # kmol/m^3 -> mol/m^3
        idx = [gas.species_index(k) for k in target_mol_m3]
        want = np.array([target_mol_m3[k] for k in target_mol_m3])
        err = float(np.abs(got[idx] / want - 1.0).max())
        worst = max(worst, err)
    check(worst < 1e-12, "浓度单位换算精确（四种单位）",
          "写入浓度与请求值最大相对偏差 %.2e" % worst)

    # 反算压力
    gas = ct.Solution(path)
    spec = StateSpec(T=T, P=ATM, mode="conc", unit="mol/m^3", values=target_mol_m3)
    info = build_state(gas, spec)
    check(abs(info.P_calc - gas.P) / gas.P < 1e-14, "反算压力与写入压力一致",
          "P_calc=%.6f atm，gas.P=%.6f atm" % (info.P_calc / ATM, gas.P / ATM))

    # 以压力为准：等比缩放
    gas = ct.Solution(path)
    spec = StateSpec(T=T, P=3.0 * ATM, mode="conc", unit="mol/m^3",
                     values=target_mol_m3, pressure_rule="input")
    info = build_state(gas, spec)
    got = gas.concentrations * 1000.0
    idx = [gas.species_index(k) for k in target_mol_m3]
    ratio = np.array([got[i] for i in idx]) / np.array(list(target_mol_m3.values()))
    check(abs(gas.P - 3.0 * ATM) < 1e-6 and ratio.std() < 1e-12,
          "“以压力为准”等比缩放正确",
          "缩放系数 %.6g（各物种一致），实际压力 %.6f atm" % (ratio.mean(), gas.P / ATM))

    # 摩尔分数模式
    gas = ct.Solution(path)
    x = {"CH4": 0.0949, "O2": 0.1899, "N2": 0.7152}
    spec = StateSpec(T=T, P=2.0 * ATM, mode="frac", unit="Mole fraction X", values=x)
    build_state(gas, spec)
    c_tot = gas.concentrations.sum() * 1000.0
    check(abs(c_tot * R_GAS * T - 2.0 * ATM) / (2.0 * ATM) < 1e-12,
          "摩尔分数模式满足理想气体状态方程",
          "Σc·R·T = %.6f atm" % (c_tot * R_GAS * T / ATM))

    # 体积分数 % 与 ppm
    gas = ct.Solution(path)
    spec = StateSpec(T=T, P=ATM, mode="frac", unit="Volume fraction %",
                     values={"CH4": 9.49, "O2": 18.99, "N2": 71.52})
    build_state(gas, spec)
    err = abs(gas.X[gas.species_index("CH4")] - 0.0949)
    check(err < 1e-12, "体积分数 % 换算正确", "ΔX(CH4) = %.2e" % err)

    # 非法物种
    ok = False
    try:
        build_state(ct.Solution(path),
                    StateSpec(T=T, P=ATM, mode="conc", unit="mol/m^3",
                              values={"XX": 1.0}))
    except StateError:
        ok = True
    check(ok, "非法物种被拒绝并抛出 StateError")

    # 负值钳位 + 提示
    gas = ct.Solution(path)
    info = build_state(gas, StateSpec(T=T, P=ATM, mode="conc", unit="mol/m^3",
                                      values={"CH4": -1.0, "N2": 5.0}))
    check(gas.X[gas.species_index("CH4")] == 0.0 and info.notices,
          "负浓度按 0 处理并给出提示", info.notices[0] if info.notices else "")

    # 全零
    ok = False
    try:
        build_state(ct.Solution(path), StateSpec(T=T, P=ATM, mode="conc",
                                                 unit="mol/m^3", values={"CH4": 0.0}))
    except StateError:
        ok = True
    check(ok, "全部为 0 的组成被拒绝")


# ==========================================================================
# [2] 解析解对拍
# ==========================================================================
def test_analytic():
    head("[2] 解析解对拍（自建单反应机理 vs 解析解）")

    # ---- 2a 一级反应 A => B --------------------------------------------
    path = make_test_mechanism("A => B", 1000.0)
    k = 1000.0
    c0 = 100.0
    T = 1000.0
    spec = StateSpec(T=T, P=c0 * R_GAS * T, mode="conc", unit="mol/m^3", values={"A": c0})
    cfg = ReactorConfig(kind="const_volume", energy="off", t_end=1.0e-2,
                        n_points=80, grid="log")
    res = ReactorRun(path, spec, cfg).run()
    iA = res.species_names.index("A")
    iB = res.species_names.index("B")
    want = c0 * np.exp(-k * res.t)
    err_a = float(np.abs(res.c_mol_m3[:, iA] - want).max() / c0)
    # B 的解析解为 c0·(1 - exp(-kt))
    want_b = c0 * (1.0 - np.exp(-k * res.t))
    err_b = float(np.abs(res.c_mol_m3[:, iB] - want_b).max() / c0)
    check(err_a < 1e-5 and err_b < 1e-5,
          "一级反应 A→B 与 exp(-kt) 解析解一致",
          "c_A 最大相对偏差 %.2e，c_B %.2e（k=1000 1/s）" % (err_a, err_b))

    # ---- 2b 二级反应 2A => D -------------------------------------------
    path = make_test_mechanism("2 A => D", 1.0)
    k, c0, T = 1.0, 10.0, 1000.0
    spec = StateSpec(T=T, P=c0 * R_GAS * T, mode="conc", unit="mol/m^3", values={"A": c0})
    cfg = ReactorConfig(kind="const_volume", energy="off", t_end=5.0e-2,
                        n_points=80, grid="log")
    res = ReactorRun(path, spec, cfg).run()
    iA = res.species_names.index("A")
    want = c0 / (1.0 + 2.0 * k * c0 * res.t)
    err = float(np.abs(res.c_mol_m3[:, iA] - want).max() / c0)
    check(err < 1e-5, "二级反应 2A→D 与解析解 c0/(1+2k·c0·t) 一致",
          "c_A 最大相对偏差 %.2e（k=1 m^3/mol/s）" % err)

    # ---- 2c 二级反应 A + B => D ----------------------------------------
    path = make_test_mechanism("A + B => D", 1.0)
    k, c0, T = 1.0, 10.0, 1000.0
    spec = StateSpec(T=T, P=2.0 * c0 * R_GAS * T, mode="conc", unit="mol/m^3",
                     values={"A": c0, "B": c0})
    cfg = ReactorConfig(kind="const_volume", energy="off", t_end=5.0e-2,
                        n_points=80, grid="log")
    res = ReactorRun(path, spec, cfg).run()
    iA = res.species_names.index("A")
    want = c0 / (1.0 + k * c0 * res.t)
    err = float(np.abs(res.c_mol_m3[:, iA] - want).max() / c0)
    check(err < 1e-5, "二级反应 A+B→D（等浓度）与解析解 c0/(1+k·c0·t) 一致",
          "c_A 最大相对偏差 %.2e" % err)

    try:
        os.remove(path)
    except OSError:
        pass


# ==========================================================================
# [3] 独立积分器对拍
# ==========================================================================
def test_scipy_integration():
    head("[3] 独立积分器对拍（SciPy Radau vs Cantera 反应器）")
    try:
        from scipy.integrate import solve_ivp
    except Exception as exc:                          # pragma: no cover
        check(False, "SciPy 可用", str(exc))
        return

    T = 1500.0
    P = ATM
    spec = ch4_air_spec(T, P)
    t_end = 5.0e-4
    cfg = ReactorConfig(kind="const_volume", energy="off", t_end=t_end,
                        n_points=30, grid="log")
    res = ReactorRun(MECH, spec, cfg).run()

    gas = ct.Solution(MECH)
    build_state(gas, spec)
    nsp = gas.n_species
    y0 = gas.concentrations.copy()                    # kmol/m^3
    mw = gas.molecular_weights.copy()

    def rhs(_t, y):
        y = np.clip(y, 0.0, None)
        tot = y.sum()
        if tot <= 0:
            return np.zeros(nsp)
        gas.TPX = T, tot * 1000.0 * R_GAS * T, y / tot
        return gas.net_production_rates

    sol = solve_ivp(rhs, (0.0, t_end), y0, method="Radau",
                    rtol=1e-10, atol=1e-22, dense_output=True)
    ref = sol.sol(res.t)                              # kmol/m^3
    ref = np.clip(ref, 0.0, None).T * 1000.0          # -> mol/m^3
    major = (res.Xf > 1e-5) & (ref[-1] > 0)
    if major.sum() >= 3:
        idx = np.nonzero(major)[0]
        dmax = float(np.abs(res.c_mol_m3[-1, idx] / ref[-1, idx] - 1.0).max())
    else:                                             # pragma: no cover
        dmax = float("nan")
    ctot_err = abs(res.c0_mol_m3.sum() * R_GAS * res.T0 / ATM - res.P[0] / ATM) / (res.P[0] / ATM)
    check(sol.success and dmax < 5e-3,
          "等温定容 CH₄/空气 1500 K 与 SciPy Radau 独立积分一致",
          "可见物种（终态 X>1e-5，%d 个）最大相对偏差 %.3e，t_end=%.1e s"
          % (int(major.sum()), dmax, t_end))


# ==========================================================================
# [4] 平衡极限
# ==========================================================================
def test_equilibrium():
    head("[4] 平衡极限（时间积分 vs 独立的热力学平衡求解器）")
    spec = ch4_air_spec(1500.0, ATM)
    cases = [
        ("const_volume", "on", 1.0, 2.0e-3, 0.05),
        ("const_volume", "off", 10.0, 2.0e-3, 0.05),
        ("const_pressure", "on", 1.0, 2.0e-3, 0.05),
        ("const_pressure", "off", 10.0, 2.0e-3, 0.05),
    ]
    for kind, energy, t_end, tol_x, tol_T in cases:
        eq_mode = EQ_MODE[(kind, energy)]
        gas = ct.Solution(MECH)
        build_state(gas, spec)
        gas.equilibrate(eq_mode, rtol=1.0e-10, max_steps=2000)
        cfg = ReactorConfig(kind=kind, energy=energy, t_end=t_end, n_points=60)
        res = ReactorRun(MECH, spec, cfg).run()
        dX = float(np.abs(res.Xf - gas.X).max())
        dT = abs(res.Tf - gas.T)
        label = "%s/%s" % ("定容" if kind == "const_volume" else "定压",
                           "绝热" if energy == "on" else "等温")
        check(dX < tol_x and dT < tol_T,
              "%s 终态与 equilibrate(\"%s\") 一致" % (label, eq_mode),
              "组成最大偏差 %.2e，温度差 %+.2e K（t_end=%.3g s，T %.1f→%.1f K）"
              % (dX, res.Tf - gas.T, t_end, res.T0, res.Tf))


# ==========================================================================
# [5] 守恒律与不变量
# ==========================================================================
def test_conservation():
    head("[5] 守恒律与不变量")
    spec = ch4_air_spec(1500.0, ATM)

    res = ReactorRun(MECH, spec, ReactorConfig(kind="const_volume", energy="on",
                                               t_end=1.0, n_points=120)).run()
    cons = res.stats["conservation"]
    check(cons["max_abs_atom_drift"] < 1e-9, "定容绝热：元素组成守恒",
          "最大相对漂移 %.2e" % cons["max_abs_atom_drift"])
    check(cons["max_rel_density_drift"] < 1e-12, "定容：密度严格守恒",
          "最大相对漂移 %.2e" % cons["max_rel_density_drift"])
    check(cons["max_rel_energy_drift"] < 1e-6, "定容绝热：比内能守恒",
          "最大相对漂移 %.2e" % cons["max_rel_energy_drift"])
    vdrift = float(np.abs(res.volume / res.volume[0] - 1.0).max())
    check(vdrift < 1e-14, "定容：体积不变", "最大相对变化 %.2e" % vdrift)

    res = ReactorRun(MECH, spec, ReactorConfig(kind="const_pressure", energy="on",
                                               t_end=1.0, n_points=120)).run()
    cons = res.stats["conservation"]
    check(cons["max_rel_energy_drift"] < 1e-6, "定压绝热：比焓守恒",
          "最大相对漂移 %.2e" % cons["max_rel_energy_drift"])
    check(cons["const_pressure_P_drift"] < 1e-9, "定压：压力不变",
          "最大相对漂移 %.2e" % cons["const_pressure_P_drift"])

    res = ReactorRun(MECH, spec, ReactorConfig(kind="const_volume", energy="off",
                                               t_end=1.0, n_points=120)).run()
    check(res.stats["conservation"]["isothermal_T_drift"] < 1e-12, "等温：温度严格不变",
          "最大相对漂移 %.2e" % res.stats["conservation"]["isothermal_T_drift"])

    # 反应源项本身的质量与元素守恒（在记录的若干状态上重算）
    gas = ct.Solution(MECH)
    elems = list(gas.element_names)
    mw = gas.molecular_weights.copy()
    worst_mass = 0.0
    worst_elem = 0.0
    for k in np.linspace(0, res.n_samples - 1, 15).round().astype(int):
        gas.TPX = float(res.T[k]), float(res.P[k]), res.X[k]
        w = gas.net_production_rates                    # kmol/m^3/s
        scale = float(np.abs(w * mw).sum()) or 1.0
        worst_mass = max(worst_mass, abs(float(np.dot(w, mw))) / scale)
        for e in elems:
            a = np.array([gas.n_atoms(i, e) for i in range(gas.n_species)])
            worst_elem = max(worst_elem, abs(float(np.dot(a, w))) / scale)
    check(worst_mass < 1e-12 and worst_elem < 1e-12,
          "反应源项满足质量守恒与元素守恒",
          "质量残差 %.2e，元素最大残差 %.2e（15 个采样状态）" % (worst_mass, worst_elem))


# ==========================================================================
# [6] 结果文件完整性
# ==========================================================================
def test_reports():
    head("[6] 结果文件完整性")
    spec = ch4_air_spec(1500.0, ATM)
    res = ReactorRun(MECH, spec, ReactorConfig(kind="const_volume", energy="on",
                                               t_end=1.0, n_points=80)).run()
    text = build_text_report(res)
    for section in ("[0] Conditions", "[1] Initial composition", "[2] Species mole fractions vs time",
                    "[3] Final product distribution", "[4] Temperature and pressure history", "[5] Main reactions",
                    "[6] Comparison with thermodynamic equilibrium", "[7] Run statistics and conservation diagnostics"):
        check(section in text, "文本报告包含 “%s”" % section)

    os.makedirs(RESULTS, exist_ok=True)
    txt_path = os.path.join(RESULTS, "selfcheck_result.txt")
    csv_path = os.path.join(RESULTS, "selfcheck_result.csv")
    save_text_report(res, txt_path)
    save_csv(res, csv_path)

    with open(txt_path, encoding="utf-8") as fh:
        txt = fh.read()
    check(len(txt) > 5000 and txt.startswith("=" * 10),
          "文本报告已写出且内容完整", "%d 个字符" % len(txt))

    with open(csv_path, encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    heads = [i for i, ln in enumerate(lines) if ln.startswith("time_s,")]
    check(len(heads) == 2, "CSV 含两张时间序列表", "找到 %d 张" % len(heads))
    if len(heads) == 2:
        ncol = len(lines[heads[0]].split(","))
        check(ncol == res.species_names.__len__() + 3,
              "CSV 第一张表列数 = 3（时间/温度/压力）+ 全部物种",
              "%d 列（物种 %d 个）" % (ncol, len(res.species_names)))
        block1 = [ln for ln in lines[heads[0] + 1: heads[1]]
                  if ln.strip() and not ln.startswith("#")]
        block2 = []
        for ln in lines[heads[1] + 1:]:
            if ln.startswith("#"):
                break
            if ln.strip():
                block2.append(ln)
        check(len(block1) == res.n_samples, "CSV 表 1 数据行数 = 采样点数",
              "%d 行（应有 %d 行）" % (len(block1), res.n_samples))
        check(len(block2) == res.n_samples, "CSV 表 2 数据行数 = 采样点数",
              "%d 行（应有 %d 行）" % (len(block2), res.n_samples))
        last = block1[-1].split(",")
        check(abs(float(last[0]) - res.t[-1]) / res.t[-1] < 1e-12,
              "CSV 末行时间与内存结果一致", last[0])
        iN2 = res.species_names.index("N2")
        check(abs(float(last[3 + iN2]) - res.Xf[iN2]) <= 1e-9 * max(res.Xf[iN2], 1e-30),
              "CSV 末行 N₂ 摩尔分数与内存结果一致（按输出精度）",
              "%s vs %.10e" % (last[3 + iN2], res.Xf[iN2]))
    n_rate = sum(1 for ln in lines if ln.startswith("t=") or "<=>" in ln or "=>" in ln)
    check(n_rate >= 10, "CSV 表 3 含反应速率快照", "%d 行含反应式" % n_rate)


# ==========================================================================
# [7] 可复现性与边界
# ==========================================================================
def test_repeatability():
    head("[7] 可复现性与边界")
    spec = ch4_air_spec(1500.0, ATM)

    cfg = ReactorConfig(kind="const_volume", energy="on", t_end=1.0, n_points=60)
    a = ReactorRun(MECH, spec, cfg).run()
    b = ReactorRun(MECH, spec, cfg).run()
    check(np.array_equal(a.X, b.X) and np.array_equal(a.t, b.t),
          "相同输入给出完全相同的结果")

    cfg_tight = ReactorConfig(kind="const_volume", energy="on", t_end=1.0,
                              n_points=60, rtol=1e-12, atol=1e-24)
    c = ReactorRun(MECH, spec, cfg_tight).run()
    dmax = float(np.abs(a.Xf - c.Xf).max())
    check(dmax < 1e-6, "收紧积分容差后结果不变",
          "摩尔分数最大差 %.2e（rtol 1e-9 → 1e-12）" % dmax)

    # 惰性体系
    spec_n2 = StateSpec(T=1500.0, P=ATM, mode="frac", unit="Mole fraction X",
                        values={"N2": 1.0})
    r = ReactorRun(MECH, spec_n2, ReactorConfig(kind="const_volume", energy="on",
                                                t_end=1.0, n_points=20)).run()
    check(float(np.abs(r.Xf - r.X0).max()) < 1e-14, "纯 N₂ 体系不发生变化",
          "最大组成变化 %.2e" % float(np.abs(r.Xf - r.X0).max()))

    # 自动模式
    r = ReactorRun(MECH, spec, ReactorConfig(kind="const_volume", energy="on",
                                             t_end=0.0, t_max=1.0e4, n_points=40)).run()
    gas = ct.Solution(MECH)
    build_state(gas, spec)
    gas.equilibrate("UV", rtol=1e-10, max_steps=2000)
    dX = float(np.abs(r.Xf - gas.X).max())
    check(np.isfinite(r.stats["t_end"]) and 1e-6 < r.stats["t_end"] <= 1e4 and dX < 2e-3,
          "自动模式找到合理终点并达到平衡",
          "t_end = %.6g s，终点与平衡组成最大偏差 %.2e" % (r.stats["t_end"], dX))

    # 参数校验
    bad = [
        (ReactorConfig(kind="bogus"), "Unknown reactor type"),
        (ReactorConfig(energy="bogus"), "Unknown energy mode"),
        (ReactorConfig(grid="bogus"), "Unknown time grid"),
        (ReactorConfig(n_points=1), "Too few sampling points"),
        (ReactorConfig(rtol=0.0), "Zero tolerance"),
    ]
    ok = True
    detail = []
    for cfg_bad, why in bad:
        try:
            cfg_bad.validate()
            ok = False
            detail.append(why)
        except StateError:
            pass
    check(ok, "非法积分参数被拒绝", "、".join(detail) if detail else "5 项非法参数均被拒绝")


# ==========================================================================
# 主流程
# ==========================================================================
def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else MECH
    print("=" * 88)
    print("Cantera-Kinetics 自检".center(80))
    print("=" * 88)
    mech = Mechanism(path)
    print("机理：%s" % mech.path)
    print("      %d 个物种 / %d 个反应 / %d 个元素"
          % (mech.n_species, mech.n_reactions, len(mech.element_names)))
    print("Cantera 版本：%s ；Python %s" % (ct.__version__, sys.version.split()[0]))

    test_state_setup()
    test_analytic()
    test_scipy_integration()
    test_equilibrium()
    test_conservation()
    test_reports()
    test_repeatability()

    print("\n" + "=" * 88)
    if _fails:
        print("存在 %d 项未通过：" % len(_fails))
        for name in _fails:
            print("   - %s" % name)
        print("=" * 88)
        return 1
    print(("ALL CHECKS PASSED —— 全部 %d 项检查通过" % len(_passes)).center(78))
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
