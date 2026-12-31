#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
状态设定：把「温度 + 压力 + 各组分浓度（或摩尔分数）」转换成 Cantera 气相状态
============================================================================

本模块只负责一件事：**把用户在界面上填的 T、P、各化合物浓度，准确地变成
一个 Cantera 气相状态**，并把换算过程中的关键量（反算压力、缩放因子、
总和校验）一并返回，便于界面与报告复核。

两种设定方式
------------
``mode = "conc"``（温度 + 浓度）
    逐个物种给出浓度（单位可选 ``mol/m^3`` / ``mol/L`` / ``kmol/m^3`` /
    ``mol/cm^3``）。摩尔分数按 ``X_i = c_i / Σc`` 归一，压力有两种处理：

    * ``pressure_rule = "conc"``（以浓度为准）：用理想气体状态方程反算压力
      ``P = (Σc)·R·T``，**用户填写的浓度被精确保留**；
    * ``pressure_rule = "input"``（以压力为准）：采用用户填写的 P，组成不变、
      浓度按 ``P/P_calc`` 等比缩放。

``mode = "frac"``（温度 + 压力 + 摩尔分数）
    逐个物种给出摩尔分数（单位可选 ``摩尔分数 X`` / ``体积分数 %`` / ``ppm``），
    归一化后与 T、P 一起确定状态。

量纲约定
--------
* 本模块对外一律使用 SI：浓度 ``mol/m^3``、压力 ``Pa``、温度 ``K``。
* Cantera 内部以 **kmol** 为物质量基准（``Solution.concentrations`` 的单位是
  kmol/m³），因此凡与 Cantera 交换浓度的地方都显式除以 ``KMOL_PER_MOL``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# 物理常量
# --------------------------------------------------------------------------
R_GAS = 8.31446261815324            # 摩尔气体常数 J/(mol·K)
N_AVOGADRO = 6.02214076e23          # 阿伏伽德罗常数 1/mol
KMOL_PER_MOL = 1000.0               # 1 kmol = 1000 mol
N_AVOGADRO_KMOL = N_AVOGADRO * KMOL_PER_MOL

ATM = 101325.0                      # 1 atm = 101325 Pa（国际标准大气压）
BAR = 1.0e5
TORR = ATM / 760.0

P_UNITS: Dict[str, float] = {
    "atm": ATM, "bar": BAR, "kPa": 1.0e3, "MPa": 1.0e6, "Pa": 1.0, "Torr": TORR,
}
T_UNITS: Dict[str, Tuple[float, float]] = {   # 名称 -> (倍率, 偏移)
    "K": (1.0, 0.0), "°C": (1.0, 273.15),
}

#: 浓度单位 -> 换算到 mol/m^3 的倍率
CONC_UNITS: Dict[str, float] = {
    "mol/m^3": 1.0,
    "mol/L": 1.0e3,
    "kmol/m^3": 1.0e3,
    "mol/cm^3": 1.0e6,
}

#: 摩尔分数类单位 -> 换算到摩尔分数的倍率
FRAC_UNITS: Dict[str, float] = {
    "Mole fraction X": 1.0,
    "Volume fraction %": 0.01,
    "ppm": 1.0e-6,
}


class StateError(ValueError):
    """状态设定失败（参数不合法、物种不存在等）。"""


# --------------------------------------------------------------------------
# 状态设定描述
# --------------------------------------------------------------------------
@dataclass
class StateSpec:
    """初始状态的完整描述（界面/命令行收集，交给 :func:`build_state`）。"""

    T: float = 1500.0                      # 温度 K
    P: float = ATM                         # 压力 Pa
    mode: str = "conc"                     # "conc" | "frac"
    unit: str = "mol/m^3"                  # mode=conc 时为 CONC_UNITS 的键
    values: Dict[str, float] = field(default_factory=dict)   # 物种 -> 数值
    pressure_rule: str = "conc"            # "conc" | "input"（仅 mode=conc 有效）

    def unit_label(self) -> str:
        return self.unit


@dataclass
class StateInfo:
    """:func:`build_state` 的结果：换算细节，用于界面提示和报告核对。"""

    T: float
    P_used: float                # 实际写入 Cantera 的压力 Pa
    P_calc: float                # 由浓度反算的压力 Pa
    scale: float                 # 浓度缩放因子（以压力为准时 != 1）
    X: np.ndarray                # 归一化摩尔分数
    c_mol_m3: np.ndarray         # 归一化后的浓度 mol/m^3
    rho: float                   # 密度 kg/m^3
    mean_mw: float               # 平均摩尔质量 kg/kmol
    sum_value: float             # 用户填写的原始数值之和
    active: List[int]            # 数值 > 0 的物种下标
    notices: List[str] = field(default_factory=list)

    @property
    def c_tot_mol_m3(self) -> float:
        return float(self.c_mol_m3.sum())

    @property
    def p_ratio(self) -> float:
        """反算压力与设定压力之比（以浓度为准时恒等于 1）。"""
        return self.P_calc / self.P_used if self.P_used > 0 else float("nan")


def to_pa(value: float, unit: str) -> float:
    if unit not in P_UNITS:
        raise StateError("Unsupported pressure unit: %s" % unit)
    return float(value) * P_UNITS[unit]


def to_kelvin(value: float, unit: str) -> float:
    if unit not in T_UNITS:
        raise StateError("Unsupported temperature unit: %s" % unit)
    scale, offset = T_UNITS[unit]
    return float(value) * scale + offset


def from_pa(pa: float, unit: str) -> float:
    return float(pa) / P_UNITS[unit]


# --------------------------------------------------------------------------
# 核心：构建状态
# --------------------------------------------------------------------------
def build_state(gas, spec: StateSpec) -> StateInfo:
    """按 ``spec`` 设定 ``gas`` 的状态，返回 :class:`StateInfo`。

    会直接把 ``gas.TPX`` 写成最终状态；物种名不存在时抛 :class:`StateError`。
    """
    if spec.mode not in ("conc", "frac"):
        raise StateError("Input mode must be 'conc' or 'frac'")
    if spec.T <= 0:
        raise StateError("Temperature must be > 0 K")
    if spec.mode == "frac" and spec.P <= 0:
        raise StateError("Pressure must be > 0")

    n = gas.n_species
    raw = np.zeros(n)
    notices: List[str] = []
    for name, value in spec.values.items():
        try:
            idx = gas.species_index(str(name))
        except Exception:
            raise StateError("Species not in mechanism: %s" % name)
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise StateError("Value for species %s could not be parsed" % name)
        if value < 0:
            notices.append("Value for species %s was negative, clipped to 0" % name)
            value = 0.0
        raw[idx] = value

    s = float(raw.sum())
    if s <= 0:
        raise StateError("All component values are zero; assign at least one component")

    if spec.mode == "conc":
        if spec.unit not in CONC_UNITS:
            raise StateError("Unsupported concentration unit: %s" % spec.unit)
        c = raw * CONC_UNITS[spec.unit]                 # mol/m^3
        c_tot = float(c.sum())
        X = c / c_tot
        c_written = c                                   # 归一化不改变浓度本身
        P_calc = c_tot * R_GAS * spec.T
        if spec.pressure_rule == "input":
            if spec.P <= 0:
                raise StateError("Pressure must be > 0 in pressure-fixed mode")
            P_used = spec.P
            scale = P_used / P_calc if P_calc > 0 else 1.0
            c_written = c * scale
            if abs(scale - 1.0) > 1e-9:
                notices.append(
                    "Pressure fixed: concentrations scaled by %.6g (ratio of target pressure %s to back-calculated pressure)"
                    % (scale, _fmt_pa(spec.P)))
        else:
            P_used = P_calc
            scale = 1.0
    else:
        if spec.unit not in FRAC_UNITS:
            raise StateError("Unsupported fraction unit: %s" % spec.unit)
        x = raw * FRAC_UNITS[spec.unit]
        s_x = float(x.sum())
        X = x / s_x
        P_used = spec.P
        P_calc = spec.P
        scale = 1.0
        c_written = X * (spec.P / (R_GAS * spec.T))
        if abs(s_x - 1.0) > 1e-6:
            notices.append("Sum of mole fractions is %.6g (not 1); normalized proportionally" % s_x)

    gas.TPX = float(spec.T), float(P_used), X

    return StateInfo(
        T=float(spec.T), P_used=float(P_used), P_calc=float(P_calc), scale=float(scale),
        X=gas.X.copy(), c_mol_m3=c_written.copy(),
        rho=float(gas.density), mean_mw=float(gas.mean_molecular_weight),
        sum_value=s, active=[int(i) for i in np.nonzero(raw > 0)[0]],
        notices=notices,
    )


def _fmt_pa(pa: float) -> str:
    return "%.6g atm" % (pa / ATM)


# --------------------------------------------------------------------------
# 预设体系（按当量比 φ 生成摩尔分数）
# --------------------------------------------------------------------------
#: 名称 -> (燃料, 每摩尔燃料的化学计量 O2, 稀释气, 每摩尔 O2 的稀释气)
PRESETS: Dict[str, Optional[Tuple[Optional[str], float, Optional[str], float]]] = {
    "— Custom —": None,
    "CH4 / Air": ("CH4", 2.0, "N2", 3.76),
    "H2 / Air": ("H2", 0.5, "N2", 3.76),
    "CO / Air": ("CO", 0.5, "N2", 3.76),
    "C3H8 / Air": ("C3H8", 5.0, "N2", 3.76),
    "CH3OH / Air": ("CH3OH", 1.5, "N2", 3.76),
    "C2H4 / Air": ("C2H4", 3.0, "N2", 3.76),
    "C2H6 / Air": ("C2H6", 3.5, "N2", 3.76),
    "CH4 / Pure O2": ("CH4", 2.0, None, 0.0),
    "H2 / Pure O2": ("H2", 0.5, None, 0.0),
    "Pure CH4 (pyrolysis)": ("CH4", 0.0, None, 0.0),
    "Pure H2 (pyrolysis)": ("H2", 0.0, None, 0.0),
    "Pure N2 (inert reference)": (None, 0.0, "N2", 3.76),
}


def preset_recipe(name: str, phi: float = 1.0) -> Dict[str, float]:
    """把预设体系 + 当量比 ``phi`` 展开成摩尔比字典。

    ``phi = 1`` 为化学计量比；``phi < 1`` 富燃（燃料相对过量）。
    返回的是**相对摩尔比**，后续再按需要折算成摩尔分数或浓度。
    """
    if name not in PRESETS or PRESETS[name] is None:
        return {}
    if phi <= 0:
        raise StateError("Equivalence ratio phi must be > 0")
    fuel, stoich_o2, diluent, ratio = PRESETS[name]      # type: ignore[misc]
    recipe: Dict[str, float] = {}
    if fuel:
        recipe[fuel] = 1.0
    o2 = (stoich_o2 / phi) if stoich_o2 > 0 else 0.0
    if o2 > 0:
        recipe["O2"] = o2
        if diluent and ratio > 0:
            recipe[diluent] = o2 * ratio
    elif diluent and not fuel:
        recipe[diluent] = 1.0
    return recipe


def recipe_to_x(recipe: Dict[str, float]) -> Dict[str, float]:
    """把摩尔比字典归一化成摩尔分数字典。"""
    s = float(sum(recipe.values()))
    if s <= 0:
        return {}
    return {k: v / s for k, v in recipe.items()}


def recipe_to_values(recipe: Dict[str, float], T: float, P: float,
                     mode: str, unit: str) -> Dict[str, float]:
    """把摩尔比字典折算成「按当前 T、P 的浓度/摩尔分数」数值字典。"""
    X = recipe_to_x(recipe)
    if not X:
        return {}
    if mode == "frac":
        factor = 1.0 / FRAC_UNITS[unit]
        return {k: v * factor for k, v in X.items()}
    c_tot = P / (R_GAS * T)                     # mol/m^3
    factor = CONC_UNITS[unit]
    return {k: v * c_tot / factor for k, v in X.items()}


def dilution_split(recipe: Dict[str, float], T: float, P: float,
                   mode: str, unit: str) -> Dict[str, float]:
    """返回把剩余的部分用 N₂ 补足到设定压力所需的 N₂ 数值（可能为 0）。"""
    X = recipe_to_x(recipe)
    if not X:
        return {}
    if mode == "frac":
        used = sum(X.values())
        rest = max(0.0, 1.0 - used)
        return {"N2": rest / FRAC_UNITS[unit]} if rest > 0 else {}
    c_tot = P / (R_GAS * T)
    used = sum(X.values()) * c_tot
    rest = max(0.0, c_tot - used)
    return {"N2": rest / CONC_UNITS[unit]} if rest > 0 else {}


# --------------------------------------------------------------------------
# 便捷查询
# --------------------------------------------------------------------------
def concentration_table(gas, c_mol_m3: np.ndarray) -> List[Tuple[str, float, float, float]]:
    """返回 ``(物种, 摩尔分数, 浓度 mol/m^3, 浓度 mol/L)`` 列表（仅非零项）。"""
    out = []
    for i in range(gas.n_species):
        if c_mol_m3[i] > 0:
            out.append((gas.species_name(i), float(gas.X[i]),
                        float(c_mol_m3[i]), float(c_mol_m3[i]) / 1000.0))
    return out
