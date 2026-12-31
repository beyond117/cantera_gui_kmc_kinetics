#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-Kinetics —— 基于 Cantera 机理文件的气相反应动力学计算内核
==================================================================

本包提供两件事：

1. :mod:`kinetics.mixture` —— 把「温度 + 压力 + 各组分浓度（或摩尔分数）」
   准确地转换为 Cantera 气相状态；
2. :mod:`kinetics.reactor` —— 在此基础上做**确定性**反应动力学时间积分
   （定容/定压 × 等温/绝热四种配置），输出反应产物分布随时间的变化。

:mod:`kinetics.report` 负责把结果写成文本报告、CSV 与曲线图。

最小用法::

    from kinetics import Mechanism, StateSpec, ReactorConfig, ReactorRun

    mech = Mechanism("data/gri30.yaml")
    spec = StateSpec(T=1500.0, P=101325.0, mode="conc", unit="mol/m^3",
                     values={"CH4": 0.764, "O2": 1.528, "N2": 5.746})
    cfg = ReactorConfig(kind="const_volume", energy="on", t_end=1.0e-2)
    res = ReactorRun(mech.path, spec, cfg).run()
    print(res.Tf, res.Xf)
"""

from __future__ import annotations

import os

from .mixture import (                          # noqa: F401
    ATM, BAR, TORR, R_GAS, N_AVOGADRO, KMOL_PER_MOL, N_AVOGADRO_KMOL,
    P_UNITS, T_UNITS, CONC_UNITS, FRAC_UNITS, PRESETS,
    StateError, StateSpec, StateInfo, build_state,
    preset_recipe, recipe_to_x, recipe_to_values, dilution_split,
    concentration_table, to_pa, to_kelvin, from_pa,
)
from .reactor import (                          # noqa: F401
    KINDS, ENERGIES, EQ_MODE,
    ReactorConfig, KineticsResult, ReactorRun,
)
from .report import (                           # noqa: F401
    build_text_report, save_text_report, save_csv,
    make_figure, save_plot, select_report_species,
)

__version__ = "1.0.0"

__all__ = [
    "Mechanism", "MechanismError",
    "StateSpec", "StateInfo", "StateError", "build_state",
    "ReactorConfig", "KineticsResult", "ReactorRun",
    "build_text_report", "save_text_report", "save_csv",
    "make_figure", "save_plot", "select_report_species",
    "ATM", "BAR", "TORR", "R_GAS", "N_AVOGADRO", "KMOL_PER_MOL",
    "P_UNITS", "T_UNITS", "CONC_UNITS", "FRAC_UNITS", "PRESETS",
    "preset_recipe", "recipe_to_x", "recipe_to_values", "dilution_split",
    "concentration_table", "to_pa", "to_kelvin", "from_pa",
]


class MechanismError(ValueError):
    """机理文件无法读取或内容不完整。"""


class Mechanism:
    """Cantera YAML 机理文件的轻量包装（供界面显示机理信息）。"""

    def __init__(self, path: str):
        self.path = os.path.abspath(str(path))
        if not os.path.isfile(self.path):
            raise MechanismError("Mechanism file not found: %s" % self.path)
        import cantera as ct
        try:
            gas = ct.Solution(self.path)
        except Exception as exc:
            raise MechanismError("Could not parse mechanism: %s\n%s" % (self.path, exc))
        self.species_names = list(gas.species_names)
        self.n_species = int(gas.n_species)
        self.n_reactions = int(gas.n_reactions)
        self.element_names = list(gas.element_names)
        self.molecular_weights = gas.molecular_weights.copy()   # kg/kmol
        self.phase_name = str(gas.name)
        self.reactions = list(gas.reactions())

    def species_index(self, name: str) -> int:
        return self.species_names.index(name)

    def summary(self) -> dict:
        revesible = sum(1 for r in self.reactions if getattr(r, "reversible", False))
        return {
            "path": self.path,
            "phase_name": self.phase_name,
            "n_species": self.n_species,
            "n_reactions": self.n_reactions,
            "n_reversible": revesible,
            "n_irreversible": self.n_reactions - revesible,
            "elements": self.element_names,
            "species": self.species_names,
        }

    def __repr__(self) -> str:
        return "<Mechanism %s: %d species / %d reactions>" % (
            os.path.basename(self.path), self.n_species, self.n_reactions)
