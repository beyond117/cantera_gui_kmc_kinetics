# -*- coding: utf-8 -*-
"""
Cantera-KMC
===========

一个基于 Cantera 机理文件（YAML）与 Gillespie 随机模拟算法（SSA）的
气相反应动力学蒙特卡洛（kinetic Monte Carlo, kMC）模拟内核。

主要模块
--------
``kmc.mechanism`` : 读取 Cantera YAML 机理，构建不可逆反应通道与随机速率常数。
``kmc.engine``    : Gillespie 直接法（Direct Method）kMC 抽样引擎。
``kmc.report``    : 模拟结果统计与文本/CSV 报告输出。
"""

from .mechanism import (
    Mechanism, MechanismError, R_GAS, N_AVOGADRO,
    KMOL_PER_MOL, N_AVOGADRO_KMOL,
)
from .engine import KMCEngine, KMCResult, KMCConfig
from .report import (
    build_text_report,
    save_text_report,
    save_csv,
    select_report_species,
)

__all__ = [
    "Mechanism",
    "MechanismError",
    "R_GAS",
    "N_AVOGADRO",
    "KMOL_PER_MOL",
    "N_AVOGADRO_KMOL",
    "KMCEngine",
    "KMCResult",
    "KMCConfig",
    "build_text_report",
    "save_text_report",
    "save_csv",
    "select_report_species",
]

__version__ = "1.0.0"
