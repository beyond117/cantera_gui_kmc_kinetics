# -*- coding: utf-8 -*-
"""
kmc.mechanism
=============

把 Cantera 的 YAML 机理（如 ``gri30.yaml``）转换成蒙特卡洛抽样所需的数据结构。

核心思想
--------
1. 每个（可逆的）总包反应被拆成 **两个不可逆反应通道**：正向通道与逆向通道。
   不可逆反应只有一个正向通道。
2. 每个通道记录：反应物及反应级数、净化学计量数变化向量、分子数（molecularity）。
3. 速率常数不自己拟合，而是在给定状态 ``(T, 总浓度, 组成)`` 下直接向 Cantera 索取
   ``forward_rate_constants`` / ``reverse_rate_constants``。这样 **三体反应
   (three-body) 与压力相关 falloff 反应 (Troe / Lindemann) 的 [M] 依赖关系
   由 Cantera 精确处理**，无需任何额外近似。

随机（蒙特卡洛）速率常数
------------------------
对一个分子数为 :math:`n_i`、体积为 V 的体系，通道 μ 的倾向函数（propensity）

.. math::

    a_\\mu = k_\\mu \\frac{\\prod_i (n_i)_{\\nu'_i}}{(N_A^{\\rm kmol} V)^{\\,m-1}} ,
    \\qquad m = \\sum_i \\nu'_i ,

其中 :math:`(n)_{\\nu} = n(n-1)\\cdots(n-\\nu+1)` 为下降阶乘。

**量纲约定（重要）**：Cantera 的 SI 内部单位以 **kmol** 为物质量基准 —— 它的
``concentrations`` 是 kmol/m³、``net_production_rates`` 是 kmol/m³/s，
``forward_rate_constants`` 因而也是 kmol 基准（一级 1/s，二级 m³/kmol/s，
三级 m⁶/kmol²/s）。因此上面分母中的阿伏伽德罗常数必须取
:math:`N_A^{\\rm kmol} = 6.02214076\\times10^{26}`（每 kmol），
即有效摩尔体积为 :math:`1000\\,N_A V`；用每 mol 的常数会使双分子通道
快 1000 倍、三分子通道快 10⁶ 倍。

这一形式同时保证：反应物分子数不足时倾向函数自动为零，分子数不会变为负数。
"""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    import cantera as ct
except Exception as exc:  # pragma: no cover - 环境缺失时给出可读提示
    raise ImportError(
        "This package requires Cantera; install it first: pip install cantera\nOriginal error: %s" % exc
    ) from exc


# --------------------------------------------------------------------------
# 物理常数（统一使用 SI 单位：mol / m / s / K）
# --------------------------------------------------------------------------
R_GAS = 8.31446261815324          # 摩尔气体常数, J/(mol*K)
N_AVOGADRO = 6.02214076e23        # 阿伏伽德罗常数, 1/mol
KMOL_PER_MOL = 1000.0             # 1 kmol = 1000 mol
N_AVOGADRO_KMOL = N_AVOGADRO * KMOL_PER_MOL   # 阿伏伽德罗常数, 1/kmol


class MechanismError(RuntimeError):
    """机理文件读取或解析失败。"""


class Mechanism:
    """Cantera 机理的蒙特卡洛化封装。

    Parameters
    ----------
    yaml_path : str
        Cantera YAML 机理文件路径（如 ``gri30.yaml``）。

    Attributes
    ----------
    species_names : list[str]
        机理中的全部物种名。
    n_species : int
        物种数。
    n_channels : int
        不可逆反应通道总数（正向 + 逆向）。
    """

    #: 单个通道最多允许的分子数
    MAX_MOLECULARITY = 6

    def __init__(self, yaml_path: str):
        self.path = os.path.abspath(str(yaml_path))
        if not os.path.isfile(self.path):
            raise MechanismError("Mechanism file not found: %s" % self.path)
        try:
            self.gas = ct.Solution(self.path)
        except Exception as exc:
            raise MechanismError(
                "Cantera could not parse mechanism %s: %s" % (self.path, exc)
            ) from exc

        self.species_names: List[str] = list(self.gas.species_names)
        self.n_species: int = int(self.gas.n_species)
        self.n_reactions: int = int(self.gas.n_reactions)
        self._index: Dict[str, int] = {s: i for i, s in enumerate(self.species_names)}

        # 倾向函数计算的复用缓冲区（惰性分配）
        self._buf0: np.ndarray | None = None
        self._buf1: np.ndarray | None = None
        self._buf2: np.ndarray | None = None
        self._scale_nav: float | None = None
        self._scales: List[float] = []

        self._build_channels()

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    @staticmethod
    def mole_fractions(counts: Sequence[float]) -> np.ndarray:
        """分子数向量 -> 摩尔分数向量。"""
        n = np.asarray(counts, dtype=np.float64)
        total = float(n.sum())
        if total <= 0:
            raise ValueError("Total molecule count must be > 0")
        return n / total

    def _side_species(self, side: dict) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """把一侧的 ``{物种: 系数}`` 转换为 ``(反应级数元组, 物种下标元组)``。

        按反应级数降序排列。Cantera 3.x 的 ``reaction.reactants`` 已把三体/falloff
        的 M 排除在外，因此这里只需筛掉不属于本机理的键。
        """
        pairs = []
        for name, coeff in side.items():
            if name in self._index:
                value = int(round(float(coeff)))
                if value > 0:
                    pairs.append((value, self._index[name]))
        pairs.sort(key=lambda p: (-p[0], p[1]))
        orders = tuple(p[0] for p in pairs)
        idx = tuple(p[1] for p in pairs)
        return orders, idx

    # ------------------------------------------------------------------
    # 机理解析
    # ------------------------------------------------------------------
    def _build_channels(self) -> None:
        index = self._index
        nsp = self.n_species

        raw: List[dict] = []
        for ri, rxn in enumerate(self.gas.reactions()):
            reversible = bool(rxn.reversible)

            net = np.zeros(nsp, dtype=np.int64)
            for name, coeff in rxn.products.items():
                if name in index:
                    net[index[name]] += int(round(float(coeff)))
            for name, coeff in rxn.reactants.items():
                if name in index:
                    net[index[name]] -= int(round(float(coeff)))

            fwd_orders, fwd_idx = self._side_species(rxn.reactants)
            rev_orders, rev_idx = self._side_species(rxn.products)

            # 三体反应（three-body-Arrhenius）的速率常数是**原始** Arrhenius 值，
            # 不含 [M] 因子（实测 forward_rate_constants == r.rate(T)），
            # 因此速率定律为 R = k_raw * prod[反应物] * [M]_eff。
            # 这里预先算出每个物种的第三体效率 eps_i，使 [M]_eff = sum_i eps_i * c_i。
            #   · 通用第三体 M：未列出的物种效率取 1
            #   · 具名第三体（如 H + O2 + O2）：只有该物种效率为 1，其余为 0
            tb_eps = None
            if str(rxn.reaction_type) == "three-body-Arrhenius":
                tb_eps = np.zeros(nsp, dtype=np.float64)
                tbody = rxn.third_body
                tb_name = getattr(tbody, "name", None)
                eff = getattr(tbody, "efficiencies", None) or {}
                if tb_name in (None, "M"):
                    tb_eps[:] = 1.0
                    for nm, ev in eff.items():
                        if nm in index:
                            tb_eps[index[nm]] = float(ev)
                else:
                    for nm, ev in eff.items():
                        if nm in index:
                            tb_eps[index[nm]] = float(ev)
                    if tb_name in index and tb_eps[index[tb_name]] == 0.0:
                        tb_eps[index[tb_name]] = 1.0

            common = dict(
                rxn_index=ri,
                equation=str(rxn.equation).strip(),
                reversible=reversible,
                third_body=rxn.third_body is not None,
                falloff=str(rxn.reaction_type).startswith("falloff"),
                reaction_type=str(rxn.reaction_type),
                reaction_object=rxn,
                tb_eps=tb_eps,
            )
            if len(fwd_orders) > 0:
                raw.append(dict(common, direction=1, orders=fwd_orders,
                                species=fwd_idx, delta=net))
            if reversible and len(rev_orders) > 0:
                raw.append(dict(common, direction=-1, orders=rev_orders,
                                species=rev_idx, delta=-net))

        if not raw:
            raise MechanismError("No usable elementary channels in mechanism: %s" % self.path)

        # 按“反应级数模式”分组：同模式的通道在数组中连续排列，便于向量化计算。
        grouped: Dict[tuple, List[dict]] = {}
        for ch in raw:
            grouped.setdefault(ch["orders"], []).append(ch)

        self.groups: List[dict] = []
        ch_rxn: List[int] = []
        ch_dir: List[int] = []
        ch_orders: List[tuple] = []
        ch_tbeps: List[object] = []
        ch_equation: List[str] = []
        ch_third: List[bool] = []
        ch_falloff: List[bool] = []
        ch_type: List[str] = []
        delta_idx: List[int] = []
        delta_val: List[float] = []
        delta_start: List[int] = []
        delta_end: List[int] = []

        cursor = 0
        for orders in sorted(grouped.keys()):
            members = grouped[orders]
            # 分子数（molecularity）是**反应级数之和** Σν'，不是反应物种类数！
            # 例如 `2 O + M` 的 orders=(2,)，分子数为 2；若误用种类数(1)，
            # 倾向函数会少除一个 (N_A^kmol V)，速率被放大 ~10^7 倍。
            m = int(sum(orders))
            if m > self.MAX_MOLECULARITY:
                raise MechanismError(
                    "Channel with molecularity %d exceeds the supported maximum %d: %s"
                    % (m, self.MAX_MOLECULARITY, members[0]["equation"])
                )

            # idx 的宽度 = orders 的**元素个数**（反应物"槽位"数），
            # 与分子数 m = Σν' 是两个不同的量，切勿混用。
            n_slots = len(orders)
            idx = np.empty((len(members), n_slots), dtype=np.intp)

            # 相同反应级数的“块”（下降阶乘按块分组计算）
            blocks = []
            pos = 0
            while pos < n_slots:
                order = orders[pos]
                end = pos
                while end < n_slots and orders[end] == order:
                    end += 1
                blocks.append((int(order), pos, end))
                pos = end

            for row, ch in enumerate(members):
                idx[row, :] = ch["species"]
                ch_orders.append(ch["orders"])
                ch_tbeps.append(ch["tb_eps"])
                ch_rxn.append(ch["rxn_index"])
                ch_dir.append(ch["direction"])
                ch_equation.append(ch["equation"])
                ch_third.append(ch["third_body"])
                ch_falloff.append(ch["falloff"])
                ch_type.append(ch["reaction_type"])

                delta_start.append(len(delta_idx))
                for si in np.nonzero(ch["delta"])[0]:
                    delta_idx.append(int(si))
                    delta_val.append(float(ch["delta"][si]))
                delta_end.append(len(delta_idx))

            self.groups.append(
                dict(orders=orders, m=m, start=cursor, end=cursor + len(members),
                     idx=idx, blocks=blocks)
            )
            cursor += len(members)

        self.n_channels: int = cursor
        self.ch_rxn = np.asarray(ch_rxn, dtype=np.intp)
        self.ch_dir = np.asarray(ch_dir, dtype=np.int8)
        # --- 第三体（three-body）通道的 [M]_eff 系数矩阵 ---
        tb_rows = [i for i, e in enumerate(ch_tbeps) if e is not None]
        if tb_rows:
            mat = np.zeros((len(tb_rows), nsp), dtype=np.float64)
            for r, i in enumerate(tb_rows):
                mat[r, :] = ch_tbeps[i]
            self._tb_channels = np.asarray(tb_rows, dtype=np.intp)
            self._tb_eps_mat = mat
        else:  # pragma: no cover
            self._tb_channels = np.empty(0, dtype=np.intp)
            self._tb_eps_mat = np.zeros((0, nsp), dtype=np.float64)
        self.n_three_body_channels: int = int(self._tb_channels.size)

        # 必须与上面按“分组顺序”写出的通道数组同序（raw 是反应顺序，不能用）
        self.ch_orders: List[tuple] = ch_orders
        # 每个通道的分子数（反应级数之和），供外部核对与报告使用
        self.ch_molecularity = np.asarray([sum(o) for o in ch_orders], dtype=np.intp)
        self.ch_equation: List[str] = ch_equation
        self.ch_third_body = np.asarray(ch_third, dtype=bool)
        self.ch_falloff = np.asarray(ch_falloff, dtype=bool)
        self.ch_reaction_type: List[str] = ch_type

        self.delta_idx = np.asarray(delta_idx, dtype=np.intp)
        self.delta_val = np.asarray(delta_val, dtype=np.float64)
        self.delta_start = np.asarray(delta_start, dtype=np.intp)
        self.delta_end = np.asarray(delta_end, dtype=np.intp)

        # 通道 -> 可读标签
        self.ch_labels = [
            "%s  [%s]" % (eq, "F" if d > 0 else "R")
            for eq, d in zip(ch_equation, ch_dir)
        ]

        # 通道 -> 速率常数数组中的下标。
        # 约定：k[k < n_reactions] 为正向速率常数，k[k >= n_reactions] 为逆向。
        ch_dir_arr = np.asarray(ch_dir, dtype=np.int8)
        self.ch_src = np.where(ch_dir_arr > 0, self.ch_rxn, self.ch_rxn + self.n_reactions)
        self._kk = np.empty(2 * self.n_reactions, dtype=np.float64)

        # 最大分子数，用于预计算 (N_A V)^{-(m-1)} 标度
        self.max_molecularity: int = max(g["m"] for g in self.groups)

    # ------------------------------------------------------------------
    # 速率常数
    # ------------------------------------------------------------------
    def rate_constants(self, T: float, total_conc: float,
                       X: Sequence[float]) -> np.ndarray:
        """返回当前状态下全部通道的 SI 速率常数 k（长度 = ``n_channels``）。

        Parameters
        ----------
        T : float
            温度，K。
        total_conc : float
            体系总摩尔浓度，mol/m³。
        X : array_like
            摩尔分数向量（长度 = ``n_species``）。
        """
        # 由总浓度反推压力，使 Cantera 内部的 [M] 与定容盒子中的真实值一致，
        # 从而三体反应与 falloff 反应的速率常数是精确的。
        P = float(total_conc) * R_GAS * float(T)
        self.gas.TPX = float(T), P, np.asarray(X, dtype=np.float64)

        n_r = self.n_reactions
        kk = self._kk
        kk[:n_r] = self.gas.forward_rate_constants
        kk[n_r:] = self.gas.reverse_rate_constants

        k = np.take(kk, self.ch_src)
        np.nan_to_num(k, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(k, 0.0, out=k)
        return k

    # ------------------------------------------------------------------
    # 倾向函数
    # ------------------------------------------------------------------
    def propensities(self, n_counts: np.ndarray, k: np.ndarray, nav: float,
                     out: np.ndarray | None = None) -> np.ndarray:
        """计算全部通道的倾向函数 a（单位：事件/秒）。

        Parameters
        ----------
        n_counts : ndarray
            各物种的分子数（float64，取值恒为整数）。
        k : ndarray
            各通道的 SI 速率常数。
        nav : float
            :math:`N_A V`，单位 m³/mol（用于浓度与体积换算的每 mol 标度）。
            本函数内部会乘以 1000 换算到 Cantera 的 kmol 基准，
            详见模块文档的"量纲约定"。
        out : ndarray, optional
            输出缓冲区，避免每步重复分配内存。

        Notes
        -----
        这是整个抽样循环最热的函数：全部运算都写成 ``numpy`` 的原地（``out=``）
        形式，避免每一步为 600 多个通道反复申请/释放内存。
        """
        a = np.empty(self.n_channels, dtype=np.float64) if out is None else out

        # Cantera 的速率常数是 kmol 基准，而 nav 是每 mol 标度：
        # 有效摩尔体积 = N_A^{kmol} V = 1000 * (N_A V)。
        nav_kmol = float(nav) * KMOL_PER_MOL
        if self._scale_nav != nav:
            self._scales = [nav_kmol ** (-(g["m"] - 1)) for g in self.groups]
            self._scale_nav = float(nav)
        scales = self._scales
        if self._buf0 is None or self._buf0.size < self.n_channels:
            self._buf0 = np.empty(self.n_channels, dtype=np.float64)
            self._buf1 = np.empty(self.n_channels, dtype=np.float64)
            self._buf2 = np.empty(self.n_channels, dtype=np.float64)

        # 三体通道补上 [M]_eff 因子：
        #   R = k_raw * prod[反应物] * [M]_eff ,
        #   [M]_eff (kmol/m^3) = sum_i eps_i * n_i / nav_kmol
        # 实现上先把 sum_i eps_i*n_i（分子数计）算出来，再统一除以 nav_kmol。
        if self._tb_channels.size:
            mfac = self._tb_eps_mat @ n_counts
            mfac *= 1.0 / nav_kmol

        take = np.take
        for gi, g in enumerate(self.groups):
            idx = g["idx"]
            start, end = g["start"], g["end"]
            ng = end - start
            f = self._buf0[:ng]
            tmp = self._buf1[:ng]
            fset = False
            for order, c0, c1 in g["blocks"]:
                if c1 - c0 == 1:
                    # 单个物种的下降阶乘：n (n-1) ... (n-order+1)
                    take(n_counts, idx[:, c0], out=tmp)
                    if order == 1:
                        block = tmp
                        if fset:
                            np.multiply(f, block, out=f)
                        else:
                            f[:] = block
                            fset = True
                        continue
                    block = self._buf2[:ng]
                    np.copyto(block, tmp)
                    for t in range(1, order):
                        np.subtract(tmp, float(t), out=tmp)
                        np.multiply(block, tmp, out=block)
                    if fset:
                        np.multiply(f, block, out=f)
                    else:
                        f[:] = block
                        fset = True
                else:
                    # 多个物种、每个反应级数相同：(n_a)(n_b)...
                    acc = self._buf2[:ng]
                    for c in range(c0, c1):
                        take(n_counts, idx[:, c], out=tmp)
                        if order == 1:
                            if c == c0:
                                np.copyto(acc, tmp)
                            else:
                                np.multiply(acc, tmp, out=acc)
                        else:
                            for t in range(1, order):
                                np.subtract(tmp, float(t), out=tmp)
                            if c == c0:
                                np.copyto(acc, tmp)
                            else:
                                np.multiply(acc, tmp, out=acc)
                    if fset:
                        np.multiply(f, acc, out=f)
                    else:
                        f[:] = acc
                        fset = True
            np.multiply(f, k[start:end], out=a[start:end])
            np.multiply(a[start:end], scales[gi], out=a[start:end])
        if self._tb_channels.size:
            a[self._tb_channels] *= mfac

        return a

    # ------------------------------------------------------------------
    # 元信息
    # ------------------------------------------------------------------
    def summary(self) -> dict:
        fwd = int(np.count_nonzero(self.ch_dir > 0))
        rev = int(np.count_nonzero(self.ch_dir < 0))
        return dict(
            path=self.path,
            n_species=self.n_species,
            n_reactions=self.n_reactions,
            n_channels=self.n_channels,
            n_forward=fwd,
            n_reverse=rev,
            n_third_body=int(np.count_nonzero(self.ch_third_body)),
            n_falloff=int(np.count_nonzero(self.ch_falloff)),
            # 需要显式乘 [M] 的通道（three-body-Arrhenius）：
            # Cantera 对这类反应返回的是不含 [M] 的原始速率常数。
            n_three_body_m=int(self.n_three_body_channels),
        )
