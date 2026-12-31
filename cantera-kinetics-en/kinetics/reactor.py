#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
反应动力学计算内核：0-D 均相气相反应器
======================================

在 Cantera 提供的 0-D 反应器上做**确定性**反应动力学计算（时间积分），
四种配置全覆盖：

==============  ==================================  ==================
反应器           Cantera 类                           能量模式
==============  ==================================  ==================
定容–绝热        ``IdealGasReactor``                 ``energy="on"``
定容–等温        ``IdealGasReactor``                 ``energy="off"``
定压–绝热        ``IdealGasConstPressureReactor``    ``energy="on"``
定压–等温        ``IdealGasConstPressureReactor``    ``energy="off"``
==============  ==================================  ==================

物理模型
--------
* 均相、充分混合、无空间梯度；
* “定容”指体系体积恒定（Cantera 的 ``IdealGasReactor`` 体积初始为 1 m³，
  反应不改变体积）；“定压”指体系压力恒定，体积随分子数与温度变化
  （``IdealGasConstPressureReactor``）；
* “绝热”指与外界无热交换，温度随反应热变化，对应的守恒量是内能（定容）
  或焓（定压）；“等温”指温度强行保持初值，相当于有一个理想恒温浴；
* 每种配置都有一个**独立于时间积分的平衡参考**可用于交叉验证：

  ============  ===============  ==================
  配置           守恒量            平衡求解模式
  ============  ===============  ==================
  定容–绝热      内能 U            ``equilibrate("UV")``
  定容–等温      温度 T            ``equilibrate("TV")``
  定压–绝热      焓 H               ``equilibrate("HP")``
  定压–等温      温度 T、压力 P     ``equilibrate("TP")``
  ============  ===============  ==================

分块推进
--------
图形界面不使用后台线程（部分 Tk 构建在多线程下会崩溃），而是通过
``begin()`` / ``advance(budget)`` / ``finalize()`` 三个接口**分块推进**，
由 Tk 的 ``after()`` 分帧驱动；``run()`` 则是一次性算完的便捷接口。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mixture import (
    StateInfo, StateSpec, StateError, build_state,
    KMOL_PER_MOL, R_GAS,
)

# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------
KINDS = {
    "const_volume": "Constant volume (IdealGasReactor)",
    "const_pressure": "Constant pressure (IdealGasConstPressureReactor)",
}
ENERGIES = {
    "on": "Adiabatic (energy conserved, T evolves)",
    "off": "Isothermal (T held at initial value)",
}
#: 反应类型 -> 报告中使用的短名
TYPE_SHORT = {
    "Arrhenius": "Arrhenius",
    "three-body-Arrhenius": "3-body",
    "falloff-Troe": "falloff-Troe",
    "falloff-Lindemann": "falloff-Lindemann",
    "Chebyshev": "Chebyshev",
    "plog": "Plog",
    "Blowers-Masel": "Blowers-Masel",
}

#: (反应器, 能量) -> equilibrate 的模式
EQ_MODE = {
    ("const_volume", "on"): "UV",
    ("const_volume", "off"): "TV",
    ("const_pressure", "on"): "HP",
    ("const_pressure", "off"): "TP",
}


@dataclass
class ReactorConfig:
    """反应器与积分的全部设置。"""

    kind: str = "const_volume"       # const_volume | const_pressure
    energy: str = "on"               # on=绝热 | off=等温
    t_end: float = 1.0e-2            # 积分终点 s；<= 0 表示自动积分至平衡
    t_max: float = 1.0e4             # 自动模式的积分上限 s
    n_points: int = 400              # 采样点数（不含 t=0 初态行）
    grid: str = "log"                # log | linear
    rtol: float = 1.0e-9             # 求解器相对容差
    atol: float = 1.0e-20            # 求解器绝对容差
    max_time_step: float = 0.0       # 0 = 不限（交给求解器自适应）

    def kind_label(self) -> str:
        return KINDS.get(self.kind, self.kind)

    def energy_label(self) -> str:
        return ENERGIES.get(self.energy, self.energy)

    def eq_mode(self) -> str:
        return EQ_MODE[(self.kind, self.energy)]

    def validate(self) -> None:
        if self.kind not in KINDS:
            raise StateError("Unknown reactor type: %s" % self.kind)
        if self.energy not in ENERGIES:
            raise StateError("Unknown energy mode: %s" % self.energy)
        if self.grid not in ("log", "linear"):
            raise StateError("Unknown time grid: %s" % self.grid)
        if self.n_points < 2:
            raise StateError("At least 2 sampling points are required")
        if self.t_end > 0 and self.t_end <= 0:
            raise StateError("End point must be > 0, or left empty for automatic")
        if self.rtol <= 0 or self.atol <= 0:
            raise StateError("Integration tolerance must be > 0")


# --------------------------------------------------------------------------
# 结果
# --------------------------------------------------------------------------
@dataclass
class KineticsResult:
    """一次完整计算的产物：时间序列 + 统计 + 反应速率 + 平衡参考。"""

    species_names: List[str]
    t: np.ndarray                    # (n,)      s
    T: np.ndarray                    # (n,)      K
    P: np.ndarray                    # (n,)      Pa
    rho: np.ndarray                  # (n,)      kg/m^3
    volume: np.ndarray               # (n,)      m^3
    u_mass: np.ndarray               # (n,)      J/kg    比内能
    h_mass: np.ndarray               # (n,)      J/kg    比焓
    mean_mw: np.ndarray              # (n,)      kg/kmol
    mw_species: np.ndarray = field(default_factory=lambda: np.zeros(0))
    X: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))                    # (n, nsp)  摩尔分数
    c_mol_m3: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    elements: List[str] = field(default_factory=list)
    element_abundance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    activity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    config: Optional[ReactorConfig] = None
    state: Optional[StateInfo] = None
    mech_path: str = ""
    n_reactions: int = 0
    notices: List[str] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)
    reactions: Dict[str, List[Dict[str, object]]] = field(default_factory=dict)
    equilibrium: Dict[str, object] = field(default_factory=dict)

    # ---------------------------------------------------------------- 便捷量
    @property
    def n_samples(self) -> int:
        return int(self.t.size)

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if self.t.size else 0.0

    @property
    def X0(self) -> np.ndarray:
        return self.X[0]

    @property
    def Xf(self) -> np.ndarray:
        return self.X[-1]

    @property
    def T0(self) -> float:
        return float(self.T[0])

    @property
    def Tf(self) -> float:
        return float(self.T[-1])

    @property
    def T_max(self) -> float:
        return float(self.T.max())

    @property
    def c0_mol_m3(self) -> np.ndarray:
        return self.c_mol_m3[0]

    @property
    def cf_mol_m3(self) -> np.ndarray:
        return self.c_mol_m3[-1]

    def index_of(self, name: str) -> int:
        return self.species_names.index(name)

    def species_curve(self, name: str) -> np.ndarray:
        return self.X[:, self.index_of(name)]

    def concentration_curve(self, name: str) -> np.ndarray:
        return self.c_mol_m3[:, self.index_of(name)]

    def peak_X(self) -> np.ndarray:
        return self.X.max(axis=0)

    def active_index(self) -> int:
        """变化最快的采样点（点火/最活跃时刻）在时间序列中的下标。"""
        if self.activity.size == 0:
            return 0
        return int(np.argmax(self.activity))


# --------------------------------------------------------------------------
# 引擎
# --------------------------------------------------------------------------
class ReactorRun:
    """分块推进的时间积分器；同一实例只服务于一次计算。"""

    def __init__(self, mech_path: str, spec: StateSpec, config: ReactorConfig):
        config.validate()
        self.mech_path = str(mech_path)
        self.spec = spec
        self.cfg = config

        self.gas = None
        self.reactor = None
        self.net = None
        self.info: Optional[StateInfo] = None

        self.t_end = float("nan")
        self._phase = "init"          # init | probe | sample | done
        self._reset_records()
        self._grid: List[float] = []
        self._idx = 0
        self._probe_t = 0.0
        self._probe_prev: Optional[Tuple[float, float, np.ndarray]] = None
        self._probe_p: Optional[float] = None
        self._conv = 0
        self._wall0 = 0.0
        self.notices: List[str] = []
        self._elem_counts: List[List[Tuple[int, float]]] = []
        self._elements: List[str] = []

    # ------------------------------------------------------------- 初始化
    def _reset_records(self):
        self._t: List[float] = []
        self._T: List[float] = []
        self._P: List[float] = []
        self._rho: List[float] = []
        self._V: List[float] = []
        self._u: List[float] = []
        self._h: List[float] = []
        self._mw: List[float] = []
        self._X: List[np.ndarray] = []
        self._c: List[np.ndarray] = []
        self._el: List[np.ndarray] = []

    def _setup_reactor(self):
        """（重新）建立 gas / 反应器 / 积分网络，并把状态设到 t=0。"""
        import cantera as ct

        self.gas = ct.Solution(self.mech_path)
        self.info = build_state(self.gas, self.spec)
        kwargs = dict(energy=self.cfg.energy, clone=False)
        if self.cfg.kind == "const_pressure":
            self.reactor = ct.IdealGasConstPressureReactor(self.gas, **kwargs)
        else:
            self.reactor = ct.IdealGasReactor(self.gas, **kwargs)
        self.net = ct.ReactorNet([self.reactor])
        self.net.rtol = float(self.cfg.rtol)
        self.net.atol = float(self.cfg.atol)
        if self.cfg.max_time_step > 0:
            self.net.max_time_step = float(self.cfg.max_time_step)

        if not self._elements:
            self._elements = list(self.gas.element_names)
            counts: List[List[Tuple[int, float]]] = [[] for _ in self._elements]
            for i in range(self.gas.n_species):
                for k, e in enumerate(self._elements):
                    cnt = self.gas.n_atoms(i, e)
                    if cnt > 0:
                        counts[k].append((i, float(cnt)))
            self._elem_counts = counts

    def begin(self):
        """建立反应器并开始推进（此后反复调用 :meth:`advance`）。"""
        self._wall0 = time.time()
        self._reset_records()
        self._setup_reactor()
        self._record(0.0)
        if self.cfg.t_end > 0:
            self.t_end = float(self.cfg.t_end)
            self._build_grid()
            self._phase = "sample"
        else:
            self.t_end = float("nan")
            self._phase = "probe"
            self._probe_t = 0.0
            self._probe_prev = None
            self._probe_p = None
            self._conv = 0
            self._x0 = self.reactor.phase.X.copy()
            self._T0 = float(self.reactor.phase.T)
        return self

    # ------------------------------------------------------------- 记录
    def _record(self, t: float):
        ph = self.reactor.phase
        self._t.append(float(t))
        self._T.append(float(ph.T))
        self._P.append(float(ph.P))
        self._rho.append(float(ph.density))
        self._V.append(float(self.reactor.volume))
        self._u.append(float(ph.int_energy_mass))
        self._h.append(float(ph.enthalpy_mass))
        self._mw.append(float(ph.mean_molecular_weight))
        self._X.append(ph.X.copy())
        self._c.append(ph.concentrations.copy() * KMOL_PER_MOL)   # kmol/m^3 -> mol/m^3
        self._el.append(self._element_abundance(ph))

    def _element_abundance(self, ph) -> np.ndarray:
        """单位质量混合物中每种元素的物质的量（mol/kg），应严格守恒。"""
        X = ph.X
        out = np.empty(len(self._elements))
        for k, items in enumerate(self._elem_counts):
            acc = 0.0
            for i, cnt in items:
                acc += X[i] * cnt
            out[k] = acc
        return out / ph.mean_molecular_weight

    # ------------------------------------------------------------- 时间网格
    def _build_grid(self):
        te = float(self.t_end)
        n = max(2, int(self.cfg.n_points))
        if self.cfg.grid == "linear":
            ts = np.linspace(te / n, te, n)
        else:
            lo = max(te * 1.0e-8, 1.0e-15)
            ts = np.logspace(math.log10(lo), math.log10(te), n)
        ts = np.unique(np.clip(ts, 1.0e-15, te))
        self._grid = [float(x) for x in ts]
        self._idx = 0

    # ------------------------------------------------------------- 推进
    @property
    def phase(self) -> str:
        return self._phase

    @property
    def done(self) -> bool:
        return self._phase == "done"

    @property
    def progress(self) -> float:
        if self._phase == "done":
            return 1.0
        if self._phase == "probe":
            if self._probe_t <= 0:
                return 0.0
            lo, hi = math.log10(1.0e-12), math.log10(max(self.cfg.t_max, 1.0e-11))
            if hi <= lo:
                return 0.0
            return float(min(0.98, max(0.0, (math.log10(self._probe_t) - lo) / (hi - lo))))
        if self._phase == "sample":
            if not self._grid:
                return 0.0
            return float(min(0.999, self._idx / len(self._grid)))
        return 0.0

    def advance(self, budget: float = 0.04) -> bool:
        """在 ``budget`` 秒的算力预算内尽可能推进。

        返回 ``True`` 表示尚未算完，需要继续调用。
        """
        if self._phase in ("done", "init"):
            return False
        deadline = time.time() + max(0.0, float(budget))
        while True:
            if self._phase == "probe":
                self._probe_step()
                if self._phase != "probe":
                    continue
            elif self._phase == "sample":
                if self._idx >= len(self._grid):
                    self._phase = "done"
                    return False
                self._sample_step()
                if self._idx >= len(self._grid):
                    self._phase = "done"
                    return False
            else:
                return False
            if time.time() >= deadline:
                return True

    def _probe_step(self):
        """自动模式第 1 阶段：用十倍递增的检查点找到体系基本达到平衡的时间。

        判据用**归一化反应进度** ``p = ½·Σ|X_i - X_i0|``（0 表示完全没反应，
        1 表示组成完全变了一轮）：

        * 先在十倍递增的时间点上推进；
        * 当 ``p`` 已经明显大于 0（说明确实发生了反应），而相邻两个检查点之间
          的增量又小于 ``1e-4·p`` 时，就认为体系已基本稳定，取当前时刻为终点。

        这样既不会把“诱导期内几乎不变的组成”误判成平衡，也不会在点火这类
        组成剧变的区间提前停下。
        """
        if self._probe_t <= 0:
            self._probe_t = 1.0e-12
        else:
            self._probe_t *= 10.0
        t = min(self._probe_t, float(self.cfg.t_max))
        try:
            self.net.advance(t)
        except Exception as exc:                       # pragma: no cover
            self.notices.append("Integration interrupted at t=%.4g s: %s" % (t, exc))
            self.t_end = max(float(self.net.time), 1.0e-15)
            self._restart_sampling()
            return

        X = self.reactor.phase.X
        progress = float(np.abs(X - self._x0).sum() / 2.0)
        if self._probe_p is not None:
            delta = progress - self._probe_p
            settled = (self._probe_p > 1.0e-3) and (delta < 1.0e-4 * self._probe_p)
            self._conv = self._conv + 1 if settled else 0
        self._probe_p = progress
        self._probe_prev = (float(self.reactor.phase.T), float(self.reactor.phase.P), X.copy())

        if self._conv >= 2 or t >= float(self.cfg.t_max):
            if progress <= 1.0e-3:
                self.notices.append(
                    "No significant change within the upper time limit %.4g s (reaction progress only %.3g): "
                    "reaction is very slow, already at equilibrium, or chemically frozen at this temperature."
                    % (float(self.cfg.t_max), progress))
            self.t_end = float(t)
            self._restart_sampling()

    def _restart_sampling(self):
        """探测结束后重建反应器，从 t=0 起按时间网格重新采样。"""
        self._setup_reactor()
        self._reset_records()
        self._record(0.0)
        self._build_grid()
        self._probe_prev = None
        self._probe_p = None
        self._conv = 0
        self._phase = "sample"

    def _sample_step(self):
        t = self._grid[self._idx]
        if t > self.net.time:
            self.net.advance(t)
        self._record(float(self.net.time))
        self._idx += 1

    # ------------------------------------------------------------- 收尾
    def run(self, budget: float = 0.1) -> "KineticsResult":
        """一次性算完的便捷接口。"""
        self.begin()
        while self.advance(budget):
            pass
        return self.finalize()

    def finalize(self) -> KineticsResult:
        import cantera as ct

        if self._phase == "init":
            self.begin()
        while self.advance(0.1):
            pass

        t = np.asarray(self._t, dtype=float)
        X = np.asarray(self._X, dtype=float)
        c = np.asarray(self._c, dtype=float)
        el = np.asarray(self._el, dtype=float)
        T = np.asarray(self._T, dtype=float)
        P = np.asarray(self._P, dtype=float)
        rho = np.asarray(self._rho, dtype=float)
        V = np.asarray(self._V, dtype=float)
        u = np.asarray(self._u, dtype=float)
        h = np.asarray(self._h, dtype=float)
        mw = np.asarray(self._mw, dtype=float)

        act = _activity(t, X)

        wall = time.time() - self._wall0
        stats: Dict[str, object] = {
            "wall_time": wall,
            "t_end": float(self.t_end),
            "t_end_auto": bool(self.cfg.t_end <= 0),
            "n_samples": int(t.size),
            "n_grid": int(len(self._grid)),
            "grid": self.cfg.grid,
            "rtol": self.cfg.rtol,
            "atol": self.cfg.atol,
            "phase": self._phase,
            "state_mode": self.spec.mode,
            "conc_unit": self.spec.unit if self.spec.mode == "conc" else "",
            "pressure_rule": self.spec.pressure_rule,
        }
        try:
            if self.net is not None and self.net.time > 0:
                ss = dict(self.net.solver_stats)
                for key in ("steps", "rhs_evals", "jac_evals", "lin_solve_setups",
                            "err_test_fails", "nonlinear_iters"):
                    if key in ss:
                        stats["solver_" + key] = ss[key]
        except Exception:                                   # pragma: no cover
            pass

        # ---------------- 守恒量诊断
        cons: Dict[str, float] = {}
        cons["max_abs_atom_drift"] = _max_rel_drift(el)
        cons["max_rel_density_drift"] = _max_rel_drift(rho)
        if self.cfg.energy == "on":
            key = "Specific enthalpy" if self.cfg.kind == "const_pressure" else "Specific internal energy"
            cons["energy_quantity"] = key
            cons["max_rel_energy_drift"] = _max_rel_drift(h if self.cfg.kind == "const_pressure" else u)
        else:
            cons["energy_quantity"] = "Temperature (isothermal)"
            cons["max_rel_energy_drift"] = float(np.abs(T - T[0]).max() / max(T[0], 1.0))
        cons["isothermal_T_drift"] = float(np.abs(T - T[0]).max() / max(T[0], 1.0))
        cons["const_pressure_P_drift"] = float(np.abs(P - P[0]).max() / max(P[0], 1.0))
        stats["conservation"] = cons

        misses = list(self.notices)
        if self._phase != "done":
            misses.append("Integration did not reach the end point; results may be incomplete")

        result = KineticsResult(
            species_names=list(self.gas.species_names),
            t=t, T=T, P=P, rho=rho, volume=V, u_mass=u, h_mass=h, mean_mw=mw,
            mw_species=self.gas.molecular_weights.copy(),
            X=X, c_mol_m3=c, elements=list(self._elements), element_abundance=el,
            activity=act, config=self.cfg, state=self.info,
            mech_path=self.mech_path, n_reactions=int(self.gas.n_reactions),
            notices=misses, stats=stats,
        )

        # ---------------- 反应速率快照（初始 / 最活跃 / 最终）
        try:
            k_act = result.active_index()
            result.reactions["Initial"] = _reaction_table(
                ct, self.mech_path, T[0], P[0], X[0])
            result.reactions["Most active t=%.4g s" % t[k_act]] = _reaction_table(
                ct, self.mech_path, T[k_act], P[k_act], X[k_act])
            result.reactions["End t=%.4g s" % t[-1]] = _reaction_table(
                ct, self.mech_path, T[-1], P[-1], X[-1])
        except Exception as exc:                            # pragma: no cover
            result.notices.append("Reaction-rate snapshot failed: %s" % exc)

        # ---------------- 独立平衡参考
        try:
            result.equilibrium = _equilibrium_reference(
                ct, self.mech_path, self.spec, self.cfg)
        except Exception as exc:                            # pragma: no cover
            result.equilibrium = {"error": str(exc)}

        return result


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------
def _activity(t: np.ndarray, X: np.ndarray) -> np.ndarray:
    """采样点上的“活跃度”：相邻两点摩尔分数的最大变化率 (1/s)。"""
    n = t.size
    act = np.zeros(n)
    if n < 2:
        return act
    for k in range(n):
        lo = max(0, k - 1)
        hi = min(n - 1, k + 1)
        dt = t[hi] - t[lo]
        if dt > 0:
            act[k] = float(np.abs(X[hi] - X[lo]).max() / dt)
    return act


def _max_rel_drift(arr: np.ndarray) -> float:
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    ref = arr[0]
    denom = np.where(np.abs(ref) > 0, np.abs(ref), 1.0)
    return float(np.abs((arr - ref) / denom).max())


def _reaction_table(ct, mech_path: str, T: float, P: float, X: np.ndarray,
                    topn: int = 15) -> List[Dict[str, object]]:
    """给定状态下按 |净反应进度率| 排序的前 ``topn`` 个反应。"""
    gas = ct.Solution(mech_path)
    gas.TPX = float(T), float(P), X
    rnet = gas.net_rates_of_progress
    rf = gas.forward_rates_of_progress
    rr = gas.reverse_rates_of_progress
    order = np.argsort(-np.abs(rnet))[:topn]
    top = float(np.abs(rnet).max()) if rnet.size else 0.0
    floor = top * 1.0e-10 if top > 0 else 0.0
    rows: List[Dict[str, object]] = []
    for i in order:
        idx = int(i)
        if abs(rnet[idx]) <= max(floor, 1.0e-300):
            continue
        rx = gas.reaction(idx)
        rows.append({
            "index": idx,
            "equation": str(rx.equation),
            "net": float(rnet[idx]),
            "forward": float(rf[idx]),
            "reverse": float(rr[idx]),
            "type": str(getattr(rx, "reaction_type", "")),
            "type_short": TYPE_SHORT.get(str(getattr(rx, "reaction_type", "")),
                                         str(getattr(rx, "reaction_type", ""))),
        })
    return rows


def _equilibrium_reference(ct, mech_path: str, spec: StateSpec,
                           cfg: ReactorConfig) -> Dict[str, object]:
    """用独立的热力学平衡求解器给出同一初始状态的平衡终态。"""
    gas = ct.Solution(mech_path)
    build_state(gas, spec)
    mode = cfg.eq_mode()
    gas.equilibrate(mode, rtol=1.0e-10, max_steps=2000, max_iter=200)
    return {
        "mode": mode,
        "T": float(gas.T),
        "P": float(gas.P),
        "X": gas.X.copy(),
        "c_mol_m3": gas.concentrations * KMOL_PER_MOL,
    }
