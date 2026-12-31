# -*- coding: utf-8 -*-
"""
kmc.engine
==========

Gillespie 直接法（Direct Method, SSA）动力学蒙特卡洛抽样引擎。

模拟系综（ensemble）
--------------------
**定容、等温（CVT）闭系**：

* 体系体积由初始条件按理想气体状态方程确定
  :math:`V = (N_0/N_A)\\,R T / P`，其中 :math:`N_0` 为初始分子总数；
  压力 P 的作用是确定体系体积（即确定密度/浓度）；
* 模拟过程中体积不变、温度不变；
* 反应使总分子数变化，因此体系压力会随之变化——代码中每一步都把当前真实
  总浓度传给 Cantera，以保证三体 / falloff 速率常数正确。

抽样流程（每步）
----------------
1. 由 Cantera 取得当前状态下全部通道的速率常数 :math:`k_\\mu`；
2. 计算倾向函数 :math:`a_\\mu` 与总量 :math:`a_0=\\sum_\\mu a_\\mu`；
3. 抽取两个均匀随机数 :math:`u_1,u_2\\in(0,1)`：

   .. math::

      \\Delta t = -\\frac{\\ln(1-u_1)}{a_0}, \\qquad
      \\mu = \\min\\Big\\{j : \\sum_{i\\le j} a_i \\ge u_2 a_0\\Big\\};

4. 执行通道 μ 的化学计量数变化
   :math:`\\mathbf{n} \\leftarrow \\mathbf{n} + \\boldsymbol{\\nu}`，
   累加该通道的事件计数，回到第 1 步。

分块推进接口
------------
除了一次算完的 :meth:`KMCEngine.run` 之外，引擎还提供
:meth:`~KMCEngine.begin` / :meth:`~KMCEngine.advance` / :meth:`~KMCEngine.finalize`
三个原语，允许调用方（例如图形界面）把长时间的抽样切成若干小块，
在主事件循环里分帧推进，从而无需后台线程。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .mechanism import Mechanism, N_AVOGADRO, R_GAS


# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------
@dataclass
class KMCConfig:
    """一次 kMC 模拟的输入条件。

    Parameters
    ----------
    T : float
        温度，K。
    P : float
        压力，Pa（用于确定体系体积）。
    counts : array_like
        初始各物种分子数（长度 = 机理物种数）。
    max_events : int
        最大事件数（最大抽样步数）。
    max_time : float or None
        最大模拟时间，s；None 表示不限制。
    seed : int or None
        随机数种子；None 表示随机。
    refresh_interval : int
        每隔多少事件向 Cantera 重新索取一次速率常数。默认 1（每一步都重算，
        精度最高；Cantera 单次调用约 20 µs，开销可忽略）。
    record_factor : float
        采样时间网格的几何增长因子（默认 1.02，即时间按对数均匀采样）。
    phys_check_interval : int
        每隔多少事件做一次元素守恒/非负性自检；0 表示关闭。
    """

    T: float = 1500.0
    P: float = 101325.0
    counts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    max_events: int = 100_000
    max_time: Optional[float] = None
    seed: Optional[int] = None
    refresh_interval: int = 1
    record_factor: float = 1.02
    phys_check_interval: int = 20_000

    def __post_init__(self):
        self.T = float(self.T)
        self.P = float(self.P)
        self.counts = np.asarray(self.counts, dtype=np.float64).copy()
        self.max_events = int(self.max_events)
        if self.max_events < 1:
            raise ValueError("Maximum event count must be >= 1")
        if self.T <= 0:
            raise ValueError("Temperature must be > 0 K")
        if self.P <= 0:
            raise ValueError("Pressure must be > 0 Pa")
        if np.any(self.counts < 0):
            raise ValueError("Initial molecule count cannot be negative")
        self.total_molecules = int(round(float(self.counts.sum())))
        if self.total_molecules < 2:
            raise ValueError("Initial total molecules must be at least 2")

    def volume(self, nav: float) -> float:
        return nav / N_AVOGADRO


# --------------------------------------------------------------------------
# 结果
# --------------------------------------------------------------------------
@dataclass
class KMCResult:
    """kMC 模拟的输出结果。"""

    species_names: List[str]
    times: np.ndarray               # (n_rec, )                    单位 s
    counts: np.ndarray              # (n_rec, n_species)           分子数
    flux: np.ndarray                # (n_channels, )               各通道事件数
    config: KMCConfig
    mechanism_summary: dict
    volume: float                   # m^3
    nav: float                      # N_A * V, m^3/mol
    n_events: int
    final_time: float
    wall_time: float
    stop_reason: str
    ch_labels: List[str]
    ch_dir: np.ndarray
    ch_rxn: np.ndarray
    ch_orders: List[tuple]
    ch_equation: List[str]
    warnings: List[str] = field(default_factory=list)
    element_atoms: Optional[np.ndarray] = None
    element_names: List[str] = field(default_factory=list)

    # -- 便捷派生量 ---------------------------------------------------
    @property
    def n_species(self) -> int:
        return len(self.species_names)

    @property
    def n_channels(self) -> int:
        return int(self.flux.size)

    @property
    def n_events_with_flux(self) -> int:
        return int(np.count_nonzero(self.flux))

    @property
    def mole_fractions(self) -> np.ndarray:
        total = self.counts.sum(axis=1, keepdims=True)
        total = np.where(total > 0, total, 1.0)
        return self.counts / total

    def initial_counts(self) -> np.ndarray:
        return self.counts[0]

    def final_counts(self) -> np.ndarray:
        return self.counts[-1]

    def active_species_mask(self) -> np.ndarray:
        """在整段模拟中出现过的物种（含初始物种）。"""
        return self.counts.max(axis=0) > 0

    def reaction_summary(self, top: Optional[int] = None) -> List[dict]:
        """把通道事件数整理成“反应 + 方向”的列表（按事件数降序）。"""
        rows = []
        for ch, cnt in enumerate(self.flux):
            if cnt <= 0:
                continue
            rows.append(dict(
                channel=ch,
                reaction_index=int(self.ch_rxn[ch]),
                direction="F" if self.ch_dir[ch] > 0 else "R",
                equation=self.ch_equation[ch],
                count=int(cnt),
            ))
        rows.sort(key=lambda r: -r["count"])
        total = max(1, int(self.flux.sum()))
        for r in rows:
            r["fraction"] = r["count"] / total
        return rows[:top] if top else rows


# --------------------------------------------------------------------------
# 引擎
# --------------------------------------------------------------------------
class KMCEngine:
    """Gillespie 直接法 kMC 抽样器。

    典型用法（一次算完）::

        res = KMCEngine(mech, cfg).run()

    分块用法（供 GUI 分帧推进，避免后台线程）::

        eng = KMCEngine(mech, cfg)
        eng.begin()
        while eng.advance(2000) and not should_stop:
            ...
        res = eng.finalize()
    """

    def __init__(self, mechanism: Mechanism, config: KMCConfig):
        self.mech = mechanism
        self.cfg = config

        if config.counts.shape[0] != mechanism.n_species:
            raise ValueError(
                "Initial count vector length %d does not match mechanism species count %d"
                % (config.counts.shape[0], mechanism.n_species)
            )

        self.n = np.rint(config.counts).astype(np.float64)
        self.n0 = float(self.n.sum())

        # 定容盒子：
        #   V     = (n_tot / N_A) * R T / P      [m^3]
        #   N_A V = n_tot * R T / P              [m^3/mol]
        # 浓度  = 分子数 / (N_A V)               [mol/m^3]
        self.nav = self.n0 * R_GAS * config.T / config.P
        self.volume = self.nav / N_AVOGADRO

        self._a = np.empty(mechanism.n_channels, dtype=np.float64)
        self._cs = np.empty(mechanism.n_channels, dtype=np.float64)
        self._X = np.empty(mechanism.n_species, dtype=np.float64)

        # 元素组成矩阵 (n_elements, n_species)，用于守恒自检
        gas = mechanism.gas
        self.element_names = list(gas.element_names)
        emat = np.zeros((len(self.element_names), mechanism.n_species), dtype=np.float64)
        for i in range(mechanism.n_species):
            comp = gas.species(i).composition
            for e, el in enumerate(self.element_names):
                emat[e, i] = float(comp.get(el, 0.0))
        self.elem_matrix = emat
        self.ref_atoms = emat @ self.n

        self._st: Optional[dict] = None

    # ------------------------------------------------------------------
    # 分块推进接口
    # ------------------------------------------------------------------
    def begin(self, stop_event=None) -> None:
        """初始化一次抽样（清空上一轮的中间状态）。"""
        cfg = self.cfg
        self.n = np.rint(cfg.counts).astype(np.float64)
        self._st = dict(
            rng=np.random.default_rng(cfg.seed),
            flux=np.zeros(self.mech.n_channels, dtype=np.int64),
            times=[0.0],
            counts=[self.n.copy()],
            t=0.0,
            events=0,
            strand=max(1, cfg.max_events // 2000),
            last_rec_event=0,
            next_t=0.0,
            k=None,
            stop_reason=None,
            warnings=[],
            wall0=time.perf_counter(),
            last_progress=0,
            stop_event=stop_event,
        )

    def advance(self, max_steps: int = 2000) -> bool:
        """推进至多 ``max_steps`` 个事件。

        Returns
        -------
        bool
            True 表示还可以继续推进；False 表示已经结束
            （达到事件数/时间上限、总倾向为零、或收到停止请求）。
        """
        st = self._st
        if st is None:
            raise RuntimeError("Call begin() first")
        if st["stop_reason"] is not None:
            return False

        mech = self.mech
        cfg = self.cfg
        n = self.n
        T = cfg.T
        nav = self.nav
        nch = mech.n_channels
        a = self._a
        cs = self._cs
        rng = st["rng"]
        flux = st["flux"]
        times = st["times"]
        counts = st["counts"]
        factor = max(1.0001, float(cfg.record_factor))

        t = st["t"]
        events = st["events"]
        k = st["k"]
        stop_event = st["stop_event"]
        phys = cfg.phys_check_interval
        budget = int(max_steps)

        while budget > 0 and events < cfg.max_events:
            if stop_event is not None and stop_event.is_set():
                st["stop_reason"] = "Stopped manually by user"
                break

            total_n = float(n.sum())
            if total_n <= 0:
                st["stop_reason"] = "No molecules left in the system"
                break

            # --- 1. 速率常数 -------------------------------------------
            if k is None or cfg.refresh_interval <= 1 or (events % cfg.refresh_interval == 0):
                np.divide(n, total_n, out=self._X)
                k = mech.rate_constants(T, total_n / nav, self._X)

            # --- 2. 倾向函数 -------------------------------------------
            mech.propensities(n, k, nav, out=a)
            a0 = float(a.sum())
            if not math.isfinite(a0) or a0 <= 0.0:
                st["stop_reason"] = "Zero total propensity (system reached a stable/frozen state at this temperature)"
                break

            # --- 3. 抽样时间与通道 -------------------------------------
            t += -math.log1p(-rng.random()) / a0
            if cfg.max_time is not None and t >= cfg.max_time:
                t = float(cfg.max_time)
                st["stop_reason"] = "Maximum simulation time reached"
                break

            np.cumsum(a, out=cs)
            ch = int(np.searchsorted(cs, rng.random() * a0, side="left"))
            if ch >= nch:
                ch = nch - 1

            # --- 4. 更新分子数 -----------------------------------------
            s, e = mech.delta_start[ch], mech.delta_end[ch]
            n[mech.delta_idx[s:e]] += mech.delta_val[s:e]
            flux[ch] += 1
            events += 1
            budget -= 1

            # --- 5. 记录快照 -------------------------------------------
            do_record = False
            if t >= st["next_t"]:
                do_record = True
                nt = st["next_t"]
                if nt <= 0.0:
                    nt = t * factor
                else:
                    while nt <= t:
                        nt *= factor
                st["next_t"] = nt
            if events - st["last_rec_event"] >= st["strand"]:
                do_record = True
            if do_record:
                times.append(t)
                counts.append(n.copy())
                st["last_rec_event"] = events

            # --- 6. 物理一致性自检 -------------------------------------
            if phys and events % phys == 0:
                if float(n.min()) < -1e-6:
                    st["warnings"].append("Event %d: negative molecule count appeared, clipped to 0" % events)
                    np.maximum(n, 0.0, out=n)
                drift = np.abs(self.elem_matrix @ n - self.ref_atoms)
                scale = max(1.0, float(self.ref_atoms.max()))
                if float(drift.max()) > 1e-6 * scale:
                    st["warnings"].append("Event %d: element conservation drift %.3e"
                                          % (events, float(drift.max())))

        st["t"] = t
        st["events"] = events
        st["k"] = k

        if st["stop_reason"] is not None:
            return False
        if events >= cfg.max_events:
            st["stop_reason"] = "Maximum event count reached"
            return False
        if budget <= 0:
            return True
        return False

    def finalize(self) -> KMCResult:
        """结束抽样并汇总为 :class:`KMCResult`。"""
        st = self._st
        if st is None:
            raise RuntimeError("Call begin() first")
        t = st["t"]
        n = self.n
        if st["times"][-1] != t:
            st["times"].append(t)
            st["counts"].append(n.copy())
        wall = time.perf_counter() - st["wall0"]

        # 收尾自检
        warnings = list(st["warnings"])
        drift = np.abs(self.elem_matrix @ n - self.ref_atoms)
        if float(drift.max()) > 1e-6 * max(1.0, float(self.ref_atoms.max())):
            warnings.append("Element conservation drift at end: %.3e" % float(drift.max()))

        return KMCResult(
            species_names=list(self.mech.species_names),
            times=np.asarray(st["times"], dtype=np.float64),
            counts=np.asarray(st["counts"], dtype=np.float64),
            flux=st["flux"],
            config=self.cfg,
            mechanism_summary=self.mech.summary(),
            volume=self.volume,
            nav=self.nav,
            n_events=st["events"],
            final_time=t,
            wall_time=wall,
            stop_reason=st["stop_reason"] or "Finished",
            ch_labels=list(self.mech.ch_labels),
            ch_dir=self.mech.ch_dir.copy(),
            ch_rxn=self.mech.ch_rxn.copy(),
            ch_orders=list(self.mech.ch_orders),
            ch_equation=list(self.mech.ch_equation),
            warnings=warnings,
            element_atoms=self.ref_atoms.copy(),
            element_names=list(self.element_names),
        )

    # ------------------------------------------------------------------
    def run(self,
            progress_cb: Optional[Callable[[dict], None]] = None,
            stop_event=None,
            chunk: int = 5000,
            progress_every: int = 1) -> KMCResult:
        """一次算完的便捷接口（命令行/脚本使用）。

        Parameters
        ----------
        progress_cb : callable, optional
            进度回调，参数为 dict（events / t / wall / progress）。
        stop_event : threading.Event, optional
            设置后模拟会尽快安全停止。
        chunk : int
            每次推进的事件块大小。
        progress_every : int
            每多少个块回调一次进度。
        """
        self.begin(stop_event=stop_event)
        blocks = 0
        while self.advance(chunk):
            blocks += 1
            if progress_cb is not None and (blocks % max(1, progress_every) == 0):
                st = self._st
                progress_cb(dict(events=st["events"], t=st["t"],
                                 wall=time.perf_counter() - st["wall0"],
                                 progress=st["events"] / self.cfg.max_events))
        res = self.finalize()
        if progress_cb is not None:
            progress_cb(dict(events=res.n_events, t=res.final_time,
                             wall=res.wall_time, progress=1.0, done=True))
        return res
