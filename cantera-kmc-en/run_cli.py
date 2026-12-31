#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-KMC 命令行接口（无需图形界面）
======================================

适用于批量计算、参数扫描或把结果接入脚本流水线。

示例
----
::

    # 列出机理中的物种
    python run_cli.py --list-species

    # 甲烷/空气化学计量比，1500 K，1 atm，5000 个分子，10 万个事件
    python run_cli.py --T 1500 --P 1.0 --fuel "CH4:1, O2:2, N2:7.52" \
        --total 5000 --events 100000 --out results/ch4_air.txt

    # 换机理、换配比、同时输出图像
    python run_cli.py --mech data/h2o2.yaml --T 1200 --P 5 \
        --fuel "H2:2, O2:1, N2:3.76" --total 20000 --events 200000 \
        --out results/h2_air.txt --plot results/h2_air.png
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from kmc import (                                     # noqa: E402
    Mechanism, KMCEngine, KMCConfig, save_text_report, save_csv,
)


def parse_fuel(spec: str) -> dict:
    """解析 ``"CH4:1, O2:2, N2:7.52"`` 形式的组成。"""
    out: dict[str, float] = {}
    for chunk in spec.replace(";", ",").replace("，", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk:
            name, value = chunk.split(":", 1)
        elif "=" in chunk:
            name, value = chunk.split("=", 1)
        else:
            name, value = chunk, "1"
        out[name.strip()] = float(value)
    if not out:
        raise argparse.ArgumentTypeError("Composition must not be empty")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Cantera-KMC: kinetic Monte Carlo from a Cantera mechanism (command line)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mech", default=os.path.join(APP_DIR, "data", "gri30.yaml"),
                    help="Path to the Cantera YAML mechanism (default data/gri30.yaml)")
    ap.add_argument("--list-species", action="store_true", help="List all species and exit")
    ap.add_argument("--T", type=float, default=1500.0, help="Temperature, K (default 1500)")
    ap.add_argument("--P", type=float, default=1.0, help="Pressure, atm (default 1)")
    ap.add_argument("--fuel", default="CH4:1, O2:2, N2:7.52",
                    help='Initial composition, e.g. "CH4:1, O2:2, N2:7.52" (ratios)')
    ap.add_argument("--total", type=int, default=5000, help="Initial total molecules (default 5000)")
    ap.add_argument("--events", type=int, default=100000, help="Maximum events (default 100000)")
    ap.add_argument("--max-time", type=float, default=0.0, help="Maximum simulation time, s (0=unlimited)")
    ap.add_argument("--seed", type=int, default=12345, help="Random seed (default 12345)")
    ap.add_argument("--refresh", type=int, default=1,
                    help="Rate-constant refresh interval in events (1=recompute every step)")
    ap.add_argument("--out", default=None, help="Text report path (.txt)")
    ap.add_argument("--csv", default=None, help="CSV data file path (optional)")
    ap.add_argument("--plot", default=None, help="Figure path (.png, optional)")
    args = ap.parse_args(argv)

    # ---------------- 机理 ----------------
    try:
        mech = Mechanism(args.mech)
    except Exception as exc:
        print("Error: could not load mechanism %s\n%s" % (args.mech, exc), file=sys.stderr)
        return 2

    if args.list_species:
        print("Mechanism: %s" % mech.path)
        print("Species: %d, reactions: %d, channels: %d"
              % (mech.n_species, mech.n_reactions, mech.n_channels))
        for i, name in enumerate(mech.species_names):
            print("%4d  %s" % (i, name))
        return 0

    # ---------------- 初始组成 ----------------
    recipe = parse_fuel(args.fuel)
    missing = [s for s in recipe if s not in mech.species_names]
    if missing:
        print("Error: species not in mechanism %s: %s"
              % (os.path.basename(args.mech), ", ".join(missing)), file=sys.stderr)
        return 2

    base = min(recipe.values())
    ratio = {s: v / base for s, v in recipe.items()}
    ratio_sum = sum(ratio.values())
    counts = np.zeros(mech.n_species, dtype=np.float64)
    for name, value in ratio.items():
        counts[mech.species_names.index(name)] = max(1, int(round(value / ratio_sum * args.total)))

    cfg = KMCConfig(T=args.T, P=args.P * 101325.0, counts=counts,
                    max_events=args.events,
                    max_time=(None if args.max_time <= 0 else args.max_time),
                    seed=args.seed, refresh_interval=max(1, args.refresh))

    engine = KMCEngine(mech, cfg)
    print("Mechanism: %s" % os.path.basename(mech.path))
    print("State: T = %.2f K, P = %.4f atm, N0 = %d, V = %.4e m^3"
          % (cfg.T, args.P, cfg.total_molecules, engine.volume))
    print("Composition: " + ", ".join("%s=%d" % (s, counts[mech.species_names.index(s)])
                              for s in ratio))
    print("Running simulation...")

    last = [-1]

    def progress(d):
        pct = int(d["progress"] * 100)
        if pct // 10 != last[0] // 10 or d.get("done"):
            last[0] = pct
            print("  Events %-10s  t = %.4e s  elapsed %.1f s"
                  % (format(d["events"], ","), d["t"], d["wall"]))

    result = engine.run(progress_cb=progress, chunk=20000)

    print("\nDone: %d events, time %.6e s, elapsed %.2f s (%.0f events/s)"
          % (result.n_events, result.final_time, result.wall_time,
             result.n_events / max(result.wall_time, 1e-9)))
    print("Stop reason: %s" % result.stop_reason)
    print("Checks: %s" % ("passed (element conservation, non-negative counts)" if not result.warnings
                        else "; ".join(result.warnings)))

    nf = result.final_counts()
    tot = float(nf.sum())
    print("\nFinal product distribution (top 12 species):")
    print("  %-10s %12s %14s" % ("Species", "Molecules", "Mole fraction"))
    for i in [i for i in np.argsort(-nf) if nf[i] > 0][:12]:
        print("  %-10s %12d %14.6e" % (result.species_names[i], int(nf[i]), nf[i] / tot))

    # ---------------- 输出 ----------------
    if args.out:
        path = save_text_report(result, args.out)
        print("\nText report saved: %s" % path)
    if args.csv:
        path = save_csv(result, args.csv)
        print("CSV data saved: %s" % path)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        from kmc_gui import setup_matplotlib_fonts
        setup_matplotlib_fonts()
        from matplotlib.figure import Figure
        fig = Figure(figsize=(9, 6), dpi=140)
        ax = fig.add_subplot(111)
        peak = result.counts.max(axis=0)
        sel = [int(i) for i in np.argsort(-peak) if peak[i] >= max(3.0, 0.002 * cfg.total_molecules)][:8]
        t = result.times
        for i in sel:
            ax.plot(t, result.counts[:, i] / tot, lw=1.5, label=result.species_names[i])
        ax.set_xscale("log")
        ax.set_xlabel("time / s")
        ax.set_ylabel("Mole fraction")
        ax.set_title("kMC species distribution (%d events)" % result.n_events)
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.25, ls=":")
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.plot)) or ".", exist_ok=True)
        fig.savefig(args.plot)
        print("Figure saved: %s" % os.path.abspath(args.plot))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
