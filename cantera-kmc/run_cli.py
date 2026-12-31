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
        raise argparse.ArgumentTypeError("组成不能为空")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Cantera-KMC：基于 Cantera 机理的动力学蒙特卡洛模拟（命令行版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mech", default=os.path.join(APP_DIR, "data", "gri30.yaml"),
                    help="Cantera YAML 机理文件路径（默认 data/gri30.yaml）")
    ap.add_argument("--list-species", action="store_true", help="列出机理中的全部物种后退出")
    ap.add_argument("--T", type=float, default=1500.0, help="温度，K（默认 1500）")
    ap.add_argument("--P", type=float, default=1.0, help="压力，atm（默认 1）")
    ap.add_argument("--fuel", default="CH4:1, O2:2, N2:7.52",
                    help='初始组成，形如 "CH4:1, O2:2, N2:7.52"（比例）')
    ap.add_argument("--total", type=int, default=5000, help="初始分子总数（默认 5000）")
    ap.add_argument("--events", type=int, default=100000, help="最大事件数（默认 100000）")
    ap.add_argument("--max-time", type=float, default=0.0, help="最大模拟时间，s（0=不限）")
    ap.add_argument("--seed", type=int, default=12345, help="随机数种子（默认 12345）")
    ap.add_argument("--refresh", type=int, default=1,
                    help="速率常数刷新间隔，单位：事件（1=每步精确重算）")
    ap.add_argument("--out", default=None, help="文本结果文件路径（.txt）")
    ap.add_argument("--csv", default=None, help="CSV 数据文件路径（可选）")
    ap.add_argument("--plot", default=None, help="结果图像路径（.png，可选）")
    args = ap.parse_args(argv)

    # ---------------- 机理 ----------------
    try:
        mech = Mechanism(args.mech)
    except Exception as exc:
        print("错误：无法加载机理文件 %s\n%s" % (args.mech, exc), file=sys.stderr)
        return 2

    if args.list_species:
        print("机理文件：%s" % mech.path)
        print("物种数：%d，反应数：%d，不可逆通道数：%d"
              % (mech.n_species, mech.n_reactions, mech.n_channels))
        for i, name in enumerate(mech.species_names):
            print("%4d  %s" % (i, name))
        return 0

    # ---------------- 初始组成 ----------------
    recipe = parse_fuel(args.fuel)
    missing = [s for s in recipe if s not in mech.species_names]
    if missing:
        print("错误：机理 %s 中不存在物种 %s"
              % (os.path.basename(args.mech), "、".join(missing)), file=sys.stderr)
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
    print("机理：%s" % os.path.basename(mech.path))
    print("条件：T = %.2f K，P = %.4f atm，N0 = %d，V = %.4e m^3"
          % (cfg.T, args.P, cfg.total_molecules, engine.volume))
    print("成分：" + "，".join("%s=%d" % (s, counts[mech.species_names.index(s)])
                              for s in ratio))
    print("开始模拟…")

    last = [-1]

    def progress(d):
        pct = int(d["progress"] * 100)
        if pct // 10 != last[0] // 10 or d.get("done"):
            last[0] = pct
            print("  事件 %-10s  t = %.4e s  用时 %.1f s"
                  % (format(d["events"], ","), d["t"], d["wall"]))

    result = engine.run(progress_cb=progress, chunk=20000)

    print("\n完成：%d 个事件，模拟时长 %.6e s，用时 %.2f s（%.0f 事件/秒）"
          % (result.n_events, result.final_time, result.wall_time,
             result.n_events / max(result.wall_time, 1e-9)))
    print("终止原因：%s" % result.stop_reason)
    print("自检：%s" % ("通过（元素守恒，分子数非负）" if not result.warnings
                        else "；".join(result.warnings)))

    nf = result.final_counts()
    tot = float(nf.sum())
    print("\n最终产物分布（前 12 个物种）：")
    print("  %-10s %12s %14s" % ("物种", "分子数", "摩尔分数"))
    for i in [i for i in np.argsort(-nf) if nf[i] > 0][:12]:
        print("  %-10s %12d %14.6e" % (result.species_names[i], int(nf[i]), nf[i] / tot))

    # ---------------- 输出 ----------------
    if args.out:
        path = save_text_report(result, args.out)
        print("\n文本结果已保存：%s" % path)
    if args.csv:
        path = save_csv(result, args.csv)
        print("CSV 数据已保存：%s" % path)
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
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("摩尔分数")
        ax.set_title("kMC 物种分布（%d 个事件）" % result.n_events)
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.25, ls=":")
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.plot)) or ".", exist_ok=True)
        fig.savefig(args.plot)
        print("图像已保存：%s" % os.path.abspath(args.plot))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
