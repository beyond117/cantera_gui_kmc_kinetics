#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cantera-Kinetics —— 命令行入口
==============================

用命令行完成与图形界面完全相同的计算：读取 Cantera YAML 机理，设定温度、
压力与各化合物浓度（或摩尔分数），选择反应器与能量模式，做确定性反应动力学
时间积分，并把结果写成文本报告 / CSV / 曲线图。

示例::

    # 甲烷/空气（化学计量）1500 K、1 atm，定容绝热，自动积分至平衡
    python run_case.py --T 1500 --P 1 --preset "CH₄ / 空气" --phi 1.0 \\
        --reactor cv --energy adiabatic --auto --out results/ch4.txt

    # 手动给出各化合物浓度（mol/m^3）
    python run_case.py --T 1200 --P 5 --mode conc --unit "mol/m^3" \\
        --comp "H2:20.6, O2:10.3, N2:38.7" --t-end 1e-3 \\
        --out results/h2.txt --csv results/h2.csv --plot results/h2.png

    # 列出机理中的物种
    python run_case.py --list-species
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from kinetics import (                                  # noqa: E402
    Mechanism, MechanismError, StateSpec, StateError, ReactorConfig, ReactorRun,
    build_text_report, save_text_report, save_csv, save_plot,
    ATM, CONC_UNITS, FRAC_UNITS, P_UNITS, PRESETS,
    preset_recipe, recipe_to_values, to_pa,
)

DEFAULT_YAML = os.path.join(APP_DIR, "data", "gri30.yaml")
RESULTS = os.path.join(APP_DIR, "results")

KIND_MAP = {"cv": "const_volume", "cp": "const_pressure"}
ENERGY_MAP = {"adiabatic": "on", "isothermal": "off", "绝热": "on", "等温": "off"}


def parse_comp(text: str) -> dict:
    """解析 ``"CH4:0.77, O2:1.54"`` 形式的组成。"""
    out = {}
    for chunk in str(text).replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise StateError("组成项格式应为 “物种:数值”，收到：%s" % chunk)
        name, value = chunk.split(":", 1)
        out[name.strip()] = float(value)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cantera-Kinetics：基于 Cantera 机理的反应动力学计算（命令行版）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mech", default=DEFAULT_YAML, help="Cantera YAML 机理文件路径")
    p.add_argument("--list-species", action="store_true", help="列出机理中的全部物种后退出")

    g = p.add_argument_group("状态条件")
    g.add_argument("--T", type=float, default=1500.0, help="温度，K（默认 1500）")
    g.add_argument("--P", type=float, default=1.0, help="压力数值（默认 1.0）")
    g.add_argument("--p-unit", default="atm", choices=list(P_UNITS), help="压力单位")
    g.add_argument("--mode", default="conc", choices=["conc", "frac"],
                   help="设定方式：conc=温度+浓度；frac=温度+压力+摩尔分数")
    g.add_argument("--unit", default=None,
                   help="浓度单位（mol/m^3、mol/L、kmol/m^3、mol/cm^3）"
                        "或摩尔分数单位（摩尔分数 X、体积分数 %%、ppm）")
    g.add_argument("--comp", default=None,
                   help='各化合物数值，如 "CH4:0.77, O2:1.54, N2:5.81"')
    g.add_argument("--preset", default=None, help="预设体系名称（见 --list-presets）")
    g.add_argument("--list-presets", action="store_true", help="列出预设体系后退出")
    g.add_argument("--phi", type=float, default=1.0, help="预设体系的当量比 φ（默认 1.0）")
    g.add_argument("--rule", default="conc", choices=["conc", "input"],
                   help="浓度模式下压力的处理：conc=以浓度为准反算压力（默认）；"
                        "input=以压力为准、等比缩放浓度")

    g = p.add_argument_group("反应器与积分")
    g.add_argument("--reactor", default="cv", choices=["cv", "cp"],
                   help="cv=定容（默认）；cp=定压")
    g.add_argument("--energy", default="on", help="adiabatic=绝热（默认，on）；isothermal=等温（off）")
    g.add_argument("--t-end", type=float, default=1.0e-2,
                   help="积分终点，s（默认 1e-2；被 --auto 覆盖）")
    g.add_argument("--auto", action="store_true", help="自动积分至平衡（自动确定终点）")
    g.add_argument("--t-max", type=float, default=1.0e4, help="自动模式的积分上限，s")
    g.add_argument("--points", type=int, default=400, help="采样点数（默认 400）")
    g.add_argument("--grid", default="log", choices=["log", "linear"], help="时间网格")
    g.add_argument("--rtol", type=float, default=1.0e-9, help="积分相对容差")
    g.add_argument("--atol", type=float, default=1.0e-20, help="积分绝对容差")

    g = p.add_argument_group("输出")
    g.add_argument("--out", default=None, help="文本报告路径（.txt）")
    g.add_argument("--csv", default=None, help="CSV 数据文件路径（可选）")
    g.add_argument("--plot", default=None, help="曲线图路径（.png，可选）")
    g.add_argument("--quiet", action="store_true", help="只输出摘要")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_presets:
        print("可用预设体系（配合 --phi 使用）：")
        for name in PRESETS:
            print("   ", name)
        return 0

    try:
        mech = Mechanism(args.mech)
    except MechanismError as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 2

    if args.list_species:
        print("机理：%s（%d 个物种 / %d 个反应）"
              % (mech.path, mech.n_species, mech.n_reactions))
        for i, name in enumerate(mech.species_names):
            print("  %3d  %s" % (i + 1, name))
        return 0

    T = float(args.T)
    P = to_pa(float(args.P), args.p_unit)
    mode = args.mode
    unit = args.unit or ("mol/m^3" if mode == "conc" else "摩尔分数 X")
    if mode == "conc" and unit not in CONC_UNITS:
        print("错误：浓度单位应为 %s 之一" % "、".join(CONC_UNITS), file=sys.stderr)
        return 2
    if mode == "frac" and unit not in FRAC_UNITS:
        print("错误：摩尔分数单位应为 %s 之一" % "、".join(FRAC_UNITS), file=sys.stderr)
        return 2

    try:
        if args.comp:
            values = parse_comp(args.comp)
        elif args.preset:
            if args.preset not in PRESETS:
                print("错误：未知预设体系 “%s”（用 --list-presets 查看）" % args.preset,
                      file=sys.stderr)
                return 2
            recipe = preset_recipe(args.preset, args.phi)
            values = recipe_to_values(recipe, T, P, mode, unit)
        else:
            print("错误：需要 --comp 或 --preset 之一来指定初始组成。", file=sys.stderr)
            return 2
        missing = [s for s in values if s not in mech.species_names]
        if missing:
            print("错误：机理中缺少物种 %s" % "、".join(missing), file=sys.stderr)
            return 2
        spec = StateSpec(T=T, P=P, mode=mode, unit=unit, values=values,
                         pressure_rule=args.rule if mode == "conc" else "conc")
        cfg = ReactorConfig(kind=KIND_MAP[args.reactor],
                            energy=ENERGY_MAP.get(args.energy, "on"),
                            t_end=0.0 if args.auto else float(args.t_end),
                            t_max=float(args.t_max), n_points=int(args.points),
                            grid=args.grid, rtol=args.rtol, atol=args.atol)
        cfg.validate()
    except (StateError, ValueError) as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 2

    if not args.quiet:
        print("机理：%s（%d 物种 / %d 反应）" % (mech.path, mech.n_species, mech.n_reactions))
        print("条件：T=%.6g K，P=%.6g %s（%.6g atm），%s，%s"
              % (T, args.P, args.p_unit, P / ATM, cfg.kind_label(), cfg.energy_label()))
        print("组成（%s %s）：%s"
              % (mode, unit, ", ".join("%s=%.6g" % kv for kv in values.items())))

    run = ReactorRun(mech.path, spec, cfg)
    result = run.run(budget=0.1)

    st = result.state
    print("完成：%d 个采样点，终点 t=%.6g s，耗时 %.2f s"
          % (result.n_samples, result.stats.get("t_end", result.duration),
             result.stats.get("wall_time", 0.0)))
    if st is not None:
        print("      Σc=%.6g mol/m^3，反算压力 %.6g atm%s"
              % (st.c_tot_mol_m3, st.P_calc / ATM,
                 "（已按设定压力缩放 %.6g 倍）" % st.scale if abs(st.scale - 1) > 1e-9 else ""))
    print("      温度 %.4f K → %.4f K；压力 %.6f atm → %.6f atm"
          % (result.T0, result.Tf, result.P[0] / ATM, result.P[-1] / ATM))
    cons = result.stats.get("conservation", {})
    print("      守恒诊断：元素 %.2e，密度 %.2e，%s %.2e"
          % (cons.get("max_abs_atom_drift", float("nan")),
             cons.get("max_rel_density_drift", float("nan")),
             cons.get("energy_quantity", "能量"),
             cons.get("max_rel_energy_drift", float("nan"))))
    eq = result.equilibrium or {}
    if "T" in eq:
        print("      平衡对照：equilibrate(\"%s\") T=%.4f K（本计算 %.4f K），组成最大偏差 %.2e"
              % (eq["mode"], eq["T"], result.Tf,
                 float(np.abs(np.asarray(eq["X"]) - result.Xf).max())))
    if result.notices:
        for msg in result.notices:
            print("      提示：%s" % msg)

    if not args.quiet:
        order = np.argsort(-result.Xf)[:10]
        print("\n最终产物分布（摩尔分数，前 10）：")
        for i in order:
            if result.Xf[i] <= 0:
                continue
            print("      %-12s %.6e   (浓度 %.6e mol/m^3)"
                  % (result.species_names[i], result.Xf[i], result.cf_mol_m3[i]))

    os.makedirs(RESULTS, exist_ok=True)
    if args.out:
        save_text_report(result, args.out)
        print("\n文本报告已保存：%s" % args.out)
    if args.csv:
        save_csv(result, args.csv)
        print("CSV 数据已保存：%s" % args.csv)
    if args.plot:
        save_plot(result, args.plot)
        print("曲线图已保存：%s" % args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
