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
    python run_case.py --T 1500 --P 1 --preset "CH4 / Air" --phi 1.0 \\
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
ENERGY_MAP = {"adiabatic": "on", "isothermal": "off", "on": "on", "off": "off"}


def parse_comp(text: str) -> dict:
    """解析 ``"CH4:0.77, O2:1.54"`` 形式的组成。"""
    out = {}
    for chunk in str(text).replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise StateError("Component must be 'species:value', got: %s" % chunk)
        name, value = chunk.split(":", 1)
        out[name.strip()] = float(value)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cantera-Kinetics: reaction kinetics from a Cantera mechanism (command line)",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mech", default=DEFAULT_YAML, help="Path to the Cantera YAML mechanism")
    p.add_argument("--list-species", action="store_true", help="List all species in the mechanism and exit")

    g = p.add_argument_group("State conditions")
    g.add_argument("--T", type=float, default=1500.0, help="Temperature, K (default 1500)")
    g.add_argument("--P", type=float, default=1.0, help="Pressure value (default 1.0)")
    g.add_argument("--p-unit", default="atm", choices=list(P_UNITS), help="Pressure unit")
    g.add_argument("--mode", default="conc", choices=["conc", "frac"],
                   help="Input mode: conc=T+concentration; frac=T+P+mole fraction")
    g.add_argument("--unit", default=None,
                   help="Concentration unit (mol/m^3, mol/L, kmol/m^3, mol/cm^3) or fraction unit (Mole fraction X, Volume fraction %%, ppm)")
    g.add_argument("--comp", default=None,
                   help='Component values, e.g. "CH4:0.77, O2:1.54, N2:5.81"')
    g.add_argument("--preset", default=None, help="Preset mixture name (see --list-presets)")
    g.add_argument("--list-presets", action="store_true", help="List presets and exit")
    g.add_argument("--phi", type=float, default=1.0, help="Equivalence ratio phi for the preset (default 1.0)")
    g.add_argument("--rule", default="conc", choices=["conc", "input"],
                   help="Pressure handling in concentration mode: conc=back-calculate P from concentrations (default); input=keep P and scale concentrations")

    g = p.add_argument_group("Reactor and integration")
    g.add_argument("--reactor", default="cv", choices=["cv", "cp"],
                   help="cv=constant volume (default); cp=constant pressure")
    g.add_argument("--energy", default="on", help="on/adiabatic=adiabatic (default); off/isothermal=isothermal")
    g.add_argument("--t-end", type=float, default=1.0e-2,
                   help="End point, s (default 1e-2; overridden by --auto)")
    g.add_argument("--auto", action="store_true", help="Integrate to equilibrium automatically")
    g.add_argument("--t-max", type=float, default=1.0e4, help="Upper time limit in auto mode, s")
    g.add_argument("--points", type=int, default=400, help="Sampling points (default 400)")
    g.add_argument("--grid", default="log", choices=["log", "linear"], help="Time grid")
    g.add_argument("--rtol", type=float, default=1.0e-9, help="Relative integration tolerance")
    g.add_argument("--atol", type=float, default=1.0e-20, help="Absolute integration tolerance")

    g = p.add_argument_group("Output")
    g.add_argument("--out", default=None, help="Text report path (.txt)")
    g.add_argument("--csv", default=None, help="CSV data file path (optional)")
    g.add_argument("--plot", default=None, help="Figure path (.png, optional)")
    g.add_argument("--quiet", action="store_true", help="Summary only")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_presets:
        print("Available presets (use with --phi):")
        for name in PRESETS:
            print("   ", name)
        return 0

    try:
        mech = Mechanism(args.mech)
    except MechanismError as exc:
        print("Error: %s" % exc, file=sys.stderr)
        return 2

    if args.list_species:
        print("Mechanism: %s (%d species / %d reactions)"
              % (mech.path, mech.n_species, mech.n_reactions))
        for i, name in enumerate(mech.species_names):
            print("  %3d  %s" % (i + 1, name))
        return 0

    T = float(args.T)
    P = to_pa(float(args.P), args.p_unit)
    mode = args.mode
    unit = args.unit or ("mol/m^3" if mode == "conc" else "Mole fraction X")
    if mode == "conc" and unit not in CONC_UNITS:
        print("Error: concentration unit must be one of %s" % ", ".join(CONC_UNITS), file=sys.stderr)
        return 2
    if mode == "frac" and unit not in FRAC_UNITS:
        print("Error: fraction unit must be one of %s" % ", ".join(FRAC_UNITS), file=sys.stderr)
        return 2

    try:
        if args.comp:
            values = parse_comp(args.comp)
        elif args.preset:
            if args.preset not in PRESETS:
                print("Error: unknown preset \"%s\" (see --list-presets)" % args.preset,
                      file=sys.stderr)
                return 2
            recipe = preset_recipe(args.preset, args.phi)
            values = recipe_to_values(recipe, T, P, mode, unit)
        else:
            print("Error: specify the initial composition with --comp or --preset.", file=sys.stderr)
            return 2
        missing = [s for s in values if s not in mech.species_names]
        if missing:
            print("Error: species missing from mechanism: %s" % ", ".join(missing), file=sys.stderr)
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
        print("Error: %s" % exc, file=sys.stderr)
        return 2

    if not args.quiet:
        print("Mechanism: %s (%d species / %d reactions)" % (mech.path, mech.n_species, mech.n_reactions))
        print("State: T=%.6g K, P=%.6g %s (%.6g atm), %s, %s"
              % (T, args.P, args.p_unit, P / ATM, cfg.kind_label(), cfg.energy_label()))
        print("Composition (%s %s): %s"
              % (mode, unit, ", ".join("%s=%.6g" % kv for kv in values.items())))

    run = ReactorRun(mech.path, spec, cfg)
    result = run.run(budget=0.1)

    st = result.state
    print("Done: %d samples, end t=%.6g s, elapsed %.2f s"
          % (result.n_samples, result.stats.get("t_end", result.duration),
             result.stats.get("wall_time", 0.0)))
    if st is not None:
        print("      Σc=%.6g mol/m^3, back-calculated P %.6g atm%s"
              % (st.c_tot_mol_m3, st.P_calc / ATM,
                 "(scaled by %.6g to match target P)" % st.scale if abs(st.scale - 1) > 1e-9 else ""))
    print("      T %.4f K → %.4f K; P %.6f atm → %.6f atm"
          % (result.T0, result.Tf, result.P[0] / ATM, result.P[-1] / ATM))
    cons = result.stats.get("conservation", {})
    print("      Conservation: elements %.2e, density %.2e, %s %.2e"
          % (cons.get("max_abs_atom_drift", float("nan")),
             cons.get("max_rel_density_drift", float("nan")),
             cons.get("energy_quantity", "conserved quantity"),
             cons.get("max_rel_energy_drift", float("nan"))))
    eq = result.equilibrium or {}
    if "T" in eq:
        print("      Equilibrium: equilibrate(\"%s\") T=%.4f K (run %.4f K), max composition Δ %.2e"
              % (eq["mode"], eq["T"], result.Tf,
                 float(np.abs(np.asarray(eq["X"]) - result.Xf).max())))
    if result.notices:
        for msg in result.notices:
            print("      Note: %s" % msg)

    if not args.quiet:
        order = np.argsort(-result.Xf)[:10]
        print("\nFinal product distribution (mole fraction, top 10):")
        for i in order:
            if result.Xf[i] <= 0:
                continue
            print("      %-12s %.6e   (c %.6e mol/m^3)"
                  % (result.species_names[i], result.Xf[i], result.cf_mol_m3[i]))

    os.makedirs(RESULTS, exist_ok=True)
    if args.out:
        save_text_report(result, args.out)
        print("\nText report saved: %s" % args.out)
    if args.csv:
        save_csv(result, args.csv)
        print("CSV data saved: %s" % args.csv)
    if args.plot:
        save_plot(result, args.plot)
        print("Figure saved: %s" % args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
