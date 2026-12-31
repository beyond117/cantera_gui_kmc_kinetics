# cantera_gui_kmc_kinetics

#### Description

This repository contains two complementary Cantera-based tools for gas-phase
reaction simulation, corresponding to the two methods compared in the accompanying
paper:

- **`cantera-kinetics/` — Deterministic reaction kinetics.** A 0-D homogeneous
  ideal-gas reactor that uses Cantera's CVODES adaptive implicit integrator for
  deterministic time integration of the reaction network. It reports product
  evolution vs time, the main elementary reaction rates and an independent
  thermodynamic-equilibrium reference.
- **`cantera-kmc/` — Kinetic Monte Carlo (kMC).** A Gillespie direct-method
  (SSA) stochastic simulator for the same reaction network. It reports species
  molecule-count evolution vs time and elementary-channel flux statistics.

Both tools provide a **Tkinter graphical interface** and an equivalent
**command-line entry point**, and can save text reports (`.txt`), data files
(`.csv`) and figures (`.png`).

> **Associated paper.** This repository accompanies a manuscript submitted to the
> journal *Entropy* (MDPI). The archived dataset is on Zenodo, DOI:
> [10.5281/zenodo.25818725](https://doi.org/10.5281/zenodo.25818725).
>
> **Reproducing the archived results.** The Zenodo results were produced with the
> **Chinese-language version** of this code. To reproduce those numbers exactly,
> please use the Chinese version; this English release localizes the graphical
> interface, text/CSV reports, console messages and plot labels and does not
> change the underlying numerics.
>
> **AI-assisted development.** These Python scripts were developed with the help
> of Doubao. The code is provided as-is for research use.

#### Software Architecture

```
cantera_gui_kmc_kinetics/
├── cantera-kinetics/                 # Deterministic 0-D reactor
│   ├── kinetics_gui.py               #   GUI entry point
│   ├── run_case.py                   #   Command-line entry point (equivalent to the GUI)
│   ├── kinetics/                     #   Computation core
│   │   ├── mixture.py                #     State setup: T, P, concentrations / mole fractions and unit conversion
│   │   ├── reactor.py               #     Reactor integration and conservation diagnostics
│   │   ├── report.py                 #     Text report, CSV and figure output
│   │   └── __init__.py
│   ├── examples/selfcheck.py         #   Cross-check against an independent implementation
│   ├── data/gri30.yaml               #   Bundled mechanism (GRI-Mech 3.0)
│   ├── screenshots/                  #   Interface and result screenshots
│   ├── results/                      #   Demo and check outputs
│   └── requirements.txt
├── cantera-kmc/                      # Gillespie SSA kinetic Monte Carlo
│   ├── kmc_gui.py                    #   GUI entry point
│   ├── run_cli.py                    #   Command-line entry point
│   ├── kmc/                          #   Simulation core
│   │   ├── mechanism.py             #     Mechanism parsing, channels, propensities and rate constants
│   │   ├── engine.py                 #     Gillespie SSA engine (KMCConfig / KMCEngine / KMCResult)
│   │   ├── report.py                 #     Text report, CSV and figure output
│   │   └── __init__.py
│   ├── examples/
│   │   ├── selfcheck.py              #   Element conservation, propensity and equilibrium checks
│   │   └── channel_rate_audit.py     #   Per-channel rate audit against Cantera progress rates
│   ├── data/gri30.yaml               #   Bundled mechanism (GRI-Mech 3.0)
│   ├── screenshots/                  #   Interface and result screenshots
│   ├── results/                      #   Demo and check outputs
│   └── requirements.txt
└── README.md / README.en.md
```

- **Deterministic method:** the state layer converts T, P and species values into
  a Cantera gas state; the reactor layer integrates over four configurations
  (constant volume / constant pressure × adiabatic / isothermal); the output
  layer writes the report, CSV and figure.
- **kMC method:** the mechanism layer splits each reversible reaction into
  forward and reverse irreversible channels and builds propensities with a
  falling factorial; the engine layer runs the Gillespie direct method on a
  closed, constant-volume, isothermal cell and records molecule counts on a
  log-spaced time grid. Three-body and falloff (Troe / Lindemann) channels are
  handled exactly by Cantera.

#### Installation

- Python 3.9+
- Dependencies: `cantera >= 3.0`, `numpy >= 1.22`, `matplotlib >= 3.5`;
  `tkinter` is bundled with the Python standard library (on some Linux
  distributions install `python3-tk` separately).
- `scipy >= 1.7` is optional and only needed by the independent-integrator check
  in `cantera-kinetics/examples/selfcheck.py`.

Install the dependencies in each subdirectory:

```bash
# Deterministic reactor
cd cantera-kinetics
pip install -r requirements.txt

# kMC simulator
cd ../cantera-kmc
pip install -r requirements.txt
```

> **Headless Linux server:** run the GUI with
> `xvfb-run -a python kinetics_gui.py` (or `kmc_gui.py`).

#### Instructions

**1. Deterministic reactor (`cantera-kinetics/`)**

Graphical interface:

```bash
cd cantera-kinetics
python kinetics_gui.py
```

Command line:

```bash
# Methane/air (stoichiometric), 1500 K, 1 atm, constant-volume adiabatic, auto to equilibrium
python run_case.py --T 1500 --P 1 --preset "CH4 / Air" --phi 1.0 \
    --reactor cv --energy adiabatic --auto \
    --out results/ch4.txt --csv results/ch4.csv --plot results/ch4.png

# Explicit concentrations (mol/m^3) and a fixed end time
python run_case.py --T 1200 --P 5 --mode conc --unit "mol/m^3" \
    --comp "H2:20.6, O2:10.3, N2:38.7" --t-end 1e-3 --out results/h2.txt

python run_case.py --list-presets    # list preset mixtures
python run_case.py --list-species    # list species in the mechanism
python run_case.py --help            # all arguments
```

Python API:

```python
from kinetics import Mechanism, StateSpec, ReactorConfig, ReactorRun

mech = Mechanism("data/gri30.yaml")
spec = StateSpec(T=1500.0, P=101325.0, mode="frac",
                 values={"CH4": 1.0, "O2": 2.0, "N2": 7.52})
cfg = ReactorConfig(kind="const_volume", energy="on", n_points=400)
result = ReactorRun(mech.path, spec, cfg).run()
```

**2. kMC simulator (`cantera-kmc/`)**

Graphical interface:

```bash
cd cantera-kmc
python kmc_gui.py
```

Command line:

```bash
# Methane/air, 1500 K, 1 atm, 5000 molecules, 100k events
python run_cli.py --T 1500 --P 1 --fuel "CH4:1, O2:2, N2:7.52" \
    --total 5000 --events 100000 \
    --out results/demo.txt --csv results/demo.csv --plot results/demo.png

python run_cli.py --list-species    # list species in the mechanism
python run_cli.py --help            # all arguments
```

Python API:

```python
from kmc import Mechanism, KMCEngine, KMCConfig

mech = Mechanism("data/gri30.yaml")
cfg = KMCConfig(T=1500.0, P=101325.0,
                 counts={"CH4": 476, "O2": 950, "N2": 3574},
                 max_events=100000, seed=12345)
result = KMCEngine(mech, cfg).run()
```

**3. Validation**

```bash
# Deterministic reactor: analytical solution / independent integrator / equilibrium solver / conservation
cd cantera-kinetics && python examples/selfcheck.py

# kMC: element conservation, propensity, equilibrium composition and seed reproducibility
cd ../cantera-kmc && python examples/selfcheck.py

# kMC: per-channel rate audit against Cantera progress rates
python examples/channel_rate_audit.py
```

On success they print `ALL CHECKS PASSED` and
`CHANNEL RATE AUDIT PASSED`, respectively.

**Outputs**

- **Text report (`.txt`):** conditions, initial composition, species evolution,
  final product distribution, main reaction rates or channel event statistics,
  conservation / equilibrium diagnostics.
- **CSV (`.csv`):** species mole-fraction / molecule-count time series, plus a
  reaction-rate snapshot or channel event statistics.
- **Figure (`.png`):** species evolution vs time (the kMC package also includes a
  reaction-flux bar chart).

#### Disclaimer

- This code is provided **"as-is"** without any express or implied warranty,
  including but not limited to warranties of merchantability, fitness for a
  particular purpose, non-infringement, or correctness of the results.
- The repository is for research use only; the code and sample outputs are not a
  basis for engineering, safety or commercial decisions. Users are responsible
  for validating their own results and assume all associated liability.
- In no event shall the authors or contributors be liable for any direct,
  indirect, incidental, or consequential damages arising from the use of this
  code.

#### Contribution

1. Fork the repository
2. Create `Feat_xxx` branch
3. Commit your code
4. Create Pull Request

#### Gitee Feature

1. You can use `Readme_XXX.md` to support different languages, such as
   `Readme_en.md`, `Readme_zh.md`.
2. Gitee blog [blog.gitee.com](https://blog.gitee.com)
3. Explore open source projects [https://gitee.com/explore](https://gitee.com/explore)
4. The most valuable open source project [GVP](https://gitee.com/gvp)
5. The manual of Gitee [https://gitee.com/help](https://gitee.com/help)
6. The most popular members [https://gitee.com/gitee-stars/](https://gitee.com/gitee-stars/)

> （注：部分内容由豆包 AI 生成）