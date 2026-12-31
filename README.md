# cantera_gui_kmc_kinetics

#### 介绍

本仓库包含两套基于 [Cantera](https://cantera.org/) 的气相反应模拟工具，分别对应论文中
对比的两种方法：

- **`cantera-kinetics/` —— 确定性反应动力学**：0 维均相理想气体反应器，调用 Cantera
  的 CVODES 自适应隐式积分器对反应网络做确定性时间积分，给出产物分布随时间的变化、主要
  基元反应速率，并附独立热力学平衡对照。
- **`cantera-kmc/` —— 动力学蒙特卡洛（kMC）**：采用 Gillespie 直接法（Direct Method,
  SSA）对同一反应网络做随机抽样，给出各物种分子数随时间的演化与反应通道通量统计。

两套工具均提供 **tkinter 图形界面**与等价的**命令行入口**，可保存文本报告（`.txt`）、
数据文件（`.csv`）与曲线图（`.png`）。

> **配套论文：** 本仓库配套论文已投稿至期刊 *Entropy*（MDPI）。归档数据集见 Zenodo，
> DOI：[10.5281/zenodo.25818725](https://doi.org/10.5281/zenodo.25818725)。
>
> **可复现版本说明：** Zenodo 归档数据集中的结果均由**中文版**代码算得；复现这些数值
> 请使用中文版。英文版本仅将图形界面文字、文本/CSV 报告、控制台提示与图标签译为英文，
> 计算逻辑未作改动。
>
> **AI 协助开发：** 这些 Python 脚本在 Doubao 的协助下开发完成，代码按现状提供，仅供
> 研究使用。

#### 软件架构

```
cantera_gui_kmc_kinetics/
├── cantera-kinetics/                 # 确定性 0-D 反应器
│   ├── kinetics_gui.py               #   图形界面入口
│   ├── run_case.py                   #   命令行入口（与界面等价）
│   ├── kinetics/                     #   计算内核
│   │   ├── mixture.py                #     状态设定：T、P、浓度 / 摩尔分数与单位换算
│   │   ├── reactor.py               #     反应器积分与守恒诊断
│   │   ├── report.py                 #     文本报告、CSV 与曲线图输出
│   │   └── __init__.py
│   ├── examples/selfcheck.py         #   对照独立实现的自检
│   ├── data/gri30.yaml               #   自带机理（GRI-Mech 3.0）
│   ├── screenshots/                 #   界面与结果截图
│   ├── results/                      #   演示与自检产物
│   └── requirements.txt
├── cantera-kmc/                      # Gillespie SSA 动力学蒙特卡洛
│   ├── kmc_gui.py                    #   图形界面入口
│   ├── run_cli.py                    #   命令行入口
│   ├── kmc/                          #   模拟内核
│   │   ├── mechanism.py              #     机理解析、反应通道、倾向函数与速率常数
│   │   ├── engine.py                 #     Gillespie SSA 引擎（KMCConfig / KMCEngine / KMCResult）
│   │   ├── report.py                 #     文本报告、CSV 与曲线图输出
│   │   └── __init__.py
│   ├── examples/
│   │   ├── selfcheck.py              #   元素守恒、倾向函数与平衡组成自检
│   │   └── channel_rate_audit.py     #   逐通道速率与 Cantera 反应进度率对拍
│   ├── data/gri30.yaml               #   自带机理（GRI-Mech 3.0）
│   ├── screenshots/                  #   界面与结果截图
│   ├── results/                      #   演示与自检产物
│   └── requirements.txt
└── README.md / README.en.md
```

- **确定性方法**：状态层把 T、P、各物种数值换算成 Cantera 气相状态；反应器层在
  定容/定压 × 绝热/等温四种配置下积分；输出层生成报告、CSV 与图像。
- **kMC 方法**：机理层把可逆反应拆成正向/逆向不可逆通道，按下降阶乘构造倾向函数；
  引擎层在定容–等温闭系上执行 Gillespie 直接法，按对数间隔时间网格记录分子数；
  三体与 falloff（Troe / Lindemann）反应由 Cantera 精确处理。

#### 安装教程

- Python 3.9+
- 依赖：`cantera >= 3.0`、`numpy >= 1.22`、`matplotlib >= 3.5`；`tkinter` 随 Python
  标准库提供，部分 Linux 发行版需先安装 `python3-tk`。
- `scipy >= 1.7` 为可选项，仅 `cantera-kinetics/examples/selfcheck.py` 的独立积分器
  对拍一组需要。

分别进入对应子目录安装依赖：

```bash
# 确定性反应器
cd cantera-kinetics
pip install -r requirements.txt

# kMC 模拟器
cd ../cantera-kmc
pip install -r requirements.txt
```

> **无显示器的 Linux 服务器**：GUI 用 `xvfb-run -a python kinetics_gui.py`（或
> `kmc_gui.py`）运行。

#### 使用说明

**一、确定性反应器（`cantera-kinetics/`）**

图形界面：

```bash
cd cantera-kinetics
python kinetics_gui.py
```

命令行：

```bash
# 甲烷/空气（化学计量）1500 K、1 atm，定容绝热，自动积分至平衡
python run_case.py --T 1500 --P 1 --preset "CH₄ / 空气" --phi 1.0 \
    --reactor cv --energy adiabatic --auto \
    --out results/ch4.txt --csv results/ch4.csv --plot results/ch4.png

# 直接给出各化合物浓度（mol/m^3）与指定积分终点
python run_case.py --T 1200 --P 5 --mode conc --unit "mol/m^3" \
    --comp "H2:20.6, O2:10.3, N2:38.7" --t-end 1e-3 --out results/h2.txt

python run_case.py --list-presets    # 列预设体系
python run_case.py --list-species    # 列机理中的全部物种
python run_case.py --help            # 全部参数
```

作为库调用：

```python
from kinetics import Mechanism, StateSpec, ReactorConfig, ReactorRun

mech = Mechanism("data/gri30.yaml")
spec = StateSpec(T=1500.0, P=101325.0, mode="frac",
                 values={"CH4": 1.0, "O2": 2.0, "N2": 7.52})
cfg = ReactorConfig(kind="const_volume", energy="on", n_points=400)
result = ReactorRun(mech.path, spec, cfg).run()
```

**二、kMC 模拟器（`cantera-kmc/`）**

图形界面：

```bash
cd cantera-kmc
python kmc_gui.py
```

命令行：

```bash
# 甲烷/空气，1500 K，1 atm，5000 分子，10 万事件
python run_cli.py --T 1500 --P 1 --fuel "CH4:1, O2:2, N2:7.52" \
    --total 5000 --events 100000 \
    --out results/demo.txt --csv results/demo.csv --plot results/demo.png

python run_cli.py --list-species    # 列机理全部物种
python run_cli.py --help            # 全部参数
```

作为库调用：

```python
from kmc import Mechanism, KMCEngine, KMCConfig

mech = Mechanism("data/gri30.yaml")
cfg = KMCConfig(T=1500.0, P=101325.0,
                 counts={"CH4": 476, "O2": 950, "N2": 3574},
                 max_events=100000, seed=12345)
result = KMCEngine(mech, cfg).run()
```

**三、正确性验证**

```bash
# 确定性反应器：解析解 / 独立积分器 / 平衡求解器 / 守恒律交叉验证
cd cantera-kinetics && python examples/selfcheck.py

# kMC：元素守恒、倾向函数、平衡组成与种子可复现性自检
cd ../cantera-kmc && python examples/selfcheck.py

# kMC：逐通道速率与 Cantera 反应进度率对拍
python examples/channel_rate_audit.py
```

全部通过时分别打印 `ALL CHECKS PASSED` 与 `CHANNEL RATE AUDIT PASSED`。

**输出文件**

- **文本报告（`.txt`）**：计算条件、初始组成、物种演化、最终产物分布、主要反应速率或
  通道事件统计、守恒/平衡诊断。
- **CSV（`.csv`）**：物种摩尔分数 / 分子数时间序列，以及反应速率快照或通道事件统计。
- **曲线图（`.png`）**：物种分布随时间的演化（kMC 另含反应通量条形图）。

#### 免责声明

- 本代码按“现状（as-is）”提供，不附带任何明示或默示的担保，包括但不限于对适销性、
  特定用途适用性、不侵权以及计算结果正确性的担保。
- 本仓库仅供科研使用，代码与示例结果不构成工程、安全或商业决策依据；使用者应对自身
  计算结果自行核验，并承担由此产生的相应责任。
- 在任何情况下，作者与贡献者均不对因使用本代码所引起的任何直接、间接、附带或后果性
  损失承担责任。

#### 参与贡献

1. Fork 本仓库
2. 新建 `Feat_xxx` 分支
3. 提交代码
4. 新建 Pull Request

#### 特技

1. 使用 `Readme_XXX.md` 来支持不同的语言，例如 `Readme_en.md`, `Readme_zh.md`
2. Gitee 官方博客 [blog.gitee.com](https://blog.gitee.com)
3. 你可以 [https://gitee.com/explore](https://gitee.com/explore) 这个地址来了解 Gitee 上的优秀开源项目
4. [GVP](https://gitee.com/gvp) 全称是 Gitee 最有价值开源项目，是综合评定出的优秀开源项目
5. Gitee 官方提供的使用手册 [https://gitee.com/help](https://gitee.com/help)
6. Gitee 封面人物是一档用来展示 Gitee 会员风采的栏目 [https://gitee.com/gitee-stars/](https://gitee.com/gitee-stars/)

> （注：部分内容由豆包 AI 生成）