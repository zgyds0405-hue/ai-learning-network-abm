# 社交网络下 AI 辅助学习的双能力演化与同伴影响建模

本项目模拟学生在社交网络中如何分配独立练习和 AI 协作练习时间。学生可以根据同伴信息改变试探方向的概率，从自己的时间比例出发调整一步，经过试用才决定是否保留。启用技巧支持时，协作能力较强的邻居还会影响轮内的练习效率。

程序使用合成网络和示意性参数，不调用大语言模型，不含真实学生数据。计算结果用于机制比较，不代表课堂因果效应。

## 快速复核

复核环境为 Python 3.9.6、NumPy 2.0.2、Matplotlib 3.9.4。以下命令在项目根目录执行。Matplotlib 绘制中文时可使用 Arial Unicode MS、Noto Sans CJK SC 或 SimHei。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 simulation/check_numerics.py
python3 simulation/check_results.py
python3 simulation/plot_figures.py
```

- `check_numerics.py` 复核第一组基准初值下的首轮步长、固定组和评分端点，将结果写入 `simulation/check/numerics.csv`。
- `check_results.py pioneer` 以主种子 7001 复跑局部先驱扩散。每轮按个人比例至少 0.30 计入采纳者，采纳人数至少为总人数的一半即为达标。首次达到阈值才记录事件。第 200 轮首次达标和截至第 200 轮仍未达标分别记录在 `simulation/check/T50_runs.csv` 的两个字段中。未达时将截尾轮次记为 200，首次达标轮次留空。
- `check_results.py panels` 复跑四种基准情景和六档参考强度。每组 10 次，共 100 次。输出 `simulation/check/traces.npz`，保留各次的时间序列和末轮个体比例。
- 不加参数运行 `check_results.py` 会依次执行上述两组复核，并比对两份原始汇总 CSV。复核输出单独存放在 `simulation/check/`。建议先运行复核，再运行原始脚本，以免重写对照文件。
- `plot_figures.py` 读取上述轨迹，输出论文图 2 和图 3 的 PDF 和 PNG。两图的文件名前缀沿用原始脚本的 fig1 和 fig2。

## 原始实验

四个脚本使用同目录的仿真函数。运行任一脚本会在对应结果目录生成或覆盖其原始图件和汇总文件。

| 脚本，位于 simulation 目录 | 主要功能 | 论文图号 | 输出目录 |
| --- | --- | --- | --- |
| reproduce_paper_sim.py | 稀疏边表、RK4、同步决策、基准情景和参数扫描 | 2、3、5、6 | paper_results |
| extended_experiments.py | 同伴参考规则、重连概率、拓扑及异质群体 | 4、9、11、13 | extended_results |
| exp5_pioneer_small_world.py | 先驱扩散与半数采纳时间 | 10 | extended_results |
| counterintuitive_experiments.py | 评分权重、技巧支架、评价周期与双社群混合 | 7、8、12、14 | counterintuitive_results |

```bash
python3 simulation/reproduce_paper_sim.py
python3 simulation/extended_experiments.py
python3 simulation/exp5_pioneer_small_world.py
python3 simulation/counterintuitive_experiments.py
```

初始脚本保留生成时的图表标题和编号。`paper_table5_summary.csv` 对应论文表 14。S1 固定每人的初始比例，0.50 为群体均值。S1、S2 保留网络结构但关闭同伴影响。论文图 6、7、9、12 修正了旧标题或图例中的表述，数据不变。

## 复核结果和边界

- 基准网络有 1,600 名学习者，平均度为 8，重连概率为 0.15。每轮时长 1，使用 5 个四阶龙格–库塔子步。基准为 200 轮，评价周期实验为 400 轮。
- 主种子 2026 的第一组基准初值下，首轮积分从 5 个子步加密至 10 个子步。独立能力、协作能力的最大绝对差分别约为 3.09 × 10⁻⁸ 和 4.45 × 10⁻⁸。这个比较只覆盖首轮。
- 局部先驱实验的 70 次运行均在第 67 至 83 轮首次达标。重连概率由 0 变为 1 时，平均半数采纳时间从 82.5 轮缩短至 68.1 轮。两组第 200 轮均分相差 0.06 分，不能据此推断长期稳态。
- 原始仿真脚本为本项目的 Python 实现，AI 参与设计和调试。另附的复核及重绘脚本由 OpenAI Codex 辅助编写。复核覆盖上述指定实验。

