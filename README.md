# 多臂老虎机模拟与 ε-Greedy 算法实验
本项目实现了经典的 **多臂老虎机** 问题，并使用 **ε-Greedy 算法** 进行探索与利用的平衡实验。通过多次独立运行（run）和步进（step），统计平均奖励和最优动作选择比例，并可视化不同 ε 值、不同臂数对算法性能的影响。

## 项目结构
├── BanditSimulator.py # 老虎机环境模拟器，生成固定随机种子下的真实奖励分布

├── run_experiment.py # ε-Greedy 算法核心逻辑，返回每步的平均奖励与最优动作百分比

├── plot_results.py # 绘图函数，生成平均奖励曲线、最优动作曲线、臂数对比图

├── Main.py # 主程序入口，设置参数、运行实验并生成图表

└── README.md # 项目说明

## 环境依赖

- Python 3.7+
- NumPy
- Matplotlib
- typing-extensions（用于类型提示）

安装依赖：
```bash
pip install numpy matplotlib typing-extensions
```

快速开始
直接运行主程序：

bash
python Main.py
程序将：

创建老虎机环境（10 臂，2000 步，2000 次运行）

对 ε = 0.0, 0.01, 0.1 分别运行实验

绘制：

平均奖励随步数变化曲线

最优动作选择百分比曲线

对比臂数为 5, 10, 20 时（ε=0.1）的平均奖励曲线

实验结果示例
运行后你会看到类似如下的输出和图表：

text
ε=0.0 complete Average_reward: 0.9123 Optimal_percentage: 34.12%
ε=0.01 complete Average_reward: 1.0234 Optimal_percentage: 78.56%
ε=0.1 complete Average_reward: 1.1234 Optimal_percentage: 92.34%
图表将直观展示：

ε 越大，初期探索越多，但长期平均奖励更高

ε=0（纯贪心）容易陷入次优臂，最优动作比例偏低

臂数增加时，收敛速度变慢，但算法仍能逐渐接近最优

参数调整
你可以在 Main.py 中修改以下常量来定制实验：

常量	说明	默认值
NUMBER_OF_STEPS	每轮实验的步数	2000
NUMBER_OF_RUNS	独立重复运行的次数	2000
NUMBER_OF_ARMS	老虎机的臂数	10
EPSILONS	待测试的 ε 值列表	[0.0, 0.01, 0.1]
MEAN_VALUE	真实奖励均值的均值	0.0
TRUE_VALUE_STD	真实奖励均值的标准差	1.0
REWARD_STD	每次拉杆奖励的噪声标准差	1.0
核心算法说明
环境模拟：每个臂的真实期望奖励从正态分布 N(mean_value, true_value_std²) 采样；每次拉杆的实际奖励从 N(期望奖励, reward_std²) 采样。
<img width="1000" height="600" alt="Figure_1" src="https://github.com/user-attachments/assets/dd8bd2ce-ba61-4840-81bb-3fd3ea874fbb" />
<img width="1000" height="600" alt="Figure_2" src="https://github.com/user-attachments/assets/4de2ee67-4480-4d7a-9725-50ed78184173" />
<img width="1000" height="600" alt="Figure_3" src="https://github.com/user-attachments/assets/2d6b9e08-0140-488b-bbac-e6ac12179e4a" />


ε-Greedy 算法：

以 ε 概率随机选择一个臂（探索）

以 1-ε 概率选择当前估计价值最高的臂（利用）

使用增量式样本均值更新 Q 值：Q ← Q + (reward - Q)/count

文件功能详解
BanditSimulator.py
初始化时生成所有 run 和 step 下的真实奖励值

提供 pull_arm(run, step, arm) 返回该步的奖励

get_best_arms() 返回每个 run 的最优臂索引

run_experiment.py
执行 ε-Greedy 算法，返回：

avg_rewards：长度为 n_steps 的数组，每步所有 run 的平均奖励

opt_pct：每步选择最优动作的百分比（0-100）

plot_results.py
plot_avg_reward：不同 ε 下平均奖励对比

plot_optimal_action_pct：不同 ε 下最优动作比例对比

plot_arm_comparison：固定 ε，对比不同臂数的性能

贡献与许可
本项目仅用于学习和展示，可自由修改使用。欢迎通过 Issue 或 PR 提出建议。

作者：[李梓赫]
