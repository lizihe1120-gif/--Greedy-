import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Tuple, List, Union

plt.style.use('seaborn-v0_8-whitegrid')  

def _setup_plot(n_steps: int, title: str, x_label: str, y_label: str) -> plt.Figure:
    """
    :param n_steps: 总步数，用于生成x轴
    :param title: 图表标题
    :param x_label: x轴标签
    :param y_label: y轴标签
    :return: 初始化后的Figure对象
    """
    fig, ax = plt.subplots(figsize=(10, 6))  # 固定图表尺寸
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlim(1, n_steps)  # 固定x轴范围
    ax.grid(alpha=0.3, linestyle='--')  # 优化网格样式
    return fig, ax

def plot_avg_reward(
    results: Dict[float, Tuple[np.ndarray, np.ndarray]],
    n_arms: int,
    n_steps: int,
    suffix: str = ""
) -> None:
    """
    绘制不同ε值下的平均奖励曲线
    :param results: 实验结果字典 {ε值: (平均奖励数组, 最优动作百分比数组)}
    :param n_arms: 老虎机臂数
    :param n_steps: 实验总步数
    :param suffix: 标题后缀（如"2000 Runs"）
    """
    if not isinstance(results, dict) or len(results) == 0:
        raise ValueError("results必须是非空字典")
    if n_steps <= 0 or n_arms <= 0:
        raise ValueError("臂数和步数必须为正整数")
    
    fig, ax = _setup_plot(n_steps, 
                          f"{n_arms}-Armed Bandit: Average Reward {suffix}",
                          "Steps", "Average Reward")
    
    # 绘制不同ε值的曲线
    linestyles = ['-', '--', '-.', ':']
    for i, (eps, (avg_reward, _)) in enumerate(results.items()):
        # 校验数组长度
        if len(avg_reward) != n_steps:
            raise ValueError(f"ε={eps}的奖励数组长度({len(avg_reward)})与步数({n_steps})不匹配")
        ax.plot(np.arange(1, n_steps+1), avg_reward, 
                label=f"ε = {eps}", 
                linestyle=linestyles[i % len(linestyles)],
                linewidth=2)
    
    ax.legend(loc='lower right', fontsize=10)  # 指定图例位置
    plt.tight_layout()  # 自动调整布局避免标签被截断
    plt.show()

def plot_optimal_action_pct(
    results: Dict[float, Tuple[np.ndarray, np.ndarray]],
    n_arms: int,
    n_steps: int,
    suffix: str = ""
) -> None:
    """
    绘制不同ε值下选择最优动作的百分比曲线
    """
    if not isinstance(results, dict) or len(results) == 0:
        raise ValueError("results必须是非空字典")
    if n_steps <= 0 or n_arms <= 0:
        raise ValueError("臂数和步数必须为正整数")
    
    fig, ax = _setup_plot(n_steps,
                          f"{n_arms}-Armed Bandit: Optimal Action Percentage {suffix}",
                          "Steps", "Optimal Action (%)")
    
    linestyles = ['-', '--', '-.', ':']
    for i, (eps, (_, opt_pct)) in enumerate(results.items()):
        if len(opt_pct) != n_steps:
            raise ValueError(f"ε={eps}的最优动作数组长度({len(opt_pct)})与步数({n_steps})不匹配")
        ax.plot(np.arange(1, n_steps+1), opt_pct,
                label=f"ε = {eps}",
                linestyle=linestyles[i % len(linestyles)],
                linewidth=2)
    
    ax.set_ylim(0, 100)  # 百分比固定0-100范围
    ax.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    plt.show()

def plot_arm_comparison(
    results_by_arms: Dict[int, np.ndarray],
    eps: float,
    n_steps: int,
    n_runs: int = 2000  # 修复硬编码
) -> None:
    """
    对比不同臂数对平均奖励的影响
    :param results_by_arms: {臂数: 平均奖励数组}
    :param eps: 固定的ε值
    :param n_steps: 实验总步数
    :param n_runs: 实验重复次数（默认2000）
    """
    if not isinstance(results_by_arms, dict) or len(results_by_arms) == 0:
        raise ValueError("results_by_arms必须是非空字典")
    
    fig, ax = _setup_plot(n_steps,
                          f"Effect of Arm Numbers (ε={eps}, {n_runs} Runs)",
                          "Steps", "Average Reward")
    
    # 用颜色区分不同臂数
    colors = plt.cm.viridis(np.linspace(0, 1, len(results_by_arms)))
    for (n_arms, avg_reward), color in zip(results_by_arms.items(), colors):
        if len(avg_reward) != n_steps:
            raise ValueError(f"臂数{n_arms}的奖励数组长度({len(avg_reward)})与步数({n_steps})不匹配")
        ax.plot(np.arange(1, n_steps+1), avg_reward,
                label=f"n = {n_arms}",
                color=color,
                linewidth=2)
    
    ax.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    plt.show()
