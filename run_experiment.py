import numpy as np
from typing import Tuple, Optional
from typing_extensions import TypeAlias

# 类型别名：与绘图函数的数组格式对齐
NDArrayFloat: TypeAlias = np.ndarray
NDArrayInt: TypeAlias = np.ndarray

def run_experiment(
    env: "BanditSimulator",  
    eps: float,
    n_steps: int
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    """
    运行 ε-greedy 多臂老虎机算法，返回每步平均奖励和最优动作选择百分比
    参数:
        env: BanditSimulator实例，需包含n_runs/n_arms属性，以及pull_arm/get_best_arms方法
        eps: 探索概率（0≤eps≤1），与绘图函数的ε命名对齐
        n_steps: 实验总步数，与绘图函数的n_steps命名对齐
    
    返回:
        avg_rewards: 形状(n_steps,)，每一步的平均奖励（所有实验轮次的均值）
        opt_pct: 形状(n_steps,)，每一步选择最优臂的百分比（0-100）
    
    异常:
        ValueError: 输入参数不合法（如eps超出范围、n_steps非正）
        AttributeError: 环境实例缺少必要属性/方法
    """
    # 校验eps范围
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"探索概率eps必须在[0,1]范围内，当前值：{eps}")
    # 校验步数
    if not isinstance(n_steps, int) or n_steps <= 0:
        raise ValueError(f"步数n_steps必须为正整数，当前值：{n_steps}")
    # 校验环境
    required_attrs = ["number_of_runs", "number_of_arms", "pull_arm", "get_best_arms"]
    for attr in required_attrs:
        if not hasattr(env, attr):
            raise AttributeError(f"环境实例缺少必要属性/方法：{attr}（需BanditSimulator类型）")
    
         
    n_runs = env.number_of_runs     # 实验轮次数
    n_arms = env.number_of_arms     # 老虎机臂数
    best_arms = env.get_best_arms()  # 每轮的最优臂索引
    
    # 校验最优臂数组长度
    if len(best_arms) != n_runs:
        raise ValueError(f"最优臂数组长度({len(best_arms)})与实验轮数({n_runs})不匹配")
    
    # 结果存储数组
    avg_rewards = np.zeros(n_steps, dtype=np.float64)
    opt_pct = np.zeros(n_steps, dtype=np.float64)
    
    # 价值估计（每轮每个臂的Q值）和动作计数（每轮每个臂被选择的次数）
    q_estimates = np.zeros((n_runs, n_arms), dtype=np.float64)
    action_counts = np.zeros((n_runs, n_arms), dtype=np.int64)

    for step in range(n_steps):
        # 批量生成当前步所有轮次的动作和奖励
        curr_actions = np.zeros(n_runs, dtype=np.int64)
        curr_rewards = np.zeros(n_runs, dtype=np.float64)
        
        # 批量生成随机数
        random_vals = np.random.random(n_runs)
        
        for run in range(n_runs):
            # ε-greedy 动作选择
            if random_vals[run] < eps:
                # 随机选择臂
                chosen_arm = np.random.choice(n_arms)
            else:
                # 贪心选择
                noisy_q = q_estimates[run] + np.random.random(n_arms) * 1e-8
                chosen_arm = np.argmax(noisy_q)
            curr_actions[run] = chosen_arm

            # 从环境获取奖励
            reward = env.pull_arm(run, step, chosen_arm)
            curr_rewards[run] = reward

            # 更新价值估计（样本均值法：Q_n+1 = Q_n + (r - Q_n)/n）
            action_counts[run, chosen_arm] += 1
            n = action_counts[run, chosen_arm]  # 当前臂已被选择的次数
            q_estimates[run, chosen_arm] += (reward - q_estimates[run, chosen_arm]) / n

        avg_rewards[step] = np.mean(curr_rewards)
        # 计算最优动作占比（转换为百分比）
        is_optimal = (curr_actions == best_arms)
        opt_pct[step] = np.mean(is_optimal) * 100.0

    return avg_rewards, opt_pct
