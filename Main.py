import numpy as np
import time
from BanditSimulator import BanditSimulator
from run_experiment import run_experiment
from plot_results import plot_avg_reward, plot_optimal_action_pct, plot_arm_comparison

#basic data
NUMBER_OF_STEPS =2000 
NUMBER_OF_RUNS =2000
NUMBER_OF_ARMS =10 
EPSILONS = [0.0, 0.01, 0.1]
MEAN_VALUE =0.0
TRUE_VALUE_STD =1.0
REWARD_STD =1.0 

#build simulator
environment = BanditSimulator(
    number_of_runs=NUMBER_OF_RUNS,
    number_of_arms=NUMBER_OF_ARMS, 
    number_of_steps=NUMBER_OF_STEPS,
    mean_value=MEAN_VALUE,
    true_value_std=TRUE_VALUE_STD,
    reward_std=REWARD_STD, 
    base_seed=int(time.time()) % (2**32)
)

#ε test
experiment_results = {}
for epsilon in EPSILONS: 
    average_reward, optimal_percentage =run_experiment(environment, epsilon, NUMBER_OF_STEPS)
    experiment_results[epsilon] =(average_reward, optimal_percentage)
    print(f"ε={epsilon} complete Average_reward: {average_reward[-1]:.4f} Optimal_percentage: {optimal_percentage[-1]:.2f}%")  

#printing 
plot_avg_reward(experiment_results, NUMBER_OF_ARMS, NUMBER_OF_STEPS)
plot_optimal_action_pct(experiment_results, NUMBER_OF_ARMS, NUMBER_OF_STEPS)

#compare
def compare_arm_counts(epsilon=0.1, arm_counts_to_compare=[5, 10, 20]): 
    print(f"Comparing with different arm in epsilon{epsilon}") 
    results_by_arm_count ={}
    for number_of_arms in arm_counts_to_compare:
        environment_comp =BanditSimulator(
            number_of_runs=NUMBER_OF_RUNS,
            number_of_arms=number_of_arms, 
            number_of_steps=NUMBER_OF_STEPS,
            mean_value=MEAN_VALUE, 
            true_value_std=TRUE_VALUE_STD, 
            reward_std=REWARD_STD, 
            base_seed=42
        )
        average_reward, _ =run_experiment(environment_comp, epsilon, NUMBER_OF_STEPS)
        results_by_arm_count[number_of_arms] = average_reward
    plot_arm_comparison(results_by_arm_count, epsilon, NUMBER_OF_STEPS)

compare_arm_counts(epsilon=0.1, arm_counts_to_compare=[5, 10, 20]) 