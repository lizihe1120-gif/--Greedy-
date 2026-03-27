import numpy as np

class BanditSimulator:
    def __init__(self, number_of_runs, number_of_arms, number_of_steps,
                 mean_value, true_value_std, reward_std, base_seed):
        self.number_of_runs =number_of_runs
        self.number_of_arms =number_of_arms 
        self.number_of_steps =number_of_steps
        self.mean_value =mean_value
        self.true_value_std =true_value_std 
        self.reward_std =reward_std
        self.base_seed =base_seed

        #create reward
        self.true_action_values = np.zeros((number_of_runs, number_of_arms))
        self.rewards = np.zeros((number_of_runs, number_of_steps, number_of_arms))

        for run in range(number_of_runs):
            np.random.seed(base_seed + run) 
            run_value = np.random.normal(loc=mean_value, scale=true_value_std, size=number_of_arms)
            self.true_action_values[run] = run_value
            rewards_run = np.random.normal(loc=run_value, scale=reward_std,
                                           size=(number_of_steps, number_of_arms))
            self.rewards[run] = rewards_run

    def pull_arm(self, run_index, step_index, arm_index):
        return self.rewards[run_index, step_index, arm_index]

    def get_best_arms(self): 
        return np.argmax(self.true_action_values, axis=1)