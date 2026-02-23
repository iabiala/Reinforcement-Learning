import gymnasium as gym
from gymnasium import spaces
import numpy as np

class PowerGridMoreContstraintsEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # Generator data
        self.gen_bus = [0, 1]           # 0-indexed
        self.p_min = np.array([0.0, 0.0])
        self.p_max = np.array([200.0, 300.0])
        self.cost = np.array([20.0, 30.0])

        # Bus data
        self.demand = np.array([0.0, 0.0, 250.0])

        # Line data
        self.from_bus = [0, 0, 1]
        self.to_bus = [1, 2, 2]
        self.b = np.array([-10.0, -5.0, -10.0])
        self.f_max = np.array([150.0, 150.0, 150.0])

        self.n_gen = len(self.gen_bus)
        self.n_line = len(self.from_bus)
        self.n_bus = len(self.demand)


        # Continuous action space - Generator dispatch for each generator
        self.action_space = spaces.Box(
            low = self.p_min,
            high = self.p_max,
            dtype = np.float64
        )

        obs_size = self.n_bus + self.n_line + 1
        # Observation space - Demand at each bus
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float64
        )

        # Add more state variables
        self.current_flows = np.zeros(self.n_line)
        self.current_balance = 0.0
    
    # Define the line flow constraints
    def compute_line_flows(self, theta):
        flows = np.array([
            self.b[k] * (theta[self.from_bus[k]] - theta[self.to_bus[k]])
            for k in range(self.n_line)
        ])
        return flows
    
    # Define the step
    def step(self, action):
        # Clip action to valid range
        P = np.clip(action, self.p_min, self.p_max)

        # Compute net injections at each bus
        injections = np.zeros(self.n_bus)
        for g in range(self.n_gen):
            injections[self.gen_bus[g]] += P[g]
        injections -= self.demand

        # Compute voltage angles using DC power flow
        B = np.zeros((self.n_bus, self.n_bus))
        for k in range(self.n_line):
            i, j = self.from_bus[k], self.to_bus[k]
            B[i, i] -= self.b[k]
            B[j, j] -= self.b[k]
            B[i, j] += self.b[k]
            B[j, i] += self.b[k]

        # Fix slack bus (bus 0)
        B_reduced = B[1:, 1:]
        inj_reduced = injections[1:]
        theta_reduced = np.linalg.solve(B_reduced, inj_reduced)
        theta = np.concatenate([[0.0], theta_reduced])

        # Compute line flows
        flows = np.array([
            self.b[k] * (theta[self.from_bus[k]] - theta[self.to_bus[k]])
            for k in range(self.n_line)
        ])
        self.current_flows = flows

        # Compute cost
        total_cost = np.sum(self.cost * P)

        # Penalties
        self.balance_error = np.sum(P) - np.sum(self.demand)
        balance_penalty = 10 * abs(self.balance_error)

        flow_violation = np.sum(np.maximum(0, np.abs(flows) - self.f_max))
        flow_penalty = 10 * flow_violation

        # Reward = negative cost - penalties
        reward = -(total_cost / 10000 + balance_penalty + flow_penalty)

        obs = self._get_obs()
        done = False
        return obs, reward, done, False, {}
    
    def reset(self, seed=None):
        # Generate a random demand slightly at each episode
        self.demand = np.array([
            0.0,
            0.0,
            np.random.uniform(150.0, 300.0)
        ])
        self.current_flows = np.zeros(self.n_line)
        self.current_balance = 0.0
        return self._get_obs(), {}
    
    def _get_obs(self):
        return np.concatenate([
            self.demand,
            self.current_flows / self.f_max,
            [self.current_balance / np.sum(self.demand)]

        ])