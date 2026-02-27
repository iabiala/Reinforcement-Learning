import gymnasium as gym
from gymnasium import spaces
import numpy as np


class PowerGridMoreConstraintsEnv(gym.Env):
    """
    DC Optimal Power Flow environment (single-step episodes).

    Topology:
        Bus 0: Generator 0 (max 200 MW) — slack bus
        Bus 1: Generator 1 (max 300 MW)
        Bus 2: Load bus (demand sampled in [150, 300] MW on each reset)

    Lines:
        0: Bus 0 → Bus 1
        1: Bus 0 → Bus 2
        2: Bus 1 → Bus 2
    """

    def __init__(self):
        super().__init__()

        # --- Generator parameters ---
        self.gen_bus = [0, 1]
        self.p_min = np.array([0.0, 0.0])
        self.p_max = np.array([200.0, 300.0])
        self.cost = np.array([20.0, 30.0])

        # --- Load ---
        self.demand = np.array([0.0, 0.0, 250.0])

        # --- Network parameters (positive susceptances) ---
        self.from_bus = [0, 0, 1]
        self.to_bus = [1, 2, 2]
        self.b = np.array([10.0, 5.0, 10.0])
        self.f_max = np.array([150.0, 150.0, 150.0])

        # --- Derived counts ---
        self.n_gen = len(self.gen_bus)
        self.n_line = len(self.from_bus)
        self.n_bus = len(self.demand)

        # --- Sanity checks ---
        assert len(self.gen_bus) == self.n_gen
        assert max(self.gen_bus) < self.n_bus
        assert max(max(self.from_bus), max(self.to_bus)) < self.n_bus

        # Maximum prices of deploying the two generators
        self._max_cost = float(np.sum(self.p_max * self.cost))  # 13 000

        # --- Spaces ---
        self.action_space = spaces.Box(
            low=self.p_min,
            high=self.p_max,
            dtype=np.float64
        )

        # obs: [total_demand, flow_1, flow_2, flow_3, balance]  → 5 features
        obs_size = 1 + self.n_line + 1
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float64
        )

        # --- State ---
        self.current_flows = np.zeros(self.n_line)
        self.current_balance = 0.0

        # --- Reset guard ---
        self._needs_reset = True

        # Initialise state via reset so obs is valid from the start
        self.reset()

    def compute_line_flows(self, theta: np.ndarray) -> np.ndarray:
        """Return MW flows on each line given bus voltage angles theta."""
        return np.array([
            self.b[k] * (theta[self.from_bus[k]] - theta[self.to_bus[k]])
            for k in range(self.n_line)
        ])

    def _build_b_matrix(self) -> np.ndarray:
        """Build the full nodal susceptance (B) matrix."""
        B = np.zeros((self.n_bus, self.n_bus))
        for k in range(self.n_line):
            i, j = self.from_bus[k], self.to_bus[k]
            B[i, i] += self.b[k]
            B[j, j] += self.b[k]
            B[i, j] -= self.b[k]
            B[j, i] -= self.b[k]
        return B

    def _get_obs(self) -> np.ndarray:
        total_demand = np.sum(self.demand)
        return np.concatenate([
            [total_demand / 300.0],             # normalised to [0, 1]
            self.current_flows / self.f_max,    # normalised to [-1, 1]
            [self.current_balance / 300.0]      # normalised to [-1, 1]
        ])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.demand = np.array([
            0.0,
            0.0,
            self.np_random.uniform(150.0, 300.0)
        ])
        self.current_flows = np.zeros(self.n_line)
        self.current_balance = 0.0

        self._needs_reset = False

        return self._get_obs(), {}

    def step(self, action):

        # --- Clip action to generator limits ---
        P = np.clip(action, self.p_min, self.p_max).astype(np.float64)

        # --- Net power injections at each bus ---
        injections = np.zeros(self.n_bus)
        for g in range(self.n_gen):
            injections[self.gen_bus[g]] += P[g]
        injections -= self.demand

        # --- DC power flow (bus 0 is slack) ---
        B = self._build_b_matrix()
        B_reduced = B[1:, 1:]

        try:
            theta_reduced = np.linalg.solve(B_reduced, injections[1:])
        except np.linalg.LinAlgError:
            self._needs_reset = True
            return self._get_obs(), -1e6, True, False, {"error": "singular_b_matrix"}

        theta = np.concatenate([[0.0], theta_reduced])

        # --- Line flows ---
        flows = self.compute_line_flows(theta)
        self.current_flows = flows

        # --- Power balance error ---
        self.current_balance = float(np.sum(P) - np.sum(self.demand))

        # --- Reward components ---
        # Generation cost, normalised to [0, 1]
        cost_term = np.sum(self.cost * P) / self._max_cost

        # Power balance penalty, normalised to [0, ~1.7]
        balance_penalty = abs(self.current_balance) / 300.0

        # Thermal limit penalty — penalize each line individually
        flow_penalty = 0.0
        for k in range(self.n_line):
            if abs(flows[k]) > self.f_max[k]:
                flow_penalty += (abs(flows[k]) - self.f_max[k]) / self.f_max[k]
            else:
                flow_penalty += 0.0

        # Economic dispatch penalty — penalize G2 usage when G1 is not maxed out
        # g1_headroom: how much G1 capacity is left unused [0, 1]
        # g2_usage: how much of G2 is being dispatched [0, 1]
        # penalty is high when G1 has room but G2 is being used anyway
        economic_penalty = 0.0
        if P[0] < self.p_max[0] and P[1] > 0:
            g1_headroom = (self.p_max[0] - P[0]) / self.p_max[0]
            g2_usage = P[1] / self.p_max[1]
            economic_penalty = g1_headroom * g2_usage
        else:
            economic_penalty = 0.0

 
        reward = -(cost_term + (8.0 * balance_penalty) + (3.0 * flow_penalty) + (5.0 * economic_penalty))

        

        # Episode is done — require reset() before next step()
        self._needs_reset = True

        flow_violation_mw = sum(
            max(0, abs(flows[k]) - self.f_max[k]) for k in range(self.n_line)
        )

        return self._get_obs(), reward, True, False, {
            "balance_error_mw": abs(self.current_balance),
            "flow_violation_mw": float(flow_violation_mw)
        }
