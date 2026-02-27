import gymnasium as gym
from gymnasium import spaces
import numpy as np


class PowerGridMoreConstraintsEnv(gym.Env):
    """
    DC Optimal Power Flow environment (single-step episodes).

    Topology:
        Bus 0: Generator 0 (max 200 MW, cost $20/MWh) — slack bus
        Bus 1: Generator 1 (max 300 MW, cost $30/MWh)
        Bus 2: Load bus (demand sampled in [150, 300] MW on each reset)

    Lines:
        0: Bus 0 → Bus 1
        1: Bus 0 → Bus 2
        2: Bus 1 → Bus 2

    Merit-Order Dispatch Logic:
        Generators are sorted by cost (ascending). The cheapest generator is
        dispatched first up to its maximum, then the next cheapest covers
        any remaining demand — subject to thermal line limits.
    """

    def __init__(self):
        super().__init__()

        # --- Generator parameters ---
        self.gen_bus = [0, 1]
        self.p_min = np.array([0.0, 0.0])
        self.p_max = np.array([200.0, 300.0])
        self.cost = np.array([20.0, 30.0])

        # --- Precompute merit order (cheapest first) ---
        self.merit_order = list(np.argsort(self.cost))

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

        # Maximum cost of deploying all generators at max output
        self._max_cost = float(np.sum(self.p_max * self.cost))  # 13,000

        # --- Action space: agent proposes generation per generator ---
        self.action_space = spaces.Box(
            low=np.array([0.0]), 
            high=np.array([1.0]), 
            dtype=np.float64)

        # obs: [total_demand, flow_1, flow_2, flow_3, bus_balance_0, bus_balance_1, bus_balance_2,
        #        merit_gen0_dispatch_frac, merit_gen1_dispatch_frac]
        obs_size = 1 + self.n_line + self.n_bus + self.n_gen
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float64
        )

        # --- State ---
        self.current_flows = np.zeros(self.n_line)
        self.current_bus_balance = np.zeros(self.n_bus)   # per-bus mismatch (MW)
        self.current_merit_dispatch = np.zeros(self.n_gen)

        # --- Reset guard ---
        self._needs_reset = True

        self.reset()

    # ------------------------------------------------------------------
    # Merit-order reference dispatch
    # ------------------------------------------------------------------
    def compute_merit_order_dispatch(self, total_demand: float) -> np.ndarray:
        """
        Compute the ideal merit-order (economic) dispatch.

        Generators are filled in ascending cost order.  Each generator is
        dispatched to its p_max before the next one is turned on.

        Parameters
        ----------
        total_demand : float
            Total system load in MW.

        Returns
        -------
        np.ndarray, shape (n_gen,)
            Optimal dispatch for each generator in MW.
        """
        dispatch = np.zeros(self.n_gen)
        remaining = total_demand

        for g_idx in self.merit_order:
            if remaining <= 0.0:
                break
            allocation = min(remaining, self.p_max[g_idx])
            dispatch[g_idx] = allocation
            remaining -= allocation

        return dispatch

    # ------------------------------------------------------------------
    # Network helpers
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Per-bus balance residuals
    # ------------------------------------------------------------------
    def compute_bus_balance(self, P: np.ndarray, flows: np.ndarray) -> np.ndarray:
        """
        Compute the power balance residual at every bus.

        For bus i:
            balance[i] = generation[i] - demand[i]
                         - sum of flows leaving i
                         + sum of flows entering i

        A perfectly balanced bus has balance[i] == 0.

        Parameters
        ----------
        P : np.ndarray, shape (n_gen,)
            Scheduled generation (MW).
        flows : np.ndarray, shape (n_line,)
            Line flows (MW), signed by from→to convention.

        Returns
        -------
        np.ndarray, shape (n_bus,)
            Residual injection at each bus (MW).  Positive = surplus,
            negative = deficit.
        """
        balance = -self.demand.copy()

        # Add generation at each bus
        for g in range(self.n_gen):
            balance[self.gen_bus[g]] += P[g]

        # Subtract net flow leaving each bus
        for k in range(self.n_line):
            balance[self.from_bus[k]] -= flows[k]   # flow leaves from_bus
            balance[self.to_bus[k]]   += flows[k]   # flow enters to_bus

        return balance

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        total_demand = np.sum(self.demand)
        return np.concatenate([
            [total_demand / 300.0],                              # [0, 1]
            self.current_flows / self.f_max,                    # [-1, 1]
            self.current_bus_balance / 300.0,                   # per-bus balance, normalised
            self.current_merit_dispatch / self.p_max,           # [0, 1] per gen
        ])

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.demand = np.array([
            0.0,
            0.0,
            self.np_random.uniform(150.0, 300.0)
        ])
        self.current_flows = np.zeros(self.n_line)
        self.current_bus_balance = np.zeros(self.n_bus)

        total_demand = float(np.sum(self.demand))
        self.current_merit_dispatch = self.compute_merit_order_dispatch(total_demand)

        self._needs_reset = False
        return self._get_obs(), {}

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action):
        """
        The agent proposes raw generation values P[g] for each generator.

        The environment enforces:
          - per-bus power balance (each bus must balance via network flows)
          - thermal line limits
          - merit-order economic dispatch
        """

        # --- Clip action to generator limits ---
        total_demand = np.sum(self.demand)
        
        split = float(np.clip(action[0], 0.0, 1.0))
        g1 = np.clip(split * total_demand, self.p_min[0], self.p_max[0])
        g2 = np.clip(total_demand - g1,    self.p_min[1], self.p_max[1])
        P = np.array([g1, g2])

        total_demand = float(np.sum(self.demand))

        # --- Compute the merit-order reference dispatch ---
        merit_dispatch = self.compute_merit_order_dispatch(total_demand)
        self.current_merit_dispatch = merit_dispatch

        # --- Net power injections at each bus (for DC power flow solve) ---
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

        # --- Per-bus balance residuals ---
        bus_balance = self.compute_bus_balance(P, flows)
        self.current_bus_balance = bus_balance

        # ============================================================
        # Reward components
        # ============================================================

        # 1. Generation cost, normalised to [0, 1]
        cost_term = np.sum(self.cost * P) / self._max_cost

        # 2. Per-bus power balance penalty
        #    Each bus must independently balance; penalise all residuals.
        #    Normalise by 300 MW (max system demand) so the scale matches
        #    the other penalty terms.
        bus_balance_penalty = np.sum(bus_balance ** 2) / (300.0 ** 2)

        # 3. Thermal limit penalty — penalise per-line overloads
        flow_penalty = sum(
            max(0.0, abs(flows[k]) - self.f_max[k]) / self.f_max[k]
            for k in range(self.n_line)
        )

        # 4. Merit-order penalty
        merit_penalty = 0.0
        for rank, g_idx in enumerate(self.merit_order):
            ref = merit_dispatch[g_idx]
            actual = P[g_idx]
            deviation = abs(actual - ref) / self.p_max[g_idx]
            merit_penalty += deviation

            if rank < len(self.merit_order) - 1:
                cheaper_shortfall = max(0.0, ref - actual) / self.p_max[g_idx]
                next_g = self.merit_order[rank + 1]
                expensive_excess = max(0.0, P[next_g] - merit_dispatch[next_g]) / self.p_max[next_g]
                merit_penalty += cheaper_shortfall * expensive_excess * 2.0

        # ============================================================
        # Composite reward
        # ============================================================
        reward = -(
            cost_term
            + 8.0 * bus_balance_penalty   # top priority: per-bus balance
            + 3.0 * flow_penalty          # thermal constraints
            + 8.0 * merit_penalty         # economic merit-order compliance
        )

        self._needs_reset = True

        flow_violation_mw = sum(
            max(0.0, abs(flows[k]) - self.f_max[k]) for k in range(self.n_line)
        )
        merit_deviation_mw = float(np.sum(np.abs(P - merit_dispatch)))

        return self._get_obs(), reward, True, False, {
            "bus_balance_mw":       bus_balance.tolist(),        # per-bus residuals
            "flow_violation_mw":    float(flow_violation_mw),
            "merit_dispatch_ref":   merit_dispatch.tolist(),
            "merit_deviation_mw":   merit_deviation_mw,
            "agent_dispatch":       P.tolist(),
        }