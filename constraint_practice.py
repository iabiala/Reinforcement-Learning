import gymnasium as gym
from gymnasium import spaces
import numpy as np

class PowerGridConstraintsEnv(gym.Env):
    """
    My solution to solve DC Optimal Power Flow taking each time-step as 
    a single-step episode

    Arrangement (Python is zero-indexed):

        Bus 0: Generator 0 (max 200 MW, cost $20/MWh) - slack bus
        Bus 1: Generator 1 (max 300 MW, cost $30/MWh)
        Bus 2: Load bus (demand sampled between 150 MW and 300 MW for each reset)

    Line connections:
        0: Bus 0 -> Bus 1
        1: Bus 0 -> Bus 2
        2: Bus 1 -> Bus 2

    The idea behind DCOPF Economic Dispatch is that the cheapest generator is dispatched
    first up to its maximum, then the next cheapest covers any remaining demand which are 
    subject to thermal line limits and bus balance constraints 

    """
    # Initialize the environment
    def __init__(self):
        super().__init__()

        # Generator parameters
        # This defines the minimum and maximum capacity of the generators, where they are connected
        # and the cost of generating in $/MWh
        self.gen_bus = [0, 1]
        self.p_min = np.array([0.0, 0.0])
        self.p_max = np.array([200.0, 300.0])
        self.cost = np.array([20.0, 30.0])

        # Arrange the order of the generator from the cheapest to the expensive
        self.merit_order = list(np.argsort(self.cost))

        # Load parameters
        self.demand = np.array([0.0, 0.0, 250.0])

        # Network parameters (line susceptances)
        self.from_bus = [0, 0, 1]
        self.to_bus = [1, 2, 2]
        self.b = np.array([10.0, 5.0, 10.0])
        self.f_max = np.array([150.0, 150.0, 150.0])

        # Count of the generators, lines and buses
        self.n_gen = len(self.gen_bus)
        self.n_line = len(self.from_bus)
        self.n_bus = len(self.demand)

        # Calculate the cost of the generators when they run at full capacity
        self.max_cost = float(np.sum(self.p_max * self.cost)) 

        """
        Action space: Power output per generator
        """ 
        self.action_space = spaces.Box(
            low=np.array([0.0]),
            high=np.array([1.0]),
            dtype=np.float64
        )


        """
        Observation space: total demand, thermal flow, 
        each bus balance, fraction of the generator output dispatched
        """ 
        # obs_size = [total_demand, thermal line constraints]
        obs_size = 1 + self.n_line
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float64
        )

        # State
        self.current_flows = np.zeros(self.n_line)
        self.current_bus_balance = np.zeros(self.n_bus)
        self.current_merit_dispatch = np.zeros(self.n_gen)

        # Reset guard
        self._needs_reset = True
        self.reset()

    # Merit order dispatch
    def compute_merit_order_dispatch(self, total_demand):
        dispatch = np.zeros(self.n_gen)
        remaining = total_demand

        for g_id in self.merit_order:
            if remaining <= 0.0:
                break
            allocation = min(remaining, self.p_max[g_id])
            dispatch[g_id] = allocation
            remaining -= allocation
        return dispatch
        

    def compute_line_flows(self, theta):

       return np.array([
            self.b[k] * (theta[self.from_bus[k]] - theta[self.to_bus[k]])
            for k in range(self.n_line)
        ])
    
    # Compute the line susceptance
    def susceptance_matrix(self):
        B = np.zeros((self.n_bus, self.n_bus))
        for k in range(self.n_line):
            i, j = self.from_bus[k], self.to_bus[k]
            # self inductance
            B[i, i] += self.b[k]
            B[j, j] += self.b[k]
            # mutual inductance
            B[i, j] -= self.b[k]
            B[j, i] -= self.b[k]
        return B
    
    # Compute the line balance
    def compute_bus_balance(self, P, flows):

        balance = -self.demand.copy()

        # Add generation at each bus
        for g in range(self.n_gen):
            balance[self.gen_bus[g]] += P[g]
        
        # Subtract net flow leaving each bus
        for k in range(self.n_line):
            balance[self.from_bus[k]] -= flows[k]       # flow leaving from_bus
            balance[self.to_bus[k]] += flows[k]

        return balance
    
    def _get_obs(self):
        total_demand = np.sum(self.demand)
        return np.concatenate([
            [total_demand / 300.0],
            self.current_flows / self.f_max,
        ])
    

    # Reset function
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.demand = np.array([
            0.0,
            0.0,
            np.clip(self.np_random.normal(225.0, 25.0), 150.0, 300.0)
        ])

        self.current_flows = np.zeros(self.n_line)
        self.current_bus_balance = np.zeros(self.n_bus)

        total_demand = float(np.sum(self.demand))
        self.current_merit_dispatch = self.compute_merit_order_dispatch(total_demand)

        self._needs_reset = False
        return self._get_obs(), {}
    
    # Step function
    def step(self, action):
        # --- Clip action to generator limits ---
        total_demand = np.sum(self.demand)
        
        split = float(np.clip(action[0], 0.0, 1.0))
        g1 = np.clip(split * total_demand, self.p_min[0], self.p_max[0])
        g2 = np.clip(total_demand - g1,    self.p_min[1], self.p_max[1])
        P = np.array([g1, g2])

        merit_dispatch = self.compute_merit_order_dispatch(total_demand)
        self.current_merit_dispatch = merit_dispatch

        # Compute the net power injections
        injections = np.zeros(self.n_bus)
        for g in range(self.n_gen):
            injections[self.gen_bus[g]] += P[g]
        injections -= self.demand

        # --- DC power flow (bus 0 is slack) ---
        B = self.susceptance_matrix()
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
        cost_term = np.sum(self.cost * P) / self.max_cost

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


