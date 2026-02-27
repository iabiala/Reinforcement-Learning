import numpy as np
import torch
from stable_baselines3 import SAC
from envv_constraints import PowerGridMoreConstraintsEnv
import pandas as pd

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

env = PowerGridMoreConstraintsEnv()
model = SAC.load("sac_powergrid_with_power_balance", env=env)

# --- Random Demand Test (10 samples) ---
print("\n--- Random Demand Test Results ---")
rng = np.random.default_rng(SEED)
demands = rng.uniform(150.0, 300.0, size=30)

results = []

for i, demand_val in enumerate(demands):
    # Properly reset env then override demand
    obs, _ = env.reset(seed=int(demand_val * 1000))
    env.demand = np.array([0.0, 0.0, demand_val])
    env.current_merit_dispatch = env.compute_merit_order_dispatch(demand_val)
    obs = env._get_obs()

    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    # Recompute G1/G2 MW from split ratio
    split = float(action[0])
    g1_mw = float(np.clip(split * demand_val, env.p_min[0], env.p_max[0]))
    g2_mw = float(np.clip(demand_val - g1_mw, env.p_min[1], env.p_max[1]))

    actual_cost = 20.0 * g1_mw + 30.0 * g2_mw
    g1_opt = min(env.p_max[0], demand_val)
    g2_opt = max(0.0, demand_val - g1_opt)
    optimal_cost = 20.0 * g1_opt + 30.0 * g2_opt

    # Sum per-bus balance residuals for total balance error
    balance_error = sum(abs(x) for x in info["bus_balance_mw"])

    results.append({
        "Test #":                i + 1,
        "Demand (MW)":           round(demand_val, 2),
        "G1 Dispatch (MW)":      round(g1_mw, 2),
        "G2 Dispatch (MW)":      round(g2_mw, 2),
        "Total Generation (MW)": round(g1_mw + g2_mw, 2),
        "Balance Error (MW)":    round(balance_error, 2),
        "Flow Violation (MW)":   round(info["flow_violation_mw"], 2),
        "Actual Cost ($)":       round(actual_cost, 2),
        "Optimal Cost ($)":      round(optimal_cost, 2),
        "Cost Gap ($)":          round(actual_cost - optimal_cost, 2),
        "Reward":                round(float(reward), 4),
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))
df.to_excel("agent_test_results_6_pb.xlsx", index=False)
print("\nResults saved to agent_test_results_6_pb.xlsx")