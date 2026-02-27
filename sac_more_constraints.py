import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import EvalCallback
from envv_constraints import PowerGridMoreConstraintsEnv
import matplotlib.pyplot as plt
import pandas as pd

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self):
        reward = self.locals.get("rewards")
        if reward is not None:
            self.rewards.append(float(reward[0]))
        return True


env = PowerGridMoreConstraintsEnv()
callback = RewardCallback()

model = SAC(
    "MlpPolicy",
    env,
    verbose=1,
    seed=SEED,
    learning_rate=3e-4,
    buffer_size=100_000,
    learning_starts=1000,
    batch_size=256,
    tau=0.005,
    gamma=0.0,          # bandit environment — no future rewards to discount
    ent_coef="auto",    # SAC tunes entropy coefficient automatically
    policy_kwargs=dict(net_arch=[128, 128])
)

model.learn(total_timesteps=200_000, callback=callback)
model.save("sac_powergrid_with_power_balance")

# --- Single Evaluation ---
obs, info = env.reset(seed=SEED)
action, _ = model.predict(obs, deterministic=True)
obs, reward, terminated, truncated, info = env.step(action)

demand = sum(env.demand)

g1_opt = min(env.p_max[0], demand)
g2_opt = max(0.0, demand - g1_opt)
optimal_cost = 20.0 * g1_opt + 30.0 * g2_opt
actual_cost  = 20.0 * action[0] + 30.0 * action[1]

print("Action:", action)
print("Reward:", reward)
print("\n--- Dispatch Results ---")
print(f"G1 dispatch      : {action[0]:.2f} MW")
print(f"G2 dispatch      : {action[1]:.2f} MW")
print(f"Total generation : {action[0] + action[1]:.2f} MW")
print(f"Total demand     : {demand:.2f} MW")
print(f"Balance error    : {abs((action[0] + action[1]) - demand):.2f} MW")
print(f"Total cost       : ${actual_cost:.2f}")
print(f"Optimal cost (unconstrained): ${optimal_cost:.2f}")
print(f"Cost gap         : ${actual_cost - optimal_cost:.2f}")
print(f"Balance error MW : {sum(abs(x) for x in info['bus_balance_mw']):.2f}")
print(f"Flow violation MW: {info['flow_violation_mw']:.2f}")


eval_env = PowerGridMoreConstraintsEnv()
eval_callback = EvalCallback(
    eval_env,
    eval_freq=5000,
    n_eval_episodes=50,
    deterministic=True,
    verbose=1
)

model.learn(total_timesteps=200_000, callback=[callback, eval_callback])
# --- Plot ---
window = 4000
smoothed = pd.Series(callback.rewards).rolling(window).mean()

plt.figure(figsize=(10, 5))
plt.plot(callback.rewards, color='darkgray', alpha=0.5,
         linewidth=0.5, label='Raw reward')
plt.plot(smoothed, color='blue', linewidth=1.5,
         label=f'Sliding average (window={window})')
plt.xlabel("Timestep")
plt.ylabel("Reward")
plt.title("SAC Training 8*3*8 Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
