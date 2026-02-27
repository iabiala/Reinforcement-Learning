import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from envv_constraints import PowerGridMoreConstraintsEnv
import matplotlib.pyplot as plt
import pandas as pd

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Define callback to track per-step rewards
class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self):
        if self.locals.get("rewards") is not None:
            self.rewards.append(self.locals["rewards"][0])
        return True


# Create env and callback
env = PowerGridMoreConstraintsEnv()
env.reset(seed=SEED)
callback = RewardCallback()

# Train with tuned hyperparameters
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    seed=SEED,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    ent_coef=0.01,
    policy_kwargs=dict(net_arch=[64, 64])
)

model.learn(total_timesteps=1_000_000, callback=callback)

# Test the trained agent
obs, info = env.reset(seed=SEED)
action, _ = model.predict(obs, deterministic=True)
obs, reward, terminated, truncated, info = env.step(action)

# Compute optimal cost for the actual demand this episode
demand = sum(env.demand)
g1_opt = min(env.p_max[0], demand)
g2_opt = max(0.0, demand - g1_opt)
optimal_cost = 20.0 * g1_opt + 30.0 * g2_opt
actual_cost = 20.0 * action[0] + 30.0 * action[1]

# Print results
print("Action:", action)
print("Reward:", reward)
print("\n--- Dispatch Results ---")
print(f"G1 dispatch      : {action[0]:.2f} MW")
print(f"G2 dispatch      : {action[1]:.2f} MW")
print(f"Total generation : {action[0] + action[1]:.2f} MW")
print(f"Total demand     : {demand:.2f} MW")
print(f"Balance error    : {abs((action[0] + action[1]) - demand):.2f} MW")
print(f"Total cost       : ${actual_cost:.2f}")
print(f"Optimal cost     : ${optimal_cost:.2f}")
print(f"Cost gap         : ${actual_cost - optimal_cost:.2f}")

# Plot training reward with sliding average
window = 5000
smoothed = pd.Series(callback.rewards).rolling(window).mean()

plt.figure(figsize=(10, 5))
plt.plot(callback.rewards, color='lightblue', alpha=0.3, linewidth=0.5, label='Raw reward')
plt.plot(smoothed, color='blue', linewidth=1.5, label=f'Sliding average (window={window})')
plt.xlabel("Timestep")
plt.ylabel("Reward")
plt.title("PPO Training Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()