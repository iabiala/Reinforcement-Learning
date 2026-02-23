"""
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from envv import PowerGridEnv
import matplotlib.pyplot as plt

# Define callback
class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self):
        if self.locals.get("rewards") is not None:
            self.rewards.append(self.locals["rewards"][0])
        return True

# Create env and callback
env = PowerGridEnv()
callback = RewardCallback()

# Train - pass callback here
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=500000, callback=callback)  # <-- callback passed here

# Test the trained agent
obs, info = env.reset()
action, _ = model.predict(obs)
obs, reward, terminated, truncated, info = env.step(action)
print("Action:", action)
print("Reward:", reward)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(callback.rewards)
plt.xlabel("Timestep")
plt.ylabel("Reward")
plt.title("PPO Training Reward")
plt.grid(True)
plt.show()
"""
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from envv import PowerGridEnv
import matplotlib.pyplot as plt

# Define callback
class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self):
        if self.locals.get("rewards") is not None:
            self.rewards.append(self.locals["rewards"][0])
        return True

# Create env and callback
env = PowerGridEnv()
callback = RewardCallback()

# Train
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=2000000, callback=callback)

# Test the trained agent
obs, info = env.reset()
action, _ = model.predict(obs, deterministic=True)  # deterministic=True for best action
obs, reward, terminated, truncated, info = env.step(action)

# Print results
print("Action:", action)
print("Reward:", reward)
print("\n--- Dispatch Results ---")
print(f"G1 dispatch      : {action[0]:.2f} MW")
print(f"G2 dispatch      : {action[1]:.2f} MW")
print(f"Total generation : {action[0] + action[1]:.2f} MW")
print(f"Total demand     : {sum(env.demand):.2f} MW")
print(f"Balance error    : {abs((action[0] + action[1]) - sum(env.demand)):.2f} MW")
print(f"Total cost       : ${(20 * action[0]) + (30 * action[1]):.2f}")
print(f"Optimal cost     : $5500.00")
print(f"Cost gap         : ${((20 * action[0]) + (30 * action[1])) - 5500:.2f}")

# Plot
plt.figure(figsize=(10, 5))
plt.plot(callback.rewards)
plt.xlabel("Timestep")
plt.ylabel("Reward")
plt.title("PPO Training Reward")
plt.grid(True)
plt.show()