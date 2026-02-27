from envv_constraints import PowerGridMoreConstraintsEnv
import numpy as np

# Create environment
env = PowerGridMoreConstraintsEnv()

# Test random action
obs, info = env.reset()

print("Initial observation:", obs)

# Take a random action
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)



print("Action taken:", action)
print("Reward:", reward)
print("Next observation:", obs)