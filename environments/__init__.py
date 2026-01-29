import gymnasium as gym

# LunarLander only
from .lunar_lander import LunarLanderLLM
gym.register(
    id='LunarLanderLLM-v3',
    entry_point='environments:LunarLanderLLM',
    max_episode_steps=1000,
    reward_threshold=200,
)