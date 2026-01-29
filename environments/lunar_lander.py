import gymnasium as gym
from gymnasium import spaces
from gym_llm import LLMEnv
import numpy as np


class LunarLanderLLM(gym.Env, LLMEnv):
    """
    LunarLander-v3 wrapper for LLM control.
    Based on official Gymnasium documentation.
    """
    def __init__(self, render_mode=None):
        self.env = gym.make('LunarLander-v3', render_mode=render_mode)
        
        # Convert 8-dim observation to Dict with clear names
        self.observation_space = spaces.Dict({
            'x_position': spaces.Box(low=-2.5, high=2.5, shape=(), dtype=np.float32),
            'y_position': spaces.Box(low=-2.5, high=2.5, shape=(), dtype=np.float32),
            'x_velocity': spaces.Box(low=-10, high=10, shape=(), dtype=np.float32),
            'y_velocity': spaces.Box(low=-10, high=10, shape=(), dtype=np.float32),
            'angle': spaces.Box(low=-6.28, high=6.28, shape=(), dtype=np.float32),
            'angular_velocity': spaces.Box(low=-10, high=10, shape=(), dtype=np.float32),
            'left_leg_contact': spaces.Discrete(2),
            'right_leg_contact': spaces.Discrete(2)
        })
        
        self.action_space = self.env.action_space
        self.metadata = self.env.metadata
    
    def _array_to_dict(self, obs_array):
        """Convert 8-dim array to Dict observation"""
        return {
            'x_position': float(obs_array[0]),
            'y_position': float(obs_array[1]),
            'x_velocity': float(obs_array[2]),
            'y_velocity': float(obs_array[3]),
            'angle': float(obs_array[4]),
            'angular_velocity': float(obs_array[5]),
            'left_leg_contact': int(obs_array[6]),
            'right_leg_contact': int(obs_array[7])
        }
    
    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        obs_dict = self._array_to_dict(obs)
        return obs_dict, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_dict = self._array_to_dict(obs)
        return obs_dict, reward, terminated, truncated, info
    
    def render(self):
        return self.env.render()
    
    def close(self):
        return self.env.close()
    
    def get_observation_schema(self) -> dict:
        """
        Official observation space from Gymnasium docs.
        Note: Angular velocity units are in 0.4 rad/s (multiply by 2.5 for rad/s)
        """
        return {
            'x_position': 'Horizontal position relative to landing pad. 0.0 = center of landing pad (TARGET). Negative = LEFT of pad, Positive = RIGHT of pad. Range: -2.5 to 2.5',
            'y_position': 'Vertical height above ground. 0.0 = ground level / landing pad surface (TARGET). Higher value = higher altitude. Range: -2.5 to 2.5 (typically starts around 1.4)',
            'x_velocity': 'Horizontal velocity. Negative = moving LEFT, Positive = moving RIGHT. Range: -10 to 10',
            'y_velocity': 'Vertical velocity. Negative = descending (falling DOWN), Positive = ascending (moving UP). Range: -10 to 10',
            'angle': 'Lander tilt angle in radians. 0.0 = perfectly upright (TARGET), Negative = tilted LEFT, Positive = tilted RIGHT. Range: -6.28 to 6.28 (approximately -2π to 2π)',
            'angular_velocity': 'Rotation speed (in units of 0.4 rad/s). Negative = rotating LEFT, Positive = rotating RIGHT. Range: -10 to 10',
            'left_leg_contact': '1 if left landing leg is touching ground, 0 if not',
            'right_leg_contact': '1 if right landing leg is touching ground, 0 if not'
        }
    
    def get_action_schema(self) -> dict:
        """
        Official action space from Gymnasium docs.
        Note: Side thruster position changes with lander orientation (known bug),
        causing orientation-dependent torque effects.
        """
        return {
            0: 'Do NOTHING - Coast with no thrust (saves fuel but lander falls due to gravity)',
            1: 'Fire LEFT orientation engine - Helps rotate/tilt the lander. Cost: -0.03 per frame',
            2: 'Fire MAIN engine - Thrust downward, pushes lander UP, increases y_velocity (slows descent or ascends). Cost: -0.3 per frame',
            3: 'Fire RIGHT orientation engine - Helps rotate/tilt the lander. Cost: -0.03 per frame'
        }
    
    def get_goal_description(self) -> str:
        """Official goal and reward structure from Gymnasium docs"""
        return '''Land the lunar module safely on the landing pad at coordinates (0, 0).

PRIMARY OBJECTIVE:
- Target position: x = 0, y = 0 (center of landing pad, ground level)
- Success criterion: Score 200+ points in total
- Landing outside the pad is possible but reduces score

REWARD STRUCTURE (per step):
- Position reward: Closer to (0, 0) = Higher reward
- Velocity reward: Slower movement = Higher reward
- Angle penalty: More upright (angle ≈ 0) = Higher reward
- Leg contact: +10 points for each leg that is in contact with the ground
- Fuel costs: Main engine -0.3, Side engines -0.03 per frame
- Landing outcome: Safe landing = +100, Crash = -100

TERMINATION CONDITIONS:
- Lander crashes (body touches ground): -100 penalty, episode ends
- Lander exits viewport (|x| > 1): Episode ends
- Lander becomes inactive (stops moving): Episode ends

PHYSICS NOTES:
- Gravity: -10.0 (constant downward acceleration)
- Side thrusters have orientation-dependent torque (documented bug)
- Fuel is infinite (no fuel limit)
- Landing pad is always at (0, 0)

OPTIMAL STRATEGY (from Pontryagin's maximum principle):
Engines should be at full throttle or off (discrete actions).

CONTROL PRIORITIES (guidelines, not strict rules):
1. Prevent crash: Control descent speed (y_velocity) with MAIN engine
   - Monitor both y_position and y_velocity
   - Fast descent + low altitude = high crash risk
   
2. Stabilize angle: Keep upright (angle ≈ 0) with side engines
   - Tilted RIGHT (angle > 0): Use LEFT engine (Action 1) to rotate counter-clockwise
   - Tilted LEFT (angle < 0): Use RIGHT engine (Action 3) to rotate clockwise
   
3. Center position: Move toward x = 0 with side engines
   - Drifting RIGHT (x > 0): Use LEFT engine (Action 1) to push left
   - Drifting LEFT (x < 0): Use RIGHT engine (Action 3) to push right
   - Only when descent and angle are controlled
   
4. Soft landing: Both legs touch ground gently for maximum bonus
   - Controlled descent speed
   - Upright orientation
   - Centered on pad

Note: Specific thresholds (e.g., "fast descent" or "significant tilt") are context-dependent.
Balance safety vs fuel efficiency based on the current situation.'''


# Register environment
gym.register(
    id='LunarLanderLLM-v3',
    entry_point='environments.lunar_lander:LunarLanderLLM',
    max_episode_steps=1000,
    reward_threshold=200,
)