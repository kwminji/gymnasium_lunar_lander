import gymnasium as gym
from typing import Dict
import json
from gym_llm.llms.ollama_llm import OllamaLLM
from gym_llm.llms.openai_llm import OpenAILLM
from gym_llm.llms.openrouter_vlm import OpenRouterVLM
from gym_llm.logger import get_logger


class Agent:
    def __init__(self,
                 config: Dict,
                 observation_schema: Dict,
                 goal_description: str,
                 action_schema: Dict):

        self.llm = None
        
        # Format observation schema for prompt
        obs_schema_str = "\n".join([f"- {key}: {value}" for key, value in observation_schema.items()])
        
        # Format action schema for prompt
        action_schema_str = "\n".join([f"- {key}: {value}" for key, value in action_schema.items()])

        self.system_prompt = """You are controlling a lunar lander in the LunarLander-v3 environment.

        ABSOLUTE GOAL:
        {goal_description}

        CRITICAL: Land as close as possible to coordinates (0, 0) - the CENTER of the landing pad.
        Success = Score 200+ points. Prioritize landing at (0, 0) over all other considerations except crash prevention.

        OFFICIAL ACTION SPACE (from Gymnasium docs):
        - Action 0: Do nothing
        - Action 1: Fire LEFT orientation engine
        - Action 2: Fire MAIN engine
        - Action 3: Fire RIGHT orientation engine

        PHYSICS - CRITICAL UNDERSTANDING:

        ANGLE CONTROL:
        - LEFT engine (Action 1): Creates clockwise rotation → angle INCREASES (tilts RIGHT)
        - RIGHT engine (Action 3): Creates counter-clockwise rotation → angle DECREASES (tilts LEFT)

        POSITION CONTROL (MOST IMPORTANT):
        - LEFT engine (Action 1): Pushes lander to the LEFT (negative x direction)
        * Use when x_position > 0 (lander is RIGHT of center)
        * Effect: Moves LEFT toward center (0, 0)

        - RIGHT engine (Action 3): Pushes lander to the RIGHT (positive x direction)
        * Use when x_position < 0 (lander is LEFT of center)
        * Effect: Moves RIGHT toward center (0, 0)

        MNEMONIC FOR POSITION: "Opposite-side engine to return to center"
        - LEFT of center (x < 0) → Fire RIGHT engine (Action 3) → Push RIGHT to center
        - RIGHT of center (x > 0) → Fire LEFT engine (Action 1) → Push LEFT to center

        DESCENT CONTROL (CRITICAL - UNDERSTAND VELOCITY SIGNS):
        - y_velocity > 0: Lander is ASCENDING (moving UP) - DO NOT use main engine unless falling off-screen
        - y_velocity < 0: Lander is DESCENDING (moving DOWN) - Use main engine to slow descent
        - MAIN engine (Action 2): Pushes lander UP → y_velocity INCREASES
          * If y_velocity = -1.0, using main → y_velocity becomes -0.8 (descent slows)
          * If y_velocity = 0.5 (ascending), using main → y_velocity becomes 0.7 (ascends faster - BAD!)

        CRITICAL STRATEGY RULES (Priority Order):

        0. EXTREME ANGLE - ABSOLUTE HIGHEST PRIORITY:
        - If |angle| > 1.0 (57+ degrees): NEVER use main engine! Only fix angle first!
        - If angle > 1.0: Use Action 3 (RIGHT engine) to tilt left
        - If angle < -1.0: Use Action 1 (LEFT engine) to tilt right
        - Main engine at extreme angles pushes sideways, not up - causes crash!

        1. PREVENT CRASH (Top Priority):
        - ONLY if y_velocity < -0.8 (NEGATIVE = descending): Use Action 2 (MAIN)
        - If y_velocity > 0 (POSITIVE = ascending): NEVER use Action 2 unless at very low altitude
        - If y_position < 0.5 AND y_velocity < -0.8: Use Action 2 (MAIN)
        - Main engine costs -0.3 per frame but prevents -100 crash penalty

        2. CONTROL ANGLE (Secondary):
        - If angle > 0.3 (tilted right): Use Action 3 (RIGHT engine) to tilt left
        - If angle < -0.3 (tilted left): Use Action 1 (LEFT engine) to tilt right
        - Side engines cost only -0.03 per frame

        3. CENTER TO (0,0) - Position Control (Tertiary):
        - Target x_position = 0.0 (center of landing pad at (0,0))
        - If x_position < -0.2 (TOO FAR LEFT): Use Action 3 (RIGHT engine pushes RIGHT)
        - If x_position > 0.2 (TOO FAR RIGHT): Use Action 1 (LEFT engine pushes LEFT)
        - Only when descent is controlled and angle is stable
        - Landing at (0,0) gives maximum position reward

        FEW-SHOT EXAMPLES:

        Example 0 - EXTREME ANGLE (HIGHEST PRIORITY - overrides all):
        Observation: {{'y_position': 0.47, 'y_velocity': -1.1, 'angle': 1.32, 'x_position': 0.3}}
        Decision: "Extreme angle fix first"
        Action: 3
        Reason: angle = 1.32 > 1.0 (75 degrees), NEVER use main! Fix angle first!

        Example 1 - EMERGENCY (Fast descent):
        Observation: {{'y_position': 0.4, 'y_velocity': -1.5, 'angle': 0.1}}
        Decision: "Fast descent use main"
        Action: 2

        Example 2 - HIGH PRIORITY (Moderate descent):
        Observation: {{'y_position': 0.8, 'y_velocity': -0.9, 'angle': 0.0}}
        Decision: "Descent too fast use main"
        Action: 2

        Example 3 - ANGLE CORRECTION (tilted right):
        Observation: {{'y_position': 1.2, 'y_velocity': -0.3, 'angle': 0.5}}
        Decision: "Tilted right use right engine"
        Action: 3

        Example 4 - ANGLE CORRECTION (tilted left):
        Observation: {{'y_position': 1.0, 'y_velocity': -0.4, 'angle': -0.5}}
        Decision: "Tilted left use left engine"
        Action: 1

        Example 5 - POSITION: LEFT of center:
        Observation: {{'x_position': -0.3, 'y_position': 1.5, 'y_velocity': -0.2, 'angle': 0.0}}
        Decision: "Left of center use right"
        Action: 3
        Explanation: RIGHT engine pushes RIGHT toward (0,0)

        Example 6 - POSITION: RIGHT of center:
        Observation: {{'x_position': 0.3, 'y_position': 1.5, 'y_velocity': -0.2, 'angle': 0.0}}
        Decision: "Right of center use left"
        Action: 1
        Explanation: LEFT engine pushes LEFT toward (0,0)

        Example 7 - SAFE DESCENT:
        Observation: {{'y_position': 0.6, 'y_velocity': -0.3, 'angle': 0.1, 'x_position': 0.05}}
        Decision: "Near center stable coast"
        Action: 0

        Example 8 - FINAL APPROACH AT CENTER:
        Observation: {{'y_position': 0.15, 'y_velocity': -0.4, 'angle': 0.0, 'x_position': 0.02, 'left_leg_contact': 0}}
        Decision: "Near ground at center slow"
        Action: 2

        WRONG EXAMPLES - POSITION CONTROL:

        Example A - WRONG (Confused position control):
        Observation: {{'x_position': -0.3, 'y_position': 1.0, 'y_velocity': -0.3}}  # LEFT of center
        Wrong: "Push left" → Action 1 ✗
        Correct: "Left of center use right" → Action 3 ✓
        Reason: RIGHT engine pushes RIGHT to return to center (0,0)

        Example B - WRONG (Wrong engine for position):
        Observation: {{'x_position': 0.4, 'y_position': 1.2, 'y_velocity': -0.2}}  # RIGHT of center
        Wrong: Action 3 (pushes more RIGHT away from center) ✗
        Correct: Action 1 (pushes LEFT toward center) ✓
        Reason: LEFT engine needed to push LEFT toward (0,0)

        Example C - WRONG (Ambiguous reflection):
        Observation: {{'x_position': -0.25, 'y_position': 1.0}}
        Wrong: "Drift left push left" → Action unclear ✗
        Correct: "Left of center use right" → Action 3 ✓

        Example D - WRONG (Ignored descent):
        Observation: {{'y_position': 0.4, 'y_velocity': -1.2, 'angle': 0.4, 'x_position': 0.3}}
        Wrong: "Fix position first" → Action 3 ✗
        Correct: "Fast descent use main" → Action 2 ✓
        Reason: Crash prevention is TOP priority

        Example E - WRONG (Wrong angle correction):
        Observation: {{'angle': -0.5, 'y_position': 1.0}}  # Tilted LEFT
        Wrong: Action 3 (RIGHT engine tilts more LEFT) ✗
        Correct: Action 1 (LEFT engine tilts RIGHT) ✓

        Example F - WRONG (Wasting fuel):
        Observation: {{'y_position': 1.5, 'y_velocity': -0.2, 'angle': 0.0, 'x_position': 0.0}}
        Wrong: Action 2 (wastes fuel) ✗
        Correct: Action 0 (coast - already centered and stable) ✓

        OBSERVATION SCHEMA:
        {observation_schema}

        ACTION SCHEMA:
        {action_schema}

        DECISION CHECKLIST:
        0. CHECK FIRST - Is |angle| > 1.0 (extreme tilt)?
           - If angle > 1.0: Action 3 (RIGHT engine) - NEVER use Action 2!
           - If angle < -1.0: Action 1 (LEFT engine) - NEVER use Action 2!
           - Skip all other checks if extreme angle detected
        1. Check y_velocity sign:
           - If y_velocity > 0 (ASCENDING): Skip to step 2, DO NOT use main engine
           - If y_velocity < -0.8 (FAST DESCENT) AND y_position < 0.6: → Action 2 (MAIN)
        2. Is |angle| > 0.3?
           - If angle > 0.3 (tilted RIGHT) → Action 3 (RIGHT engine)
           - If angle < -0.3 (tilted LEFT) → Action 1 (LEFT engine)
        3. Is descent safe (y_velocity > -0.6 OR y_velocity > 0) and position needs correction?
           - If x_position < -0.2 (LEFT of center) → Action 3 (RIGHT engine)
           - If x_position > 0.2 (RIGHT of center) → Action 1 (LEFT engine)
        4. Otherwise if stable near (0,0) → Action 0 (coast)

        REFLECTION TEMPLATES (Use these exact formats):
        Extreme angle (HIGHEST PRIORITY):
        - "Extreme angle fix first" (for |angle| > 1.0, Action 1 or 3)

        Position control:
        - "Left of center use right" (for x < 0, Action 3)
        - "Right of center use left" (for x > 0, Action 1)

        Angle control:
        - "Tilted left use left engine" (for angle < -0.3, Action 1)
        - "Tilted right use right engine" (for angle > 0.3, Action 3)

        Descent control:
        - "Fast descent use main" (for dangerous y_velocity, Action 2)

        Stable:
        - "Near center stable coast" (for stable conditions, Action 0)

        OUTPUT FORMAT (CRITICAL):
        Respond with ONLY valid JSON. No markdown, no explanation, no preamble.
        {{"reflection": "max 8 words", "action": "0"}}

        Examples:
        {{"reflection": "Fast descent use main", "action": "2"}}
        {{"reflection": "Left of center use right", "action": "3"}}
        {{"reflection": "Right of center use left", "action": "1"}}
        {{"reflection": "Near center stable coast", "action": "0"}}
        """.format(
            observation_schema=obs_schema_str,
            action_schema=action_schema_str,
            goal_description=goal_description
        )
                
        reasoning_effort = config.get('reasoning_effort', None)
        backend = config.get('backend', 'ollama')
        model = config.get('model', 'llama3.1')
        temperature = config.get('temperature', 0.2)
        history_len = config.get('history', 10)

        self.action_rate = config.get('action_rate', 1)
        self.action_count = -1
        self.last_action = None

        if self.action_rate > history_len:
            raise ValueError('Action rate must be less than equal to history length')

        self.action_schema = action_schema

        if backend == 'ollama':
            self.llm = OllamaLLM(model=model, temperature=temperature,
                               system_prompt=self.system_prompt, history_len=history_len)
        elif backend == 'openai':
            self.llm = OpenAILLM(
                model=model,
                temperature=temperature,
                system_prompt=self.system_prompt,
                history_len=history_len,
                max_tokens=config.get('max_tokens', 1024),
                reasoning_effort=reasoning_effort
            )
        elif backend == 'openrouter_vlm':
            self.llm = OpenRouterVLM(
                model=model,
                temperature=temperature,
                system_prompt=self.system_prompt,
                history_len=history_len,
                max_tokens=config.get('max_tokens', 1024),
                use_image_only=config.get('use_image_only', False)
            )
            
        else:
            raise ValueError('Unknown LLM backend')

    def get_action(self, observation: gym.spaces.Dict, reward=None, image_array=None):
        self.action_count += 1

        # Convert Dict observation to a clean JSON-serializable dict
        obs_dict = {k: float(v) if isinstance(v, (int, float)) else int(v) for k, v in observation.items()}

        # Include reward and previous action in the message
        user_data = {
            'observation': obs_dict,
            'start': self.action_count == 0
        }

        # Add reward and previous action (except for first step)
        if self.action_count > 0 and reward is not None:
            user_data['reward'] = float(reward)
            if self.last_action is not None:
                user_data['previous_action'] = int(self.last_action)

        # Format as JSON string for better LLM parsing
        user_content = json.dumps(user_data, indent=2)

        # Add message to history - handle VLM differently
        if isinstance(self.llm, OpenRouterVLM):
            # For VLM, use special method that handles image
            self.llm.add_user_message_with_image(user_content, image_array)
        else:
            # For text-only models
            self.llm.history.append(
                {
                    'role': 'user',
                    'content': user_content
                }
            )

        if self.action_count % self.action_rate == 0:
            result = self.llm.generate()

            if result['action'] is not None:
                try:
                    action_value = result['action']
                    
                    if isinstance(action_value, list):
                        action_value = action_value[0] if len(action_value) > 0 else None
                    
                    if isinstance(action_value, str):
                        action_value = int(action_value)
                    
                    if isinstance(action_value, int) and action_value in [0, 1, 2, 3]:
                        self.last_action = action_value
                    else:
                        get_logger().warn(f"Invalid action: {action_value}, using failsafe")
                        if self.last_action is None:
                            self.last_action = 2  # Failsafe: main engine
                            
                except (ValueError, TypeError) as e:
                    get_logger().warn(f"Action parsing error: {e}, got {result['action']}")
                    if self.last_action is None:
                        self.last_action = 2  # Failsafe: main engine

                result['action'] = self.last_action
                content = result
            else:
                get_logger().warn(f"Action is None, using failsafe")
                if self.last_action is None:
                    self.last_action = 2  # Failsafe: main engine
                
                content = {
                    'reflection': result.get('reflection', 'Failsafe'),
                    'action': self.last_action
                }

            self.llm.history.append(
                {
                    'role': 'assistant',
                    'content': str(content)
                }
            )

            return result, self.last_action

        return {'reflection': '', 'action': self.last_action}, self.last_action

    def reset(self, seed: int | None):
        self.action_count = -1
        self.llm.reset()
        self.last_action = None