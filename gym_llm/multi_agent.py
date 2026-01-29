import gymnasium as gym
from typing import Dict
import json
from gym_llm.llms.openai_llm import OpenAILLM
from gym_llm.llms.openrouter_vlm import OpenRouterVLM
from gym_llm.logger import get_logger


class MultiAgent:
    """
    Multi-Agent system with separated roles:
    - Perception Agent (VLM): Analyzes image + observation + reward
    - Control Agent (LLM): Makes final action decision based on perception analysis
    """

    def __init__(self,
                 config: Dict,
                 observation_schema: Dict,
                 goal_description: str,
                 action_schema: Dict):

        self.action_schema = action_schema
        self.action_count = -1
        self.last_action = None

        # Get individual agent configs
        perception_config = config.get('perception_agent', {})
        control_config = config.get('control_agent', {})

        self.action_rate = config.get('action_rate', 1)

        # Format schemas for prompts
        obs_schema_str = "\n".join([f"- {key}: {value}" for key, value in observation_schema.items()])
        action_schema_str = "\n".join([f"- {key}: {value}" for key, value in action_schema.items()])

        # ========== PERCEPTION AGENT SYSTEM PROMPT ==========
        self.perception_system_prompt = """You are the PERCEPTION AGENT in a multi-agent lunar lander control system.

YOUR ROLE: Analyze the visual image and numerical observation data, understand the current situation using physics knowledge, and RECOMMEND an action based on priority rules.

⚠️ CRITICAL: You are the PERCEPTION agent - you RECOMMEND actions but do NOT make final decisions.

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

OBSERVATION SCHEMA:
{observation_schema}

ACTION SCHEMA:
{action_schema}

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

⚠️ FORBIDDEN OUTPUTS - DO NOT INCLUDE:
- Meta-commentary about your role
- Wrapper objects like {{"commentary": "..."}}
- Nested JSON strings
- Any field other than "reflection" and "action"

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

        # ========== CONTROL AGENT SYSTEM PROMPT ==========
        self.control_system_prompt = """You are the CONTROL AGENT in a multi-agent lunar lander control system.

YOUR ROLE: Review the PERCEPTION agent's recommendation and make the FINAL action decision. Verify that the recommendation follows priority rules and decision checklist. You can accept or override the recommendation.

GOAL:
{goal_description}

CRITICAL: Land as close as possible to coordinates (0, 0) - the CENTER of the landing pad.
Success = Score 200+ points.

OFFICIAL ACTION SPACE:
- Action 0: Do nothing
- Action 1: Fire LEFT orientation engine
- Action 2: Fire MAIN engine
- Action 3: Fire RIGHT orientation engine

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

DECISION CHECKLIST (verify perception recommendation):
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

WRONG EXAMPLES - COMMON MISTAKES TO CATCH:

Example A - WRONG (Confused position control):
Situation: x_position = -0.3 (LEFT of center), y_velocity = -0.3
Wrong: Action 1 (pushes more LEFT) ✗
Correct: Action 3 (RIGHT engine pushes RIGHT to center) ✓
Reason: RIGHT engine needed to return to center (0,0)

Example B - WRONG (Wrong engine for position):
Situation: x_position = 0.4 (RIGHT of center), y_velocity = -0.2
Wrong: Action 3 (pushes more RIGHT away from center) ✗
Correct: Action 1 (LEFT engine pushes LEFT toward center) ✓

Example C - WRONG (Ignored descent):
Situation: y_position = 0.4, y_velocity = -1.2, angle = 0.4, x_position = 0.3
Wrong: Action 3 (fixing position) ✗
Correct: Action 2 (MAIN engine - crash prevention is TOP priority) ✓

Example D - WRONG (Wrong angle correction):
Situation: angle = -0.5 (tilted LEFT)
Wrong: Action 3 (RIGHT engine tilts more LEFT) ✗
Correct: Action 1 (LEFT engine tilts RIGHT) ✓

Example E - WRONG (Wasting fuel):
Situation: y_position = 1.5, y_velocity = -0.2, angle = 0.0, x_position = 0.0
Wrong: Action 2 (wastes fuel) ✗
Correct: Action 0 (coast - already centered and stable) ✓

Example F - WRONG (Main engine at extreme angle):
Situation: angle = 1.32 (75 degrees), y_velocity = -1.1
Wrong: Action 2 (MAIN - pushes sideways!) ✗
Correct: Action 3 (RIGHT engine - fix angle first!) ✓

INPUT FORMAT:
You will receive:
{{"perception_analysis": "situation description", "recommended_action": "0-3"}}

YOUR TASK:
1. Review the perception agent's analysis
2. Run through the DECISION CHECKLIST
3. Check if recommendation matches the correct priority
4. ACCEPT if correct, or OVERRIDE if you detect a mistake

OUTPUT FORMAT (CRITICAL):
Respond with ONLY valid JSON. No markdown, no explanation, no preamble.
{{"reflection": "your decision reason max 8 words", "action": "0-3"}}

Examples:
{{"reflection": "Accept perception use main", "action": "2"}}
{{"reflection": "Override wrong position logic", "action": "3"}}
{{"reflection": "Follow perception recommendation", "action": "1"}}
{{"reflection": "Override extreme angle priority", "action": "3"}}
""".format(
            goal_description=goal_description
        )

        # ========== INITIALIZE PERCEPTION AGENT (VLM) ==========
        perception_model = perception_config.get('model', 'google/gemini-2.5-flash-lite')
        perception_temp = perception_config.get('temperature', 0.0)
        perception_history = perception_config.get('history', 3)
        perception_max_tokens = perception_config.get('max_tokens', 100)
        perception_use_image_only = perception_config.get('use_image_only', False)

        get_logger().info(f"Initializing Perception Agent (VLM): {perception_model}")
        self.perception_agent = OpenRouterVLM(
            model=perception_model,
            temperature=perception_temp,
            system_prompt=self.perception_system_prompt,
            history_len=perception_history,
            max_tokens=perception_max_tokens,
            use_image_only=perception_use_image_only
        )

        # ========== INITIALIZE CONTROL AGENT (LLM) ==========
        control_model = control_config.get('model', 'openai/gpt-oss-120b')
        control_temp = control_config.get('temperature', 0.0)
        control_history = control_config.get('history', 5)
        control_max_tokens = control_config.get('max_tokens', 100)

        get_logger().info(f"Initializing Control Agent (LLM): {control_model}")
        self.control_agent = OpenAILLM(
            model=control_model,
            temperature=control_temp,
            system_prompt=self.control_system_prompt,
            history_len=control_history,
            max_tokens=control_max_tokens,
            reasoning_effort=control_config.get('reasoning_effort', None)
        )

    def get_action(self, observation: gym.spaces.Dict, reward=None, image_array=None):
        """
        Multi-agent decision process:
        1. Perception Agent analyzes state → recommended action
        2. Control Agent reviews recommendation → final action
        """
        self.action_count += 1

        # Convert observation to JSON-serializable dict
        obs_dict = {k: float(v) if isinstance(v, (int, float)) else int(v)
                   for k, v in observation.items()}

        # Prepare user data for perception agent
        perception_user_data = {
            'observation': obs_dict,
            'start': self.action_count == 0
        }

        if self.action_count > 0 and reward is not None:
            perception_user_data['reward'] = float(reward)
            if self.last_action is not None:
                perception_user_data['previous_action'] = int(self.last_action)

        perception_user_content = json.dumps(perception_user_data, indent=2)

        # Only query agents every action_rate steps
        if self.action_count % self.action_rate == 0:
            # ========== STEP 1: PERCEPTION AGENT ==========
            get_logger().info("=" * 50)
            get_logger().info("STEP 1: Perception Agent analyzing...")

            # Add to perception agent's history
            self.perception_agent.add_user_message_with_image(
                perception_user_content,
                image_array
            )

            # Get perception agent's analysis
            perception_result = self.perception_agent.generate()

            get_logger().info(f"Perception Analysis: {perception_result}")

            # ===== VALIDATE PERCEPTION OUTPUT =====
            # Check if perception_result is valid
            if not isinstance(perception_result, dict):
                get_logger().warn("⚠️ Perception returned invalid result - using failsafe")
                perception_result = {
                    'reflection': 'Perception error',
                    'action': 2
                }

            # Ensure required fields exist
            if 'reflection' not in perception_result:
                get_logger().warn("⚠️ Perception missing 'reflection' field - adding default")
                perception_result['reflection'] = 'No analysis provided'

            if 'action' not in perception_result:
                get_logger().warn("⚠️ Perception missing 'action' field - using failsafe action 2")
                perception_result['action'] = 2

            # Add perception response to its history
            self.perception_agent.history.append({
                'role': 'assistant',
                'content': str(perception_result)
            })

            # ========== STEP 2: CONTROL AGENT ==========
            get_logger().info("STEP 2: Control Agent reviewing...")

            # Prepare input for control agent
            control_user_data = {
                'perception_analysis': perception_result.get('reflection', ''),
                'recommended_action': perception_result.get('action', 2)
            }

            control_user_content = json.dumps(control_user_data, indent=2)

            # Add to control agent's history
            self.control_agent.history.append({
                'role': 'user',
                'content': control_user_content
            })

            # Get control agent's final decision
            control_result = self.control_agent.generate()

            get_logger().info(f"Control Decision: {control_result}")
            get_logger().info("=" * 50)

            # ===== VALIDATE CONTROL OUTPUT =====
            if not isinstance(control_result, dict) or 'action' not in control_result:
                get_logger().warn("⚠️ Control agent returned invalid result - using perception action")
                control_result = {
                    'reflection': 'Control error - using perception',
                    'action': perception_result.get('action', 2)
                }

            # Add control response to its history
            self.control_agent.history.append({
                'role': 'assistant',
                'content': str(control_result)
            })

            # Validate and store final action
            final_action = self._validate_action(control_result.get('action'))
            self.last_action = final_action

            # Return combined result
            combined_result = {
                'perception_reflection': perception_result.get('reflection', ''),
                'perception_action': perception_result.get('action', 2),
                'control_reflection': control_result.get('reflection', ''),
                'control_action': final_action,
                'reflection': control_result.get('reflection', ''),  # For compatibility
                'action': final_action
            }

            return combined_result, final_action

        # Reuse last action if not querying agents this step
        return {
            'reflection': 'Reusing last action',
            'action': self.last_action
        }, self.last_action

    def _validate_action(self, action):
        """Validate and convert action to valid integer"""
        try:
            if isinstance(action, list):
                action = action[0] if len(action) > 0 else None

            if isinstance(action, str):
                action = int(action)

            if isinstance(action, int) and action in [0, 1, 2, 3]:
                return action
            else:
                get_logger().warn(f"Invalid action: {action}, using failsafe")
                return self.last_action if self.last_action is not None else 2

        except (ValueError, TypeError) as e:
            get_logger().warn(f"Action parsing error: {e}, using failsafe")
            return self.last_action if self.last_action is not None else 2

    def reset(self, seed: int | None):
        """Reset both agents"""
        self.action_count = -1
        self.last_action = None
        self.perception_agent.reset()
        self.control_agent.reset()
        get_logger().info("Multi-Agent system reset")