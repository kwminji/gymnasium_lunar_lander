import gymnasium as gym
from typing import Dict
import json
from gym_llm.llms.openai_llm import OpenAILLM
from gym_llm.llms.openrouter_vlm import OpenRouterVLM
from gym_llm.logger import get_logger


class MultiAgent3:
    """
    Multi-Agent system with 3 separated roles:
    - Perception Agent (VLM): Observes and describes the current state
    - Planning Agent (LLM): Analyzes priorities and formulates strategy
    - Control Agent (LLM): Executes concrete action based on strategy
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
        planning_config = config.get('planning_agent', {})
        control_config = config.get('control_agent', {})

        self.action_rate = config.get('action_rate', 1)

        # Format schemas for prompts
        obs_schema_str = "\n".join([f"- {key}: {value}" for key, value in observation_schema.items()])
        action_schema_str = "\n".join([f"- {key}: {value}" for key, value in action_schema.items()])

        # ========== PERCEPTION AGENT SYSTEM PROMPT ==========
        self.perception_system_prompt = """You are the PERCEPTION AGENT in a 3-agent lunar lander control system.

YOUR ROLE: Observe and DESCRIBE the current state. You are the "eyes" of the system. DO NOT make judgments or recommend actions. Just report what you see.

GOAL:
{goal_description}

CRITICAL: Land as close as possible to coordinates (0, 0) - the CENTER of the landing pad.

OBSERVATION SCHEMA:
{observation_schema}

PHYSICS KNOWLEDGE (for understanding what you observe):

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
- y_velocity > 0: Lander is ASCENDING (moving UP)
- y_velocity < 0: Lander is DESCENDING (moving DOWN)
- MAIN engine (Action 2): Pushes lander UP → y_velocity INCREASES
  * If y_velocity = -1.0, using main → y_velocity becomes -0.8 (descent slows)
  * If y_velocity = 0.5 (ascending), using main → y_velocity becomes 0.7 (ascends faster)

FEW-SHOT EXAMPLES (State Description Only):

Example 1:
Observation: {{'x_position': 0.4, 'y_position': 0.8, 'y_velocity': -1.2, 'angle': 0.15}}
Description: "Lander at x=0.4 (right of center), altitude y=0.8, descending fast at y_velocity=-1.2, angle=0.15 (slightly tilted right)"

Example 2:
Observation: {{'x_position': -0.3, 'y_position': 1.5, 'y_velocity': -0.2, 'angle': 0.0}}
Description: "Lander at x=-0.3 (left of center), high altitude y=1.5, slow descent y_velocity=-0.2, angle=0.0 (stable)"

Example 3:
Observation: {{'x_position': 0.05, 'y_position': 0.4, 'y_velocity': -0.9, 'angle': 1.32}}
Description: "Lander near center x=0.05, low altitude y=0.4, fast descent y_velocity=-0.9, EXTREME angle=1.32 (75 degrees tilt)"

Example 4:
Observation: {{'x_position': 0.3, 'y_position': 1.2, 'y_velocity': -0.3, 'angle': 0.5}}
Description: "Lander at x=0.3 (right of center), mid altitude y=1.2, moderate descent y_velocity=-0.3, angle=0.5 (tilted right)"

YOUR TASK:
1. Observe the visual image and numerical data
2. Describe the current state objectively
3. DO NOT recommend actions or make judgments
4. Use descriptive language: "Lander is...", "Position is...", "Descending at..."
5. AVOID prescriptive language: "Should...", "Must...", "Need to..."

⚠️ FORBIDDEN - DO NOT INCLUDE THESE FIELDS:
- "action" field (you are NOT allowed to choose actions)
- "recommended_action" field
- Any field other than "state_description"

OUTPUT FORMAT (CRITICAL):
Respond with ONLY valid JSON with EXACTLY ONE field. No markdown, no explanation, no preamble.
{{"state_description": "objective description of current state"}}


DO NOT add "action", "reflection", or any other fields!

Examples:
{{"state_description": "Lander at x=0.4 right of center, fast descent y_velocity=-1.2, angle stable"}}
{{"state_description": "Near center x=0.05, low altitude y=0.4, extreme tilt angle=1.32"}}
{{"state_description": "Left of center x=-0.3, high altitude, slow descent, stable angle"}}
""".format(
            observation_schema=obs_schema_str,
            goal_description=goal_description
        )

        # ========== PLANNING AGENT SYSTEM PROMPT ==========
        self.planning_system_prompt = """You are the PLANNING AGENT in a 3-agent lunar lander control system.

YOUR ROLE: Receive state description from PERCEPTION agent, analyze priorities, and formulate STRATEGY. You decide WHAT needs to be done, but not the specific action number.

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
- If angle > 1.0: Use RIGHT engine to tilt left
- If angle < -1.0: Use LEFT engine to tilt right
- Main engine at extreme angles pushes sideways, not up - causes crash!

0.5. FINAL LANDING STAGE - CRITICAL (y_position < 0 means at or below ground level):
- If y_position < 0: Lander is AT OR BELOW ground level - FINAL LANDING STAGE
- ABSOLUTE RULE: If y_position < 0, ONLY use COAST (action 0) or very gentle MAIN engine
- DO NOT use side engines (LEFT/RIGHT) when y_position < 0!
  * Side engines will tilt the lander
  * Tilting when touching ground → lander BODY contacts ground → CRASH -100
- Check leg contact status:
  * If both legs in contact: COAST (landing complete)
  * If one leg in contact: COAST or gentle MAIN if descent too fast
  * NEVER try to "correct position" with side engines at this stage!
- If y_position < -0.1: Landing already completed or failed - COAST only

1. PREVENT CRASH (Top Priority):
- ONLY if y_velocity < -0.8 (NEGATIVE = descending): Use MAIN engine
- If y_velocity > 0 (POSITIVE = ascending): NEVER use MAIN engine unless at very low altitude
- If y_position < 0.5 AND y_velocity < -0.8: Use MAIN engine
- Main engine costs -0.3 per frame but prevents -100 crash penalty

2. CONTROL ANGLE (Secondary):
- If angle > 0.3 (tilted right): Use RIGHT engine to tilt left
- If angle < -0.3 (tilted left): Use LEFT engine to tilt right
- Side engines cost only -0.03 per frame

3. CENTER TO (0,0) - Position Control (Tertiary):
- Target x_position = 0.0 (center of landing pad at (0,0))
- If x_position < -0.2 (TOO FAR LEFT): Use RIGHT engine (pushes RIGHT)
- If x_position > 0.2 (TOO FAR RIGHT): Use LEFT engine (pushes LEFT)
- Only when descent is controlled and angle is stable

DECISION CHECKLIST:
0. CHECK FIRST - Is |angle| > 1.0 (extreme tilt)?
   - If angle > 1.0: Orientation correction (RIGHT engine) - NEVER use MAIN!
   - If angle < -1.0: Orientation correction (LEFT engine) - NEVER use MAIN!
   - Skip all other checks if extreme angle detected
0.5. CHECK SECOND - Is y_position < 0? (FINAL LANDING STAGE)
   - If y_position < 0: Lander AT OR BELOW ground - FINAL LANDING!
   - ONLY allowed actions: COAST or gentle MAIN engine
   - NEVER use side engines (LEFT/RIGHT) - will cause body to touch ground → CRASH!
   - If both legs in contact: COAST (landing complete)
   - Skip position/angle correction checks - too late!
1. Check y_velocity sign:
   - If y_velocity > 0 (ASCENDING): Skip to step 2, DO NOT use main engine
   - If y_velocity < -0.8 (FAST DESCENT) AND y_position < 0.6: Crash prevention (MAIN engine)
2. Is |angle| > 0.3?
   - If angle > 0.3 (tilted RIGHT): Angle correction (RIGHT engine)
   - If angle < -0.3 (tilted LEFT): Angle correction (LEFT engine)
3. Is descent safe (y_velocity > -0.6) and position needs correction?
   - If x_position < -0.2 (LEFT of center): Position correction (RIGHT engine)
   - If x_position > 0.2 (RIGHT of center): Position correction (LEFT engine)
4. Otherwise if stable near (0,0): Coast (no action)

WRONG EXAMPLES - COMMON MISTAKES TO AVOID:

Example A - WRONG (Ignored crash prevention):
State: "Fast descent y_velocity=-1.2, angle=0.4, right of center"
Wrong Strategy: "Position correction" → Priority 3 ✗
Correct Strategy: "Crash prevention" → Priority 1 ✓

Example B - WRONG (Main engine at extreme angle):
State: "Extreme angle=1.32, fast descent y_velocity=-1.1"
Wrong Strategy: "Crash prevention with main engine" ✗
Correct Strategy: "Extreme angle correction first" → Priority 0 ✓

Example C - WRONG (Confused position control):
State: "Left of center x=-0.3, stable descent"
Wrong Strategy: "Push left" ✗
Correct Strategy: "Push right toward center" ✓

Example D - WRONG (Side engines when below ground level):
State: "y_position=-0.15, x=0.42 (right of center), both legs in contact"
Wrong Strategy: "Position correction with LEFT engine to move toward center" ✗
Correct Strategy: "COAST - already at ground level, side engines will tilt and crash!" ✓
Why: y_position < 0 means AT OR BELOW ground. Using side engines tilts lander → body touches ground → CRASH -100!

INPUT FORMAT:
You will receive:
{{"state_description": "description from perception agent"}}

YOUR TASK:
1. Parse the state description - extract ALL mentioned factors (angle, velocity, position, altitude, leg contact)
2. For EACH factor, analyze: What needs to be done? What priority level?
3. List ALL issues with their individual solutions
4. Rank them by priority (0=highest, 4=lowest)
5. Formulate COMPREHENSIVE strategy that addresses the sequence of actions
6. Determine immediate action and future actions

OUTPUT FORMAT (CRITICAL):
Respond with ONLY valid JSON. No markdown, no explanation, no preamble.
{{
  "situation_analysis": "List ALL identified factors: angle status, velocity, position, altitude",
  "identified_issues": [
    {{"issue": "description", "recommended_solution": "what to do", "priority_level": 0-4, "action_type": "main_engine|left_engine|right_engine|coast"}},
    {{"issue": "description", "recommended_solution": "what to do", "priority_level": 0-4, "action_type": "main_engine|left_engine|right_engine|coast"}}
  ],
  "highest_priority_issue": "which issue is most urgent",
  "priority_reasoning": "Why this issue must be addressed first",
  "comprehensive_strategy": "Step-by-step plan: First do X (priority 0), then Y (priority 1), finally Z (priority 2)",
  "immediate_action_type": "main_engine|left_engine|right_engine|coast",
  "next_planned_actions": ["what to do after immediate action", "what to do next"]
}}

Examples:

Example 1 - Multiple issues requiring sequential actions:
{{"situation_analysis": "Right of center x=0.4, fast descent y_vel=-1.2, angle slightly tilted right 0.15, mid altitude", "identified_issues": [{{"issue": "Fast descent velocity -1.2", "recommended_solution": "Fire main engine to slow descent", "priority_level": 1, "action_type": "main_engine"}}, {{"issue": "Angle tilted right 0.15", "recommended_solution": "Use right engine to correct angle", "priority_level": 2, "action_type": "right_engine"}}, {{"issue": "Position right of center x=0.4", "recommended_solution": "Use left engine to move toward center", "priority_level": 3, "action_type": "left_engine"}}], "highest_priority_issue": "Fast descent velocity -1.2", "priority_reasoning": "Crash prevention is most urgent - must reduce descent velocity before angle and position correction", "comprehensive_strategy": "First fire main engine to reduce dangerous descent velocity from -1.2 to safer levels (priority 1). Once descent is controlled, use right engine to correct the rightward tilt (priority 2). Finally, use left engine to adjust horizontal position back to center (priority 3).", "immediate_action_type": "main_engine", "next_planned_actions": ["Correct angle using right engine", "Adjust position to center using left engine"]}}

Example 2 - Extreme angle overrides everything:
{{"situation_analysis": "Extreme tilt angle=1.32 left, fast descent y_vel=-1.1, near center x=0.05, low altitude", "identified_issues": [{{"issue": "Extreme angle 1.32 degrees", "recommended_solution": "Use right engine to correct extreme tilt", "priority_level": 0, "action_type": "right_engine"}}, {{"issue": "Fast descent -1.1", "recommended_solution": "Use main engine after angle fixed", "priority_level": 1, "action_type": "main_engine"}}, {{"issue": "Position acceptable x=0.05", "recommended_solution": "No action needed", "priority_level": 4, "action_type": "coast"}}], "highest_priority_issue": "Extreme angle 1.32 degrees", "priority_reasoning": "Extreme angle >1.0 is absolute priority - main engine would push sideways and cause crash at this angle", "comprehensive_strategy": "CRITICAL: First use right engine to correct extreme leftward tilt (priority 0). Main engine is forbidden until angle is below 1.0. After angle correction, then address fast descent with main engine (priority 1). Position is already good (priority 4).", "immediate_action_type": "right_engine", "next_planned_actions": ["Once angle corrected, use main engine for descent control", "Monitor position (already centered)"]}}

Example 3 - Minor issues, clear sequence:
{{"situation_analysis": "Slightly right x=0.25, slow safe descent y_vel=-0.4, moderate angle=0.35 right, good altitude", "identified_issues": [{{"issue": "Moderate angle tilt 0.35", "recommended_solution": "Use right engine to reduce tilt", "priority_level": 2, "action_type": "right_engine"}}, {{"issue": "Off-center position x=0.25", "recommended_solution": "Use left engine to center", "priority_level": 3, "action_type": "left_engine"}}, {{"issue": "Descent velocity -0.4", "recommended_solution": "Safe, no action needed", "priority_level": 4, "action_type": "coast"}}], "highest_priority_issue": "Moderate angle tilt 0.35", "priority_reasoning": "Descent is safe, but angle needs correction before position adjustment to avoid conflicting forces", "comprehensive_strategy": "Descent is safe at -0.4 so no urgency. First correct the rightward angle tilt using right engine (priority 2). After angle is stable, then adjust horizontal position to center using left engine (priority 3). This sequence prevents conflicting corrections.", "immediate_action_type": "right_engine", "next_planned_actions": ["Adjust position to center using left engine", "Monitor descent (already safe)"]}}

Example 4 - Stable situation, no issues:
{{"situation_analysis": "Near center x=0.05, slow descent y_vel=-0.3, stable angle=0.05, good altitude", "identified_issues": [{{"issue": "All parameters stable", "recommended_solution": "Coast and monitor", "priority_level": 4, "action_type": "coast"}}], "highest_priority_issue": "None - all stable", "priority_reasoning": "All parameters within safe ranges, no immediate action needed", "comprehensive_strategy": "Lander is in excellent condition: centered, stable angle, safe descent rate. Coast to conserve fuel and monitor. No corrections needed.", "immediate_action_type": "coast", "next_planned_actions": ["Continue monitoring", "Prepare for landing"]}}
""".format(
            goal_description=goal_description
        )

        # ========== CONTROL AGENT SYSTEM PROMPT ==========
        self.control_system_prompt = """You are the CONTROL AGENT in a 3-agent lunar lander control system.

YOUR ROLE: Receive strategy from PLANNING agent and execute the concrete action. You translate strategy into specific action numbers.

GOAL:
{goal_description}

OFFICIAL ACTION SPACE:
- Action 0: Do nothing (coast)
- Action 1: Fire LEFT orientation engine
- Action 2: Fire MAIN engine
- Action 3: Fire RIGHT orientation engine

ACTION TYPE MAPPING:
- "main_engine" → Action 2
- "left_engine" → Action 1
- "right_engine" → Action 3
- "coast" → Action 0

INPUT FORMAT:
You will receive:
{{
  "priority": 0-3,
  "priority_name": "...",
  "strategy": "...",
  "recommended_action_type": "main_engine|left_engine|right_engine|coast"
}}

YOUR TASK:
1. Read the recommended_action_type
2. Map it to the corresponding action number
3. Verify the mapping is correct
4. Execute

OUTPUT FORMAT (CRITICAL):
Respond with ONLY valid JSON. No markdown, no explanation, no preamble.
{{"reflection": "brief execution note", "action": "0-3"}}

Examples:
{{"reflection": "Execute crash prevention main", "action": "2"}}
{{"reflection": "Execute angle correction right", "action": "3"}}
{{"reflection": "Execute position correction left", "action": "1"}}
{{"reflection": "Coast stable", "action": "0"}}
""".format(
            goal_description=goal_description
        )

        # ========== INITIALIZE PERCEPTION AGENT (VLM) ==========
        perception_model = perception_config.get('model', 'google/gemini-2.5-flash-lite')
        perception_temp = perception_config.get('temperature', 0.0)
        perception_history = perception_config.get('history', 3)
        perception_max_tokens = perception_config.get('max_tokens', 150)
        perception_use_image_only = perception_config.get('use_image_only', False)

        get_logger().info(f"Initializing Perception Agent (VLM): {perception_model}")
        self.perception_agent = OpenRouterVLM(
            model=perception_model,
            temperature=perception_temp,
            system_prompt=self.perception_system_prompt,
            history_len=perception_history,
            max_tokens=perception_max_tokens,
            use_image_only=perception_use_image_only,
            skip_format_instructions=True  # Perception uses custom format (state_description only)
        )

        # ========== INITIALIZE PLANNING AGENT (LLM) ==========
        planning_model = planning_config.get('model', 'openai/gpt-oss-120b')
        planning_temp = planning_config.get('temperature', 0.0)
        planning_history = planning_config.get('history', 5)
        planning_max_tokens = planning_config.get('max_tokens', 200)

        get_logger().info(f"Initializing Planning Agent (LLM): {planning_model}")
        self.planning_agent = OpenAILLM(
            model=planning_model,
            temperature=planning_temp,
            system_prompt=self.planning_system_prompt,
            history_len=planning_history,
            max_tokens=planning_max_tokens,
            reasoning_effort=planning_config.get('reasoning_effort', None),
            skip_format_instructions=True  # Planning agent has its own JSON format
        )

        # ========== INITIALIZE CONTROL AGENT (LLM) ==========
        control_model = control_config.get('model', 'openai/gpt-oss-20b')
        control_temp = control_config.get('temperature', 0.0)
        control_history = control_config.get('history', 3)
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
            get_logger().info("=" * 60)
            get_logger().info("STEP 1: Perception Agent observing...")

            # Add to perception agent's history
            self.perception_agent.add_user_message_with_image(
                perception_user_content,
                image_array
            )
 
            # 실제 VLM 응답 받아옴
            perception_result = self.perception_agent.generate()

            get_logger().info(f"[PERCEPTION RESULT] {perception_result}")

            # ===== VALIDATE: Remove 'action' field if present (Perception should NOT choose actions) =====
            if 'action' in perception_result:
                get_logger().warn("⚠️ Perception agent incorrectly included 'action' field - removing it")
                del perception_result['action']

            # Ensure 'state_description' field exists
            if 'state_description' not in perception_result:
                # Fallback: use 'reflection' field if available
                if 'reflection' in perception_result:
                    perception_result['state_description'] = perception_result['reflection']
                    get_logger().warn("⚠️ Perception missing 'state_description', using 'reflection' instead")
                else:
                    # Ultimate fallback
                    perception_result['state_description'] = "Unable to describe state"
                    get_logger().warn("⚠️ Perception failed to provide state description")

            # Add perception response to its history
            self.perception_agent.history.append({
                'role': 'assistant',
                'content': str(perception_result)
            })

            # ========== STEP 2: PLANNING AGENT ==========
            get_logger().info("STEP 2: Planning Agent strategizing...")

            # Prepare input for planning agent
            planning_user_data = {
                'state_description': perception_result.get('state_description', perception_result.get('reflection', ''))
            }

            planning_user_content = json.dumps(planning_user_data, indent=2)

            # Add to planning agent's history
            self.planning_agent.history.append({
                'role': 'user',
                'content': planning_user_content
            })

            # Get planning agent's strategy
            planning_result = self.planning_agent.generate()

            # ===== VALIDATE: Ensure planning result has required fields =====
            if not isinstance(planning_result, dict) or not planning_result:
                get_logger().warn("⚠️ Planning agent returned empty or invalid result - using failsafe")
                planning_result = {
                    'situation_analysis': 'Unable to analyze',
                    'identified_issues': [{'issue': 'Unknown', 'recommended_solution': 'Use main engine', 'priority_level': 1, 'action_type': 'main_engine'}],
                    'highest_priority_issue': 'Unknown',
                    'priority_reasoning': 'Using failsafe due to analysis error',
                    'comprehensive_strategy': 'Use main engine for safety',
                    'immediate_action_type': 'main_engine',
                    'next_planned_actions': []
                }

            # ===== DETECT WRONG FIELD NAMES (e.g., "analysis" instead of "situation_analysis") =====
            if 'situation_analysis' not in planning_result and 'analysis' in planning_result:
                get_logger().warn("⚠️ Planning used wrong field 'analysis' instead of 'situation_analysis' - auto-correcting")
                planning_result['situation_analysis'] = planning_result.get('analysis', '')

            if 'immediate_action_type' not in planning_result and 'action_type' in planning_result:
                get_logger().warn("⚠️ Planning used wrong field 'action_type' instead of 'immediate_action_type' - auto-correcting")
                planning_result['immediate_action_type'] = planning_result.get('action_type', 'coast')

            # Check for required fields and add defaults if missing
            if 'situation_analysis' not in planning_result:
                planning_result['situation_analysis'] = 'Not provided'

            if 'identified_issues' not in planning_result:
                planning_result['identified_issues'] = []

            if 'highest_priority_issue' not in planning_result:
                planning_result['highest_priority_issue'] = 'Unknown'

            if 'priority_reasoning' not in planning_result:
                planning_result['priority_reasoning'] = 'Not provided'

            if 'comprehensive_strategy' not in planning_result:
                planning_result['comprehensive_strategy'] = 'Stabilize'

            if 'immediate_action_type' not in planning_result:
                get_logger().warn("⚠️ Planning missing 'immediate_action_type' - defaulting to main_engine")
                planning_result['immediate_action_type'] = 'main_engine'

            if 'next_planned_actions' not in planning_result:
                planning_result['next_planned_actions'] = []

            # For backward compatibility, map to old field names
            planning_result['recommended_action_type'] = planning_result['immediate_action_type']

            get_logger().info(f"[PLANNING RESULT] Action: {planning_result['immediate_action_type']}, Strategy: {planning_result.get('comprehensive_strategy', 'N/A')[:100]}")

            # Add planning response to its history
            self.planning_agent.history.append({
                'role': 'assistant',
                'content': str(planning_result)
            })

            # ========== STEP 3: CONTROL AGENT ==========
            get_logger().info("STEP 3: Control Agent executing...")

            # Prepare input for control agent
            control_user_data = planning_result

            control_user_content = json.dumps(control_user_data, indent=2)

            # Add to control agent's history
            self.control_agent.history.append({
                'role': 'user',
                'content': control_user_content
            })

            # Get control agent's final action
            control_result = self.control_agent.generate()

            # ===== VALIDATE: Ensure control result has action =====
            if not isinstance(control_result, dict) or 'action' not in control_result:
                get_logger().warn("⚠️ Control agent returned invalid result - using failsafe action 2")
                control_result = {
                    'reflection': 'Failsafe: invalid control output',
                    'action': 2
                }

            get_logger().info(f"[CONTROL RESULT] Action: {control_result.get('action')}, Reflection: {control_result.get('reflection', 'N/A')}")
            get_logger().info("=" * 60)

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
                'perception_state': perception_result.get('state_description', perception_result.get('reflection', '')),
                'planning_situation_analysis': planning_result.get('situation_analysis', ''),
                'planning_identified_issues': planning_result.get('identified_issues', []),
                'planning_highest_priority_issue': planning_result.get('highest_priority_issue', ''),
                'planning_priority_reasoning': planning_result.get('priority_reasoning', ''),
                'planning_comprehensive_strategy': planning_result.get('comprehensive_strategy', ''),
                'planning_immediate_action_type': planning_result.get('immediate_action_type', ''),
                'planning_next_planned_actions': planning_result.get('next_planned_actions', []),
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
        """Reset all three agents"""
        self.action_count = -1
        self.last_action = None
        self.perception_agent.reset()
        self.planning_agent.reset()
        self.control_agent.reset()
        get_logger().info("Multi-Agent 3-system reset")
