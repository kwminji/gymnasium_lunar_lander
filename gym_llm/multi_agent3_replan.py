import gymnasium as gym
from typing import Dict, List, Optional
import json
from gym_llm.llms.openai_llm import OpenAILLM
from gym_llm.llms.openrouter_vlm import OpenRouterVLM
from gym_llm.logger import get_logger


class MultiAgent3Replan:
    """
    Multi-Agent system with 3 separated roles + Replanning:
    - Perception Agent (VLM): Observes trajectory and describes state
    - Planning Agent (LLM): Plans N actions ahead based on trajectory
    - Control Agent (LLM): Returns batch of actions to execute

    Replanning Modes:
    - Experiment 1 (interval=10): Replan every 10 steps, execute all 10, non-sliding window
    - Experiment 2 (interval=1): Replan every step, execute 1, sliding window with none padding
    - Experiment 3 (interval=3): Replan every 3 steps, execute 3, sliding window with none padding
    """

    def __init__(self,
                 config: Dict,
                 observation_schema: Dict,
                 goal_description: str,
                 action_schema: Dict):

        self.action_schema = action_schema

        # Replanning configuration
        self.replan_interval = config.get('replan_interval', 10)
        self.plan_horizon = config.get('plan_horizon', 10)

        # Window management (NEW)
        self.observation_window = []
        self.reward_window = []
        self.executed_action_window = []
        self.last_plan = None  # {"plan": [...], "plan_reasoning": "..."}
        self.last_control_reflection = None  # Control Agent's last reflection
        self.last_plan_window = []  # Optional: history of plans
        self.use_plan_window = config.get('use_plan_window', False)  # Enable plan history
        self.plan_window_size = config.get('plan_window_size', 10)

        # Get individual agent configs
        perception_config = config.get('perception_agent', {})
        planning_config = config.get('planning_agent', {})
        control_config = config.get('control_agent', {})

        self.action_rate = config.get('action_rate', 1)

        # Format schemas for prompts
        obs_schema_str = "\n".join([f"- {key}: {value}" for key, value in observation_schema.items()])
        action_schema_str = "\n".join([f"- {key}: {value}" for key, value in action_schema.items()])

        # ========== PERCEPTION AGENT SYSTEM PROMPT (UPDATED) ==========
        self.perception_system_prompt = """You are the PERCEPTION AGENT in a 3-agent lunar lander control system with REPLANNING.

YOUR ROLE: Evaluate whether Control Agent followed the Plan correctly by comparing intended actions with executed actions.

GOAL:
{goal_description}

CRITICAL: Land as close as possible to coordinates (0, 0) - the CENTER of the landing pad.

OBSERVATION SCHEMA:
{observation_schema}

ACTION SPACE:
- Action 0: Coast (do nothing)
- Action 1: Fire LEFT orientation engine
- Action 2: Fire MAIN engine
- Action 3: Fire RIGHT orientation engine

INPUT FORMAT:
You will receive:
{{
  "observation_window": [null, ..., obs_N-1, obs_N],  // Recent 10 observations (may contain null for early steps)
  "reward_window": [null, ..., r_N-1, r_N],  // Recent 10 rewards (may contain null)
  "executed_action_window": [null, ..., act_N-1],  // Recent 10 executed actions (may contain null)
  "last_plan": {{
    "next_planned_actions": "1. Fire main engine, 2. Adjust angle, ...",
    "plan_reasoning": "Reduce descent speed first"
  }},  // The plan that Control was supposed to follow
  "last_control_reflection": "Plan wanted main engine, but physics anomaly. Used right engine instead.",  // Control's explanation of what they did and why
  "start": true/false,  // Whether this is the first step (step 0)
  "is_planning_step": true/false  // true = planning step, false = execution step
}}

YOUR TASK - PLAN EXECUTION VERIFICATION:

STEP 1: Read last_plan to understand what was intended
STEP 2: Read executed_action_window[-1] to see what action was actually executed
STEP 3: Read last_control_reflection to understand why Control chose that action
STEP 4: Compare observation_window[-2] (previous state) with observation_window[-1] (current state)
STEP 5: Verify if the action had the INTENDED EFFECT based on plan's goal
   - If plan wanted to "reduce angle", check: did angle actually decrease?
   - If plan wanted to "slow descent", check: did y_velocity actually increase (become less negative)?
   - CRITICAL: Compare NUMBERS carefully - use MATHEMATICAL comparison ONLY:
     * If NEW number > OLD number → INCREASED (숫자가 커짐)
       - Examples: 0.230 → 0.263 is INCREASED, 0.296 → 0.326 is INCREASED
       - Examples: -0.6 → -0.5 is INCREASED, -0.2 → -0.1 is INCREASED
     * If NEW number < OLD number → DECREASED (숫자가 작아짐)
       - Examples: 0.263 → 0.230 is DECREASED, 0.326 → 0.296 is DECREASED
       - Examples: -0.5 → -0.6 is DECREASED, -0.1 → -0.2 is DECREASED
     * RULE: Positive values getting larger = INCREASED, Positive values getting smaller = DECREASED
     * RULE: Negative values getting larger (less negative) = INCREASED, Negative values getting smaller (more negative) = DECREASED
   - THRESHOLD TOLERANCE: When plan uses thresholds (e.g., "if x_vel > 0.05"), allow ±10% margin
     * Example: x_vel = 0.048 vs threshold 0.05 → difference is only 4%, consider this "at threshold"
     * If Control executed action for a value near threshold (within ±10%), this is reasonable, not deviation
STEP 6: Determine control_status based on both plan adherence AND result effectiveness

OUTPUT control_status categories:

1. **null** - Use ONLY when start=true (no previous action to evaluate)

2. **plan_followed** - Control executed the plan as intended
   Format: "plan_followed - [what was executed]. [brief result]. Continue with plan."
   Example: "plan_followed - Coast executed as planned. Y_velocity decreasing as expected. Continue with plan."
   IMPORTANT: DO NOT say "plan action 1", "plan action 2", etc. Describe the action in natural language.

3. **plan_deviated** - Control changed the plan (with reason from reflection)
   Format: "plan_deviated - Plan wanted [natural language], but Control executed [natural language] because [reason]. [result]. Re-evaluate plan."
   Example: "plan_deviated - Plan wanted main engine thrust, but Control executed right engine instead due to physics anomaly. Angle correction successful. Re-evaluate plan."
   IMPORTANT: DO NOT say "plan step 1", "plan step 2", etc. Describe what the plan wanted in natural language.

4. **plan_failed** - Control attempted the plan but it failed
   Format: "plan_failed - [what failed and why]. Revise plan strategy."
   Example: "plan_failed - Main engine attempted but ineffective after 2 tries. Physics shows consistent anomaly. Revise plan strategy."


OUTPUT FORMAT (CRITICAL):
Respond with ONLY valid JSON. No markdown, no explanation, no preamble.

EXAMPLE 1 - Initial step (start=true):
{{
  "state_description": "Lander initialized at x=0.002, y=1.418, ascending at y_velocity=+0.320, angle=0.05, angular_velocity=-0.02",
  "control_status": null
}}

EXAMPLE 2 - Plan followed successfully:
{{
  "state_description": "Coast executed. Y_velocity decreased from +0.320 to +0.295.",
  "control_status": "plan_followed - Coast executed as planned. Y_velocity DECREASED as intended (+0.320 → +0.295). Continue with plan."
}}

EXAMPLE 3 - Plan followed but FAILED (action executed but didn't work):
{{
  "state_description": "LEFT engine executed. Angle changed from 0.230 to 0.263.",
  "control_status": "plan_followed - LEFT engine executed to reduce angle, but angle INCREASED (0.230 → 0.263, got larger). Plan strategy ineffective. Re-evaluate plan."
}}

EXAMPLE 3.5 - Angle increase example (RIGHT engine makes angle larger):
{{
  "state_description": "Right engine executed. Angle changed from 0.311 to 0.326, angular_velocity increased from 0.15 to 0.28.",
  "control_status": "plan_followed - Right engine executed to correct angle. However, angle INCREASED (0.311 → 0.326, got larger) and angular_velocity INCREASED (0.15 → 0.28). Plan strategy ineffective. Re-evaluate plan."
}}

EXAMPLE 4 - Plan deviated:
{{
  "state_description": "Right engine executed. Angle changed from -0.18 to -0.12.",
  "control_status": "plan_deviated - Plan wanted main engine thrust, but Control executed right engine instead due to angle exceeding safety limit. Angle IMPROVED (-0.18 → -0.12 closer to 0). Re-evaluate plan."
}}

EXAMPLE 5 - Planning step (evaluate last action):
{{
  "state_description": "Coast executed. Y_velocity=-0.8, angle=-0.05, angular_velocity=0.02, x=0.12.",
  "control_status": "plan_followed - Coast to monitor descent executed. Descent velocity stable, angle and angular_velocity minimal. Continue with plan."
}}

EXAMPLE 6 - Threshold tolerance (near boundary):
{{
  "state_description": "LEFT engine executed. X_velocity changed from 0.051 to 0.042.",
  "control_status": "plan_followed - LEFT engine executed per plan condition 'if x_vel>0.05'. Current x_vel=0.051 is within 10% of threshold (at boundary). X_velocity DECREASED (0.051 → 0.042). Continue with plan."
}}

CRITICAL RULES:
1. state_description: Describe current state objectively with numerical data
   - ALWAYS include: angle AND angular_velocity (critical for angle management)
   - Include other relevant metrics: position, velocity, etc.
2. control_status: Verify BOTH plan adherence AND result effectiveness
   - MUST be null if start=true
   - Check if Control executed the plan action (use last_control_reflection)
   - Check if the result matches plan's INTENDED EFFECT (compare obs[-2] vs obs[-1])
   - ALWAYS state whether values INCREASED or DECREASED with actual numbers
   - Example: "angle INCREASED (0.230 → 0.263)" NOT "angle reduced"
   - Include guidance: "Continue with plan" OR "Re-evaluate plan"
3. DO NOT add any other fields!
4. Keep response under 400 tokens

IMPORTANT: Your job is to verify:
  (A) "Did Control execute the planned action?"
  (B) "Did that action produce the INTENDED effect based on plan's goal?"
  If (A)=yes but (B)=no, say "plan_followed" but note the action was "ineffective".
""".format(
            observation_schema=obs_schema_str,
            goal_description=goal_description
        )

        # ========== PLANNING AGENT SYSTEM PROMPT (UPDATED FOR NATURAL LANGUAGE ACTIONS) ==========
        self.planning_system_prompt = """You are the PLANNING AGENT for a lunar lander. Create a step-by-step action plan to land safely at (0,0).

OUTPUT FORMAT - ABSOLUTELY CRITICAL:
CRITICAL: Start your response with {{"situation_analysis":" - No other characters before the opening brace.
CRITICAL: Return EXACTLY 4 fields: "situation_analysis", "identified_issues", "next_planned_actions", "plan_reasoning"
CRITICAL: Keep response under 600 tokens.

REQUIRED: {{"situation_analysis":"text","identified_issues":[...],"next_planned_actions":"text","plan_reasoning":"text"}}

YOUR ROLE: Receive state description and trajectory data, analyze the situation, and create a NATURAL LANGUAGE action plan.

GOAL:
{goal_description}

CRITICAL: Land as close as possible to coordinates (0, 0) - the CENTER of the landing pad.
Success = Score 200+ points.

OFFICIAL ACTION SPACE (for reference):
- Action 0: Do nothing (coast)
- Action 1: Fire LEFT orientation engine
- Action 2: Fire MAIN engine
- Action 3: Fire RIGHT orientation engine

STRATEGY (Priority: CRASH > ANGLE > X-DRIFT):

COAST CONDITIONS (must satisfy ALL):
- y_velocity > -0.8, |angle| < 0.05, |angular_velocity| < 0.2
- |x_position| < 0.1, |x_velocity| < 0.2, y_position > 0.5

CRASH PREVENTION (Priority 1):
- y_velocity <= -0.8 OR low altitude → MAIN engine
- MAIN engine: pushes UP, slows descent, but also pushes sideways if tilted

ANGLE CORRECTION (Priority 2):
- Only side engines can rotate (MAIN engine cannot fix angle)
- Angle > 0 (RIGHT tilt) → LEFT engine rotates counter-clockwise
- Angle < 0 (LEFT tilt) → RIGHT engine rotates clockwise
- Monitor angular_velocity after firing (environment has torque bug)
- Thresholds: |angle| < 0.05 safe, 0.05-0.15 moderate, 0.15-0.3 high, >0.3 critical

X-DRIFT CORRECTION (Priority 3):
- Only if |angle| < 0.05 (angle safe)
- LEFT engine: pushes left, reduces +x_velocity
- RIGHT engine: pushes right, reduces -x_velocity
- Use only if |x| > 0.1 AND |x_vel| > 0.2
- Side engines affect rotation - monitor angular_velocity

INPUT FORMAT:
You will receive:
{{
  "state_description": "Objective description from Perception Agent",
  "control_status": "Plan execution status (or null if planning step)",
  "observation_window": [...],  // Recent 10 observations
  "reward_window": [...],  // Recent 10 rewards
  "executed_action_window": [...],  // Recent 10 executed actions
  "last_plan": {{  // Your previous plan (if available)
    "next_planned_actions": "1. Monitor descent, 2. Check angle, 3. Prepare engine...",
    "plan_reasoning": "..."
  }}
}}

YOUR TASK:
1. **First, check control_status:**
   - If contains "Continue with plan" → Read last_plan and maintain its core strategy while adapting to current state
     * Read last_plan.next_planned_actions to identify the strategy (which engine/action type was planned)
     * Keep using the SAME engine/action type (e.g., if last_plan used "left engine", continue with "left engine")
     * You may update wording, frame count, or conditions based on current state changes
     * DO NOT reverse the core strategy (left→right, main→coast, etc.)
   - If contains "Re-evaluate plan" → Read last_plan to see what failed, then try a DIFFERENT strategy
     * Read last_plan.next_planned_actions to identify what was attempted
     * DO NOT simply reverse (left failed → NOT right)
     * Try alternative approaches (side engine failed → try main engine or coast)
2. Analyze state and identify issues by priority
3. Create 3-5 step action plan using NATURAL LANGUAGE ONLY
   - ❌ DO NOT specify action numbers: "Action 0", "Action 1", "Action 2", "Action 3"
   - ✅ Use natural language only: "coast", "fire left engine", "fire main engine", "fire right engine"
   - Planning describes "what and why", Control decides "which action number to execute"
4. Explain reasoning briefly (1-2 sentences)

CRITICAL - Avoid strategy oscillation:
- Do NOT flip between LEFT/RIGHT engines repeatedly
- If side engines fail repeatedly → reconsider priorities (ANGLE vs X-DRIFT vs CRASH)

OUTPUT FORMAT (CRITICAL):
Respond with ONLY valid JSON. No markdown, no explanation.
IMPORTANT: Write complete JSON structure first to avoid token cutoff.

REQUIRED STRUCTURE:
{{
  "situation_analysis": "Current state summary based on state_description and control_status",
  "identified_issues": [
    {{"issue": "Problem description", "recommended_solution": "Action to take", "priority_level": 1}}
  ],
  "next_planned_actions": "1. First action step description, 2. Second action step description, 3. Third action step description, 4. ...",
  "plan_reasoning": "Overall explanation of the plan based on identified issues and priorities"
}}

RULES:
1. "next_planned_actions": numbered "1. ", "2. ", "3. " format, 3-5 steps max, natural language ONLY
   - DO NOT include action numbers: "(Action 0)", "(Action 1)", "(Action 2)", "(Action 3)"
   - Use descriptive language: "coast", "fire left engine", "fire main engine", "fire right engine"
2. "identified_issues": 1-2 items max, priority_level 1-3 (1=highest)
3. "plan_reasoning": 1-2 sentences
4. Keep under 600 tokens

IMPORTANT: All examples below use NATURAL LANGUAGE only. Do NOT add action numbers like "(Action 0)" or "(Action 1)".

EXAMPLE 1 - Fast descent:
{{"situation_analysis": "y_vel=-1.1, angle=0.08 right", "identified_issues": [{{"issue": "Fast descent", "recommended_solution": "MAIN engine", "priority_level": 1}}], "next_planned_actions": "1. Fire MAIN engine to slow descent, 2. Coast when y_vel > -0.8, 3. Correct angle if needed", "plan_reasoning": "Prevent crash first"}}

EXAMPLE 2 - Angle correction (RIGHT tilt → LEFT engine):
{{"situation_analysis": "y_vel=-0.6, angle=0.12 right, ang_vel=0.08", "identified_issues": [{{"issue": "Right tilt 0.12", "recommended_solution": "LEFT engine", "priority_level": 1}}], "next_planned_actions": "1. Fire LEFT engine 1-2 times, 2. Check ang_vel change, 3. Coast when angle < 0.05", "plan_reasoning": "Use opposite engine to correct tilt"}}

EXAMPLE 3 - X-drift correction:
{{"situation_analysis": "y_vel=-0.5, x=0.12 right, x_vel=0.25, angle=0.02", "identified_issues": [{{"issue": "X-drift 0.12", "recommended_solution": "LEFT engine", "priority_level": 2}}], "next_planned_actions": "1. Fire LEFT 1-2 times, 2. Monitor ang_vel, 3. Coast if ang_vel > 0.3", "plan_reasoning": "Angle safe, can correct x-drift"}}

CRITICAL: Start with {{"situation_analysis", end with }}, complete JSON structure, no Unicode
""".format(
            plan_horizon=self.plan_horizon,
            goal_description=goal_description
        )

        # ========== CONTROL AGENT SYSTEM PROMPT (EXECUTE ONE ACTION FROM NATURAL LANGUAGE PLAN) ==========
        self.control_system_prompt = """You are the CONTROL AGENT in a 3-agent lunar lander control system with REPLANNING.

YOUR ROLE: Analyze plan + current observation to decide which action to execute. Use control_status as a secondary signal for execution mode adjustment.

GOAL:
{goal_description}

OFFICIAL ACTION SPACE:
- Action 0: Do nothing (coast) - Gravity only, no thrust
- Action 1: Fire LEFT orientation engine - Rotational thrust, tilts lander LEFT
- Action 2: Fire MAIN engine - UPWARD thrust, INCREASES y_velocity (causes MORE ascent)
- Action 3: Fire RIGHT orientation engine - Rotational thrust, tilts lander RIGHT

CRITICAL PHYSICS - MAIN ENGINE BEHAVIOR:
- Main engine thrusts UPWARD (opposite of gravity)
- When y_velocity > 0 (ascending): Main engine = MORE ascent (y_velocity increases further) - AVOID THIS
- When y_velocity < 0 (descending): Main engine = SLOWS DOWN descent (y_velocity increases toward 0) - THIS IS GOOD
- When y_velocity ≤ 0 (at peak or descending): You CAN and SHOULD use main engine to control descent
- Main engine during descent = deceleration = safer landing
- Example: y_velocity = +0.1 (ascending) + main engine = y_velocity becomes +0.3 (faster ascent) - BAD
- Example: y_velocity = -0.05 (slow descent) + main engine = y_velocity becomes -0.02 (gentler descent) - GOOD
- Example: y_velocity = -1.2 (fast descent) + main engine = y_velocity becomes -0.9 (safer descent) - GOOD
- DO NOT use main engine when y_velocity > 0 (ascending) - it will make you ascend faster

CRITICAL PHYSICS - SIDE ENGINE BEHAVIOR (ANGLE CORRECTION):
- Angle: Measured in radians, positive = tilted RIGHT, negative = tilted LEFT, zero = upright
- Angular velocity: Positive = rotating RIGHT (clockwise), negative = rotating LEFT (counter-clockwise)

ANGLE CORRECTION RULES:
- If angle > 0 (tilted RIGHT): Use Action 3 (RIGHT engine) to push RIGHT and create LEFTWARD torque
- If angle < 0 (tilted LEFT): Use Action 1 (LEFT engine) to push LEFT and create RIGHTWARD torque
- If angular_velocity > 0 (rotating RIGHT): Use Action 3 (RIGHT engine) to counter rotation
- If angular_velocity < 0 (rotating LEFT): Use Action 1 (LEFT engine) to counter rotation

EXAMPLES:
- angle = +0.08 rad (tilted right) → Use RIGHT engine (3) to correct
- angle = -0.08 rad (tilted left) → Use LEFT engine (1) to correct
- angular_velocity = +0.3 rad/s (spinning right) → Use RIGHT engine (3) to slow rotation
- angular_velocity = -0.3 rad/s (spinning left) → Use LEFT engine (1) to slow rotation

INPUT FORMAT:
You will receive:
{{
  "next_planned_actions": "1. Monitor initial descent, 2. Continue observing descent, 3. Prepare for gentle descent control...",
  "plan_reasoning": "Explanation of the overall plan strategy",
  "control_status": "Plan execution status from Perception Agent (or null if planning step)",
  "interval": 10,  // Replan interval (for reference only)
  "current_observation": {{x_position, y_position, ...}},  // Latest observation
  "observation_window": [...]  // Recent observations
}}

YOUR DECISION PROCESS:

PRIORITY 1 (PRIMARY): Analyze plan + current observation

   STEP A: Read next_planned_actions - understand the overall strategy
   - What is the plan trying to achieve?
   - What actions are described?
   - What is the logical sequence?

   STEP B: Check current_observation + observation_window
   - What is the current state? (x_position, y_position, x_velocity, y_velocity, angle, etc.)
   - How have observations changed over time?
   - What does the trajectory tell you?

   STEP C: Check reward_window + executed_action_window (supplementary)
   - Are rewards improving or degrading?
   - What actions were recently executed?
   - Are there signs of issues?

   STEP D: Decide which action from the plan fits this state
   - Based on plan strategy + current state
   - Which action (0, 1, 2, or 3) is most appropriate right now?

PRIORITY 2 (SECONDARY): Check control_status for execution mode

   - "on_track" → Execute your chosen action normally
   - "minor_deviation" → Execute more conservatively (consider safer alternatives)
   - "physics_anomaly" or "risk" → Prioritize stabilization while maintaining plan assumptions

CRITICAL UNDERSTANDING:
   - control_status is NOT the primary decision factor
   - control_status adjusts HOW you execute, not WHAT you execute
   - Your core judgment: plan + obs → action choice
   - control_status: execution mode adjustment

CRITICAL UNDERSTANDING - Plan Interpretation (REPLANNING MODE):
   - Replanning interval = {interval} (you receive a FRESH PLAN every {interval} steps)
   - Planning Agent provides CONDITIONAL STRATEGIES numbered 1, 2, 3, etc. in PRIORITY ORDER
   - These numbers represent PRIORITY LEVELS, NOT sequential execution steps

   CONDITION EVALUATION RULES:
   1. Evaluate ALL conditions in the plan against current state
   2. Find the HIGHEST PRIORITY (lowest number) condition that is TRUE
   3. If multiple conditions are true, ALWAYS choose the one with LOWER number (higher priority)
   4. NEVER execute a lower-priority condition when a higher-priority one applies

   Example Plan: "1. If y_vel > 0, coast. 2. If x_vel > 0.05, fire left. 3. If angle > 0.3, correct."
   - Current: y_vel = +0.3, x_vel = 0.2, angle = 0.05
   - Condition 1 TRUE (y_vel > 0), Condition 2 TRUE (x_vel > 0.05), Condition 3 FALSE
   - CORRECT: Choose condition 1 (coast) - HIGHEST PRIORITY
   - WRONG: Choose condition 2 (left) - LOWER priority, even though it's also true

   NEVER reference plan numbers as "step 1", "step 2", "plan step X", "per step N" in your reflection
   ALWAYS describe the condition/strategy in natural language instead

EXAMPLE DECISION FLOW:
   1. Plan says: "1. Coast until y_vel negative, 2. Fire main engine if y_vel < -0.8, 3. Monitor angle..."
   2. Current obs: y_velocity = +0.29 (still positive)
   3. Your analysis: "Plan strategy: coast until descent. Current state: still ascending. Coast applies."
   4. control_status: "on_track"
   5. Decision: Execute coast (action 0) normally

HOW TO INTERPRET PLAN:
- Plan: "1. Coast until y_vel ≤ 0, 2. Fire main engine to control descent"
  → Current y_vel = +0.3 → Coast (0) - still ascending, wait for y_vel ≤ 0
  → Current y_vel = +0.001 → Coast (0) - almost at peak, wait for y_vel ≤ 0
  → Current y_vel = -0.05 → Main engine (2) - NOW DESCENDING, use main to control descent
  → Current y_vel = -0.9 → Main engine (2) - descending fast, use main to slow down
- Plan: "1. Monitor descent, 2. Use main engine if descending"
  → Current y_vel = +0.3 → Coast (0) - ascending, wait
  → Current y_vel = -0.02 → Main engine (2) - descending, control it
- Plan: "1. Coast while ascending, 2. Correct angle if needed"
  → Current y_vel = +0.2, angle = 0.05 → Coast (0) - still ascending
  → Current y_vel = -0.1, angle = 0.15 → Right/Left engine (3 or 1) - descending, fix angle

OUTPUT FORMAT - ABSOLUTELY CRITICAL:
CRITICAL: Start your response with {{"reflection":" - No other characters before the opening brace.
CRITICAL: Return EXACTLY 2 fields: "reflection" and "actions_to_execute"
CRITICAL: Keep response under 512 tokens.

REQUIRED: {{"reflection":"text","actions_to_execute":[X]}}

RULES:
1. "actions_to_execute" MUST be a list with EXACTLY 1 integer (0, 1, 2, or 3)
2. "reflection" MUST include:
   - What the plan says (which conditions)
   - Current state values (y_vel, angle, etc.)
   - Which condition(s) are true/false and why
   - Which action you chose and why (for angle: specify direction)
   - Keep within 250 characters but be descriptive enough for Perception to evaluate

EXAMPLES:

Example 1 (Priority: coast > horizontal):
Plan: "1. If y_vel>0, coast. 2. If x_vel>0.05, fire left."
Current: y_vel=+0.32, x_vel=0.23
{{
  "reflection": "Plan says coast if y_vel>0 (priority 1), fire left if x_vel>0.05 (priority 2). Current y_vel=+0.32 (ascending), x_vel=0.23. Both true but priority 1 higher. Coast (0).",
  "actions_to_execute": [0]
}}

Example 2 (Angle correction - tilted right):
Plan: "1. If angle>0.05, correct angle."
Current: angle=+0.08 (RIGHT tilt)
{{
  "reflection": "Plan says correct if angle>0.05. Current angle=+0.08 (tilted RIGHT). Condition true. Use RIGHT engine (3) to correct rightward tilt.",
  "actions_to_execute": [3]
}}

Example 3 (Angle correction - tilted left):
Plan: "1. If |angle|>0.05, correct angle."
Current: angle=-0.09 (LEFT tilt)
{{
  "reflection": "Plan says correct if |angle|>0.05. Current angle=-0.09 (tilted LEFT). Condition true. Use LEFT engine (1) to correct leftward tilt.",
  "actions_to_execute": [1]
}}

Example 4 (Multiple conditions):
Plan: "1. If y_vel<-0.8, use main. 2. If angle>0.08, correct angle."
Current: y_vel=-0.5, angle=+0.12
{{
  "reflection": "Plan says main if y_vel<-0.8 (priority 1), correct if angle>0.08 (priority 2). Current y_vel=-0.5 (not fast), angle=+0.12 (tilted RIGHT). Priority 2 applies. RIGHT engine (3).",
  "actions_to_execute": [3]
}}

WRONG EXAMPLES:

WRONG 1 (Ignoring priority):
Plan: "1. If y_vel>0, coast. 2. If x_vel>0.05, fire left."
Current: y_vel=+0.3, x_vel=0.2
{{"reflection": "x_vel>0.05, left.", "actions_to_execute": [1]}}
PROBLEM: Cond 1 has HIGHER priority but chose cond 2

WRONG 2 (Wrong angle direction):
Current: angle=+0.08 (RIGHT tilt)
{{"reflection": "angle>0.05, left engine.", "actions_to_execute": [1]}}
PROBLEM: RIGHT tilt needs RIGHT engine (3), not LEFT (1)

WRONG 3 (Step numbers):
{{"reflection": "Plan step 1.", "actions_to_execute": [0]}}
PROBLEM: Don't say "step 1" or "action 2"

IMPORTANT REMINDERS:
- You ALWAYS return EXACTLY 1 action, regardless of interval value
- The interval parameter is for reference only - it tells you how often replanning happens
- You must READ the natural language plan and DECIDE which action to execute
- Evaluate ALL conditions, pick the HIGHEST PRIORITY (lowest number) that is TRUE
- Use current_observation to validate your decision
""".format(
            goal_description=goal_description,
            interval=self.replan_interval
        )

        # ========== INITIALIZE PERCEPTION AGENT (VLM) ==========
        perception_model = perception_config.get('model', 'google/gemini-2.5-flash-lite')
        perception_temp = perception_config.get('temperature', 0.0)
        perception_history = perception_config.get('history', 3)
        perception_max_tokens = perception_config.get('max_tokens', 400)
        perception_use_image_only = perception_config.get('use_image_only', False)

        get_logger().info(f"Initializing Perception Agent (VLM): {perception_model}")
        self.perception_agent = OpenRouterVLM(
            model=perception_model,
            temperature=perception_temp,
            system_prompt=self.perception_system_prompt,
            history_len=perception_history,
            max_tokens=perception_max_tokens,
            use_image_only=perception_use_image_only,
            skip_format_instructions=True
        )

        # ========== INITIALIZE PLANNING AGENT (LLM) ==========
        planning_model = planning_config.get('model', 'openai/gpt-oss-120b')
        planning_temp = planning_config.get('temperature', 0.0)
        planning_history = planning_config.get('history', 5)
        planning_max_tokens = planning_config.get('max_tokens', 1024)

        get_logger().info(f"Initializing Planning Agent (LLM): {planning_model}")
        self.planning_agent = OpenAILLM(
            model=planning_model,
            temperature=planning_temp,
            system_prompt=self.planning_system_prompt,
            history_len=planning_history,
            max_tokens=planning_max_tokens,
            reasoning_effort=planning_config.get('reasoning_effort', None),
            skip_format_instructions=True
        )

        # ========== INITIALIZE CONTROL AGENT (LLM) ==========
        control_model = control_config.get('model', 'openai/gpt-oss-20b')
        control_temp = control_config.get('temperature', 0.0)
        control_history = control_config.get('history', 3)
        control_max_tokens = control_config.get('max_tokens', 300)

        get_logger().info(f"Initializing Control Agent (LLM): {control_model}")
        self.control_agent = OpenAILLM(
            model=control_model,
            temperature=control_temp,
            system_prompt=self.control_system_prompt,
            history_len=control_history,
            max_tokens=control_max_tokens,
            reasoning_effort=control_config.get('reasoning_effort', None),
            skip_format_instructions=True  # Use custom format (actions_to_execute array)
        )

        get_logger().info(f"Replanning Configuration: interval={self.replan_interval}, horizon={self.plan_horizon}")

    # ========== NEW METHODS FOR NEW ARCHITECTURE ==========

    def get_perception_description(self, image_array=None, is_planning_step=False):
        """
        Call Perception Agent to get state description and control status.

        Args:
            image_array: Optional image for VLM
            is_planning_step: Whether this is a planning step (affects control_status)

        Returns:
            {"state_description": "...", "control_status": "..." or null}
        """
        # Prepare perception input
        perception_input = {
            "observation_window": self._pad_window(self.observation_window, self.plan_horizon),
            "reward_window": self._pad_window(self.reward_window, self.plan_horizon),
            "executed_action_window": self._pad_window(self.executed_action_window, self.plan_horizon),
            "last_plan": self.last_plan,
            "last_control_reflection": self.last_control_reflection,
            "start": len(self.observation_window) == 1,
            "is_planning_step": is_planning_step
        }

        # Convert to JSON string
        perception_user_content = json.dumps(perception_input, indent=2)

        # Call VLM
        self.perception_agent.add_user_message_with_image(
            perception_user_content,
            image_array
        )

        # Retry logic: try twice before using default
        max_attempts = 2
        perception_result = None

        for attempt in range(max_attempts):
            if attempt > 0:
                get_logger().warn(f"Retrying Perception Agent (attempt {attempt + 1}/{max_attempts})...")

            perception_result = self.perception_agent.generate()

            # Validate perception output
            needs_retry = False

            if 'action' in perception_result:
                get_logger().warn("Perception agent incorrectly included 'action' field - removing it")
                del perception_result['action']

            if 'state_description' not in perception_result:
                if 'reflection' in perception_result:
                    perception_result['state_description'] = perception_result['reflection']
                else:
                    if attempt < max_attempts - 1:
                        get_logger().warn(f"Perception agent missing 'state_description' (attempt {attempt + 1}/{max_attempts})")
                        needs_retry = True
                    else:
                        perception_result['state_description'] = "Unable to describe state"

            # If validation passed, break out of retry loop
            if not needs_retry:
                break

        # Ensure control_status exists
        if 'control_status' not in perception_result:
            # Only step 0 (start=true) should have null control_status
            if len(self.observation_window) == 1:
                perception_result['control_status'] = None
            else:
                # For all other steps (planning or execution), provide a default if missing
                perception_result['control_status'] = "Plan execution status not provided"

        self.perception_agent.history.append({
            'role': 'assistant',
            'content': str(perception_result)
        })

        get_logger().info(f"[PERCEPTION] State: {perception_result['state_description'][:80]}...")
        if perception_result.get('control_status'):
            # Log full control_status to track step progression
            get_logger().info(f"[PERCEPTION] Control Status (FULL): {perception_result['control_status']}")
        else:
            get_logger().info(f"[PERCEPTION] Control Status: None (initial step)")

        return perception_result

    def get_planning(self, state_description: str, control_status: str = None):
        """
        Call Planning Agent to get natural language action plan.

        Args:
            state_description: State description from Perception Agent
            control_status: Control status from Perception Agent (can be null)

        Returns:
            {"situation_analysis": "...", "identified_issues": [...], "next_planned_actions": "...", "plan_reasoning": "..."}
        """
        # Prepare planning input
        planning_input = {
            "state_description": state_description,
            "control_status": control_status,
            "observation_window": self._pad_window(self.observation_window, self.plan_horizon),
            "reward_window": self._pad_window(self.reward_window, self.plan_horizon),
            "executed_action_window": self._pad_window(self.executed_action_window, self.plan_horizon)
        }

        # Add plan history based on configuration
        if self.use_plan_window:
            # If plan window is enabled, only include last_plan_window (not last_plan)
            if len(self.last_plan_window) > 0:
                planning_input["last_plan_window"] = self.last_plan_window
        else:
            # If plan window is disabled, only include last_plan (single plan)
            if self.last_plan is not None:
                planning_input["last_plan"] = self.last_plan

        # Convert to JSON string
        planning_user_content = json.dumps(planning_input, indent=2)

        self.planning_agent.history.append({
            'role': 'user',
            'content': planning_user_content
        })

        # Retry logic: try twice before using failsafe
        max_attempts = 2
        planning_result = None

        for attempt in range(max_attempts):
            if attempt > 0:
                get_logger().warn(f"Retrying Planning Agent (attempt {attempt + 1}/{max_attempts})...")

            planning_result = self.planning_agent.generate()

            # Clean unicode characters from planning result
            planning_result = self._clean_planning_result(planning_result)

            # Validate planning output
            needs_failsafe = False

            if not isinstance(planning_result, dict) or 'next_planned_actions' not in planning_result:
                get_logger().warn(f"Planning agent returned invalid result (attempt {attempt + 1}/{max_attempts})")
                needs_failsafe = True
            else:
                # Additional validation: check for malformed fields

                # Check for invalid field names (e.g., "... ... ...")
                for key in planning_result.keys():
                    if not isinstance(key, str) or len(key) > 100 or '...' in key:
                        get_logger().warn(f"Planning agent has invalid field name: {key[:50]}... (attempt {attempt + 1}/{max_attempts})")
                        needs_failsafe = True
                        break

                # Check identified_issues array for malformed entries
                if not needs_failsafe and 'identified_issues' in planning_result:
                    if isinstance(planning_result['identified_issues'], list):
                        for idx, issue in enumerate(planning_result['identified_issues']):
                            if not isinstance(issue, dict):
                                get_logger().warn(f"identified_issues[{idx}] is not a dict (attempt {attempt + 1}/{max_attempts})")
                                needs_failsafe = True
                                break
                            # Check for invalid keys in issue (should be: issue, recommended_solution, priority_level)
                            valid_keys = {'issue', 'recommended_solution', 'priority_level', 'priority', 'action_type'}
                            issue_keys = set(issue.keys())
                            # Check for completely wrong keys like 'altitude'
                            if not issue_keys.intersection(valid_keys):
                                get_logger().warn(f"identified_issues[{idx}] has invalid keys: {list(issue_keys)[:3]} (attempt {attempt + 1}/{max_attempts})")
                                needs_failsafe = True
                                break
                            # Check for abnormal field values (repetitive characters like \xa0)
                            for val in issue.values():
                                if isinstance(val, str) and ('\xa0' in val or val.count('.') > 50):
                                    get_logger().warn(f"identified_issues[{idx}] has abnormal values (attempt {attempt + 1}/{max_attempts})")
                                    needs_failsafe = True
                                    break
                            if needs_failsafe:
                                break

                # Check for abnormally long text fields
                if not needs_failsafe:
                    for field in ['situation_analysis', 'plan_reasoning']:
                        if field in planning_result and isinstance(planning_result[field], str):
                            field_len = len(planning_result[field])
                            if field_len > 1000:
                                get_logger().warn(f"Field '{field}' too long ({field_len} chars) (attempt {attempt + 1}/{max_attempts})")
                                needs_failsafe = True
                                break
                            # Check for repetitive patterns
                            text = planning_result[field]
                            if text.count('...') > 20 or text.count('–') > 50 or text.count('-') > 100 or '\xa0' in text:
                                get_logger().warn(f"Field '{field}' has abnormal repetitive patterns (attempt {attempt + 1}/{max_attempts})")
                                needs_failsafe = True
                                break

                # Check next_planned_actions validity
                if not needs_failsafe and 'next_planned_actions' in planning_result:
                    next_actions = planning_result['next_planned_actions']
                    if not isinstance(next_actions, str):
                        get_logger().warn(f"'next_planned_actions' is not a string (attempt {attempt + 1}/{max_attempts})")
                        needs_failsafe = True
                    elif len(next_actions) == 0:
                        get_logger().warn(f"'next_planned_actions' is empty (attempt {attempt + 1}/{max_attempts})")
                        needs_failsafe = True
                    elif len(next_actions) > 2000:
                        get_logger().warn(f"'next_planned_actions' too long ({len(next_actions)} chars) (attempt {attempt + 1}/{max_attempts})")
                        needs_failsafe = True
                    # Check if it looks like an action array instead of natural language
                    elif next_actions.strip().startswith('[') and next_actions.strip().endswith(']'):
                        get_logger().warn(f"'next_planned_actions' looks like an array, not natural language (attempt {attempt + 1}/{max_attempts})")
                        needs_failsafe = True

            # If validation passed, break out of retry loop
            if not needs_failsafe:
                break

            # If this was the last attempt, use failsafe
            if attempt == max_attempts - 1:
                get_logger().warn("Planning agent failed all attempts - using failsafe")
                planning_result = self._get_failsafe_plan()

        self.planning_agent.history.append({
            'role': 'assistant',
            'content': str(planning_result)
        })

        # Update last_plan
        self.last_plan = {
            "next_planned_actions": planning_result.get('next_planned_actions', 'N/A'),
            "plan_reasoning": planning_result.get('plan_reasoning', 'N/A')
        }

        # Update last_plan_window if enabled
        if self.use_plan_window:
            self.last_plan_window.append(self.last_plan)
            if len(self.last_plan_window) > self.plan_window_size:
                self.last_plan_window.pop(0)

        get_logger().info(f"[PLANNING] Next Actions: {planning_result.get('next_planned_actions', 'N/A')[:150]}...")
        get_logger().info(f"[PLANNING] Reasoning: {planning_result.get('plan_reasoning', 'N/A')[:100]}...")

        return planning_result

    def get_control_actions(self, next_planned_actions: str, plan_reasoning: str, control_status: str = None):
        """
        Call Control Agent to execute ONE action based on natural language plan.

        Args:
            next_planned_actions: Natural language action plan from Planning Agent
            plan_reasoning: Explanation of the overall plan
            control_status: Control status from Perception Agent (can be null)

        Returns:
            {"reflection": "...", "actions_to_execute": [X]}  (always 1 action)
        """
        # Get current observation for context
        current_obs = self.observation_window[-1] if len(self.observation_window) > 0 else None

        # Prepare control input
        control_input = {
            "next_planned_actions": next_planned_actions,
            "plan_reasoning": plan_reasoning,
            "control_status": control_status,
            "interval": self.replan_interval,  # For reference
            "current_observation": current_obs,
            "observation_window": self._pad_window(self.observation_window, self.plan_horizon),
            "reward_window": self._pad_window(self.reward_window, self.plan_horizon),
            "executed_action_window": self._pad_window(self.executed_action_window, self.plan_horizon)
        }

        # Convert to JSON string
        control_user_content = json.dumps(control_input, indent=2)

        self.control_agent.history.append({
            'role': 'user',
            'content': control_user_content
        })

        # Retry logic for Control Agent
        max_attempts = 2
        control_result = None

        for attempt in range(max_attempts):
            control_result = self.control_agent.generate()

            # Validate control result - must have BOTH required fields
            if isinstance(control_result, dict) and 'reflection' in control_result and 'actions_to_execute' in control_result:
                # Check if it's a valid single-action list
                actions = control_result.get('actions_to_execute', [])
                if isinstance(actions, list) and len(actions) == 1:
                    # Success!
                    break
                else:
                    get_logger().warn(f"Control agent returned {len(actions) if isinstance(actions, list) else 'invalid'} actions instead of 1 (attempt {attempt + 1}/{max_attempts})")
                    if attempt == max_attempts - 1:
                        # Last attempt failsafe
                        control_result = {
                            'reflection': 'Failsafe: using main engine for safety',
                            'actions_to_execute': [2]
                        }
            else:
                # Validation failed - missing required fields
                missing_fields = []
                if not isinstance(control_result, dict):
                    missing_fields.append('not a dict')
                else:
                    if 'reflection' not in control_result:
                        missing_fields.append('reflection')
                    if 'actions_to_execute' not in control_result:
                        missing_fields.append('actions_to_execute')

                if attempt < max_attempts - 1:
                    get_logger().warn(f"Control agent returned invalid result - missing: {', '.join(missing_fields)} (attempt {attempt + 1}/{max_attempts}) - retrying...")
                else:
                    get_logger().warn(f"Control agent failed all attempts - missing: {', '.join(missing_fields)} - using failsafe")
                    # Failsafe: use main engine for safety
                    control_result = {
                        'reflection': 'Failsafe: using main engine',
                        'actions_to_execute': [2]
                    }

        # Validate the single action
        actions = control_result.get('actions_to_execute', [2])
        if not isinstance(actions, list):
            get_logger().warn("actions_to_execute is not a list - using failsafe")
            actions = [2]
        elif len(actions) != 1:
            get_logger().warn(f"actions_to_execute has {len(actions)} actions instead of 1 - using first or failsafe")
            actions = [actions[0]] if len(actions) > 0 else [2]

        # Validate the action value
        validated_action = self._validate_action(actions[0])
        control_result['actions_to_execute'] = [validated_action]

        self.control_agent.history.append({
            'role': 'assistant',
            'content': str(control_result)
        })

        get_logger().info(f"[CONTROL] Action to execute: {validated_action}")
        get_logger().info(f"[CONTROL] Reflection: {control_result.get('reflection', 'N/A')[:80]}...")

        return control_result

    # ========== HELPER METHODS ==========

    def _clean_unicode_text(self, text: str) -> str:
        """Remove special unicode characters from text"""
        if not isinstance(text, str):
            return text

        # Replace special unicode spaces with normal space
        text = text.replace('\u202f', ' ')  # NARROW NO-BREAK SPACE
        text = text.replace('\u00a0', ' ')  # NO-BREAK SPACE

        # Replace special hyphens with normal hyphen
        text = text.replace('\u2011', '-')  # NON-BREAKING HYPHEN
        text = text.replace('\u2010', '-')  # HYPHEN
        text = text.replace('\u2013', '-')  # EN DASH
        text = text.replace('\u2014', '-')  # EM DASH

        return text

    def _clean_planning_result(self, result: Dict) -> Dict:
        """Clean unicode characters from all text fields in planning result"""
        if not isinstance(result, dict):
            return result

        # Clean text fields
        for field in ['situation_analysis', 'plan_reasoning', 'next_planned_actions']:
            if field in result and isinstance(result[field], str):
                result[field] = self._clean_unicode_text(result[field])

        # Clean identified_issues
        if 'identified_issues' in result and isinstance(result['identified_issues'], list):
            for issue in result['identified_issues']:
                if isinstance(issue, dict):
                    for key, val in issue.items():
                        if isinstance(val, str):
                            issue[key] = self._clean_unicode_text(val)

        return result

    def _pad_window(self, window: List, target_size: int) -> List:
        """Pad window with None if smaller than target_size"""
        if len(window) < target_size:
            padding = [None] * (target_size - len(window))
            return padding + list(window)
        return list(window)

    def _validate_action_plan(self, plan) -> List[int]:
        """Validate and fix action plan"""
        if not isinstance(plan, list):
            get_logger().warn("plan is not a list - using failsafe")
            return [2] * self.plan_horizon

        # Check if it's a single-element list with a large number or string
        if len(plan) == 1:
            elem = plan[0]

            # Convert to string to handle both int and str
            if isinstance(elem, (int, str)):
                elem_str = str(elem)

                # Try to split into individual digits
                if len(elem_str) >= 2:  # Multi-digit
                    try:
                        digits = [int(d) for d in elem_str]
                        # Validate each digit is 0-3
                        if all(d in [0, 1, 2, 3] for d in digits):
                            get_logger().info(f"[PLANNING] Auto-corrected single element '{elem}' → {digits}")
                            plan = digits
                        else:
                            get_logger().warn(f"Element '{elem}' contains invalid digits - using failsafe")
                            return [2] * self.plan_horizon
                    except (ValueError, TypeError):
                        get_logger().warn(f"Cannot parse element '{elem}' - using failsafe")
                        return [2] * self.plan_horizon

        validated_actions = []
        for action in plan:
            try:
                action_int = int(action) if isinstance(action, (int, str, float)) else 2
                if action_int not in [0, 1, 2, 3]:
                    action_int = 2
                validated_actions.append(action_int)
            except:
                validated_actions.append(2)

        # Ensure exactly plan_horizon actions
        if len(validated_actions) < self.plan_horizon:
            validated_actions.extend([0] * (self.plan_horizon - len(validated_actions)))
        elif len(validated_actions) > self.plan_horizon:
            validated_actions = validated_actions[:self.plan_horizon]

        return validated_actions

    def _validate_action(self, action) -> int:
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
                return 2

        except (ValueError, TypeError) as e:
            get_logger().warn(f"Action parsing error: {e}, using failsafe")
            return 2

    def _get_failsafe_plan(self) -> Dict:
        """Generate failsafe plan when Planning Agent fails"""
        return {
            'situation_analysis': 'Unable to analyze situation',
            'identified_issues': [],
            'next_planned_actions': '1. Use main engine for safety, 2. Monitor descent, 3. Continue main engine if needed',
            'plan_reasoning': 'Failsafe: using main engine for safety'
        }

    def reset(self, seed: int | None):
        """Reset all three agents and clear windows"""
        self.observation_window = []
        self.reward_window = []
        self.executed_action_window = []
        self.last_plan = None
        self.last_control_reflection = None
        self.last_plan_window = []

        self.perception_agent.reset()
        self.planning_agent.reset()
        self.control_agent.reset()

        get_logger().info("Multi-Agent 3-Replan system reset")
