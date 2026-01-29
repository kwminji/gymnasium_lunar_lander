import yaml
from pathlib import Path
from typing import Dict
import gymnasium as gym
import imageio
from datetime import datetime
import gym_llm
import json
import cv2

from gym_llm.logger import get_logger, EmptyLogger


def parse_config(path: Path) -> Dict:
    if not path.exists():
        raise ValueError(f'Config file {path} not found')

    return yaml.safe_load(open(path, 'r'))

def get_env(env_config: Dict, render_mode: str = 'human'):
    name = env_config.get('name', '')
    kwargs = env_config.get('kwargs', {})

    if kwargs is None:
        kwargs = {}

    if 'render_mode' not in kwargs:
        kwargs['render_mode'] = render_mode

    return gym.make(id=name, **kwargs)

def get_env_definition(env):
    if not isinstance(env.unwrapped, gym_llm.LLMEnv):
        raise ValueError(f'Expected an instance of LLMEnv, got {type(env)}')

    if not isinstance(env, gym.Env):
        raise ValueError(f'Expected an instance of gym.Env, got {type(env)}')

    return {'observation_schema': env.unwrapped.get_observation_schema(),
            'action_schema': env.unwrapped.get_action_schema(),
            'goal_description': env.unwrapped.get_goal_description()
            }


def run_experiment(config):
    exp_config = config.get('experiment')

    exp_save_path = Path(exp_config.get('parent')) / exp_config.get('name')

    if exp_config.get('use_datetime', False):
        exp_save_path = exp_save_path / datetime.now().strftime('%Y-%m-%d_%H-%M')

    exp_save_path.mkdir(parents=True, exist_ok=True)

    # save the config file
    with open(exp_save_path / 'config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    seed = exp_config.get('seed', 0)
    num_runs = exp_config.get('num_runs', 1)
    save_gif = exp_config.get('save_gif', False)
    show_window = exp_config.get('show_window', False)
    gif_fps = exp_config.get('gif_fps', 30)
    verbose = exp_config.get('verbose', False)

    logger = EmptyLogger()
    if verbose:
        logger = get_logger()

    render_mode = 'human'
    if save_gif:
        render_mode = 'rgb_array'

    env = get_env(env_config=config.get('environment'), render_mode=render_mode)

    # Check if using multi-agent mode
    use_multi_agent = config.get('agent', {}).get('use_multi_agent', False)
    use_3agent = config.get('agent', {}).get('use_3agent', False)
    use_3agent_replan = config.get('agent', {}).get('use_3agent_replan', False)

    if use_3agent_replan:
        replan_interval = config.get('agent', {}).get('replan_interval', 10)
        plan_horizon = config.get('agent', {}).get('plan_horizon', 10)
        logger.info(f"Using 3-Agent Replanning mode (interval={replan_interval}, horizon={plan_horizon})")
        agent = gym_llm.MultiAgent3Replan(config=config.get('agent'),
                                          **get_env_definition(env))
    elif use_3agent:
        logger.info("Using 3-Agent mode (Perception + Planning + Control)")
        agent = gym_llm.MultiAgent3(config=config.get('agent'),
                                    **get_env_definition(env))
    elif use_multi_agent:
        logger.info("Using 2-Agent mode (Perception + Control)")
        agent = gym_llm.MultiAgent(config=config.get('agent'),
                                   **get_env_definition(env))
    else:
        logger.info("Using Single-Agent mode")
        agent = gym_llm.Agent(config=config.get('agent'),
                             **get_env_definition(env))

    total_rewards = []
    total_steps = []

    # Create rendering folder if save_gif is enabled
    if save_gif:
        rendering_path = exp_save_path / 'rendering'
        rendering_path.mkdir(parents=True, exist_ok=True)

    # Check if we need to use VLM (vision-based)
    use_vlm = config.get('agent', {}).get('backend', '') == 'openrouter_vlm' or use_multi_agent or use_3agent or use_3agent_replan

    # Get replan_interval for replanning mode
    if use_3agent_replan:
        replan_interval = config.get('agent', {}).get('replan_interval', 1)
        plan_horizon = config.get('agent', {}).get('plan_horizon', 10)

    for i in range(num_runs):
        run_seed = seed + i
        obs, _ = env.reset(seed=run_seed)
        agent.reset(seed=run_seed)

        done = False
        total_reward = 0
        episode_step = 0

        imgs = []
        raw_outputs = {}

        # ========== REPLANNING MODE (NEW ARCHITECTURE) ==========
        if use_3agent_replan:
            action_counter = 0  # 전체 실행된 액션 번호
            steps_since_last_plan = 0  # 마지막 planning 이후 경과한 step 수

            # Initialize window with first observation
            agent.observation_window.append(obs)
            agent.reward_window.append(0.0)  # Initial reward is 0
            agent.last_plan = None  # No previous plan at start
            agent.last_control_reflection = None  # No previous control reflection at start

            # Store current plan info for execution-only steps
            current_plan_info = None

            while not done:
                logger.info('=' * 60)
                logger.info(f'[STEP {episode_step}] Window size: {len(agent.observation_window)}, Steps since plan: {steps_since_last_plan}')

                # Determine if this is a planning step
                is_planning_step = (steps_since_last_plan % replan_interval == 0)

                # Render frame for VLM
                frame = env.render() if (use_vlm or save_gif) else None

                # 1. Perception Agent - ALWAYS called every step
                perception_result = agent.get_perception_description(image_array=frame, is_planning_step=is_planning_step)
                state_description = perception_result['state_description']
                control_status = perception_result.get('control_status')

                # 2. Planning Agent - called only at planning steps (interval)
                if is_planning_step:
                    logger.info(f'[PLANNING STEP] Calling Planning Agent')
                    planning_result = agent.get_planning(
                        state_description=state_description,
                        control_status=control_status
                    )
                    next_planned_actions = planning_result.get('next_planned_actions', 'N/A')
                    plan_reasoning = planning_result.get('plan_reasoning', 'N/A')

                    # Store for execution-only steps
                    current_plan_info = {
                        'next_planned_actions': next_planned_actions,
                        'plan_reasoning': plan_reasoning
                    }
                else:
                    # Execution-only step: use stored plan
                    logger.info(f'[EXECUTION STEP] Using existing plan')
                    planning_result = None
                    if current_plan_info is not None:
                        next_planned_actions = current_plan_info['next_planned_actions']
                        plan_reasoning = current_plan_info['plan_reasoning']
                    else:
                        # Fallback (should not happen)
                        next_planned_actions = 'Failsafe: use main engine'
                        plan_reasoning = 'No plan available'

                # 3. Control Agent - ALWAYS called every step
                control_result = agent.get_control_actions(
                    next_planned_actions=next_planned_actions,
                    plan_reasoning=plan_reasoning,
                    control_status=control_status
                )

                actions_to_execute = control_result['actions_to_execute']

                logger.info(f'[CONTROL] Action to execute: {actions_to_execute[0]}')

                # ========== EXECUTE ACTION (ONE action per step) ==========
                action = actions_to_execute[0]  # Always exactly 1 action
                action_counter += 1

                # Render frame for GIF
                if save_gif:
                    frame = env.render()

                # Execute action in environment
                obs, reward, terminated, truncated, _ = env.step(action)

                # Save GIF frame
                if save_gif and frame is not None:
                    imgs.append(frame)
                    frame_filename = rendering_path / f'run_{i}_seed_{run_seed}_step_{episode_step}.png'
                    cv2.imwrite(str(frame_filename), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                    if show_window:
                        cv2.imshow('LunarLander', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                        cv2.waitKey(1)

                total_reward += reward
                episode_step += 1
                done = terminated or truncated
                steps_since_last_plan += 1

                # Save raw outputs
                raw_outputs[episode_step] = {
                    'action_number': action_counter,
                    'action': action,
                    'reward': reward,
                    'is_planning_step': is_planning_step,
                    'episode_step': episode_step,
                    'total_reward': total_reward,
                    'window_size': len(agent.observation_window),
                    'perception': perception_result,
                    'control': control_result
                }

                # Add planning result only on planning steps
                if is_planning_step and planning_result is not None:
                    raw_outputs[episode_step]['planning'] = planning_result

                # Logging
                if verbose:
                    logger.info('--------------------------------')
                    logger.info(f'    Episode Step: {episode_step}')
                    logger.info(f'    Action Number: a{action_counter}')
                    logger.info(f'    Action: {action}')
                    logger.info(f'    Is Planning Step: {is_planning_step}')
                    logger.info(f'    Reward: {reward:.2f}')
                    logger.info(f'    Total Reward: {total_reward:.2f}')
                    logger.info(f'    Window Size: {len(agent.observation_window)}')

                # ========== WINDOW MANAGEMENT ==========
                # Append new observation
                agent.observation_window.append(obs)
                agent.reward_window.append(reward)
                agent.executed_action_window.append(action)

                # Save control reflection for next Perception step
                agent.last_control_reflection = control_result.get('reflection')

                # Maintain window size (sliding window)
                if len(agent.observation_window) > plan_horizon:
                    agent.observation_window.pop(0)
                    agent.reward_window.pop(0)
                    agent.executed_action_window.pop(0)

                logger.info(f'[WINDOW] Updated, size: {len(agent.observation_window)}')

        # ========== NON-REPLANNING MODE (기존 로직) ==========
        else:
            reward_history = []
            
            while not done:
                if use_vlm or save_gif:
                    frame = env.render()
                else:
                    frame = None

                if use_vlm:
                    raw_output, action = agent.get_action(obs, reward=reward_history[-1] if len(reward_history) > 0 else None, image_array=frame)
                else:
                    raw_output, action = agent.get_action(obs, reward=reward_history[-1] if len(reward_history) > 0 else None)

                obs, reward, terminated, truncated, _ = env.step(action)

                if save_gif:
                    imgs.append(frame)
                    frame_filename = rendering_path / f'run_{i}_seed_{run_seed}_step_{episode_step}.png'
                    cv2.imwrite(str(frame_filename), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                    if show_window:
                        cv2.imshow('LunarLander', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                        cv2.waitKey(1)

                total_reward += reward
                episode_step += 1
                done = terminated or truncated
                reward_history.append(reward)

                raw_outputs[episode_step] = raw_output

                # Step 로깅
                if verbose:
                    logger.info('********************************')
                    logger.info(f'    Episode Step: {episode_step}')
                    logger.info(f'    Observation: {obs}')

                    # 3-agent specific logging
                    if use_3agent and 'perception_state' in raw_output:
                        logger.info(f'    [PERCEPTION] State: {raw_output["perception_state"]}')
                        logger.info(f'    [CONTROL] Final Action: {raw_output.get("control_action", "N/A")}')
                    # Multi-agent specific logging
                    elif use_multi_agent and 'perception_reflection' in raw_output:
                        logger.info(f'    [PERCEPTION] Analysis: {raw_output["perception_reflection"]}')
                        logger.info(f'    [CONTROL] Final Action: {raw_output["control_action"]}')
                    else:
                        # Single agent logging
                        logger.info(f'    Reflection: {raw_output.get("reflection", "N/A")}')
                        logger.info(f'    Action: {raw_output.get("action", "N/A")}')
                        logger.info(f'    Reward: {reward}')
                        logger.info(f'    Total reward: {total_reward}')

        logger.info('********************************')
        logger.info(f'    Total reward: {total_reward}')
        logger.info(f'    Total steps: {episode_step}')

        if save_gif:
            imageio.mimsave(exp_save_path / f'run_{i}_seed_{run_seed}.gif',
                            imgs, fps=gif_fps)
            if show_window:
                cv2.destroyAllWindows()

        with open(exp_save_path / f'run_{i}_seed_{run_seed}_raw_outputs.json', 'w') as f:
            json.dump(raw_outputs, f, indent=4)

        total_rewards.append(total_reward)
        total_steps.append(episode_step)

    avg_reward = sum(total_rewards) / num_runs
    avg_steps = sum(total_steps) / num_runs

    # save results in a json file
    with open(exp_save_path / 'results.json', 'w') as f:
        json.dump({
            'total_rewards': total_rewards,
            'total_steps': total_steps,
            'avg_reward': avg_reward,
            'avg_steps': avg_steps
        }, f, indent=4)

    logger.info('********************************')
    logger.info(f'    Average reward: {avg_reward}')
    logger.info(f'    Average steps: {avg_steps}')