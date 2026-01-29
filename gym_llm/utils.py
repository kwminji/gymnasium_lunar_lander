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
    # Multi-agent and 3-agent modes always use VLM for perception agent
    use_vlm = config.get('agent', {}).get('backend', '') == 'openrouter_vlm' or use_multi_agent or use_3agent or use_3agent_replan

    for i in range(num_runs):
        obs, _ = env.reset(seed=seed)
        agent.reset(seed=seed)

        seed += 1

        done = False
        total_reward = 0
        num_steps = 0
        reward = 0  # Initialize reward for first step

        imgs = []
        raw_outputs = {}

        while not done:
            # For VLM, we need to get the frame before calling get_action
            if use_vlm or save_gif:
                frame = env.render()
            else:
                frame = None

            # Pass the frame and reward to get_action
            # For first step (num_steps == 0), reward is 0 (initial value)
            if use_vlm:
                raw_output, action = agent.get_action(obs, reward=reward if num_steps > 0 else None, image_array=frame)
            else:
                raw_output, action = agent.get_action(obs, reward=reward if num_steps > 0 else None)

            obs, reward, terminated, truncated, _ = env.step(action)

            if save_gif:
                imgs.append(frame)

                frame_filename = rendering_path / f'run_{i}_seed_{seed-1}_step_{num_steps}.png'
                cv2.imwrite(str(frame_filename), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                if show_window:
                    cv2.imshow('LunarLander', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(1) 

            total_reward += reward
            num_steps += 1
            done = terminated or truncated

            logger.info('********************************')
            logger.info(f'    Observation: {obs}')

            # 3-agent replanning specific logging
            if use_3agent_replan and 'replanned' in raw_output:
                logger.info(f'    [REPLAN] Replanned this step: {raw_output.get("replanned", False)}')
                logger.info(f'    [REPLAN] Plan index: {raw_output.get("plan_index", "N/A")}/{len(raw_output.get("planned_actions", []))}')
                logger.info(f'    [REPLAN] Current plan: {raw_output.get("planned_actions", [])}')
                logger.info(f'    [PLANNING] Trajectory Analysis: {raw_output.get("planning_trajectory_analysis", "N/A")[:100]}')
                logger.info(f'    [PLANNING] Strategy: {raw_output.get("planning_strategy", "N/A")[:100]}')
                logger.info(f'    [CONTROL] Reflection: {raw_output.get("control_reflection", "N/A")}')
                logger.info(f'    [CONTROL] Final Action: {raw_output.get("control_action", "N/A")}')
            # 3-agent specific logging
            elif use_3agent and 'perception_state' in raw_output:
                logger.info(f'    [PERCEPTION] State: {raw_output["perception_state"]}')

                situation = raw_output.get("planning_situation_analysis", "N/A")
                logger.info(f'    [PLANNING] Situation Analysis: {situation if situation else "N/A"}')

                # Log each identified issue
                identified_issues = raw_output.get("planning_identified_issues", [])
                if identified_issues:
                    logger.info(f'    [PLANNING] Identified Issues ({len(identified_issues)} total):')
                    for idx, issue in enumerate(identified_issues, 1):
                        logger.info(f'        Issue {idx}: {issue.get("issue", "N/A")}')
                        logger.info(f'          → Solution: {issue.get("recommended_solution", "N/A")}')
                        logger.info(f'          → Priority Level: {issue.get("priority_level", "?")}')
                        logger.info(f'          → Action Type: {issue.get("action_type", "N/A")}')
                else:
                    logger.info(f'    [PLANNING] Identified Issues: None (may indicate planning error)')

                highest_priority = raw_output.get("planning_highest_priority_issue", "N/A")
                logger.info(f'    [PLANNING] Highest Priority Issue: {highest_priority if highest_priority else "N/A"}')

                priority_reasoning = raw_output.get("planning_priority_reasoning", "N/A")
                logger.info(f'    [PLANNING] Priority Reasoning: {priority_reasoning if priority_reasoning else "N/A"}')

                strategy = raw_output.get("planning_comprehensive_strategy", "N/A")
                logger.info(f'    [PLANNING] Comprehensive Strategy: {strategy if strategy else "N/A"}')

                immediate_action = raw_output.get("planning_immediate_action_type", "N/A")
                logger.info(f'    [PLANNING] Immediate Action: {immediate_action if immediate_action else "N/A"}')

                next_actions = raw_output.get("planning_next_planned_actions", [])
                if next_actions:
                    logger.info(f'    [PLANNING] Next Planned Actions: {", ".join(next_actions)}')
                else:
                    logger.info(f'    [PLANNING] Next Planned Actions: None')

                control_reflection = raw_output.get("control_reflection", "N/A")
                logger.info(f'    [CONTROL] Execution: {control_reflection if control_reflection else "N/A"}')

                control_action = raw_output.get("control_action", "N/A")
                logger.info(f'    [CONTROL] Final Action: {control_action if control_action != "" else "N/A"}')
            # Multi-agent specific logging
            elif use_multi_agent and 'perception_reflection' in raw_output:
                logger.info(f'    [PERCEPTION] Analysis: {raw_output["perception_reflection"]}')
                logger.info(f'    [PERCEPTION] Recommended Action: {raw_output["perception_action"]}')
                logger.info(f'    [CONTROL] Decision: {raw_output["control_reflection"]}')
                logger.info(f'    [CONTROL] Final Action: {raw_output["control_action"]}')
            else:
                logger.info(f'    Reflection: {raw_output["reflection"]}')

            logger.info(f'    Action: {raw_output["action"]} -> {agent.action_schema.get(int(raw_output["action"]), "Unknown action")}')
            logger.info(f'    Reward: {reward} -> Total reward: {total_reward}')
            logger.info(f'    Num steps: {num_steps}')
            logger.info(f'    Terminated: {terminated}')
            logger.info(f'    Truncated: {truncated}')

            raw_outputs[num_steps] = raw_output

        logger.info('********************************')
        logger.info(f'    Total reward: {total_reward}')
        logger.info(f'    Num steps: {num_steps}')

        if save_gif:
            imageio.mimsave(exp_save_path / f'run_{i}_seed_{seed-1}.gif',
                            imgs, fps=gif_fps)
            if show_window:
                cv2.destroyAllWindows()  # Close window after each run

        with open(exp_save_path / f'run_{i}_seed_{seed-1}_raw_outputs.json', 'w') as f:
            json.dump(raw_outputs, f, indent=4)

        total_rewards.append(total_reward)
        total_steps.append(num_steps)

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