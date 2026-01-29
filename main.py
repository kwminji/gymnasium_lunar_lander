from pathlib import Path
import argparse
import environments  # to register the environments

from gym_llm import parse_config, run_experiment

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run RL experiment')
    parser.add_argument('--config', type=str, default='./configs/lunar_lander_geminipro3_vlm_obs_img.yaml',
                        help='Path to config file')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Config 파일 파싱
    config = parse_config(path=Path(args.config))
    
    # seed가 주어진 경우 override
    if args.seed is not None:
        config['seed'] = args.seed
    
    # 실험 실행
    run_experiment(config=config)