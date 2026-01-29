#!/bin/bash

echo "Starting batch experiments with uv..."

# 로그 디렉토리 생성
mkdir -p logs

# 백그라운드에서 실행
uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 1 > logs/exp_seed1.log 2>&1 &
uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 2 > logs/exp_seed2.log 2>&1 &
uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 3 > logs/exp_seed3.log 2>&1 &
# uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 4 > logs/exp_seed4.log 2>&1 &
# uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 5 > logs/exp_seed5.log 2>&1 &
# uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 6 > logs/exp_seed6.log 2>&1 &
# uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 7 > logs/exp_seed7.log 2>&1 &
# uv run --active main.py --config ./configs/lunar_lander_geminipro3_vlm_obs_img.yaml --seed 8 > logs/exp_seed8.log 2>&1 &

echo ""
echo "All experiments started in background!"
echo "Check logs folder for outputs"
echo ""
echo "To monitor progress:"
echo "  tail -f logs/exp_seed1.log"
echo ""
echo "To check running processes:"
echo "  pgrep -af main.py"
