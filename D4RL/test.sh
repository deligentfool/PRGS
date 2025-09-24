CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env hopper_medium_replay
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env hopper_medium_expert
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env hopper_medium
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env walker2d_medium_replay
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env walker2d_medium_expert
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env walker2d_medium
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env halfcheetah_medium_replay
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env halfcheetah_medium_expert
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env halfcheetah_medium

CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env antmaze_large_diverse
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env antmaze_medium_diverse
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env antmaze_medium
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env antmaze_umaze_diverse
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env antmaze_umaze

CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env door_cloned
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env door_human
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env hammer_cloned
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env hammer_human
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env pen_cloned
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env pen_human
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env relocate_cloned
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env relocate_human

CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env kitchen_complete
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env kitchen_partial

CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env maze2d_large
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env maze2d_medium
CUDA_VISIBLE_DEVICES=0 python3 main.py --algo dt_prgs --env maze2d_umaze