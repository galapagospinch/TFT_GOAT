#!/bin/bash
# collecte du dataset CombatNetV2 : 4 jobs en parallèle
cd /home/user/TFT_GOAT
P=.venv/bin/python
C=reports/checkpoints
jobs=(
"--mode scripted --games 500 --seed 7000000 --out runs/cnv2/rec_scripted_0.pkl"
"--mode scripted --games 500 --seed 7100000 --out runs/cnv2/rec_scripted_1.pkl"
"--mode hero --checkpoint $C/integrated_mlp_ft_set17.pt --games 400 --seed 7200000 --out runs/cnv2/rec_mlpft_hero.pkl"
"--mode quad --checkpoint $C/integrated_mlp_ft_set17.pt --games 250 --seed 7300000 --out runs/cnv2/rec_mlpft_quad.pkl"
"--mode hero --checkpoint $C/selfplay_league_set17.pt --games 300 --seed 7400000 --out runs/cnv2/rec_league_hero.pkl"
"--mode quad --checkpoint $C/selfplay_league_set17.pt --games 250 --seed 7500000 --out runs/cnv2/rec_league_quad.pkl"
"--mode hero --checkpoint $C/integrated_mlp_ft_engine_long_set17.pt --games 300 --seed 7600000 --out runs/cnv2/rec_englong_hero.pkl"
"--mode quad --checkpoint $C/integrated_mlp_ft_engine_long_set17.pt --games 250 --seed 7700000 --out runs/cnv2/rec_englong_quad.pkl"
"--mode hero --checkpoint $C/integrated_attention_bc_set17.pt --games 300 --seed 7800000 --out runs/cnv2/rec_attn_hero.pkl"
"--mode quad --checkpoint $C/integrated_attention_bc_set17.pt --games 200 --seed 7900000 --out runs/cnv2/rec_attn_quad.pkl"
"--mode hero --checkpoint $C/ppo_real_v2_set17.pt --games 300 --seed 8000000 --out runs/cnv2/rec_realv2_hero.pkl"
)
printf '%s\n' "${jobs[@]}" | xargs -P 4 -I{} sh -c "$P -m scripts.combatnet_v2 record {} >> runs/cnv2/collect.log 2>&1"
echo ALLDONE >> runs/cnv2/collect.log
