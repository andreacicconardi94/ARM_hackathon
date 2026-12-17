#!/bin/bash
# run_all.sh - every command behind the results in the summary, in order.
# Edit the three paths below, then run step by step (each block can be run on its own).
# Times are for a 2-core CPU without GPU; with a GPU the VAE steps are much faster.
set -e
S="$(cd "$(dirname "$0")/.." && pwd)/scripts"     # this repository's scripts
RAW="/path/to/Sb2Se3 - CAMB - Cryst_Ten"           # real data: 1a_aligned.hspy, 1b_com_aligned.hspy, 1c_full_FOV.hspy
SIM="/path/to/Simulated Data"                      # simulated .hspy files (see README, "Data")
W="/path/to/work"                                  # where every output goes
mkdir -p "$W" && cd "$W"
# preprocess.py takes --max-seconds N: on machines that kill long jobs, repeat the same command until it says "done"

# ---------------------------------------------------------------- 1. preprocessing of the real data
# log version (clustering) and linear version (mixing fractions); beam centred at the same pixel
python "$S/preprocess.py" "$RAW/1a_aligned.hspy"     --out "Data 1a"
python "$S/preprocess.py" "$RAW/1b_com_aligned.hspy" --out "Data 1b" --center-to 128,128
python "$S/preprocess.py" "$RAW/1c_full_FOV.hspy"    --out "Data 1c" --center-to 128,128
for a in "1a 1a_aligned" "1b 1b_com_aligned" "1c 1c_full_FOV"; do set -- $a
  python "$S/preprocess.py" "$RAW/$2.hspy" --out "Data $1 lin" --transform none --center-to 128,128
done

# ---------------------------------------------------------------- 2. VAE on the real data (~20 min joint, ~7 min per fold)
C="--latent 8 --epochs 12 --warmup 4 --k 12 --seed 0"
python "$S/vae.py" --data "Data 1a" "Data 1b" "Data 1c" --out vae_abc $C
python "$S/vae.py" --data "Data 1a" "Data 1b" "Data 1c" --train-on "Data 1b,Data 1c" --subsample 0.5 --out vae_loo_a $C
python "$S/vae.py" --data "Data 1a" "Data 1b" "Data 1c" --train-on "Data 1a,Data 1c" --subsample 0.5 --out vae_loo_b $C
python "$S/vae.py" --data "Data 1a" "Data 1b" "Data 1c" --train-on "Data 1a,Data 1b" --subsample 0.5 --out vae_loo_c $C
python "$S/compare_runs.py" --joint vae_abc --folds "Data 1a=vae_loo_a" "Data 1b=vae_loo_b" "Data 1c=vae_loo_c" --out compare_abc
# each real area segmented by the fold model that never saw it, with its own GMM
python "$S/vae.py" --data "Data 1a" --model vae_loo_a/model.pt --gmm per-area --k 6 --out real_heldout_1a
python "$S/vae.py" --data "Data 1b" --model vae_loo_b/model.pt --gmm per-area --k 7 --out real_heldout_1b
python "$S/vae.py" --data "Data 1c" --model vae_loo_c/model.pt --gmm per-area --k 7 --out real_heldout_1c

# ---------------------------------------------------------------- 3. semi-synthetic data (Generation_fixed.py): preprocessing + truth
# from 1a templates: sets 00, 01, 03 in "$SIM"; from 1b / 1c templates: 00..05 in "$SIM/1b", "$SIM/1c"
for n in 00 01 03; do f=$(ls "$SIM"/sb2se3_${n}_*.hspy)
  python "$S/preprocess.py" "$f" --out synth$n --drop-rows none && python "$S/export_ground_truth.py" "$f" synth$n
done
for t in 1b 1c; do for n in 00 01 02 03 04 05; do f=$(ls "$SIM/$t"/sb2se3_${n}_*.hspy)
  python "$S/preprocess.py" "$f" --out sim${t}_$n --drop-rows none --center-to 128,128 && python "$S/export_ground_truth.py" "$f" sim${t}_$n
done; done

# ---------------------------------------------------------------- 4. generalisation to unseen samples (simulated from 1b / 1c)
for t in 1b 1c; do f=$([ $t = 1b ] && echo vae_loo_b || echo vae_loo_c); D=$(echo sim${t}_0{0..5})
  python "$S/vae.py" --data $D --model $f/model.pt --gmm pretrained --k 12 --out gen_${t}_fold_global
  python "$S/vae.py" --data $D --model $f/model.pt --gmm per-area  --k 12 --out gen_${t}_fold_perarea
  python "$S/vae.py" --data $D --model vae_abc/model.pt --gmm per-area --k 12 --out gen_${t}_joint_perarea
  python "$S/vae.py" --data sim${t}_00 --out own_sim${t}_00 --latent 8 --epochs 30 --warmup 10 --k 12 --seed 0
  python "$S/generalisation.py" --method "fold model, global GMM=gen_${t}_fold_global" \
      --method "fold encoder, per-area GMM=gen_${t}_fold_perarea" --method "joint encoder, per-area GMM=gen_${t}_joint_perarea" \
      --method "own VAE (trained on the set)=own_sim${t}_00@sim${t}_00" --sets $D --oracle-k --out gen_$t
done

# ---------------------------------------------------------------- 5. calibrated P(label correct)
for n in 00 01 03; do python "$S/vae.py" --data synth$n --out vae_s$n --latent 8 --epochs 30 --warmup 10 --k 12 --seed 0; done
python "$S/calibrate.py" --fit vae_s00:synth00/ground_truth.npz vae_s01:synth01/ground_truth.npz \
    --test vae_s03:synth03/ground_truth.npz --apply "vae_abc/Data 1a" "vae_abc/Data 1b" "vae_abc/Data 1c" --out calib

# ---------------------------------------------------------------- 6. mixing fractions, validated on the 'synth' benchmark (02_v4)
mkdir -p prep_synth
for f in "$SIM"/synth/*.hspy; do n=$(basename "$f" .hspy)
  python "$S/preprocess.py" "$f" --out prep_synth/${n}_lin --drop-rows none --transform none && python "$S/export_ground_truth.py" "$f" prep_synth/${n}_lin
  python "$S/preprocess.py" "$f" --out prep_synth/${n}_log --drop-rows none && python "$S/export_ground_truth.py" "$f" prep_synth/${n}_log
done
TRL=$(echo prep_synth/seed_10{1..7}_train_lin); TRG=$(echo prep_synth/seed_10{1..7}_train_log)
python "$S/vae.py" --data $TRL --out nmfvae_train --decoder nmf --n-basis 3 --nmf-init auto --background "" \
    --latent 8 --epochs 30 --warmup 10 --k 3 --seed 0
python "$S/vae.py" --data $TRG --out convvae_train --latent 8 --epochs 20 --warmup 6 --k 3 --seed 0
EV="seed_108_test seed_109_test seed_108_validation seed_109_validation seed_108_map seed_109_map seed_108_junction seed_108_inclined seed_108_layered seed_108_sharp seed_108_pair_dense"
EL=""; EG=""; for e in $EV; do EL="$EL prep_synth/${e}_lin"; EG="$EG prep_synth/${e}_log"; done
python "$S/vae.py" --data $EL --model nmfvae_train/model.pt --gmm per-area --k 3 --n-samples 30 --out nmfvae_eval
python "$S/vae.py" --data $EG --model convvae_train/model.pt --gmm per-area --k 3 --out convvae_eval
python "$S/nmf_mixing.py" --train $TRL --eval $EL --nmfvae-train nmfvae_train --nmfvae-eval nmfvae_eval \
    --vae-eval convvae_eval --map-sets seed_108_map_lin seed_108_test_lin --out mixing_synth

# ---------------------------------------------------------------- 7. mixing fractions on the real data
for a in "1a 6" "1b 7" "1c 7"; do set -- $a
  python "$S/vae.py" --data "Data $1 lin" --out nmfvae_lin$1 --decoder nmf --n-basis $2 --nmf-init auto --background "" \
      --latent 8 --epochs 30 --warmup 10 --k $2 --seed 0 --n-samples 5
  python "$S/nmf_real.py" --data "Data $1 lin" --k $2 --nmfvae nmfvae_lin$1 --out nmf_real_$1
done
