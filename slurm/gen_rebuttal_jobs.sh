#!/bin/bash
# Generates the slurm scripts for the ICASSP rebuttal experiments.
#   A. stock (gate-free) ECCT baselines via the original Main.py   (6 jobs)
#   B. non-recurrent EfficientMPT-style EEC decoder (6 untied pair-blocks,
#      T=1, no merge)                                              (3 jobs)
#   C. ablations of the proposed R-EEC on Polar(64,32):
#      plain weight tying (no re-injection), ungated re-injection,
#      no deep supervision                                          (3 jobs)
#   D. one evaluation job that runs X_Eval.py over every trained run
# Edit the variables below for your cluster (defaults: an A100 cluster).
WORKDIR=$(pwd)                     # run from the repository root
ACCOUNT=def-yourpi                  # your Slurm account
GRES="--gres=gpu:a100:1"          # H100 example: --gres=gpu:h100:1
ENVACT="source ~/ENV_recct/bin/activate"   # your virtualenv
MAIL=you@example.com

mkdir -p "$WORKDIR/slurm_rebuttal"
hdr() {  # $1=jobname $2=walltime
cat <<H
#!/bin/bash
#SBATCH --account=$ACCOUNT
#SBATCH $GRES
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=$2
#SBATCH --job-name=$1
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=$MAIL
#SBATCH --mail-type=END,FAIL

module load python/3.11
$ENVACT
cd $WORKDIR
H
}

codes=( "POLAR|64|32" "BCH|63|51" "POLAR|128|64" )

# ---- A. stock ECCT baselines (original Main.py, no gates, no s*) ----
for cd in "${codes[@]}"; do
  ct="${cd%%|*}"; rest="${cd#*|}"; n="${rest%%|*}"; k="${rest#*|}"
  for N in 2 6; do
    f="$WORKDIR/slurm_rebuttal/run_stockECCT_${ct}${n}_N${N}.sh"
    hdr "stockECCT_${ct}${n}_N${N}" 20:00:00 > "$f"
    cat >> "$f" <<EOF
python -u Main.py --gpus=0 --workers=0 \\
    --code_type=${ct} --code_n=${n} --code_k=${k} \\
    --N_dec=${N} --d_model=32 --h=8 --epochs=1000
EOF
  done
done

# ---- B. non-recurrent EEC (EfficientMPT-style): 6 untied pair-blocks, T=1 ----
for cd in "${codes[@]}"; do
  ct="${cd%%|*}"; rest="${cd#*|}"; n="${rest%%|*}"; k="${rest#*|}"
  f="$WORKDIR/slurm_rebuttal/run_EECnonrec_${ct}${n}_N6T1.sh"
  hdr "EECnonrec_${ct}${n}_N6T1" 20:00:00 > "$f"
  cat >> "$f" <<EOF
python -u X_Main.py --gpus=0 --workers=0 \\
    --code_type=${ct} --code_n=${n} --code_k=${k} \\
    --block_type=eec --N_dec=6 --T_iters=1 --merge_mode=none \\
    --d_model=32 --h=8 --feedback_mode=none --early_exit --epochs=1000
EOF
done

# ---- C. ablations of R-EEC N=1,T=6 on Polar(64,32) ----
abl=(
  "abl_noreinject|--merge_mode=none"
  "abl_ungated|--merge_mode=ungated"
  "abl_nodeepsup|--no_deep_sup"
)
for a in "${abl[@]}"; do
  tag="${a%%|*}"; extra="${a#*|}"
  f="$WORKDIR/slurm_rebuttal/run_${tag}_POLAR64.sh"
  hdr "${tag}_POLAR64" 20:00:00 > "$f"
  cat >> "$f" <<EOF
python -u X_Main.py --gpus=0 --workers=0 \\
    --code_type=POLAR --code_n=64 --code_k=32 \\
    --block_type=eec --N_dec=1 --T_iters=6 ${extra} \\
    --d_model=32 --h=8 --feedback_mode=none --early_exit --epochs=1000
EOF
done

# ---- D. paired evaluation over every run directory (run AFTER A-C finish) ----
f="$WORKDIR/slurm_rebuttal/run_eval_all.sh"
hdr "eval_all" 06:00:00 > "$f"
cat >> "$f" <<'EOF'
# X_Eval on every Results_RECCT run (parses code type/n/k from the dir name).
# Runs whose eval_paired.json already holds timing rows are skipped, so the job
# can be resubmitted after new training runs finish and only does the new ones.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for d in Results_RECCT/*/; do
  name=$(basename "$d")
  [ -f "$d/best_model" ] || continue
  if [ -f "$d/eval_paired.json" ] && ! grep -q '"timing": \[\]' "$d/eval_paired.json"; then
    echo "--- skip (done) $name"; continue
  fi
  ct=${name%%__*}
  nk=$(echo "$name" | sed -E 's/.*Code_n_([0-9]+)_k_([0-9]+).*/\1 \2/')
  n=${nk% *}; k=${nk#* }
  echo "=== $name ($ct $n $k)"
  python -u X_Eval.py --run "$d" --code_type "$ct" --code_n "$n" --code_k "$k" \
      --gpus 0 --ebno 4 5 6 --min_fer 100 --min_words 100000 \
      --time_batch_sizes 256 1024 8192 32768 --time_repeats 20 --out "$d/eval_paired.json"
done
python tools/aggregate_eval.py --results_dir Results_RECCT --stock_dir Results_ECCT --out figs_rebuttal
EOF

echo "wrote $(ls $WORKDIR/slurm_rebuttal/*.sh | wc -l) scripts in $WORKDIR/slurm_rebuttal/"
