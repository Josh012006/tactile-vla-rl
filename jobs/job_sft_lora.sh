#!/bin/bash
# SFT with LoRA (the model YAML's: openpi's own LoRA) of pi0.5 or pi0-FAST on the FORGE demonstrations, on an L40S (46 GB).
#   sbatch jobs/job_sft_lora.sh --experiment configs/experiment/sft/peg_insert/pi05_lora_scripted.yaml      # a main run: configs/experiment/sft/<task>/, output in runs/sft/peg_insert
#   sbatch jobs/job_sft_lora.sh --model pi0_fast                            # a probe: the demonstrations of configs/algo/sft.yaml, output in runs/sft/probing
#   sbatch jobs/job_sft_lora.sh --model pi05 --demos demos/isaaclab/ForgePegInsert_Robotiq_noisy --run-name pi05_noisy
#   sbatch jobs/job_sft_lora.sh --model pi05 --set steps=1500 --set micro_batch_size=8 --model-set vlm.lora_rank=8
#   sbatch jobs/job_sft_lora.sh --resume runs/sft/peg_insert/<run name>      # continue a run that stopped (time limit, failure): its own settings are used
# Every option goes to `python -m scripts.sft` (see its --help; --set overrides configs/algo/sft.yaml, --model-set the model YAML).
# Full fine-tuning does not fit here: jobs/job_sft_full.sh (A100 80 GB).
# Before the first run, on the login node (internet needed, the job itself runs offline):
#   uv sync --group vla && source .venv/bin/activate && python -m scripts.fetch_models
#   python -m scripts.sft --model <model> --dry-run                         # reads the demonstrations, loads no model
#   wandb login                                                             # once; the job logs to wandb (--set wandb_mode=offline | disabled to change)
# Output: <output_root>/<run name>/, runs/sft/peg_insert/ for an experiment, runs/sft/probing/ otherwise (metrics.jsonl, wandb_id.txt, checkpoints/<step>/, resume/), logs/slurm/sft_lora_<jobid>.out, logs/slurm/gpu_<jobid>.csv (the card's utilisation every 30 s). A checkpoint holds every parameter (openpi's layout): about 7.7 GB with pi0.5 LoRA (computed from the parameter counts, not measured), 21 of them about 160 GB per run
# Time: 4001 steps are about 10 h on an L40S (8.7 s per step, measured) and 7 h on an A100 (6.0 s; `sbatch --gres=gpu:a100l:1 jobs/job_sft_lora.sh ...`), hence 14 h. Time limit: 5 minutes before it, Slurm sends a SIGTERM; the run writes its resume snapshot (4.5 GiB with LoRA) and stops cleanly.
#
#SBATCH --job-name=sft_lora
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --mail-type=ALL
#SBATCH --mail-user=josue.mongan@mila.quebec

# Preemption and requeue. On the `long` and `main` partitions Slurm may take the GPU back for a job of a higher tier (state PREEMPTED: SIGTERM, then a grace time). The job is requeueable:
# the SFT stops on the SIGTERM (resume snapshot written, "stopped at step N"), the job goes back to the queue WITH THE SAME JOB ID (so the evaluations that wait for it with
# --dependency=afterok:<id> keep waiting), and the script starts again: SLURM_RESTART_COUNT > 0. It then CONTINUES the run from its snapshot (`--resume <run>`, the run named by the `run:` line of
# this job's own log, which is why the log is appended to and not truncated), it does not start again. Without a `run:` line in the log nothing had started: the command is run as it was given.
# A stop on the SIGTERM that comes 5 minutes before the time limit is handled the same way (requeue, then continue). A stop never ends as a success: the job exits 75 (the evaluations wait for a
# COMPLETED job), after asking for the requeue. At most SFT_MAX_RESTARTS (default 20) restarts. scancel is not undone (a job that is being cancelled cannot be requeued).
set -u
[ $# -eq 0 ] && { echo "usage: sbatch jobs/job_sft_lora.sh --experiment configs/experiment/sft/<task>/<name>.yaml | --model <pi05 | pi0_fast> | --resume <run> [scripts.sft options]" >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR:-$HOME/projects/tactile-vla-rl}" || exit 1
mkdir -p logs/slurm runs/sft/peg_insert runs/sft/probing
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

source .venv/bin/activate
OUT="logs/slurm/${SLURM_JOB_NAME:-sft_lora}_${SLURM_JOB_ID:-local}.out"      # this job's log (the --output above), appended to when the job is requeued
RESTARTS="${SLURM_RESTART_COUNT:-0}"
last_run() { sed -n 's/^run: \([^ ]*\).*/\1/p' "$OUT" 2>/dev/null | tail -1; }       # the run folder printed by scripts.sft
ARGS=("$@")
if [ "$RESTARTS" -gt 0 ]; then
  RUN="$(last_run)"
  if [ -z "$RUN" ]; then
    echo "restart $RESTARTS: the previous attempt had not started a run: the command is run as given"
  elif [ -f "$RUN/resume/meta.json" ] || [ -f "$RUN/resume.new/meta.json" ] || [ -f "$RUN/resume.old/meta.json" ]; then
    ARGS=(--resume "$RUN")
    echo "restart $RESTARTS: continuing $RUN from its resume snapshot"
  else
    echo "restart $RESTARTS: $RUN has no complete resume snapshot (stopped before the first one): nothing is started, continue it by hand or start it again under another name" >&2
    exit 1
  fi
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false      # allocate what is used (the default preallocates 75 % of the GPU and hides the real size)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9      # XLA's allocator stops at 75 % of the card by default (a failure 'RESOURCE_EXHAUSTED' with 15 of 46 GB in use): 0.9, as openpi recommends
export WANDB__SERVICE_WAIT=300                  # wandb's helper process can be slow to start on a loaded node
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # everything was fetched by scripts.fetch_models: a missing file fails instead of downloading
# What the card does during the run: utilisation and memory every 30 s in logs/slurm/gpu_<jobid>.csv (the cluster's mails about under-used resources come from the same counters).
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 >> "logs/slurm/gpu_${SLURM_JOB_ID:-local}.csv" 2>/dev/null &
smi=$!
# Run in the background and forward the SIGTERM Slurm sends 5 minutes before the time limit (--signal=B:TERM@300): the SFT then writes a resume
# snapshot after its current step and exits 0 ("stopped at step N ... continue with ..."); the end of the script then asks for the requeue. `wait` returns early on a trapped signal: wait again.
python -m scripts.sft "${ARGS[@]}" &
child=$!
trap 'kill -TERM $child 2>/dev/null' TERM
wait $child; status=$?
while kill -0 $child 2>/dev/null; do wait $child; status=$?; done
trap - TERM
kill $smi 2>/dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/GPU memory still in use at the end: /'
# A run stopped by a SIGTERM (summary.json: "stopped": true) is not finished: ask for the requeue (the next start continues it) and do not end as a success.
if [ $status -eq 0 ]; then
  RUN="$(last_run)"
  if [ -n "$RUN" ] && grep -q '"stopped": *true' "$RUN/summary.json" 2>/dev/null; then
    echo "stopped on a SIGTERM at $(date): asking for the requeue of job $SLURM_JOB_ID (restart $((RESTARTS + 1))), $RUN will be continued"
    if [ "$RESTARTS" -ge "${SFT_MAX_RESTARTS:-20}" ] || ! scontrol requeue "$SLURM_JOB_ID"; then
      echo "NOT requeued (restart limit, or the job is being cancelled): continue with: sbatch jobs/job_sft_lora.sh --resume $RUN" >&2
    fi
    exit 75
  fi
fi
exit $status
