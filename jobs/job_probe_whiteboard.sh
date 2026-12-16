#!/bin/bash
# Smoke test of the whiteboard task (scripts/probe_whiteboard.py explains the stages and the output):
#   sbatch jobs/job_probe_whiteboard.sh                       # 2 environments, all stages
#   sbatch jobs/job_probe_whiteboard.sh --stage geometry --tag first
# Every option goes to `python -m scripts.probe_whiteboard`. Output: logs/slurm/probe_whiteboard_<jobid>.out and reports/probe_whiteboard/<tag>/. No mail.
#
#SBATCH --job-name=probe_whiteboard
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x_%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$HOME/projects/tactile-vla-rl}" || exit 1
mkdir -p logs/slurm reports/probe_whiteboard
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
source .venv-isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
export CUBLAS_WORKSPACE_CONFIG=:4096:8      # reproducible resets (src/envs/isaaclab/server.py explains)
python -m scripts.probe_whiteboard "$@"
