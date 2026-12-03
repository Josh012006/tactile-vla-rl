#!/bin/bash
# Reads the GearMesh gear geometry (tooth count, pitch, shaft positions, yaw window) from Isaac Lab's Factory USD files.
#   sbatch jobs/job_gear_geometry.sh
# Output: logs/slurm/gear_geometry_<jobid>.out  (a few seconds of work; most of the time is Kit starting)
#
#SBATCH --job-name=gear_geometry
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --no-requeue

set -u
cd "${SLURM_SUBMIT_DIR:-$HOME/projects/tactile-vla-rl}" || exit 1
mkdir -p logs/slurm
source .venv-isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
python -m scripts.demos.gear_geometry
