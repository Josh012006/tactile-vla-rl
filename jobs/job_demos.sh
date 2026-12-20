#!/bin/bash
# Demonstrations and checks of the robot on an L40S: the Isaac Lab env server (ONE environment) and the client script, in one job.
#   sbatch jobs/job_demos.sh collect    --task peg_insert --out demos/isaaclab/ForgePegInsert_Robotiq_scripted --num-episodes 50
#   sbatch jobs/job_demos.sh collect    --task gear_mesh  --out demos/isaaclab/ForgeGearMesh_Robotiq_scripted --num-episodes 50
#   sbatch jobs/job_demos.sh collect    --task nut_thread --out demos/isaaclab/ForgeNutThread_Robotiq_noisy --num-episodes 50 --noise-fraction 0.35 --action-noise-sigma 0.06
#   sbatch jobs/job_demos.sh collect    --task nut_thread --out reports/pilot_nut --num-episodes 3 --max-attempts 5 --seed 100 --video-dir reports/pilot_nut/videos     # a pilot: 3 to 5 seeds
#   sbatch jobs/job_demos.sh collect_whiteboard --out demos/isaaclab/Whiteboard_Robotiq_scripted --num-episodes 50     # the whiteboard task (configs/task/whiteboard_wipe.yaml, scripts/demos/collect_whiteboard_demos.py)
#   sbatch jobs/job_demos.sh replay     --demos-dir demos/isaaclab/ForgePegInsert_Robotiq_teleop --save-videos --video-first 20
#   sbatch jobs/job_demos.sh replay_whiteboard --demos-dir demos/isaaclab/Whiteboard_Robotiq_teleop --limit 10 --out-dir demos/isaaclab/Whiteboard_Robotiq_teleop/videos   # success, share erased, board picture and video, as an evaluation gives them
#   sbatch jobs/job_demos.sh robot_check --out reports/robot_check_tsf
#   sbatch jobs/job_demos.sh yaw_check   --out logs/yaw_check_nut_thread        # turns the hand as the teleop client's Q / E do and measures it (scripts/demos/yaw_check.py)
#   sbatch jobs/job_demos.sh gear_probe  --task gear_mesh --seeds 100,101,102,103,104   # GearMesh: yaw of the gears at reset, and an episode that turns the gear into the window of its teeth (scripts/demos/gear_geometry.py --probe)
#   sbatch jobs/job_demos.sh grasp_tilt  --task gear_mesh --seeds 2011,2012,100,101,102,103,104 --pins 0,12,24,99   # the tilt of the held object in the fingers at the start, without (0) and with the grasp pin; any of the three tasks (scripts/demos/grasp_tilt.py)
#   sbatch jobs/job_demos.sh gear_lowering --task gear_mesh --first-seed 1000 --count 100 [--below 15 | --trial]   # GearMesh: where the gear sits in the fingers (grasp), the lowering of a gear held too high, and whether a lowering stays (scripts/demos/gear_lowering.py)
#   sbatch jobs/job_demos.sh eval_starts --task gear_mesh --seed 42 --n-episodes 500 --envs-per-server 100       # GearMesh: how many starts of the fixed evaluation are invalid (gear held too high); plays no episode; the server runs --envs-per-server environments (scripts/demos/eval_starts.py)
#   sbatch jobs/job_demos.sh closing_trace --task gear_mesh --seed 42 --n-episodes 500 --envs-per-server 100 --holds 0,99 --out reports/closing_trace_gear_mesh   # GearMesh: what the gear does while the fingers close, with and without reset_grasp_hold; plays no episode (scripts/demos/closing_trace.py)
# The first word is the tool (scripts/demos/<tool>.py: collect = collect_waypoint_demos); everything after it goes to the tool as is, see its --help.
# The server is started with what the tool needs (single_env.py checks it): num_envs=1 for all of them, and
#   collect, replay : success_hold_steps=5, gripper_can_open=false   (the peg stays in the closed gripper; an episode ends 5 'inserted' steps in a row)
#   robot_check     : gripper_can_open=true                          (it opens and closes the gripper)
#   yaw_check       : gripper_can_open=false
# The server's port is chosen by the OS (a free one, on any node): two jobs on the same node never share one. DEMO_PORT=<n> forces a port.
# Extra server settings: DEMO_SERVER_SETS="--set robot=robotiq_2f85 --set reset_passes=3" sbatch --export=ALL jobs/job_demos.sh ...
# The task of the server: --task peg_insert|gear_mesh|nut_thread picks configs/task/<task>_forge.yaml (peg_insert when it is not given; ENV_CONFIG=<yaml> wins over it). `collect` also
# receives --task and checks it against the server; the other tools do not take it (the job removes it for them: replay, yaw_check and robot_check read the task from the server,
# but a replay needs the server of the task the demonstrations are of: its object, its reset, its prompt). The YAML's robot is robotiq_2f85_tsf, so the demos carry the taxels.
#   sbatch jobs/job_demos.sh replay --task gear_mesh --demos-dir demos/isaaclab/ForgeGearMesh_Robotiq_teleop --save-videos
# Teleoperation is not a job: see jobs/job_teleop_server.sh (the client runs on your PC).
# Output: logs/slurm/demos_<jobid>.out (the tool), logs/slurm/demos_server_<jobid>.log (Isaac Lab), and what the tool writes (demos in
# the `demos` link, videos and reports where its flags say).
#
#SBATCH --job-name=demos
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --no-requeue
#SBATCH --mail-type=ALL
#SBATCH --mail-user=josue.mongan@mila.quebec

set -u
cd "${SLURM_SUBMIT_DIR:-$HOME/projects/tactile-vla-rl}" || exit 1
mkdir -p logs/slurm reports
[ $# -ge 1 ] || { echo "usage: sbatch jobs/job_demos.sh <collect|collect_whiteboard|replay|replay_whiteboard|robot_check|yaw_check|gear_probe|grasp_tilt|gear_lowering|eval_starts|closing_trace> [tool arguments]" >&2; exit 1; }
TOOL="$1"; shift
TASK=""; ARGS=(); EXTRA=(); ENVS_PER_SERVER=100
while [ $# -gt 0 ]; do                       # --task is the job's (it picks the server's task YAML); only `collect` gets it too
    case "$1" in
        --task) [ $# -ge 2 ] || { echo "ERROR: --task needs a value (peg_insert, gear_mesh or nut_thread)" >&2; exit 1; }; TASK="$2"; shift 2 ;;
        --task=*) TASK="${1#--task=}"; shift ;;
        --envs-per-server) [ $# -ge 2 ] || { echo "ERROR: --envs-per-server needs a value" >&2; exit 1; }; ENVS_PER_SERVER="$2"; ARGS+=("$1" "$2"); shift 2 ;;      # eval_starts: the server runs as many environments as the evaluation (the tool gets it too and checks)
        --envs-per-server=*) ENVS_PER_SERVER="${1#--envs-per-server=}"; ARGS+=("$1"); shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
if [ -n "$TASK" ]; then
    export ENV_CONFIG="${ENV_CONFIG:-configs/task/${TASK}_forge.yaml}"      # read by jobs/env_server.sh
    [ -f "$ENV_CONFIG" ] || { echo "ERROR: no task YAML $ENV_CONFIG (--task is peg_insert, gear_mesh or nut_thread)" >&2; exit 1; }
    [ "$TOOL" = collect ] && ARGS+=(--task "$TASK")
fi
case "$TOOL" in
    collect)     MODULE=collect_waypoint_demos; SETS=(--set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false) ;;
    collect_whiteboard) MODULE=collect_whiteboard_demos; export ENV_CONFIG="${ENV_CONFIG:-configs/task/whiteboard_wipe.yaml}"; SETS=(--set num_envs=1 --set success_hold_steps=1 --set gripper_can_open=false) ;;
    replay_whiteboard) MODULE=replay_whiteboard_demos; export ENV_CONFIG="${ENV_CONFIG:-configs/task/whiteboard_wipe.yaml}"; SETS=(--set num_envs=1 --set success_hold_steps=1 --set gripper_can_open=false) ;;
    replay)      MODULE=replay_demos;           SETS=(--set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false) ;;
    robot_check) MODULE=robot_check;            SETS=(--set num_envs=1 --set gripper_can_open=true) ;;
    yaw_check)   MODULE=yaw_check;              SETS=(--set num_envs=1 --set gripper_can_open=false) ;;
    gear_probe)  MODULE=gear_geometry; EXTRA=(--probe); SETS=(--set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false) ;;
    grasp_tilt)  MODULE=grasp_tilt;    SETS=(--set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false) ;;
    gear_lowering) MODULE=gear_lowering; SETS=(--set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false) ;;
    closing_trace) MODULE=closing_trace; SETS=(--set num_envs="$ENVS_PER_SERVER") ;;     # same server as eval_starts; the tool sets the hold itself (debug op grasp_hold)
    eval_starts) MODULE=eval_starts;    SETS=(--set num_envs="$ENVS_PER_SERVER") ;;      # the evaluation's server: its task YAML as it is and K environments, nothing else (the starts depend on them)
    *) echo "unknown tool '$TOOL' (collect | collect_whiteboard | replay | replay_whiteboard | robot_check | yaw_check | gear_probe | grasp_tilt | gear_lowering | eval_starts | closing_trace)" >&2; exit 1 ;;
esac
PORT="${DEMO_PORT:-0}"      # 0 (the default): the OS picks a free port when the server opens its socket, so that another job on the same node (its own server, an evaluation, an RL run) can never be in the way; the port is read below from the `ready` line (as the evaluations do). DEMO_PORT=<n> forces one.
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT

SERVER_LOG="logs/slurm/demos_server_${SLURM_JOB_ID:-local}.log"
# shellcheck disable=SC2086
bash jobs/env_server.sh "${SETS[@]}" --set server_port="$PORT" ${DEMO_SERVER_SETS:-} > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "env server starting (pid $SERVER_PID, log $SERVER_LOG) ..."
for _ in $(seq 1 360); do
    grep -q "\[env_server\] ready" "$SERVER_LOG" && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: the env server died:"; tail -30 "$SERVER_LOG"; exit 1; }
    sleep 5
done
grep -q "\[env_server\] ready" "$SERVER_LOG" || { echo "ERROR: the env server did not become ready in 30 min"; tail -30 "$SERVER_LOG"; exit 1; }
READY_PORT=$(grep -oP '\[env_server\] ready.*port \K[0-9]+' "$SERVER_LOG" | tail -1)      # the port that is really open
[ -n "$READY_PORT" ] || { echo "ERROR: no port in the env server's ready line:"; grep "\[env_server\] ready" "$SERVER_LOG"; exit 1; }
PORT="$READY_PORT"
echo "env server ready on port $PORT"

source .venv/bin/activate
echo "task YAML: ${ENV_CONFIG:-configs/task/peg_insert_forge.yaml}"
python -m "scripts.demos.$MODULE" --port "$PORT" ${EXTRA[@]+"${EXTRA[@]}"} ${ARGS[@]+"${ARGS[@]}"}
