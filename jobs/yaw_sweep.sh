#!/bin/bash
# The yaw check in five settings per task, in an INTERACTIVE session (salloc), not a job: the Isaac Lab env server of each task is started here, scripts/demos/yaw_check.py runs against it
# in each setting, and a table compares them.
#   salloc --gres=gpu:l40s:1 --cpus-per-task=8 --mem=48G --time=01:30:00        # then, on the node it gives:
#   cd ~/projects/tactile-vla-rl && bash jobs/yaw_sweep.sh                        # both tasks, about 15 minutes
#   TASKS="gear_mesh" bash jobs/yaw_sweep.sh                                      # one task
# Settings (label: clip, position held or not, yaw rate per step):
#   joint_3deg       per-joint clip, the arithmetic before the change: what the first videos showed (the reference)
#   scale_3deg       the whole move scaled (the client's now)
#   scale_hold_3deg  scaled, and the IK also asked for the fingertip's position at the reset
#   joint_hold_3deg  per-joint clip, position held
#   scale_1.5deg     scaled, half the rate (what the simulator follows: ~1.4 degrees per step)
# Output: logs/yaw_sweep/<task>/<label>/ (yaw_check.json, yaw_check.mp4, yaw_*.png), logs/yaw_sweep/<task>/<label>.out, logs/yaw_sweep/server_<task>.log and the table in logs/yaw_sweep/summary.txt
# (the file to send back: it has every number).
set -u
cd "${SLURM_SUBMIT_DIR:-$HOME/projects/tactile-vla-rl}" || exit 1
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: run this inside the salloc session (no SLURM_JOB_ID here: this would run on the login node)" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
OUT=logs/yaw_sweep
PORT="${DEMO_PORT:-8102}"
mkdir -p "$OUT"
SETTINGS=("joint_3deg:joint:0:3" "scale_3deg:scale:0:3" "scale_hold_3deg:scale:1:3" "joint_hold_3deg:joint:1:3" "scale_1.5deg:scale:0:1.5")

SERVER_PID=""
stop_server() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""; }
trap stop_server EXIT

for TASK in ${TASKS:-gear_mesh nut_thread}; do
    mkdir -p "$OUT/$TASK"
    LOG="$OUT/server_$TASK.log"
    echo "== $TASK: env server starting (log $LOG)"
    ENV_CONFIG="configs/task/${TASK}_forge.yaml" bash jobs/env_server.sh --set num_envs=1 --set gripper_can_open=false --set server_port="$PORT" > "$LOG" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 360); do
        grep -q "\[env_server\] ready" "$LOG" && break
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: the env server died:"; tail -30 "$LOG"; exit 1; }
        sleep 5
    done
    grep -q "\[env_server\] ready" "$LOG" || { echo "ERROR: the env server was not ready in 30 min"; tail -30 "$LOG"; exit 1; }
    for S in "${SETTINGS[@]}"; do
        IFS=: read -r LABEL CLIP HOLD RATE <<< "$S"
        echo "-- $TASK $LABEL"
        ARGS=(--port "$PORT" --out "$OUT/$TASK/$LABEL" --clip "$CLIP" --rate-deg "$RATE")
        [ "$HOLD" = 1 ] && ARGS+=(--hold-position)
        (source .venv/bin/activate && python -m scripts.demos.yaw_check "${ARGS[@]}") > "$OUT/$TASK/$LABEL.out" 2>&1 || echo "   FAILED, see $OUT/$TASK/$LABEL.out"
        tail -4 "$OUT/$TASK/$LABEL.out" | head -3
    done
    stop_server
done

(source .venv/bin/activate && python - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for f in sorted(root.glob("*/*/yaw_check.json")):
    s = json.loads(f.read_text())
    rows.append((f.parent.parent.name, f.parent.name, s))
head = f"{'task':11s} {'setting':16s} {'top cmd':>7s} {'top yaw':>7s} {'peak hand mm':>12s} {'peak obj mm':>11s} {'peak tilt':>9s} {'end yaw':>7s} {'end hand mm':>11s} {'clip steps':>10s}"
lines = [head, "-" * len(head)]
for task, label, s in rows:
    t, p, e = s["top"], s["peak"], s["end"]
    lines.append(f"{task:11s} {label:16s} {t['yaw_cmd']:7.1f} {t['yaw']:7.1f} {p['hand_mm']:12.1f} {p['object_mm']:11.1f} {p['tilt']:9.1f} {e['yaw']:7.1f} {e['hand_mm']:11.1f} {s['clipped_steps']:5d}/{len(s['steps'])}")
text = "\n".join(lines)
print("\n" + text)
(root / "summary.txt").write_text(text + "\n")
EOF
)
echo "table: $OUT/summary.txt   videos: $OUT/<task>/<setting>/yaw_check.mp4"
