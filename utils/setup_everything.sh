#!/usr/bin/env bash

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <quest_ip>" >&2
  exit 1
fi

QUEST_IP="$1"

./setup_quest.sh "$QUEST_IP"
read -p "Press Enter once the Quest is connected via USB and ADB is authorized..."

adb shell am force-stop com.RSL.teleoperation
adb shell monkey -p com.RSL.teleoperation 1


sleep 2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

rm -rf "$PROJECT_ROOT/run"
mkdir -p "$PROJECT_ROOT/run"

PID_DIR="$PROJECT_ROOT/run/term_pids"
mkdir -p "$PID_DIR"

ENV_SETUP="
cd \"$PROJECT_ROOT\"
source .venv/bin/activate
source /opt/ros/kilted/setup.bash
source quest_connector/ROS-TCP-Endpoint/install/setup.bash
"


PIDS=()

start_term() {
  local name="$1"
  shift
  local pidfile="$PID_DIR/${name}.pid"

gnome-terminal -- bash -lc "
$ENV_SETUP
echo \"\$BASHPID\" > \"$pidfile\"
echo 'Running $name...'
$@
" &
}

########################################
# Start terminals
########################################

start_term "default_server_endpoint" "ros2 run ros_tcp_endpoint default_server_endpoint"
start_term "ros_topic_bridge"        "python3 quest_connector/ros_topic_bridge.py"
start_term "scrcpy"                  "scrcpy --video-source=camera --camera-id=50 --max-fps 15 --camera-size=1280x960 --v4l2-sink=/dev/video0 --no-video-playback"

# collect shell PIDs from files (give them a moment to start)
sleep 1
for f in "$PID_DIR"/*.pid; do
  [ -e "$f" ] || continue
  pid=$(cat "$f")
  PIDS+=("$pid")
done

########################################
# Wait for user, then close shells (and thus terminals)
########################################
read -p "Everything is running. Press Enter to close all spawned terminals..."

for pid in "${PIDS[@]}"; do
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
  fi
done
