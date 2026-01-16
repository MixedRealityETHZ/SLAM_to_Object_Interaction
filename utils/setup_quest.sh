#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <quest_ip>" >&2
  exit 1
fi

QUEST_IP="$1"

sudo modprobe v4l2loopback
adb tcpip 5555
adb connect "${QUEST_IP}:5555"
