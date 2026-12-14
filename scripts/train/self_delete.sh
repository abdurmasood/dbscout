#!/usr/bin/env bash
# Deletes this RunPod pod once its deadline passes, so a forgotten or stuck run can
# never keep billing. It uses the pod-scoped RUNPOD_API_KEY that RunPod injects into
# every pod: the owner's own key never has to be copied to the pod.
#
# Start it first thing on the pod, detached so it outlives the SSH session:
#   nohup setsid scripts/train/self_delete.sh 7 > /root/self_delete.log 2>&1 < /dev/null &
#
# The deadline is kept in $TIMER_DEADLINE_FILE (seconds since the epoch) and reread
# every minute. To give the run another hour:
#   echo $(( $(cat /root/self_delete.deadline) + 3600 )) > /root/self_delete.deadline
set -uo pipefail

hours="${1:?usage: self_delete.sh HOURS}"
deadline_file="${TIMER_DEADLINE_FILE:-/root/self_delete.deadline}"

# SSH sessions may not inherit the container's environment; RunPod's start script
# saves it here.
if [[ -z "${RUNPOD_API_KEY:-}" && -r /etc/rp_environment ]]; then
    # shellcheck disable=SC1091
    source /etc/rp_environment
fi
: "${RUNPOD_POD_ID:?RUNPOD_POD_ID is not set; is this a RunPod pod?}"
: "${RUNPOD_API_KEY:?RUNPOD_API_KEY is not set; is this a RunPod pod?}"

echo $(( $(date +%s) + hours * 3600 )) > "$deadline_file"
echo "$(date -u +%FT%TZ) pod $RUNPOD_POD_ID will be deleted at $(date -u -d "@$(cat "$deadline_file")" +%FT%TZ)"

while (( $(date +%s) < $(cat "$deadline_file") )); do
    sleep 60
done

echo "$(date -u +%FT%TZ) deadline reached; deleting pod $RUNPOD_POD_ID"
for attempt in $(seq 1 10); do
    # The key goes to curl on stdin, never on its command line, so ps cannot show it.
    status=$(curl -sS -o /dev/null -w '%{http_code}' -X DELETE \
        "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" -K - \
        <<< "header = \"Authorization: Bearer $RUNPOD_API_KEY\"")
    echo "$(date -u +%FT%TZ) attempt $attempt: REST DELETE returned HTTP $status"
    [[ "$status" == 204 ]] && exit 0
    # Fallback: runpodctl ships in RunPod's images and reads RUNPOD_API_KEY itself.
    # v2 spells it `pod delete`, v1 `remove pod`.
    if command -v runpodctl > /dev/null \
        && { runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID"; }; then
        exit 0
    fi
    sleep 60
done
echo "$(date -u +%FT%TZ) could not delete the pod; delete it from the console" >&2
exit 1
