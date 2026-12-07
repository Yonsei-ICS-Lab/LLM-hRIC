#!/usr/bin/env bash
# Container start: derive the gNB configuration for this container's 5GC-facing address and
# clear runtime state that a previous container left in the shared /tmp/llm_hric volume.
set -euo pipefail

TEMPLATE=/oai/ci-scripts/conf_files/gnb.sa.band78.106prb.rfsim.conf
HOST_GNB_IP=192.168.71.129   # address used by the host testbed (docker bridge gateway)

if [[ -z "${GNB_IP:-}" ]]; then
  GNB_IP="$(ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep '^192\.168\.71\.' | head -1 || true)"
fi
if [[ -z "$GNB_IP" ]]; then
  echo "entrypoint: no address on the 5GC public network (192.168.71.128/26); set GNB_IP" >&2
  exit 1
fi
mkdir -p "$(dirname "$GNB_CONF")"
grep -q "$HOST_GNB_IP" "$TEMPLATE" || { echo "entrypoint: $HOST_GNB_IP not found in $TEMPLATE" >&2; exit 1; }
sed "s/$HOST_GNB_IP/$GNB_IP/g" "$TEMPLATE" > "$GNB_CONF"
echo "entrypoint: gNB N2/N3 address $GNB_IP -> $GNB_CONF"

# PIDs restart at 1 in a new container: stale PID files would look like running processes.
mkdir -p /tmp/llm_hric/e2e_rfsim/pids "${RESULTS_DIR:-/results}"
rm -f /tmp/llm_hric/e2e_rfsim/pids/*.pid /tmp/llm_hric/rc_slice_ctrl.sock /tmp/xapp_db_* 2>/dev/null || true
chmod a+rwx /tmp/llm_hric

exec "$@"
