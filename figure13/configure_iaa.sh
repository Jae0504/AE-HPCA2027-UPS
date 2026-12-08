#!/usr/bin/env bash
# Configure N engines per IAA device on one NUMA node, or verify that setup.
set -euo pipefail
shopt -s nullglob

ENGINES=0
NUMA_NODE=0
DEVICE_LIST=""
CHECK=0
DRY_RUN=0
while (($#)); do
  case "$1" in
    --engines) ENGINES="${2:?--engines needs a value}"; shift 2 ;;
    --numa-node) NUMA_NODE="${2:?--numa-node needs a value}"; shift 2 ;;
    --devices) DEVICE_LIST="${2:?--devices needs a value}"; shift 2 ;;
    --check) CHECK=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h)
      echo "Usage: $0 --engines 1|2|4|8 [--numa-node 0] [--devices iax1,iax3] [--check|--dry-run]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done
[[ "$ENGINES" =~ ^(1|2|4|8)$ && "$NUMA_NODE" =~ ^[0-9]+$ ]] || {
  echo "A valid engine count and nonnegative NUMA node are required." >&2; exit 1;
}
SYSFS=/sys/bus/dsa/devices
devices=()
if [[ -n "$DEVICE_LIST" ]]; then
  IFS=, read -r -a devices <<< "$DEVICE_LIST"
else
  for path in "$SYSFS"/iax[0-9]*; do
    if [[ -r "$path/numa_node" && "$(<"$path/numa_node")" == "$NUMA_NODE" ]]; then
      devices+=("${path##*/}")
    fi
  done
fi
((${#devices[@]})) || { echo "No IAA devices found on NUMA node $NUMA_NODE." >&2; exit 1; }

# QPL selects any accessible queue on this NUMA node, not a device-name list.
# Reject an ambiguous subset without changing unselected devices.
declare -A selected=()
for device in "${devices[@]}"; do selected["$device"]=1; done
for path in "$SYSFS"/iax[0-9]*; do
  if [[ -r "$path/numa_node" && "$(<"$path/numa_node")" == "$NUMA_NODE" && -z "${selected[${path##*/}]:-}" ]]; then
    for queue in "$path"/wq*; do
      if [[ "$(<"$queue/state")" == enabled ]]; then
        echo "Unselected ${path##*/} has an enabled queue; include it in --devices or disable its queues before measuring." >&2
        exit 1
      fi
    done
  fi
done

# Check every device before changing any configuration.
for device in "${devices[@]}"; do
  [[ "$device" =~ ^iax[0-9]+$ && -d "$SYSFS/$device" ]] || {
    echo "Invalid IAA device: $device" >&2; exit 1;
  }
  [[ "$(<"$SYSFS/$device/numa_node")" == "$NUMA_NODE" ]] || {
    echo "$device is not on NUMA node $NUMA_NODE." >&2; exit 1;
  }
  engines=("$SYSFS/$device"/engine*)
  ((${#engines[@]} >= ENGINES)) || {
    echo "$device has ${#engines[@]} engines; $ENGINES requested." >&2; exit 1;
  }
  [[ -d "$SYSFS/$device/wq${device#iax}.0" ]] || {
    echo "Missing first work queue on $device." >&2; exit 1;
  }
  if ((CHECK)); then
    active=0
    for path in "${engines[@]}"; do
      if [[ "$(<"$path/group_id")" == 0 ]]; then active=$((active + 1)); fi
    done
    [[ "$active" == "$ENGINES" && "$(<"$SYSFS/$device/state")" == enabled ]] || {
      echo "$device does not have $ENGINES group-0 engines enabled." >&2; exit 1;
    }
    wq="$SYSFS/$device/wq${device#iax}.0"
    [[ "$(<"$wq/state")" == enabled && "$(<"$wq/group_id")" == 0 ]] || {
      echo "$device's group-0 work queue is not enabled." >&2; exit 1;
    }
    for queue in "$SYSFS/$device"/wq*; do
      if [[ "$queue" != "$wq" && "$(<"$queue/state")" == enabled ]]; then
        echo "$device has an additional enabled queue; use --configure-iaa to isolate the measurement queue." >&2
        exit 1
      fi
    done
    echo "$device: $active engines, work queue enabled"
  fi
done
if ((CHECK)); then exit 0; fi
if ((!DRY_RUN)); then
  ((EUID == 0)) || { echo "Run configuration through sudo, or use --check." >&2; exit 1; }
  command -v accel-config >/dev/null || { echo "accel-config is required." >&2; exit 1; }
fi
run() {
  if ((DRY_RUN)); then printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
for device in "${devices[@]}"; do
  path="$SYSFS/$device"
  for queue in "$path"/wq*; do
    if [[ "$(<"$queue/state")" == enabled ]]; then
      run accel-config disable-wq "$device/${queue##*/}"
    fi
  done
  if [[ "$(<"$path/state")" == enabled ]]; then run accel-config disable-device "$device"; fi
  mapfile -t engines < <(printf '%s\n' "$path"/engine* | sort -V)
  for i in "${!engines[@]}"; do
    group=-1
    if ((i < ENGINES)); then group=0; fi
    run accel-config config-engine "$device/${engines[$i]##*/}" --group-id="$group"
  done
  queue="wq${device#iax}.0"
  # Max transfer size = the device maximum (2 GiB). The accel-config default of 2 MiB rejects a
  # 2 MiB decompression block (output buffer = block + 64 B), e.g. Figure 15/16 SIFT1B TB blocks.
  run accel-config config-wq "$device/$queue" -g 0 -s 128 -p 10 -m shared \
    -y user -n "user${device#iax}" -t 128 -b 1 -d user -x "$(<"$path/max_transfer_size")"
  run accel-config enable-device "$device"
  run accel-config enable-wq "$device/$queue"
  if [[ -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]]; then
    run chown "$SUDO_UID:$SUDO_GID" "/dev/iax/$queue"
  fi
done
