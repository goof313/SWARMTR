#!/usr/bin/env bash
# Sourced by the HiveOS agent: must set $khs and $stats.
# SWARMTR's "hashrate" is nanos trained per second — every unit is a real model.
stats_raw=$(curl --silent --max-time 2 http://127.0.0.1:4069)
if [[ -z $stats_raw ]]; then
  khs=0
  stats=""
else
  khs=$(jq '.total_rate / 1000' <<< "$stats_raw")
  gpu_stats=$(cat /run/hive/gpu-stats.json 2>/dev/null)
  temps="["; fans="["
  for bus in $(jq -r '.gpus[].bus_id' <<< "$stats_raw"); do
    busid=$(printf "%02x:00.0" "$bus")
    i=-1
    [[ -n $gpu_stats ]] && i=$(jq --arg b "$busid" '(.busids // []) | index($b) // -1' <<< "$gpu_stats")
    if [[ $i -ge 0 ]]; then
      t=$(jq ".temp[$i] // 0" <<< "$gpu_stats"); f=$(jq ".fan[$i] // 0" <<< "$gpu_stats")
    else
      t=0; f=0
    fi
    temps+="$t,"; fans+="$f,"
  done
  temps="${temps%,}]"; fans="${fans%,}]"
  [[ $temps == "]" ]] && temps="[]"
  [[ $fans == "]" ]] && fans="[]"
  stats=$(jq -c --argjson t "$temps" --argjson f "$fans" '{
      hs: [.gpus[].rate / 1000], hs_units: "khs",
      temp: $t, fan: $f, uptime: .uptime, ver: .version,
      ar: [.accepted, .rejected], algo: "matter",
      bus_numbers: [.gpus[].bus_id]
    }' <<< "$stats_raw")
fi
[[ -z $khs ]] && khs=0
