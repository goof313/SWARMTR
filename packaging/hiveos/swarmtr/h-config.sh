#!/usr/bin/env bash
# Writes config.json from the flight sheet.
#   Wallet and worker template -> address (anything after a "." is the worker name)
#   Pool URL                   -> node (empty = the built-in public nodes)
[[ -z $CUSTOM_TEMPLATE ]] && echo -e "${YELLOW}Set 'Wallet and worker template' in the flight sheet${NOCOLOR}" && return 1
address=${CUSTOM_TEMPLATE%%.*}
worker=$WORKER_NAME
[[ $CUSTOM_TEMPLATE == *.* ]] && worker=${CUSTOM_TEMPLATE#*.}
cat > "$CUSTOM_CONFIG_FILENAME" <<JSON
{
  "address": "$address",
  "node": "${CUSTOM_URL:-auto}",
  "worker": "$worker",
  "devices": "all",
  "api_port": 4069
}
JSON
