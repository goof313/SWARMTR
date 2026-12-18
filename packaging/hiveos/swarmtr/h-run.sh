#!/usr/bin/env bash
cd "$(dirname "$0")"
[[ -z $CUSTOM_LOG_BASENAME ]] && . h-manifest.conf
mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
./swarmtr $CUSTOM_USER_CONFIG 2>&1 | tee --append "${CUSTOM_LOG_BASENAME}.log"
