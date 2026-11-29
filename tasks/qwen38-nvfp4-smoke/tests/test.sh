#!/bin/bash
# Pass when training produced a LoRA adapter in the output dir.
set -u
if [ -f /workspace/outputs/lora/adapter_config.json ]; then
  echo "final adapter found"
  exit 0
fi
if ls /workspace/outputs/lora/checkpoint-*/adapter_config.json >/dev/null 2>&1; then
  echo "checkpoint adapter found"
  exit 0
fi
echo "no adapter produced"
exit 1
