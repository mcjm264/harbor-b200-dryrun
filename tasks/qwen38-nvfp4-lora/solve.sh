#!/bin/bash
# Qwen3.8-Flash-Next NVFP4 MoE LoRA (merge-aware), main training leg.
# Base: jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4
# Method follows Axolotl docs (examples/qwen3.8-flash-next/nvfp4-lora.yaml)
# and the proven KefkaFT recipe (Axolotl 0.21, SonicMoE, nvfp4_merge_aware).
set -uo pipefail
exec > >(tee -a /workspace/run.log) 2>&1
echo "=== solve.sh start $(date -u +%FT%TZ) ==="
nvidia-smi || true

export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
MAX_SAMPLES="${MAX_SAMPLES:-30000}"
SAVE_STEPS_HINT="${SAVE_STEPS_HINT:-0}"

# ---------- dataset prep: Dolphin-2.9 broad uncensored mix (ShareGPT -> messages) ----------
python3 - << 'PYEOF'
import json, os, random, sys
from huggingface_hub import list_repo_files, hf_hub_download

REPO = "cognitivecomputations/Dolphin-2.9"
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "30000"))
random.seed(42)

files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".jsonl")]
print("dataset files:", files, flush=True)
# Broad mix: general instruction/chat first, then code, math, no-refusal sets.
priority = ["dolphin201", "Ultrachat", "openhermes", "not_samantha", "Orca",
            "Code-Feedback", "CodeFeedback", "coder"]
def rank(name):
    for i, p in enumerate(priority):
        if p.lower() in name.lower():
            return i
    return len(priority)
files.sort(key=rank)

ROLE = {"system": "system", "human": "user", "user": "user",
        "gpt": "assistant", "assistant": "assistant", "chatgpt": "assistant"}
out, seen = [], 0
for f in files:
    if len(out) >= MAX_SAMPLES:
        break
    try:
        path = hf_hub_download(REPO, f, repo_type="dataset")
    except Exception as e:
        print("skip", f, e, flush=True)
        continue
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if len(out) >= MAX_SAMPLES:
                break
            try:
                row = json.loads(line)
            except Exception:
                continue
            conv = row.get("conversations") or row.get("conversation")
            if not conv:
                continue
            msgs, ok = [], True
            for turn in conv:
                role = ROLE.get(str(turn.get("from", "")).lower())
                val = (turn.get("value") or "").strip()
                if role is None or not val:
                    ok = False
                    break
                msgs.append({"role": role, "content": val})
            if not ok or len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            if sum(len(m["content"]) for m in msgs) > 24000:
                continue
            out.append({"messages": msgs})
    print(f, "-> cumulative", len(out), flush=True)

random.shuffle(out)
os.makedirs("/workspace/data", exist_ok=True)
with open("/workspace/data/train.jsonl", "w", encoding="utf-8") as fh:
    for r in out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("WROTE", len(out), "samples", flush=True)
PYEOF
if [ ! -s /workspace/data/train.jsonl ]; then echo "DATASET PREP FAILED"; exit 1; fi

# ---------- config: official example + overrides ----------
axolotl fetch examples --dest /workspace/ax-examples
python3 - << 'PYEOF'
import yaml
src = "/workspace/ax-examples/qwen3.8-flash-next/nvfp4-lora.yaml"
with open(src) as f:
    cfg = yaml.safe_load(f)
cfg["base_model"] = "jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4"
cfg["datasets"] = [{"path": "/workspace/data/train.jsonl", "type": "chat_template",
                    "field_messages": "messages"}]
cfg["lora_r"] = 32
cfg["lora_alpha"] = 64
cfg["lora_dropout"] = 0.0
cfg["learning_rate"] = 0.0001
cfg["lr_scheduler"] = "cosine"
cfg["warmup_ratio"] = 0.03
cfg["num_epochs"] = 1
cfg["micro_batch_size"] = 1
cfg["gradient_accumulation_steps"] = 4
cfg["sequence_len"] = 4096
cfg["output_dir"] = "/workspace/outputs/lora"
cfg["ple_cpu_offload"] = True
cfg["saves_per_epoch"] = 4
cfg["logging_steps"] = 10
cfg["save_safetensors"] = True
cfg.pop("wandb_project", None)
with open("/workspace/train.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(yaml.safe_dump(cfg, sort_keys=False))
PYEOF

# ---------- checkpoint watcher: copy adapter checkpoints to Google Drive ----------
# Auth comes from Harbor secrets, surfaced as env vars:
#   GDRIVE_TOKEN (rclone token JSON), GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET
# Scope is drive.file: the remote can only see files it creates itself.
if [ -n "${GDRIVE_TOKEN:-}" ]; then
  export RCLONE_CONFIG_GDRIVE_TYPE=drive
  export RCLONE_CONFIG_GDRIVE_SCOPE=drive.file
  export RCLONE_CONFIG_GDRIVE_TOKEN="$GDRIVE_TOKEN"
  export RCLONE_CONFIG_GDRIVE_CLIENT_ID="${GDRIVE_CLIENT_ID:-}"
  export RCLONE_CONFIG_GDRIVE_CLIENT_SECRET="${GDRIVE_CLIENT_SECRET:-}"
  (
    while true; do
      for d in /workspace/outputs/lora/checkpoint-*; do
        [ -d "$d" ] || continue
        marker="$d/.uploaded"
        [ -f "$marker" ] && continue
        # only copy once the checkpoint looks complete (has adapter weights)
        if ls "$d"/adapter_model*.safetensors >/dev/null 2>&1; then
          sleep 20
          if rclone copy "$d" "gdrive:qwen38-ft/checkpoints/$(basename "$d")" \
               --transfers 4 --checkers 8 --retries 3 --stats-one-line; then
            touch "$marker"
            echo "drive upload done: $d"
          else
            echo "drive upload FAILED (will retry): $d"
          fi
        fi
      done
      sleep 120
    done
  ) &
  echo "checkpoint watcher started (Google Drive)"
else
  echo "WARNING: GDRIVE_TOKEN not set - checkpoints stay in sandbox only"
fi

# ---------- train ----------
echo "=== training start $(date -u +%FT%TZ) ==="
axolotl train /workspace/train.yaml
TRAIN_RC=$?
echo "=== training exit rc=$TRAIN_RC $(date -u +%FT%TZ) ==="

# final adapter upload to Drive (best effort)
if [ -n "${GDRIVE_TOKEN:-}" ]; then
  rclone copy /workspace/outputs/lora "gdrive:qwen38-ft/adapter-final" \
    --transfers 4 --checkers 8 --retries 3 --stats-one-line || true
  echo "final adapter copied to Drive"
fi

# ---------- merge LoRA into the NVFP4 base (experts-safe) ----------
# Stock axolotl merge drops expert LoRA: get_model_shards only globs
# model*.safetensors, but this base stores experts in layer-*-experts-*.safetensors.
# Patch it (KefkaFT's approach), merge format-preserving (no --dequant),
# then verify expert shards exist in the output.
if [ -f /workspace/outputs/lora/adapter_config.json ]; then
  echo "=== merge start $(date -u +%FT%TZ) ==="
  cat > /workspace/merge.py << 'PYEOF'
import glob, os, sys

def _all_shards(model_path):
    return sorted(glob.glob(os.path.join(model_path, "*.safetensors")))

patched = []
for modname in ("axolotl.utils.models", "axolotl.cli.merge_lora", "axolotl.utils.merge"):
    try:
        mod = __import__(modname, fromlist=["*"])
        if hasattr(mod, "get_model_shards"):
            mod.get_model_shards = _all_shards
            patched.append(modname)
    except Exception as e:
        print("skip", modname, e)
print("patched get_model_shards in:", patched, flush=True)

sys.argv = ["axolotl", "merge-lora", "/workspace/train.yaml",
            "--output-dir", "/workspace/outputs/merged"]
from axolotl.cli.main import main
main()
PYEOF
  python3 /workspace/merge.py || axolotl merge-lora /workspace/train.yaml --output-dir /workspace/outputs/merged || true
  if ls /workspace/outputs/merged/layer-*-experts-*.safetensors >/dev/null 2>&1; then
    echo "MERGE_OK: expert shards present in merged output"
    ls /workspace/outputs/merged/*.safetensors | wc -l
  else
    echo "MERGE_EXPERTS_MISSING: merged output lacks expert shards (adapter artifact still valid)"
  fi
  echo "=== merge done $(date -u +%FT%TZ) ==="
fi
echo "=== solve.sh done ==="
exit $TRAIN_RC
