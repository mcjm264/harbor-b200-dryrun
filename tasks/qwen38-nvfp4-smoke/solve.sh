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
MAX_SAMPLES="${MAX_SAMPLES:-300}"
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
cfg["saves_per_epoch"] = 1
cfg["max_steps"] = 25
cfg["logging_steps"] = 10
cfg["save_safetensors"] = True
cfg.pop("wandb_project", None)
with open("/workspace/train.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(yaml.safe_dump(cfg, sort_keys=False))
PYEOF

# ---------- checkpoint watcher: upload adapter checkpoints to HF ----------
if [ -n "${HF_TOKEN:-}" ]; then
  (
    while true; do
      for d in /workspace/outputs/lora/checkpoint-*; do
        [ -d "$d" ] || continue
        marker="$d/.uploaded"
        [ -f "$marker" ] && continue
        # only upload once the checkpoint looks complete (has adapter weights)
        if ls "$d"/adapter_model*.safetensors >/dev/null 2>&1; then
          sleep 20
          python3 - "$d" << 'PYEOF' && touch "$marker"
import sys
from huggingface_hub import upload_folder
upload_folder(folder_path=sys.argv[1],
              repo_id="mjkmcjm/qwen38-flash-next-uncensored-lora",
              path_in_repo="checkpoints/" + sys.argv[1].rstrip("/").split("/")[-1],
              repo_type="model", commit_message="checkpoint upload")
print("uploaded", sys.argv[1])
PYEOF
        fi
      done
      sleep 120
    done
  ) &
  echo "checkpoint watcher started"
else
  echo "WARNING: HF_TOKEN not set - checkpoints stay in sandbox only"
fi

# ---------- train ----------
echo "=== training start $(date -u +%FT%TZ) ==="
axolotl train /workspace/train.yaml
TRAIN_RC=$?
echo "=== training exit rc=$TRAIN_RC $(date -u +%FT%TZ) ==="

# final adapter upload (best effort)
if [ -n "${HF_TOKEN:-}" ]; then
  python3 - << 'PYEOF' || true
from huggingface_hub import upload_folder
upload_folder(folder_path="/workspace/outputs/lora",
              repo_id="mjkmcjm/qwen38-flash-next-uncensored-lora",
              path_in_repo="adapter-final",
              repo_type="model", commit_message="final adapter")
print("final adapter uploaded")
PYEOF
fi
echo "=== solve.sh done ==="
exit $TRAIN_RC
