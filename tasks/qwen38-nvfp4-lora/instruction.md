# Train an NVFP4 MoE LoRA on Qwen3.8-Flash-Next (uncensored base)

Run `solve.sh`. It prepares a broad uncensored SFT subset (Dolphin-2.9 mix),
builds an Axolotl config from the official `qwen3.8-flash-next/nvfp4-lora.yaml`
example with overrides (base `jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4`,
LoRA r32 on all GDN/QSA projections and all routed experts, merge-aware NVFP4),
trains on the single B300 GPU, and copies adapter checkpoints to Google Drive (rclone, drive.file scope)
under folder `qwen38-ft` when `GDRIVE_TOKEN` is provided.

Success: an adapter (adapter_config.json + adapter weights) exists under
`/workspace/outputs/lora` (final dir or a checkpoint-* subdir).
