# LoRA Adapter Checkpoints & License Provenance

- **Base Model**: `Qwen/Qwen2.5-Coder-0.5B` (License: Apache-2.0, Alibaba Cloud)
- **Adapters**:
  - `checkpoints/sft-lora/`: Stage-1 supervised LoRA fine-tuned strictly on `train` split transitions (`<= 2025-05-05`), conditioned on proof goal states and top-k retrieved permitted premises `P(tau)`.
  - `checkpoints/vf-search-lora/`: Stage-2 verifier-filtered LoRA fine-tuned on Stage-1 SFT transitions combined with bounded best-first search trajectories over `train` verified by the Lean 4 kernel (`statement_correct && proof_valid && provenance_ok`).
- **Training Split Guarantee**: Zero `val` (`OrderNumber`, `2025-07-18`) or `test` (`HeldoutFrontier`, `2025-10-01`) declarations or premises are ever included in SFT training, search trace collection, or retrieval indexing during training.
- **License**: All released LoRA adapters and code in this repository are released under `Apache-2.0`.
