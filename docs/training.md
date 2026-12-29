## Machine and training settings

Target: RTX 4050 Laptop (6 GB), i5-12450HX, 16 GB RAM, Windows 11.

- **Step 0 checks**, inside `base`: Python version, `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, GPU name and `SELECT version();`. Record them in `PROGRESS.md`. The CUDA version shown by `nvidia-smi` is the driver's limit, not PyTorch's build.
- CUDA 13.5 wheels need PyTorch 2.16 or a later release that still ships them. If `base` lacks them, use the current command from pytorch.org. Fail loudly if CUDA is missing; never fall back to CPU silently.
- Keep the laptop plugged in, in performance mode, with games and browsers closed.
- In NVIDIA Control Panel, set CUDA Sysmem Fallback Policy to "Prefer No Sysmem Fallback", so running out of VRAM raises an error instead of crawling.
- Do not run a local LLM.

**Fine-tune the reranker (starting values, verify by measurement):**

| Setting | Value |
|---|---|
| Loss | Groupwise softmax cross-entropy |
| Group | 1 positive + 7 negatives (8 pairs) |
| Forward pass / accumulation | 1 group / 8 groups (64 pairs per update) |
| Max length | 512 (about 200 issue, 300 code) |
| Precision | bf16 autocast if supported, TF32 on |
| Word embeddings | Frozen, to save VRAM |
| Optimizer | Fused AdamW, lr 2e-5, weight decay .01 |
| Schedule | 10% warmup, up to 3 epochs, early stop on validation MRR |
| Loading | 4 workers, pinned memory, dynamic padding, `__main__` guard |

- An issue with several changed chunks makes several groups, one positive each.
- First run a **VRAM probe** on the longest group. Keep peak under 5.3 GB.
- If memory is tight, in this order: gradient checkpointing, shorter max length, fewer negatives, 8-bit optimizer, LoRA. Never split a group.
- Do not load the embedding model on the GPU during training.
- Tokenise once to a memory-mapped cache. Save checkpoints and support resume.
- Log loss, validation MRR, groups per second and peak VRAM.
- The user runs long training in their own PowerShell window.
- Embedding and reranking inference: start at batch 16 and tune by measurement.
