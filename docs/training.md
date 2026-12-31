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

## Build the training pilot

Run from the project root in Anaconda base with the frozen pilot, pinned
datasets and Jina tokenizer cached. Use one PowerShell worker at a time.

```powershell
python -m ml.data.build_training --limit 10
python -m ml.data.build_training --status
python -m ml.data.build_training --all
```

The limit counts pending positions attempted, including exclusions. Status
checks local data without requesting snapshots. Ctrl+C stops the worker.
Repeat the last command to resume. A GitHub rate limit that outlasts the
client's backoff pauses the build. Wait for the reported delay. Other GitHub
errors leave positions pending and three consecutive failures pause the run.
The retry list covers the current invocation. Status counts all missing rows.

Each ignored `caches/training/pilot-v1/NNNN.json` contains one frozen position.
For accepted issues, pair each positive with the shared negatives in order
and use target zero. Only issue text and original path plus code enter the
model. Keep these local records out of Git. Reject incompatible or corrupt
records and investigate before continuing.

Completed positions include exclusions. Their count plus pending positions
must equal 500. Processing seconds sum completed attempts, excluding startup,
failed retries and checkpoint I/O. Referenced ZIP bytes include existing
cache hits once per archive. Record bytes exclude temporary BM25 indexes.
The final digest follows pilot order and excludes elapsed time.

## Review the pilot before training

Run `python -m ml.data.training_analysis` from the project root after all
500 positions finish. Open `ml/notebooks/25_training_analysis.ipynb` in
Anaconda base, restart and run all cells, then clear outputs before commit.
The notebook compares the recomputed selection with the CLI file and checks
the original pilot digest. Neither review needs GitHub or model weights.

The ignored `caches/training/pilot-v1-selection.json` references the verified
dataset SHA-256. Require a matching digest before consuming the plan. Each
entry names a one-based pilot position and a zero-based positive index.
Use that positive and the record's seven negatives in order. The pair count
includes reuse of the same negatives across a repair's groups.

Keep the first exact copy of each ordered set of issue and passage inputs.
For G retained groups and K distinct repository and normalized text keys,
a key with n retained groups receives weight G / (K × n) per group. Shuffle
the retained groups uniformly. Multiply each group's cross-entropy by its
weight before gradient accumulation. Average over the number of groups in
the update. Dividing each single-group loss by its weight cancels the effect.
This balances issue texts, without equalizing the repositories themselves.

## Inspect local MLflow metrics

From the project root, preview a saved smoke run with
`python -m ml.train.tracking --run smoke`. Preview needs no MLflow install.
After verifying the optional pins in `requirements-tracking.txt` in Anaconda
base, add `--sync` to import the saved report. Run sync only when the training
writer has stopped. Repeat it to verify the same run ID and metric history.
Imports use the original step numbers and the time of import.

For live tracking, add `--track` to the training command on both start and
resume. Checkpoints remain authoritative. Interrupted attempts that got
ahead of the checkpoint stay separate in the dashboard. A limited run stays
open until its final validation. Only settings, identifiers and scalar
metrics go to MLflow. The checkpoints remain in the ignored run directory.

After the first sync, start the dashboard in a separate base terminal from
the project root. Keep the server on the loopback interface.

```powershell
$env:MLFLOW_DISABLE_TELEMETRY = "true"
mlflow server --backend-store-uri sqlite:///caches/training/mlflow/tracking.db --host 127.0.0.1 --port 5000 --workers 1
```

Open http://127.0.0.1:5000 and select **FirstMerge reranker**. Plot loss,
normalized loss, learning rate, groups per second and peak reserved bytes
against step. Validation MRR appears only after evaluation. Four smoke
updates exercise the logging path. Compare model quality on the full run.
Stop the dashboard with Ctrl+C.

## Train and review the full pilot

Use one fresh Anaconda base terminal in the project root. Keep PostgreSQL
available for the Run 8 checks. The dashboard is optional while training.
The pilot starts from the pinned pretrained weights, independent of smoke.

```powershell
python -m ml.train.fit --run pilot --track
```

The 2,076 groups produce 260 updates per epoch. The final update contains
four groups. Evaluate 99 issues at steps 260, 520 and, if still improving,
780. Keep the earliest maximum file MRR in `best.pt`. Stop after the first
epoch without improvement over the previous best. Do not change live search.

Ctrl+C leaves the last saved update intact. Only after the previous process
has exited, check for recovery state and choose the matching command.

```powershell
if (Test-Path -LiteralPath .\caches\training\runs\pilot\latest.pt) {
    python -m ml.train.fit --run pilot --resume --track
} else {
    python -m ml.train.fit --run pilot --track
}
```

After training, run `python -m ml.train.pilot_report`. Only `completed` and
`early_stopped` are final. The report checks the selected checkpoint's
metadata. It does not repeat validation. Peak memory and throughput cover
training updates only. Review the same run in notebook 33 with the base
kernel, then clear outputs. Keep reports, weights and the tracking database local.
