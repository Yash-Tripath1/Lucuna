# Example outputs

## Simulation preview

`pilot_preview_aggregate.csv` is illustrative output from `configs/pilot_preview.json` (three seeds, 12 rounds). It demonstrates the CSV format and does not support empirical conclusions.

```bash
python -m lucuna run --config configs/pilot_preview.json --output results/pilot_preview --overwrite
```

## Recovery preview

The `recovery_preview/` folder contains all recovery outputs from `configs/recovery_preview.json`: model and parameter recovery summaries, confusion matrices, matched-seed model distances, and an HTML report. These are illustrative pilot outputs, not research findings.

```bash
python -m lucuna recover --config configs/recovery_preview.json --output results/recovery_preview --overwrite
```

## Full recovery run

The `recovery_full/` folder contains the 100-round Batch 02 run from `configs/recovery.json`: 12 training seeds, 8 held-out seeds, seven models, two observation-noise levels, and four parameter grids. It includes model and parameter predictions, confusion matrices, intervention diagnostics, and the HTML report. See `docs/BATCH_02_RESULTS.md` for a concise interpretation.

```bash
python -m lucuna recover --config configs/recovery.json --output results/recovery --overwrite
```
