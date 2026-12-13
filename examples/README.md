# Example output

`quick_aggregate.csv` is a smoke-test output from `configs/quick.json` (three seeds, 12 rounds). It demonstrates the CSV format only; it is not a research result.

Regenerate it with:

```bash
python -m lucuna run --config configs/quick.json --output results/quick --overwrite
```

Then inspect `results/quick/aggregate.csv`.
