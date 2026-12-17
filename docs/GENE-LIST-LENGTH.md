# How long is CellGemma's gene list?

This note is for issue [#52](https://github.com/healthlabstech/opencell/issues/52). It answers what can be answered from the model card's reference code and the decoder in `server/core.py`. The model itself was not run here; `server/compare_lengths.py` is the experiment for a machine with a GPU.

## What was measured

Panobinostat, Tahoe dataset, seed 7, `max_new_tokens=8192`: 3,496 genes (1,845 up, 1,651 down) out of 19,720, after about 14 minutes at about 10 tokens a second. The last tokens were still alternating `+GENE -GENE`.

## 1. Does the list end on its own, or is it cut at a number of genes?

No gene count appears anywhere in the reference code. `generate()` in the model card (`tests/fixtures/cellgemma-model-card.md:222`) defaults to `max_new_tokens=8192` and stops only at an end token:

```python
eos_token_id=[tokenizer.eos_token_id, eot_id],
```

The server does the same (`server/server.py:262`) and reports which happened: `stopped_on_end_token` or `truncated` (`server/server.py:284`). So the intended limit is a token budget, not a number of genes. The model can end early by writing `<turn|>`, but there is no target gene count to reach.

The budget cannot hold the whole list in any case. The measured run used about 2.3 tokens per gene (8,192 / 3,496). All 19,720 genes would need about 46,000 tokens, nearly three times the model's 16K context, before the prompt is counted.

## 2. Does the cut point change the predicted change per gene?

Yes, by construction. For each listed gene the decoder gets

```
[is_up, rank, n_up, n_down] + task one-hot
```

(`server/core.py:123`). `n_up` and `n_down` are the totals of the whole answer, repeated in every row. Cutting the list changes those totals, so every surviving gene's features change. Genes after the cut get no prediction at all.

With the same seed the shorter answer should be a prefix of the longer one: sampling is autoregressive, so the first tokens do not depend on where generation will stop. The rank within each direction stays the same and the counts change. How far each predicted value moves depends on the trained decoder, which is why it needs a run.

## 3. Is the order meaningful?

Yes. The model card calls the output a ranked list of residual DEGs, and the decoder uses position in the list as the `rank` feature. Earlier genes are the model's stronger calls, so "top of its ranked list" in the interface is accurate for the list.

One nuance: the displayed predicted changes (`top_changes`) come from the decoder, not from the rank. The decoder is an MLP over rank, counts and baseline expression, so decoded values need not follow list order. The phrase describes the gene list, not a promise that the first 500 decoded changes are the largest.

## 4. Does another drug behave the same way?

Not answered here without a GPU. The saved real runs in `tests/fixtures/real-runs.json` (Panobinostat, Vorinostat and a MYC knockdown) each hold about 500 genes, which is what the 1,024-token default produces, but their settings were not recorded. Run the command below for each treatment and post the numbers.

## Running the comparison

On a machine with the server running (see `docs/CONNECT.md`):

```bash
cd server
CELLGEMMA_URL=http://localhost:8811 python compare_lengths.py --seed 7 --lengths 1024 2048 4096
```

For a second drug:

```bash
CELLGEMMA_URL=http://localhost:8811 python compare_lengths.py --seed 7 \
    --drug Vorinostat --smiles 'ONC(=O)CCCCCCC(=O)Nc1ccccc1' --concentration '0.5 uM'
```

Settings to record: seed 7, temperature 0.7, control cell 1, Tahoe dataset, Panobinostat 0.5 uM, lengths 1,024 / 2,048 / 4,096.

For each shorter answer against the longest, the script prints:

- how many of the first 500 genes are shared, and how many are in the same position,
- how many predicted changes moved, with the largest and median move,
- the same for the top 50 changes, and the change in the aggregate lfc stats.

The per-gene predicted changes come from the optional `include_changes` field on `/predict` (`server/server.py:153`), which keeps every listed gene rather than only the top few.
