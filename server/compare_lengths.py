"""Compare CellGemma's answer at different token limits against a running server.

This is the experiment behind docs/GENE-LIST-LENGTH.md. It sends the same treatment, seed and
control cell with several max_new_tokens values, then reports how much of the first genes the
answers share and whether the predicted change for those genes moves.

    CELLGEMMA_URL=http://localhost:8811 python compare_lengths.py --seed 7

    CELLGEMMA_URL=http://localhost:8811 python compare_lengths.py --seed 7 \
        --drug Vorinostat --smiles 'ONC(=O)CCCCCCC(=O)Nc1ccccc1' --concentration '0.5 uM'

    CELLGEMMA_URL=http://localhost:8811 python compare_lengths.py --seed 11 \
        --gene MYC --dataset k562

Only the server does model work; this script compares the answers. It prints a table and a
comparison of each shorter answer with the longest one, ready to paste into issue #52.
"""
from __future__ import annotations

import argparse
import os
import statistics

import httpx

PANOBINOSTAT = {
    "name": "Panobinostat",
    "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    "concentration": "0.5 uM",
}
DEFAULT_LENGTHS = [1024, 2048, 4096]
DEFAULT_FIRST = 500


def perturbation(drug: str, smiles: str, concentration: str, gene: str | None) -> dict:
    """The API's perturbation object. A gene knockdown wins over the drug fields."""
    if gene:
        return {"kind": "gene", "gene": gene.upper()}
    return {"kind": "drug", "name": drug, "smiles": smiles, "concentration": concentration}


def request_body(
    dataset: str,
    pert: dict,
    length: int,
    *,
    seed: int | None = None,
    cell_idx: int = 0,
    temperature: float = 0.7,
    top_n: int = 50,
    include_changes: bool = True,
) -> dict:
    """One /predict body. Same settings for every length except max_new_tokens."""
    body = {
        "dataset": dataset,
        "perturbation": pert,
        "cell_idx": cell_idx,
        "temperature": temperature,
        "max_new_tokens": length,
        "top_n": top_n,
    }
    if seed is not None:
        body["seed"] = seed
    if include_changes:
        body["include_changes"] = True
    return body


def emitted_genes(text: str, known: set[str]) -> list[tuple[str, str]]:
    """(sign, gene) in the order the model wrote them, de-duplicated per sign, unknown genes dropped."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for token in (text or "").split():
        if len(token) < 2 or token[0] not in "+-":
            continue
        gene = token[1:].upper()
        key = (token[0], gene)
        if gene in known and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def first_genes(resp: dict, k: int = DEFAULT_FIRST) -> list[str]:
    """The first k genes in the order the model wrote them.

    The API splits the answer into up and down lists, so the original order comes from `text`.
    An older server without text falls back to the up list then the down list.
    """
    known = set(resp.get("up", [])) | set(resp.get("down", []))
    order = emitted_genes(resp.get("text", ""), known)
    if not order:
        order = [("+", g) for g in resp.get("up", [])] + [("-", g) for g in resp.get("down", [])]
    return [g for _, g in order][:k]


def rank_share(short: list[str], long: list[str], k: int = DEFAULT_FIRST) -> dict:
    """How much of the shorter answer's first k is in the longer one's first k, and in the same place."""
    a, b = short[:k], long[:k]
    shared = set(a) & set(b)
    place = {g: i for i, g in enumerate(b)}
    return {
        "k": min(k, len(a)),
        "shared": len(shared),
        "share": len(shared) / max(1, len(a)),
        "jaccard": len(shared) / max(1, len(set(a) | set(b))),
        "same_position": sum(1 for i, g in enumerate(a) if place.get(g) == i),
    }


def top_lfc(resp: dict) -> dict[str, float]:
    """Predicted change for the genes in top_changes (up and down)."""
    out = {}
    for side in ("up", "down"):
        for row in (resp.get("top_changes") or {}).get(side, []):
            out[row["gene"]] = float(row["lfc"])
    return out


def changes_by_gene(resp: dict) -> dict[str, float]:
    """Predicted change for every listed gene, from include_changes. Empty on an older server."""
    return {row["gene"]: float(row["lfc"]) for row in resp.get("changes") or []}


def change_deltas(a: dict[str, float], b: dict[str, float], genes: list[str] | None = None) -> dict:
    """How far predicted changes moved between two runs, over the genes in both."""
    keys = sorted(set(a) & set(b)) if genes is None else [g for g in genes if g in a and g in b]
    deltas = [abs(a[g] - b[g]) for g in keys]
    return {
        "compared": len(keys),
        "only_a": len(set(a) - set(b)),
        "only_b": len(set(b) - set(a)),
        "changed": sum(1 for d in deltas if d > 1e-6),
        "max": max(deltas, default=0.0),
        "median": statistics.median(deltas) if deltas else 0.0,
    }


def stats_delta(a: dict, b: dict) -> dict[str, float]:
    """Absolute change in the aggregate lfc stats between two runs."""
    sa, sb = a.get("lfc_stats") or {}, b.get("lfc_stats") or {}
    return {k: round(abs(float(sa.get(k, 0.0)) - float(sb.get(k, 0.0))), 6) for k in ("mean_abs", "max", "min")}


def fetch(client: httpx.Client, body: dict) -> dict:
    r = client.post("/predict", json=body)
    if r.status_code != 200:
        raise SystemExit(f"server said {r.status_code}: {r.text[:500]}")
    return r.json()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare CellGemma answers at different max_new_tokens values.")
    p.add_argument("--url", default=os.environ.get("CELLGEMMA_URL", "http://localhost:8811"))
    p.add_argument("--key", default=os.environ.get("CELLGEMMA_API_KEY"), help="sent as a Bearer token when set")
    p.add_argument("--dataset", default=None, help="default tahoe for a drug, k562 for a gene")
    p.add_argument("--cell", type=int, default=1, help="control cell number, 1-based (default 1)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    p.add_argument("--first", type=int, default=DEFAULT_FIRST, help="how many genes to compare (default 500)")
    p.add_argument("--top-changes", type=int, default=50, help="top_n for the top_changes comparison (max 50)")
    p.add_argument("--drug", default=PANOBINOSTAT["name"])
    p.add_argument("--smiles", default=PANOBINOSTAT["smiles"])
    p.add_argument("--concentration", default=PANOBINOSTAT["concentration"])
    p.add_argument("--gene", default=None, help="run a gene knockdown instead of a drug")
    args = p.parse_args(argv)

    dataset = args.dataset or ("k562" if args.gene else "tahoe")
    pert = perturbation(args.drug, args.smiles, args.concentration, args.gene)
    lengths = sorted(set(args.lengths))

    print(f"server {args.url}  dataset {dataset}  cell {args.cell}  seed {args.seed}  temperature {args.temperature}")
    print(f"treatment {pert}")
    print()

    headers = {"Authorization": f"Bearer {args.key}"} if args.key else {}
    runs: dict[int, dict] = {}
    with httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=3600) as client:
        for length in lengths:
            body = request_body(
                dataset, pert, length, seed=args.seed, cell_idx=max(0, args.cell - 1),
                temperature=args.temperature, top_n=args.top_changes,
            )
            resp = fetch(client, body)
            runs[length] = resp
            tps = resp.get("tokens_per_second")
            print(
                f"{length:>6} tokens: {resp['n_up'] + resp['n_down']:>5} genes "
                f"({resp['n_up']:>5} up, {resp['n_down']:>5} down)  "
                f"{'cut' if resp['truncated'] else 'ended':>5}  "
                f"{resp['seconds']['total']:>7.1f} s  {tps if tps is not None else 'n/a':>5} tokens/s"
            )

    longest = max(lengths)
    base = runs[longest]
    print()
    for length in lengths:
        if length == longest:
            continue
        run = runs[length]
        first = rank_share(first_genes(run, args.first), first_genes(base, args.first), args.first)
        tops = change_deltas(top_lfc(run), top_lfc(base))
        stats = stats_delta(run, base)
        print(f"{length} vs {longest}:")
        print(
            f"  first {first['k']} genes: {first['shared']} shared ({first['share']:.1%}), "
            f"jaccard {first['jaccard']:.3f}, same position {first['same_position']}"
        )
        if changes_by_gene(run) and changes_by_gene(base):
            changes = change_deltas(changes_by_gene(run), changes_by_gene(base), first_genes(run, args.first))
            print(
                f"  predicted change, first {first['k']}: {changes['compared']} compared, {changes['changed']} moved, "
                f"max {changes['max']:.4f}, median {changes['median']:.4f}, dropped {changes['only_a']}"
            )
        else:
            print(f"  predicted change, first {first['k']}: skipped, the server did not return include_changes")
        print(
            f"  top {args.top_changes} changes: {tops['compared']} compared, {tops['changed']} moved, "
            f"max {tops['max']:.4f}; lfc stats moved {stats}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
