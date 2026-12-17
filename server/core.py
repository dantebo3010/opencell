"""CellGemma helpers: prompt building, output parsing, decoder, scoring.

Everything here follows the model card for google/cellgemma-e4b. The prompt template is fixed on
purpose: the card says changing it can degrade predictions. Pure functions only (numpy), except the
ExpressionDecoder which imports torch lazily so the rest can be tested on any machine.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

TURN_OPEN = "<bos><|turn>user\n"
TURN_CLOSE = "<turn|>\n<|turn>model\n"

# Decoders shipped in the model repo, grouped the way the card groups them.
DATASET_KIND = {
    "tahoe": "drug", "l1000": "drug", "emeraldbay": "drug", "sciplex": "drug",
    "k562": "gene", "hepg2": "gene", "jurkat": "gene", "rpe1": "gene", "vcc": "gene", "norman": "gene",
    "parse": "cytokine", "dong": "cytokine", "tisch": "clinical",
}

GENE_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-\.]{0,24}$")


class PromptError(ValueError):
    """Raised for input that cannot make a valid prompt."""


def top_genes(values: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Top-k genes with value above zero, highest first, space separated."""
    if len(values) != len(genes):
        raise PromptError(f"values ({len(values)}) and genes ({len(genes)}) differ in length")
    order = np.argsort(values, kind="stable")[::-1]
    ranked = [genes[i] for i in order if values[i] > 0]
    return " ".join(ranked[:k])


def mean_shift_baseline(ctrl_expr: np.ndarray, genes: Sequence[str], mean_deltas: dict) -> np.ndarray:
    """max(0, control + mean_delta_global), the 'Mean Global prediction' input."""
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    missing = [g for g in genes if g not in md]
    if missing:
        raise PromptError(f"{len(missing)} genes have no mean delta (first: {missing[0]})")
    vec = np.array([md[g] for g in genes], dtype=np.float32)
    return np.maximum(0.0, np.asarray(ctrl_expr, dtype=np.float32) + vec)


def perturbation_text(kind: str, **kw) -> str:
    """Perturbation description in the field formats seen in training."""
    if kind == "drug":
        name, smiles, conc = kw.get("name"), kw.get("smiles"), kw.get("concentration")
        if not name or not smiles or not conc:
            raise PromptError("drug needs name, smiles and concentration (for example '0.5 uM')")
        if not re.search(r"\d", str(conc)) or not re.search(r"[a-zA-Zµ]", str(conc)):
            raise PromptError("concentration needs a number and a unit, for example '0.5 uM'")
        return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {conc}"
    if kind == "gene":
        genes = kw.get("genes") or ([kw["gene"]] if kw.get("gene") else [])
        kg = kw.get("kg") or {}
        if not genes:
            raise PromptError("gene knockdown needs at least one gene")
        parts = []
        for g in genes:
            s = kg.get(g.upper())
            if not s:
                raise PromptError(f"no knowledge-graph sentence for {g.upper()}")
            parts.append(f"Gene knockdown: {s.strip()}")
        return "\n".join(parts)
    if kind == "cytokine":
        g, kg = kw.get("gene"), kw.get("kg") or {}
        if not g or g.upper() not in kg:
            raise PromptError(f"cytokine gene {g!r} has no knowledge-graph sentence")
        return f"{g.upper()} {kg[g.upper()].strip()}"
    if kind in ("clinical", "text"):
        t = (kw.get("text") or "").strip()
        if not t:
            raise PromptError("clinical treatment needs a plain-text name")
        return t
    raise PromptError(f"unknown perturbation kind {kind!r}")


def build_prompt(pert_text: str, genes, ctrl_expr, baseline, k: int = 1000) -> str:
    """The fixed template: preamble, perturbation, Source, Mean Global prediction, Target."""
    return (
        f"{PREAMBLE}\n\n{pert_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, k)}\n"
        "Target: "
    )


def wrap_turn(prompt: str) -> str:
    return f"{TURN_OPEN}{prompt}{TURN_CLOSE}"


def parse_genes(text: str, gene_to_idx: dict) -> tuple[list[str], list[str]]:
    """Known up (+) and down (-) genes, in the order the model ranked them, de-duplicated."""
    up, down, seen_u, seen_d = [], [], set(), set()
    for t in text.split():
        if len(t) < 2:
            continue
        sign, g = t[0], t[1:].upper()
        if g not in gene_to_idx:
            continue
        if sign == "+" and g not in seen_u:
            up.append(g); seen_u.add(g)
        elif sign == "-" and g not in seen_d:
            down.append(g); seen_d.add(g)
    return up, down


def decoder_features(up: Sequence[str], down: Sequence[str]):
    """Feature rows for the ExpressionDecoder: [is_up, rank, n_up, n_down] + 8-way task one-hot."""
    task_oh = [0.0] * 7 + [1.0]  # the mean_global residual task
    rows, order = [], []
    for is_up, glist in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(glist):
            rows.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
            order.append(g)
    return rows, order


# ---------------------------------------------------------------- scoring

def pearson(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.asarray(list(a), dtype=np.float64)
    b = np.asarray(list(b), dtype=np.float64)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("pearson needs two equal-length vectors with at least two values")
    if np.allclose(a.std(), 0) or np.allclose(b.std(), 0):
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def top_changes(lfc: np.ndarray, genes: Sequence[str], n: int = 12) -> dict:
    """Largest predicted rises and falls, for display."""
    lfc = np.asarray(lfc, dtype=np.float64)
    order = np.argsort(lfc)
    down = [{"gene": genes[i], "lfc": round(float(lfc[i]), 4)} for i in order[:n] if lfc[i] < 0]
    up = [{"gene": genes[i], "lfc": round(float(lfc[i]), 4)} for i in order[::-1][:n] if lfc[i] > 0]
    return {"up": up, "down": down}


def gene_changes(lfc: np.ndarray, genes: Sequence[str], up: Sequence[str], down: Sequence[str]) -> list[dict]:
    """Predicted change for every gene the model listed, in the model's own order.

    top_changes keeps only the largest few. This keeps all of them, so an experiment can ask
    whether a gene's predicted value moves when the answer is cut at a different token limit.
    """
    lfc = np.asarray(lfc, dtype=np.float64)
    index = {g: i for i, g in enumerate(genes)}
    return [{"gene": g, "lfc": round(float(lfc[index[g]]), 6)} for g in list(up) + list(down) if g in index]


def rank_overlap(pred: Sequence[str], truth: Sequence[str], k: int = 50) -> float:
    """Share of the top-k predicted genes that are also in the top-k truth genes."""
    p, t = set(pred[:k]), set(truth[:k])
    return len(p & t) / max(1, min(k, len(pred) or 1))


def valid_gene_symbol(s: str) -> bool:
    return bool(GENE_RE.match(s or ""))


def finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- decoder (torch)

def make_decoder_class():
    import torch
    from torch import nn

    class ExpressionDecoder(nn.Module):
        """MLP that predicts expression change relative to baseline (from the model card)."""

        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    return ExpressionDecoder


def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    """(predicted_expr, predicted_lfc, n_up, n_down) from model text via the ExpressionDecoder."""
    import torch

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual = np.zeros_like(baseline)
    if up or down:
        rows, order = decoder_features(up, down)
        idxs = [gene_to_idx[g] for g in order]
        ctrl_vals = [float(baseline[i]) for i in idxs]
        with torch.no_grad():
            deltas = decoder(torch.tensor(rows, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
        residual[idxs] = deltas.cpu().numpy().flatten()
    pred = baseline + residual
    return pred, pred - ctrl_expr, up, down
