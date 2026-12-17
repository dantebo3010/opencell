"""API tests with a stand-in model, so every route and error path runs in seconds without the GPU."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

import core  # noqa: E402
import server  # noqa: E402

GENES = ["MYC", "TP53", "GAPDH", "ACTB", "HBG1", "CD3E", "IL2", "NPM1"]
KG = {"MYC": "MYC is a transcription factor.", "TP53": "TP53 is a tumour suppressor.", "IFNG": "IFNG encodes interferon gamma."}


class Enc(dict):
    def to(self, _):
        return self


class FakeTok:
    pad_token_id, eos_token_id = 0, 1
    seen = []

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        FakeTok.seen.append((text, add_special_tokens))
        return Enc(input_ids=torch.tensor([[5, 6, 7, 8]]))

    def convert_tokens_to_ids(self, t):
        return 2

    def decode(self, ids, skip_special_tokens=True):
        return self.out


class FakeModel:
    device = "cpu"
    kwargs = None

    def generate(self, **kw):
        FakeModel.kwargs = kw
        if self.boom:
            raise RuntimeError("cuda oom")
        return torch.cat([kw["input_ids"], torch.tensor([[10, 11, 12, 2]])], dim=1)


def fake_decoder(features, ctrl):
    return torch.full((features.shape[0], 1), 0.25)


@pytest.fixture
def client():
    saved = dict(server.STATE)
    tok, model = FakeTok(), FakeModel()
    tok.out, model.boom = "+MYC -TP53 +NOTAGENE +GAPDH -ACTB", False
    rng = np.random.default_rng(0)
    cells = [{"expression": rng.random(len(GENES)).astype(float).tolist()} for _ in range(3)]
    controls = {name: {"genes": [g.lower() for g in GENES], "cells": cells} for name in core.DATASET_KIND}
    mean = {g: 0.05 for g in GENES}
    server.STATE.update(
        ready=True, loading=False, error=None, tok=tok, model=model, torch=torch, device="cpu", gpu="fake", dtype="bfloat16",
        controls=controls, kg=KG, decoders={n: (fake_decoder, mean) for n in core.DATASET_KIND}, calls=0, errors=0,
    )
    yield TestClient(server.app), tok, model
    server.STATE.clear()
    server.STATE.update(saved)


DRUG = {"kind": "drug", "name": "Panobinostat", "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "concentration": "0.5 uM"}


def post(c, **over):
    body = {"dataset": "tahoe", "perturbation": DRUG, **over}
    return c.post("/predict", json=body)


# ---------------------------------------------------------------- health and listing

def test_health_ready(client):
    c, *_ = client
    h = c.get("/health").json()
    assert h["ok"] is True and h["model"] == "google/cellgemma-e4b" and h["gpu"] == "fake" and "Research use only" in h["notice"]


def test_health_reports_load_error(client):
    c, *_ = client
    server.STATE.update(ready=False, error="OSError: no weights")
    h = c.get("/health").json()
    assert h["ok"] is False and "no weights" in h["error"]


def test_health_while_loading(client):
    c, *_ = client
    server.STATE.update(ready=False, loading=True, error=None)
    h = c.get("/health").json()
    assert h["ok"] is False and h["loading"] is True


@pytest.mark.parametrize("path", ["/datasets", "/genes"])
def test_routes_503_until_loaded(client, path):
    c, *_ = client
    server.STATE.update(ready=False, loading=True)
    assert c.get(path).status_code == 503


def test_predict_503_until_loaded(client):
    c, *_ = client
    server.STATE.update(ready=False, loading=True)
    r = post(c)
    assert r.status_code == 503 and "loading" in r.json()["detail"]


def test_predict_503_after_load_failure(client):
    c, *_ = client
    server.STATE.update(ready=False, error="boom")
    assert "boom" in post(c).json()["detail"]


def test_datasets_lists_thirteen(client):
    c, *_ = client
    d = c.get("/datasets").json()["datasets"]
    assert len(d) == 13 and {x["kind"] for x in d} == {"drug", "gene", "cytokine", "clinical"}
    assert all(x["genes"] == len(GENES) and x["cells"] == 3 and x["available"] is True for x in d)


def test_datasets_without_control_cells_are_marked_unavailable(client):
    c, *_ = client
    server.STATE["controls"] = {"tahoe": server.STATE["controls"]["tahoe"]}
    d = {x["name"]: x for x in c.get("/datasets").json()["datasets"]}
    assert d["tahoe"]["available"] is True and d["parse"]["available"] is False and d["parse"]["cells"] == 0


def test_predict_on_a_dataset_without_controls_says_which_ones_work(client):
    c, *_ = client
    server.STATE["controls"] = {"tahoe": server.STATE["controls"]["tahoe"]}
    r = c.post("/predict", json={"dataset": "parse", "perturbation": {"kind": "cytokine", "gene": "IFNG"}})
    assert r.status_code == 404 and "No control cells ship" in r.json()["detail"] and "tahoe" in r.json()["detail"]


def test_predict_reports_the_control_cell_it_used(client):
    c, *_ = client
    server.STATE["controls"]["tahoe"]["cells"][1]["cell_id"] = "95_006_105-lib_1873"
    j = post(c, cell_idx=1).json()
    assert j["control"]["cell_id"] == "95_006_105-lib_1873" and len(j["control"]["top_genes"]) == 8 and j["control"]["n_expressed"] > 0


def test_genes_prefix_search_and_limit(client):
    c, *_ = client
    assert c.get("/genes?q=my").json()["genes"] == ["MYC"]
    assert c.get("/genes").json()["total"] == 3
    assert len(c.get("/genes?limit=1").json()["genes"]) == 1


def test_genes_no_match(client):
    c, *_ = client
    assert c.get("/genes?q=zzz").json()["genes"] == []


# ---------------------------------------------------------------- predict

def test_predict_happy_path(client):
    c, tok, model = client
    r = post(c, seed=7)
    assert r.status_code == 200
    j = r.json()
    assert j["up"] == ["MYC", "GAPDH"] and j["down"] == ["TP53", "ACTB"]  # NOTAGENE filtered out
    assert j["n_up"] == 2 and j["n_down"] == 2 and j["genes_in_dataset"] == len(GENES)
    assert j["prompt_tokens"] == 4 and j["new_tokens"] == 4 and j["stopped_on_end_token"] is True and j["truncated"] is False
    assert j["perturbation_text"].startswith("Drug name: Panobinostat")
    assert j["dataset"] == "tahoe" and j["kind"] == "drug" and "Research use only" in j["notice"]
    assert {"generate", "total"} <= set(j["seconds"])


def test_a_list_that_hit_the_token_limit_is_marked_truncated(client, monkeypatch):
    c, _, model = client
    monkeypatch.setattr(FakeModel, "generate", lambda self, **kw: torch.cat([kw["input_ids"], torch.tensor([[10, 11, 12, 13]])], dim=1))
    j = post(c).json()
    assert j["truncated"] is True and j["stopped_on_end_token"] is False


def test_predict_uses_card_sampling_defaults(client):
    c, tok, model = client
    post(c)
    kw = FakeModel.kwargs
    assert kw["do_sample"] is True and kw["temperature"] == 0.7 and kw["max_new_tokens"] == 1024
    assert kw["eos_token_id"] == [1, 2]


def test_predict_sampling_overrides_pass_through(client):
    c, *_ = client
    post(c, temperature=0.3, max_new_tokens=64, seed=1)
    kw = FakeModel.kwargs
    assert kw["temperature"] == 0.3 and kw["max_new_tokens"] == 64


def test_predict_wraps_turn_and_does_not_add_special_tokens(client):
    c, *_ = client
    FakeTok.seen.clear()
    post(c)
    text, add_special = FakeTok.seen[-1]
    assert text.startswith("<bos><|turn>user\n") and text.endswith("<turn|>\n<|turn>model\n") and add_special is False


def test_predict_prompt_has_template_sections(client):
    c, *_ = client
    p = post(c, include_prompt=True).json()["prompt"]
    assert p.startswith(core.PREAMBLE) and "\nSource: " in p and "\nMean Global prediction: " in p and p.endswith("Target: ")


def test_prompt_omitted_by_default(client):
    c, *_ = client
    assert "prompt" not in post(c).json()


def test_predict_top_changes_signs(client):
    c, *_ = client
    j = post(c).json()
    assert j["top_changes"]["up"], "the stand-in decoder raises 4 genes, so there must be rises"
    assert all(x["lfc"] > 0 for x in j["top_changes"]["up"])
    assert all(x["lfc"] < 0 for x in j["top_changes"]["down"])
    assert j["lfc_stats"]["max"] >= j["lfc_stats"]["min"]


def test_predict_changes_are_optional_and_cover_every_listed_gene(client):
    c, *_ = client
    assert "changes" not in post(c).json()
    j = post(c, include_changes=True).json()
    assert [x["gene"] for x in j["changes"]] == j["up"] + j["down"]
    assert all(core.finite(x["lfc"]) for x in j["changes"])


def test_predict_gene_knockdown_uses_kg_sentence(client):
    c, *_ = client
    r = c.post("/predict", json={"dataset": "k562", "perturbation": {"kind": "gene", "gene": "myc"}, "include_prompt": True})
    assert r.status_code == 200 and "Gene knockdown: MYC is a transcription factor." in r.json()["prompt"]


def test_predict_combination_knockdown(client):
    c, *_ = client
    r = c.post("/predict", json={"dataset": "norman", "perturbation": {"kind": "gene", "genes": ["MYC", "TP53"]}, "include_prompt": True})
    p = r.json()["prompt"]
    assert r.status_code == 200 and p.count("Gene knockdown:") == 2


def test_predict_cytokine(client):
    c, *_ = client
    r = c.post("/predict", json={"dataset": "parse", "perturbation": {"kind": "cytokine", "gene": "IFNG"}, "include_prompt": True})
    assert r.status_code == 200 and "IFNG IFNG encodes interferon gamma." in r.json()["prompt"]


def test_predict_clinical(client):
    c, *_ = client
    r = c.post("/predict", json={"dataset": "tisch", "perturbation": {"kind": "clinical", "text": "anti-PD-1"}})
    assert r.status_code == 200


def test_predict_cell_idx_changes_source(client):
    c, *_ = client
    a = post(c, cell_idx=0, include_prompt=True).json()["prompt"]
    b = post(c, cell_idx=1, include_prompt=True).json()["prompt"]
    assert a != b


def test_empty_model_output_still_returns_a_valid_response(client):
    c, tok, _ = client
    tok.out = ""
    j = post(c).json()
    assert j["up"] == [] and j["down"] == []
    assert j["top_changes"]["up"] == [] or all(x["lfc"] > 0 for x in j["top_changes"]["up"])


def test_garbage_model_output_is_ignored(client):
    c, tok, _ = client
    tok.out = "hello world +- -+ <unk> 12345"
    j = post(c).json()
    assert j["up"] == [] and j["down"] == []


# ---------------------------------------------------------------- validation

def test_unknown_dataset_404(client):
    c, *_ = client
    assert post(c, dataset="nope").status_code == 404


def test_cell_idx_out_of_range_422(client):
    c, *_ = client
    r = post(c, cell_idx=3)
    assert r.status_code == 422 and "out of range" in r.json()["detail"]


def test_negative_cell_idx_422(client):
    c, *_ = client
    assert post(c, cell_idx=-1).status_code == 422


def test_kind_dataset_mismatch_422(client):
    c, *_ = client
    r = post(c, dataset="k562")
    assert r.status_code == 422 and "gene" in r.json()["detail"]


@pytest.mark.parametrize("field", ["name", "smiles", "concentration"])
def test_drug_missing_field_422(client, field):
    c, *_ = client
    pert = {k: v for k, v in DRUG.items() if k != field}
    assert post(c, perturbation=pert).status_code == 422


def test_bad_concentration_422(client):
    c, *_ = client
    assert post(c, perturbation={**DRUG, "concentration": "lots"}).status_code == 422


def test_unknown_gene_422(client):
    c, *_ = client
    r = c.post("/predict", json={"dataset": "k562", "perturbation": {"kind": "gene", "gene": "NOTREAL"}})
    assert r.status_code == 422 and "NOTREAL" in r.json()["detail"]


@pytest.mark.parametrize("over", [{"temperature": 0}, {"temperature": 2}, {"max_new_tokens": 1}, {"max_new_tokens": 99999}, {"top_n": 0}, {"top_n": 500}, {"seed": -1}])
def test_out_of_range_numbers_422(client, over):
    c, *_ = client
    assert post(c, **over).status_code == 422


def test_bad_kind_422(client):
    c, *_ = client
    assert post(c, perturbation={"kind": "magic"}).status_code == 422


def test_too_many_genes_422(client):
    c, *_ = client
    r = c.post("/predict", json={"dataset": "norman", "perturbation": {"kind": "gene", "genes": ["A"] * 5}})
    assert r.status_code == 422


def test_oversized_text_fields_422(client):
    c, *_ = client
    assert post(c, perturbation={**DRUG, "smiles": "C" * 700}).status_code == 422


def test_missing_body_422(client):
    c, *_ = client
    assert c.post("/predict", json={}).status_code == 422


def test_method_not_allowed(client):
    c, *_ = client
    assert c.get("/predict").status_code == 405


def test_prompt_over_context_is_refused(client, monkeypatch):
    c, tok, _ = client
    monkeypatch.setattr(FakeTok, "__call__", lambda self, text, **k: Enc(input_ids=torch.zeros((1, 16000), dtype=torch.long)))
    r = post(c)
    assert r.status_code == 422 and "16K" in r.json()["detail"]


# ---------------------------------------------------------------- failures and bookkeeping

def test_generation_failure_is_500_and_counted(client):
    c, _, model = client
    model.boom = True
    r = post(c)
    assert r.status_code == 500 and "cuda oom" in r.json()["detail"]
    assert c.get("/health").json()["errors"] == 1


def test_call_counter_increments(client):
    c, *_ = client
    post(c); post(c)
    assert c.get("/health").json()["calls"] == 2


def test_cors_allows_the_explorer_origin(client):
    c, *_ = client
    r = c.get("/health", headers={"Origin": "http://localhost:4330"})
    assert r.headers["access-control-allow-origin"] in ("*", "http://localhost:4330")


def test_sources_route_never_fails_the_page(client, monkeypatch):
    c, *_ = client
    monkeypatch.setattr(server.sources, "all_sources", lambda: {"fetched_at": "x", "model": {"ok": False}, "tahoe": {"ok": False}, "cellxgene": {"ok": False}})
    assert c.get("/sources").status_code == 200


# ---------------------------------------------------------------- the real decoder class

def test_decoder_never_predicts_negative_expression():
    D = core.make_decoder_class()
    torch.manual_seed(0)
    dec = D(12, [16, 8]).eval()
    feats = torch.randn(200, 12) * 3
    ctrl = torch.rand(200) * 5 + 0.01
    out = dec(feats, ctrl)
    assert torch.isfinite(out).all() and (ctrl.view(-1, 1) + out >= -1e-4).all()


def test_decoder_output_shape():
    D = core.make_decoder_class()
    dec = D(12, [8]).eval()
    assert dec(torch.randn(5, 12), torch.rand(5) + 0.1).shape == (5, 1)


def test_reconstruct_leaves_unlisted_genes_at_baseline():
    base = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    ctrl = base - 0.5
    pred, lfc, up, down = core.reconstruct("+MYC -TP53", [g for g in GENES], ctrl, base, fake_decoder)
    assert up == ["MYC"] and down == ["TP53"]
    assert pred[0] == pytest.approx(1.25) and pred[1] == pytest.approx(2.25)
    assert (pred[2:] == base[2:]).all() and (lfc[2:] == 0.5).all()


def test_reconstruct_with_no_genes_returns_baseline():
    base = np.ones(8, dtype=np.float32)
    pred, lfc, up, down = core.reconstruct("nothing useful", GENES, base * 0.5, base, fake_decoder)
    assert (pred == base).all() and up == [] and down == []


# ---------------------------------------------------------------- gene card route
def test_gene_route_returns_a_card(client, monkeypatch):
    c = client[0]
    monkeypatch.setattr(server.sources, "gene_card", lambda sym: {"symbol": sym, "name": "x", "summary": "y"})
    r = c.get("/gene/myc")
    assert r.status_code == 200 and r.json()["symbol"] == "MYC"


def test_gene_route_404_for_unknown(client, monkeypatch):
    c = client[0] if isinstance(client, tuple) else client
    monkeypatch.setattr(server.sources, "gene_card", lambda sym: None)
    r = c.get("/gene/ZZZZ9")
    assert r.status_code == 404 and "ZZZZ9" in r.json()["detail"]


def test_gene_route_422_for_junk(client):
    c = client[0] if isinstance(client, tuple) else client
    assert c.get("/gene/not a gene!").status_code in (404, 422)
    assert c.get("/gene/%3Cscript%3E").status_code == 422


def test_gene_route_503_when_the_source_is_down(client, monkeypatch):
    c = client[0] if isinstance(client, tuple) else client
    def boom(sym): raise OSError("offline")
    monkeypatch.setattr(server.sources, "gene_card", boom)
    r = c.get("/gene/MYC")
    assert r.status_code == 503 and "could not be reached" in r.json()["detail"]
