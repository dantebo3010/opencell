import numpy as np
import pytest

import core

GENES = ["MYC", "TP53", "GAPDH", "ACTB", "HBG1", "CD3E", "IL2"]


# ---------------------------------------------------------------- prompt template

def test_preamble_is_verbatim_from_the_model_card():
    assert core.PREAMBLE.startswith("Examine how the single-cell sample, captured in 'Source:'")
    assert "predict the residual from that mean to the true final expression." in core.PREAMBLE
    assert "'Mean Global prediction:'" in core.PREAMBLE


def test_turn_wrapper_matches_gemma4_format():
    assert core.wrap_turn("X") == "<bos><|turn>user\nX<turn|>\n<|turn>model\n"


def test_prompt_sections_are_in_order_with_exact_labels():
    ctrl = np.array([5, 4, 3, 2, 1, 0, 0], dtype=np.float32)
    base = np.array([1, 2, 3, 4, 5, 0, 0], dtype=np.float32)
    p = core.build_prompt("Drug name: X", GENES, ctrl, base)
    i = [p.index(s) for s in (core.PREAMBLE, "Drug name: X", "Source: ", "Mean Global prediction: ", "Target: ")]
    assert i == sorted(i)
    assert p.endswith("Target: ")
    assert "Source: MYC TP53 GAPDH ACTB HBG1\n" in p
    assert "Mean Global prediction: HBG1 ACTB GAPDH TP53 MYC\n" in p


def test_no_system_prompt_or_thinking_token():
    p = core.wrap_turn(core.build_prompt("t", GENES, np.ones(7), np.ones(7)))
    assert "<|think|>" not in p and "system" not in p.lower().split("user")[0]


def test_top_genes_ranks_high_to_low_and_drops_zeros():
    v = np.array([0, 3, 1, 0, 2, 0, 0], dtype=np.float32)
    assert core.top_genes(v, GENES) == "TP53 HBG1 GAPDH"


def test_top_genes_respects_k():
    v = np.arange(7, 0, -1, dtype=np.float32)
    assert core.top_genes(v, GENES, k=3) == "MYC TP53 GAPDH"


def test_top_genes_all_zero_is_empty():
    assert core.top_genes(np.zeros(7), GENES) == ""


def test_top_genes_stable_on_ties():
    out = core.top_genes(np.ones(7), GENES).split()
    assert sorted(out) == sorted(GENES) and len(out) == 7


def test_top_genes_length_mismatch_raises():
    with pytest.raises(core.PromptError):
        core.top_genes(np.ones(3), GENES)


def test_top_genes_negative_values_excluded():
    v = np.array([-1, 2, -3, 0, 1, 0, 0], dtype=np.float32)
    assert core.top_genes(v, GENES) == "TP53 HBG1"


# ---------------------------------------------------------------- baseline

def test_baseline_is_control_plus_mean_delta_floored_at_zero():
    ctrl = np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    md = {"myc": 0.5, "TP53": -2.0, "GAPDH": 0, "ACTB": 0, "HBG1": 0, "CD3E": 0, "IL2": 0}
    b = core.mean_shift_baseline(ctrl, GENES, md)
    assert b[0] == pytest.approx(1.5) and b[1] == 0.0 and b.dtype == np.float32


def test_baseline_missing_gene_raises():
    with pytest.raises(core.PromptError, match="no mean delta"):
        core.mean_shift_baseline(np.ones(7), GENES, {"MYC": 0.1})


def test_baseline_never_negative():
    md = {g: -100.0 for g in GENES}
    assert (core.mean_shift_baseline(np.ones(7), GENES, md) >= 0).all()


# ---------------------------------------------------------------- perturbation text

KG = {"MYC": "MYC is a transcription factor. ", "IFNG": "IFNG encodes interferon gamma.", "TP53": "TP53 is a tumour suppressor."}


def test_drug_text_format():
    t = core.perturbation_text("drug", name="Panobinostat", smiles="CC", concentration="0.5 uM")
    assert t == "Drug name: Panobinostat\nDrug SMILES: CC\nConcentration: 0.5 uM"


@pytest.mark.parametrize("kw", [
    dict(name="", smiles="C", concentration="1 uM"),
    dict(name="X", smiles="", concentration="1 uM"),
    dict(name="X", smiles="C", concentration=""),
    dict(name="X", smiles="C"),
])
def test_drug_missing_field_rejected(kw):
    with pytest.raises(core.PromptError):
        core.perturbation_text("drug", **kw)


@pytest.mark.parametrize("conc", ["0.5", "uM", "high", "1"])
def test_concentration_needs_number_and_unit(conc):
    with pytest.raises(core.PromptError, match="unit"):
        core.perturbation_text("drug", name="X", smiles="C", concentration=conc)


@pytest.mark.parametrize("conc", ["0.5 uM", "10 nM", "1µM", "5 mg/kg"])
def test_good_concentrations_accepted(conc):
    assert conc in core.perturbation_text("drug", name="X", smiles="C", concentration=conc)


def test_gene_text_uses_kg_sentence_not_bare_symbol():
    t = core.perturbation_text("gene", gene="myc", kg=KG)
    assert t == "Gene knockdown: MYC is a transcription factor."


def test_gene_combo_writes_each_in_full_one_after_another():
    t = core.perturbation_text("gene", genes=["MYC", "TP53"], kg=KG)
    assert t.split("\n") == ["Gene knockdown: MYC is a transcription factor.", "Gene knockdown: TP53 is a tumour suppressor."]


def test_gene_without_kg_sentence_rejected():
    with pytest.raises(core.PromptError, match="NOPE"):
        core.perturbation_text("gene", gene="nope", kg=KG)


def test_gene_none_given_rejected():
    with pytest.raises(core.PromptError):
        core.perturbation_text("gene", kg=KG)


def test_cytokine_is_gene_name_then_sentence():
    assert core.perturbation_text("cytokine", gene="ifng", kg=KG) == "IFNG IFNG encodes interferon gamma."


def test_cytokine_unknown_rejected():
    with pytest.raises(core.PromptError):
        core.perturbation_text("cytokine", gene="zzz", kg=KG)


def test_clinical_is_plain_text():
    assert core.perturbation_text("clinical", text="  anti-PD-1  ") == "anti-PD-1"


def test_clinical_empty_rejected():
    with pytest.raises(core.PromptError):
        core.perturbation_text("clinical", text="  ")


def test_unknown_kind_rejected():
    with pytest.raises(core.PromptError, match="unknown"):
        core.perturbation_text("vibes")


# ---------------------------------------------------------------- parsing

IDX = {g: i for i, g in enumerate(GENES)}


def test_parse_splits_up_and_down_in_rank_order():
    up, down = core.parse_genes("+MYC -TP53 +GAPDH -ACTB", IDX)
    assert up == ["MYC", "GAPDH"] and down == ["TP53", "ACTB"]


def test_parse_drops_genes_outside_the_dataset():
    up, down = core.parse_genes("+MYC +NOTAGENE -FAKE1 -TP53", IDX)
    assert up == ["MYC"] and down == ["TP53"]


def test_parse_is_case_insensitive_on_symbols():
    up, _ = core.parse_genes("+myc", IDX)
    assert up == ["MYC"]


def test_parse_dedupes_repeated_genes():
    up, down = core.parse_genes("+MYC +MYC -MYC -MYC", IDX)
    assert up == ["MYC"] and down == ["MYC"]


def test_parse_ignores_unsigned_and_short_tokens():
    assert core.parse_genes("MYC + - TP53 ++MYC", IDX) == ([], [])


def test_parse_handles_newlines_and_extra_spaces():
    up, down = core.parse_genes("  +MYC\n-TP53\t+ACTB  ", IDX)
    assert up == ["MYC", "ACTB"] and down == ["TP53"]


def test_parse_empty_text():
    assert core.parse_genes("", IDX) == ([], [])


def test_parse_garbage_text_does_not_crash():
    assert core.parse_genes("<unk> ??? +-+ -+ \x00", IDX) == ([], [])


# ---------------------------------------------------------------- decoder features

def test_features_shape_and_task_one_hot():
    rows, order = core.decoder_features(["MYC", "TP53"], ["ACTB"])
    assert order == ["MYC", "TP53", "ACTB"]
    assert all(len(r) == 12 for r in rows)
    assert rows[0][:4] == [1.0, 0.0, 2.0, 1.0]
    assert rows[1][:4] == [1.0, 1.0, 2.0, 1.0]
    assert rows[2][:4] == [0.0, 0.0, 2.0, 1.0]
    assert rows[0][4:] == [0.0] * 7 + [1.0]


def test_features_empty():
    assert core.decoder_features([], []) == ([], [])


# ---------------------------------------------------------------- scoring

def test_pearson_perfect_and_inverse():
    a = [1, 2, 3, 4]
    assert core.pearson(a, a) == pytest.approx(1.0)
    assert core.pearson(a, [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_pearson_constant_vector_is_zero_not_nan():
    assert core.pearson([1, 1, 1], [1, 2, 3]) == 0.0


def test_pearson_length_mismatch_raises():
    with pytest.raises(ValueError):
        core.pearson([1, 2], [1, 2, 3])


def test_pearson_needs_two_points():
    with pytest.raises(ValueError):
        core.pearson([1], [1])


def test_top_changes_orders_and_splits_by_sign():
    lfc = np.array([0.5, -0.7, 0.0, 0.2, -0.1, 0.9, 0.0])
    t = core.top_changes(lfc, GENES, n=2)
    assert [x["gene"] for x in t["up"]] == ["CD3E", "MYC"]
    assert [x["gene"] for x in t["down"]] == ["TP53", "HBG1"]


def test_top_changes_zero_change_not_listed():
    t = core.top_changes(np.zeros(7), GENES)
    assert t == {"up": [], "down": []}


def test_gene_changes_keeps_every_listed_gene_in_model_order():
    lfc = np.array([0.5, -0.7, 0.0, 0.2, -0.1, 0.9, 0.0])
    changes = core.gene_changes(lfc, GENES, ["CD3E", "MYC"], ["TP53", "HBG1"])
    assert changes == [
        {"gene": "CD3E", "lfc": 0.9},
        {"gene": "MYC", "lfc": 0.5},
        {"gene": "TP53", "lfc": -0.7},
        {"gene": "HBG1", "lfc": -0.1},
    ]


def test_gene_changes_empty_when_nothing_was_listed():
    assert core.gene_changes(np.ones(7), GENES, [], []) == []


def test_rank_overlap():
    assert core.rank_overlap(["A", "B", "C"], ["C", "B", "X"], k=3) == pytest.approx(2 / 3)
    assert core.rank_overlap([], ["A"], k=5) == 0.0


@pytest.mark.parametrize("s,ok", [("MYC", True), ("HLA-DRB1", True), ("C1orf1", False), ("", False), ("A" * 40, False), ("my c", False)])
def test_valid_gene_symbol(s, ok):
    assert core.valid_gene_symbol(s) is ok


def test_finite():
    assert core.finite(1.5) and not core.finite(float("nan")) and not core.finite("x") and not core.finite(None)


def test_dataset_kinds_cover_all_thirteen_shipped_decoders():
    assert set(core.DATASET_KIND) == {"tahoe", "l1000", "emeraldbay", "sciplex", "k562", "hepg2", "jurkat", "rpe1", "vcc", "norman", "parse", "dong", "tisch"}
    assert set(core.DATASET_KIND.values()) == {"drug", "gene", "cytokine", "clinical"}
