"""The comparison helpers behind compare_lengths.py, tested without a model or a server."""
import compare_lengths as cl


def resp(up=(), down=(), text="", changes=(), top=None, stats=None):
    return {
        "up": list(up), "down": list(down), "text": text,
        "changes": [{"gene": g, "lfc": v} for g, v in changes],
        "top_changes": top or {"up": [], "down": []},
        "lfc_stats": stats or {"mean_abs": 0.0, "max": 0.0, "min": 0.0},
    }


# ---------------------------------------------------------------- the request

def test_request_body_keeps_everything_but_the_length_fixed():
    pert = cl.perturbation("Panobinostat", "CC", "0.5 uM", None)
    short = cl.request_body("tahoe", pert, 1024, seed=7, cell_idx=2, top_n=50)
    long = cl.request_body("tahoe", pert, 4096, seed=7, cell_idx=2, top_n=50)
    assert short["max_new_tokens"] == 1024 and long["max_new_tokens"] == 4096
    assert {k: v for k, v in short.items() if k != "max_new_tokens"} == {k: v for k, v in long.items() if k != "max_new_tokens"}
    assert short["seed"] == 7 and short["cell_idx"] == 2 and short["include_changes"] is True


def test_request_body_omits_seed_when_not_set():
    body = cl.request_body("tahoe", cl.perturbation("X", "C", "1 uM", None), 1024)
    assert "seed" not in body


def test_gene_wins_over_drug_fields():
    assert cl.perturbation("Panobinostat", "CC", "0.5 uM", "myc") == {"kind": "gene", "gene": "MYC"}


# ---------------------------------------------------------------- reading an answer

def test_emitted_genes_keeps_order_and_drops_unknown():
    text = "+MYC -TP53 +NOTREAL -ACTB +MYC"
    assert cl.emitted_genes(text, {"MYC", "TP53", "ACTB"}) == [("+", "MYC"), ("-", "TP53"), ("-", "ACTB")]


def test_emitted_genes_ignores_unsigned_and_short_tokens():
    assert cl.emitted_genes("MYC + - ++MYC", {"MYC"}) == []


def test_first_genes_follows_the_written_order_not_up_then_down():
    r = resp(up=["MYC", "GAPDH"], down=["TP53"], text="+MYC -TP53 +GAPDH")
    assert cl.first_genes(r, 2) == ["MYC", "TP53"]
    assert cl.first_genes(r, 5) == ["MYC", "TP53", "GAPDH"]


def test_first_genes_falls_back_when_an_older_server_has_no_text():
    r = resp(up=["MYC", "GAPDH"], down=["TP53"])
    assert cl.first_genes(r, 2) == ["MYC", "GAPDH"]


# ---------------------------------------------------------------- list overlap

def test_rank_share_of_a_prefix_is_complete_and_in_place():
    short = ["A", "B", "C"]
    long = ["A", "B", "C", "D", "E"]
    s = cl.rank_share(short, long, k=5)
    assert s == {"k": 3, "shared": 3, "share": 1.0, "jaccard": 3 / 5, "same_position": 3}


def test_rank_share_counts_reordering():
    s = cl.rank_share(["A", "B"], ["B", "A"], k=2)
    assert s["shared"] == 2 and s["same_position"] == 0


def test_rank_share_disjoint_and_empty():
    assert cl.rank_share(["A"], ["B"], k=5)["share"] == 0.0
    assert cl.rank_share([], ["B"], k=5)["k"] == 0


# ---------------------------------------------------------------- value change

def test_change_deltas_counts_genes_that_moved():
    d = cl.change_deltas({"A": 1.0, "B": -2.0}, {"A": 1.0, "B": -2.5})
    assert d["compared"] == 2 and d["changed"] == 1
    assert d["max"] == 0.5 and d["median"] == 0.25


def test_change_deltas_reports_genes_only_one_run_has():
    d = cl.change_deltas({"A": 1.0, "B": 2.0}, {"A": 1.0})
    assert d["only_a"] == 1 and d["only_b"] == 0


def test_change_deltas_can_be_limited_to_the_first_genes():
    d = cl.change_deltas({"A": 1.0, "B": 2.0}, {"A": 1.5, "B": 2.0}, genes=["A"])
    assert d["compared"] == 1 and d["max"] == 0.5


def test_top_lfc_reads_both_sides():
    r = resp(top={"up": [{"gene": "A", "lfc": 1.5}], "down": [{"gene": "B", "lfc": -0.5}]})
    assert cl.top_lfc(r) == {"A": 1.5, "B": -0.5}


def test_changes_by_gene_reads_the_optional_list():
    r = resp(changes=[("A", 1.5), ("B", -0.5)])
    assert cl.changes_by_gene(r) == {"A": 1.5, "B": -0.5}


def test_stats_delta_compares_the_aggregates():
    a = resp(stats={"mean_abs": 0.2, "max": 1.0, "min": -0.5})
    b = resp(stats={"mean_abs": 0.25, "max": 0.9, "min": -0.5})
    assert cl.stats_delta(a, b) == {"mean_abs": 0.05, "max": 0.1, "min": 0.0}
