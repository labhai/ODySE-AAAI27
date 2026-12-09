"""Fast unit tests (synthetic geometry; no datasets required)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from dataclasses import replace

import numpy as np
import pytest

from odyse.baselines import BASELINES
from odyse.dgp import DGPConfig, generate_world
from odyse.evaluation import evaluate
from odyse.odyse import fit_odyse
from odyse.reference import fit_reference

SMALL = DGPConfig(n_items=100, n_raters=80, comparisons_per_rater=60, base_dim=8, rich_dim=24,
                  groups=4, group_proportions=(.1, .3, .3, .3), alpha=1.6, regime="rich_only",
                  contamination=0.0, knn_k=10, seed=100)


@pytest.fixture(scope="module")
def world():
    return generate_world(SMALL)


def test_world_partitions(world):
    cmp = world.comparisons
    assert set(np.unique(world.rater_split)) == {0, 1, 2}
    assert set(np.unique(cmp.split)) == {0, 1, 2}           # edge partitions E0/E1/E2
    assert world.group_theta.shape == (4, SMALL.n_items)
    assert world.genuine.all()


def test_contamination_counts():
    w = generate_world(replace(SMALL, n_raters=200, contamination=.15))
    counts = np.bincount(w.rater_group[w.genuine])
    assert (~w.genuine).sum() == 30                      # 30 contaminants + 170 genuine raters
    assert sorted(counts.tolist()) == [17, 51, 51, 51]   # group counts 17/51/51/51


def test_reference_beats_pooled_on_feature_visible(world):
    ref = fit_reference(world)
    pooled = BASELINES["pooled_bt"](world)
    m_ref = evaluate(world, ref["population_theta"], ref["group_theta"], ref["responsibilities"])
    m_pool = evaluate(world, pooled["population_theta"], pooled["group_theta"])
    assert m_ref["worst_tau"] > m_pool["worst_tau"] + 0.1
    assert m_ref["global_tau"] > m_pool["global_tau"] - 0.1   # population fidelity is retained


def test_odyse_output_contract(world):
    out = fit_odyse(world, rank=2, return_audits=True)
    assert out["selected_model"] in {"feature_reference", "orthogonal_latent", "cluster_bt", "mixture_bt_em"}
    assert out["group_theta"].shape[1] == SMALL.n_items
    # the orthogonal candidate enters the pool only when its internal rank selection chose r > 0
    assert {"cluster_bt", "mixture_bt_em"} <= set(out["audits"]) <= {"orthogonal_latent", "cluster_bt", "mixture_bt_em"}
    # eligibility rule: a flexible family is selected only if its LCB_.05 gain is positive
    if out["selected_model"] != "feature_reference":
        assert out["audits"][out["selected_model"]]["lcb"] > 0


@pytest.mark.parametrize("name", [n for n in BASELINES if n != "ja_bt"])
def test_baselines_run(world, name):
    out = BASELINES[name](world, 2)
    assert out["population_theta"].shape == (SMALL.n_items,)
    assert np.isfinite(out["group_theta"]).all()


def test_evaluate_scores_unmatched_groups_with_population_ranking(world):
    # a single shared ranking must be scored against EVERY planted group
    pooled = BASELINES["pooled_bt"](world)
    m = evaluate(world, pooled["population_theta"], pooled["group_theta"])
    assert m["worst_tau"] <= m["average_group_tau"] <= 1.0


def test_human_partition_is_a_disjoint_cover():
    from odyse.human.study import load_study, partition
    d = load_study("data/human_study")
    tr, te = partition(d.events, 0)
    assert len(d.events) == 9900 and len(d.raters) == 55
    assert len(tr) + len(te) == 9900 and {e.row for e in tr}.isdisjoint({e.row for e in te})
    assert (len(tr), len(te)) == (7947, 1953)
