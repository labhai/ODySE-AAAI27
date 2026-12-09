<h1 align="center">ODySE</h1>
<h3 align="center">Evidence-Selected Minority-Aware Ranking for Pluralistic Preferences</h3>

<p align="center">
  Yujin Park<sup>1</sup>, Haejun Chung<sup>1*</sup>, Ikbeom Jang<sup>2*</sup><br>
  <sup>1</sup>Hanyang University &nbsp;·&nbsp; <sup>2</sup>Hankuk University of Foreign Studies &nbsp;·&nbsp; <sup>*</sup>corresponding authors
</p>

<p align="center">
  <b>AAAI 2027</b> &nbsp;|&nbsp;
  <a href="https://yujinpark02.github.io/ODySE-AAAI27/">Project page</a> &nbsp;|&nbsp;
  Paper (link to be added) &nbsp;|&nbsp;
  Supplementary (link to be added)
</p>

<p align="center"><img src="docs/static/images/figure_v3.png" width="85%" alt="ODySE overview"></p>

Official implementation of **ODySE** (*Orthogonal Dyadic Signal Estimation*). A single population ranking can
fit aggregate judgments while hiding coherent minority preferences, whereas per-rater models overfit sparse
feedback. ODySE fits **regularised prototype-level residuals around a shared population anchor** and admits
**more flexible reward representations only when held-out evidence supports them**.

* **Controlled simulation** (six image pools × four disagreement regimes × ten seeds): highest mean worst-group
  Kendall τ among the evaluated methods (.723 vs .602 for HJA) with population τ close to pooled BT (.747 vs .751).
* **Human study** (55 raters, 9,900 judgments): prototype residuals lower held-out NLL for the high-opposition
  cohort and the worst-20 % rater tail relative to a consensus baseline; the rater-macro NLL contrast is
  **inconclusive**. We do **not** claim to have identified stable human preference groups.

Everything in this repository reproduces numbers in the paper; [`PAPER_CODE_MAP.md`](PAPER_CODE_MAP.md) lists, for each
equation / table / hyper-parameter, where it lives in the code.

---

## Installation

```bash
git clone https://github.com/yujinPark02/ODySE-AAAI27.git && cd ODySE
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # numpy, scipy, pandas, scikit-learn
pip install -e ".[ja-bt]"        # optional: PyTorch, only needed for the JA-BT baseline
pip install -e ".[dev]" && pytest   # 15 fast tests, no datasets needed
```

## Quick start

```python
from dataclasses import replace
from odyse.dgp import DGPConfig, generate_world
from odyse.odyse import fit_odyse
from odyse.evaluation import evaluate

cfg = DGPConfig(n_items=300, n_raters=200, comparisons_per_rater=150, base_dim=16, rich_dim=64,
                groups=4, group_proportions=(.1, .3, .3, .3), alpha=1.6,
                regime="rich_only", contamination=0.0, seed=100)   # "feature-visible" regime
world = generate_world(cfg)                       # synthetic item geometry; see data/README.md for real pools
fit = fit_odyse(world, rank=4)                    # M_ref + evidence-gated flexible candidates
print(fit["selected_model"])                      # feature_reference | orthogonal_latent | cluster_bt | mixture_bt_em
print(evaluate(world, fit["population_theta"], fit["group_theta"], fit["responsibilities"]))
```

## Reproducing the paper

### Table 1 — controlled simulation (Sec. 5.1)

Needs the six frozen-feature pools (see [`data/README.md`](data/README.md)).

```bash
python scripts/run_simulation.py --data-root data/processed --workers 32 --out results/simulation.csv
python scripts/summarize_simulation.py results/simulation.csv
```

`--synthetic` runs the same pipeline on synthetic item geometry without any download (a smoke test; numbers
will not match the paper). The scripts pin BLAS to one thread per worker; **bit-identical** results require this
(`OMP_NUM_THREADS=1`), otherwise last-digit floating-point drift can flip a near-tie in the gate.
Our reference run is in [`results/table1_reproduction.csv`](results/table1_reproduction.csv).

### Tables 2–3 — human study (Sec. 5.2)

Runs out-of-the-box from the anonymised release in [`data/human_study/`](data/human_study/README.md):

```bash
python scripts/run_human_study.py --data data/human_study --out results/human_study.json
```

Expected output (point estimates match the paper exactly):

| | Bayesian-CJ | Human MEH | ODySE `M_ref` |
|---|---|---|---|
| High-opposition cohort NLL | .5995 | .5847 | **.5821** |
| Worst-20 % rater NLL | .6515 | .6585 | **.6430** |
| Rater-macro NLL | .5427 | .5439 | **.5373** |
| Rater-macro Brier | .1830 | .1814 | **.1800** |

Consensus-miss recall in the cohort: 70 / 310 / 221 of 1,030 misses (Table 3).
Bootstrap interval endpoints can differ in the third decimal from the paper (different resampling seed/implementation);
the qualitative conclusions are unchanged: the macro-NLL interval includes zero.

## How the code maps onto the method

| Paper | Code |
|---|---|
| Prototype discovery & routing (Sec. 4.1, S2.1) | [`odyse/reference.py`](odyse/reference.py), [`odyse/models/multi_annotator.py`](odyse/models/multi_annotator.py), [`odyse/models/clustering.py`](odyse/models/clustering.py) |
| Reference `M_ref`, Eqs. (3)–(5), empirical-Bayes precision | [`odyse/models/rwbt_residual.py`](odyse/models/rwbt_residual.py) |
| Orthogonal item-space candidate (Sec. 4.1, S2.2) | [`odyse/flexible/orthogonal_latent.py`](odyse/flexible/orthogonal_latent.py) |
| Cluster-BT / Mixture-BT-EM candidates | [`odyse/baselines/estimators.py`](odyse/baselines/estimators.py) |
| Evidence gate, Eq. (7), Alg. 1 (Sec. 4.2, S2.3) | [`odyse/gate.py`](odyse/gate.py), [`odyse/odyse.py`](odyse/odyse.py) |
| Simulation DGPs & partitions (Sec. 5.1, S3.1) | [`odyse/dgp/simulation.py`](odyse/dgp/simulation.py), [`odyse/dgp/geometry.py`](odyse/dgp/geometry.py) |
| `τ_worst`, `τ_global`, Eqs. (1)–(2) | [`odyse/evaluation.py`](odyse/evaluation.py) |
| Ten baselines of Table 1 | [`odyse/baselines/`](odyse/baselines) |
| Human study, calibration, cohort metrics (Sec. 5.2, S4) | [`odyse/human/study.py`](odyse/human/study.py) |

## Things to know (where the implementation is more specific than the prose)

* **Unmatched groups.** `τ_worst` uses Hungarian matching. If an estimator returns fewer components than there are
  planted groups, an unmatched group is scored with the estimator's *population* ranking, so the minimum is always
  taken over all planted groups (`odyse/evaluation.py`). A shared-ranking baseline is therefore scored against every group.
* **Orthogonal candidate enters only if used.** The orthogonal item-space model selects its own latent rank
  `r ∈ {0,…,4}` on internal edges; if it picks `r = 0` it is identical to a feature-only model and is not added to the
  gate's candidate pool (so the audit contains only Cluster-BT and Mixture-BT-EM in that case).
* **HJA** in Table 1 is the *two-step* (SVD) implementation of heterogeneous judge-aware ranking, not the joint
  gradient-trained variant. **Parsimonious MEH** is the Lasso-based per-annotator formulation with the sparsity level chosen
  on held-out log-loss along a 3-point path; its group scores average per-annotator potentials over K = 4 discovered clusters.
* **Simulation uses uniform observation weights** (`w_n = 1`); reliability weighting is active only in the human study.
* **Human-study reliability weights.** The release contains no timestamps, so the chronological *fatigue* term of
  `w_n` cannot be recomputed; `run_human_study.py` therefore reads the saved per-rater weights
  ([`data/human_study/reliability_weights.csv`](data/human_study/reliability_weights.csv)). The five other diagnostics
  are reproduced to machine precision (`--recompute-reliability` uses file order for the fatigue term).
* **Not included:** the live acquisition server / participant GUI and the raw Prolific records. Proposition 1 is a
  theoretical result (Supp. S6) and has no accompanying experiment code.
* **DeepDRiD** concatenates several pretrained feature blocks (Supp. S2.2). The loader uses whichever blocks it finds;
  with CLIP alone the DeepDRiD numbers will differ from the paper.

## Repository layout

```
odyse/            package (models, DGPs, candidates, gate, baselines, evaluation, human-study pipeline)
scripts/          run_simulation.py · summarize_simulation.py · run_human_study.py · extract_features.py
data/             README.md (how to obtain/build item features) · human_study/ (anonymised release)
results/          reference Table 1 reproduction
tests/            fast unit tests
docs/             project page (GitHub Pages)
```

## Citation

```bibtex
@inproceedings{park2027odyse,
  title     = {{ODySE}: Evidence-Selected Minority-Aware Ranking for Pluralistic Preferences},
  author    = {Park, Yujin and Chung, Haejun and Jang, Ikbeom},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code: MIT (see [`LICENSE`](LICENSE)). The image datasets (PARA, KonIQ-10k, LIVE Challenge, FIQS, DeepDRiD, LDCT-IQAC)
keep their original licences and are **not** redistributed here; the anonymised human-study responses are released for
research reproduction only.
# ODySE-AAAI27
