# Step 5 evaluation — Shrine Bowl (coupled-HMM)

- generated_by: src/07_evaluate.py
- seed: 42
- K: OL=3, DL=4 (forced by Conor)
- folds: 1 fold(s) over 1 year(s) (merged: [])
- window: bins [0, 1, 2, 3] (contact .. +0.4 s)

## Outcome prediction (no-leakage forward-filtered features)

| role | feature set | model | ROC-AUC | Brier | log-loss | n | fold mode |
|---|---|---|---|---|---|---|---|
| OL | static | logistic | 0.785714 | 0.183278 | 0.540658 | 54 | in_sample_single_fold |
| OL | static | hgb | 0.880495 | 0.171095 | 0.528129 | 54 | in_sample_single_fold |
| OL | coupled_state | logistic | 0.934066 | 0.105507 | 0.334056 | 54 | in_sample_single_fold |
| OL | coupled_state | hgb | 0.902473 | 0.157449 | 0.492003 | 54 | in_sample_single_fold |
| OL | combined | logistic | 0.975275 | 0.076865 | 0.266227 | 54 | in_sample_single_fold |
| OL | combined | hgb | 0.93956 | 0.144783 | 0.468093 | 54 | in_sample_single_fold |
| DL | static | logistic | 0.738437 | 0.192089 | 0.562894 | 52 | in_sample_single_fold |
| DL | static | hgb | 0.877193 | 0.151997 | 0.472148 | 52 | in_sample_single_fold |
| DL | coupled_state | logistic | 0.899522 | 0.128046 | 0.40281 | 52 | in_sample_single_fold |
| DL | coupled_state | hgb | 0.916268 | 0.150343 | 0.470051 | 52 | in_sample_single_fold |
| DL | combined | logistic | 0.992026 | 0.061444 | 0.237541 | 52 | in_sample_single_fold |
| DL | combined | hgb | 0.931419 | 0.130777 | 0.424918 | 52 | in_sample_single_fold |

## Transition hypotheses (pre-registered in hypotheses.md)

| id | OL state | DL state | observed | marginal | p (shuffle) | Holm p | CI (wider) |
|---|---|---|---|---|---|---|---|
| H1 | 2 | 3 | 0.089616 | 0.260297 | 1.0 | 1.0 | [0.061418, 0.118509] |
| H2 | 0 | 0 | 0.274351 | 0.285338 | 0.5 | 1.0 | [0.233763, 0.309677] |
| H3 | 1 | 2 | 0.266364 | 0.302801 | 0.86 | 1.0 | [0.206484, 0.329325] |

## Coupled-vs-uncoupled log-likelihood gain

- observed gain (in-sample): 0.012408
- null (rep-level pairing shuffle, n=500): p=0.084, null 95% range [-0.161927, 0.047342]

## QC notes

- fold 0: n_train=0 n_val=86 disjoint_ol=True disjoint_dl=True
- OL single-chain: finite=True; transition row-sum max dev=0.00e+00
- DL single-chain: finite=True; transition row-sum max dev=0.00e+00
- coupled T_OL: finite=True; row-sum max dev=2.22e-16
- coupled T_DL: finite=True; row-sum max dev=2.22e-16
- OL state shares: [0.408701, 0.360114, 0.231185]
- DL state shares: [0.276913, 0.164497, 0.293744, 0.264846]

