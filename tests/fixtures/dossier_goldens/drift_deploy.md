# Evolution dossier (maintainer-local review)

## How the deployed candidate was selected
- val_aggregate: 0.7000 (seed 0.3000, Δ +0.4000)
- candidate 1 of 2 explored
- discovered after 12 metric calls
- selection: {'strategy': 'val-argmax'}
- lineage depth: 1 step(s) from seed

## ⚠ Pre-GEPA baseline drift
The live baseline differs from GEPA's seed; the changes below are NOT from search. Reconcile before trusting the deploy diff.
```diff
--- live_baseline
+++ gepa_seed
@@ -1 +1 @@
-live.
+seed.
```

## Deploy diff (live baseline → deployed)
```diff
--- live_baseline
+++ deployed
@@ -1 +1,2 @@
-live.
+seed.
+new rule.
```

_Shows what changed and how the candidate was selected. It does not claim which individual change caused which behavior._
