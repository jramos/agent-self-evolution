# Evolution dossier (maintainer-local review)

## How the deployed candidate was selected
- val_aggregate: 0.7000 (seed 0.3000, Δ +0.4000)
- candidate 1 of 2 explored
- discovered after 12 metric calls
- selection: {'strategy': 'val-argmax'}
- lineage depth: 1 step(s) from seed

## Deploy diff (live baseline → deployed)
The compiled floor replaced candidate 1 as this run's artifact (deployed, or saved as evolved_FAILED.md if a later check rejected it), so this diff is against the floor.
```diff
--- live_baseline
+++ deployed
@@ -1 +1,3 @@
 keep.
+
+floor rule.
```

## Content not found in the candidate

**Prose units, low lexical retention (1 of 2)**
```
Always lint.
```

_A lexical comparison of the live baseline and candidate text; it does not affect the decision._

_Shows what changed and how the candidate was selected. It does not claim which individual change caused which behavior._
