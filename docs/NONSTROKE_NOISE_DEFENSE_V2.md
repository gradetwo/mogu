# Non-stroke noise defense v2: character-prior cleaning + Vision Noise Curator

This document maps the design in `nonstroke_noise_defense_design_20261226.md`
(§3/§4/§6) onto the current `mogu@dev` code base.  It is a living
operations note: update it whenever thresholds, call sites, or known gaps change.

## 1. What is wired where

| Layer | Module / entry point | Purpose |
|---|---|---|
| Character prior assembly | `src/mogu/corpus/char_prior.py` | Loads frozen `char_prior_snapshot.jsonl`, merges chassis stroke-count anchor + Stage 3 component boxes, applies double-sided mask constraints |
| Snapshot builder | `src/mogu/corpus/char_prior_snapshot.py` + `mogu corpus build-char-prior-snapshot` | Builds JSONL from L0 chassis + Stage 3 lake parquet/JSONL |
| Stage 0/1 integration | `src/mogu/corpus/stage01.py` (`compute_stage0_from_crop(..., char_prior=)`, `extract_stage1_from_mask(..., prior_decision=)`) | Prior cleaning after border-fragment strip; diagnostics written to `metrics_json`; Stage 1 records `prior_decision` and `prior_under_stroke` in `structural_json` |
| CLI flag | `mogu corpus stage0|stage1|stage01 --char-prior-snapshot <path>` | Auto-detects `os/v2/layer0_structural/char_prior_snapshot.jsonl` when present |
| Vision agent role | `src/mogu/vision/roles/noise_curator.py` + `rubrics/noise_curator_1.0.md` | `run_noise_curator()` calls the configured VLM, validates `agent-verdict/1.0`, and enforces mask hard constraints |
| Vision CLI | `mogu noise-curator --image ... --char ... --script ... --out ... [--cleaned-mask ...]` | Single-glyph manual/queued audit; writes verdict + audit JSON sidecar |
| Risk triage | `needs_noise_review()` in `noise_curator.py` | Deterministic high-risk rules for tiered vision review |

## 2. Character prior semantics

- Anchor priority: `chassis_10k.jsonl` `stroke_count` > snapshot `stroke_count` >
  no prior.  Stage 3 `stroke_count_prior` is stored only in
  `polluted_stat_reference` with `stat_prior_polluted=true` and never used as a
  hard upper/lower bound.
- Script tolerance (`SCRIPT_PRIOR_LIMITS`):
  - kai/clerical/seal/weibei: `Δup=1, Δdown=1` (`strict`)
  - running: `Δup=2, Δdown=0` (`medium`)
  - cursive: `Δup=2, Δdown=0` (`weak`; only isolated far specks removed)
- Component protection: detached component inside a prior component box (or the
  padded main-ink bbox when boxes are absent) and close to the main ink is kept
  as a genuine dot.  Those ids are persisted as `prior_protected_component_ids`.
- Over-budget trimming: only when `component_count > N0 + Δup`; the most
  suspicious unprotected small components are removed until the budget is met.
  If every over-budget component is protected, the decision becomes
  `protected_over_budget_conflict`, Stage 0 adds warning
  `prior_protected_over_budget_conflict` (grade at most B), and the mask is left
  intact for review.
- Stage 1 adds `stage1_actual_strokes` and `stage1_under_stroke`; strict scripts
  under `N0 - Δdown` set `prior_decision = "prior_under_stroke"` for review.

## 3. Vision Noise Curator hard constraints

`run_noise_curator()` nominates then deterministically filters:

1. Never erase main ink (`main_idx`); requesting it → verdict downgraded to
   `review`, nothing erased.
2. Never erase `prior_protected_component_ids`; requesting it → `review`.
3. Erasing must remove `< 8%` of total ink; larger requests → `review`.
4. Only mask-level edit: output `mask = mask & ~erase_mask`; main-ink ratio is
   checked before/after and must not drop.
5. Audit fields returned/persisted: `erase_source ∈ {none, vision}`,
   `erase_components`, `erase_ink_ratio_delta`, `verdict_id`, `rubric_hash`,
   `input_image_sha256`, `model`, `provider`, `cache_hit`, `panel_sha256`.
   `morphology`/`prior`/`human` erase sources are reserved for their upstream
   layers; the current vision call always reports `vision` or `none`.

## 4. Commands

```bash
# 1) Build frozen prior snapshot (use explicit paths when running from a worktree)
python -m mogu.cli corpus build-char-prior-snapshot \
  --chassis os/v2/layer0_structural/chassis_10k.jsonl \
  --stage3 os/v2/lake/tables/corpus_stage3 \
  --out os/v2/layer0_structural/char_prior_snapshot.jsonl

# 2) Re-run Stage 0/1 with prior-aware cleaning (resume-safe)
python -m mogu.cli corpus stage01 --resume \
  --char-prior-snapshot os/v2/layer0_structural/char_prior_snapshot.jsonl

# 3) Single-glyph vision audit (needs vision.model_noise_curator configured)
python -m mogu.cli noise-curator \
  --image /path/to/crop.png --char 玉 --script kai \
  --out out/noise_curator_verdict.json --cleaned-mask out/cleaned_mask.png
```

## 5. Known gaps / optional next steps

- **Batch vision invocation is not automatic in Stage 01.**  Stage 01 runs the
  deterministic geometry + character-prior filtration for all rows and writes
  triage fields (`prior_decision`, `stage1_under_stroke`, `ink_components_total`,
  Stage 1 `geometry_confidence`).  A scheduled queue can call
  `needs_noise_review()` + `run_noise_curator()` on flagged rows; no VLM model is
  configured in this repository by default, so live API accuracy is not measured
  here.
- **`erase_source` values `morphology`/`prior`/`human` are not yet written by
  Stage 01**; only `vision`/`none` come from the curator audit.  When a queue
  writer is added, persist those values in the same sidecar.
- **Stage 3 statistics re-estimation** after a full clean rerun is an operational
  step; this patch does not mutate existing lake statistics.  Until re-estimated,
  `stat_stroke_prior` remains flagged `stat_prior_polluted=true`.
- **Performance**: character prior adds one `connectedComponentsWithStats`
  pass per crop only when a prior is available; snapshot loading is per worker
  process and O(file size).  For very large snapshots, pre-split by script or
  load lazily if worker memory becomes a bottleneck.
- **Dataset baseline**: local verification used the local Stage 3 lake
  (51,000 rows = 10,200 chars x 5 scripts), not the merged 720,520-row dataset;
  rerun snapshot construction and Stage 01 on the merged dataset when available.