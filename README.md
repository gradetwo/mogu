# Mogu — Calligraphy Asset Platform (v2)

Mogu (`mogu`) is the Calligraphy Asset Platform paired with [`yanshi-fit`](https://github.com/gradetwo/yanshi). It manages the complete lifecycle of Chinese calligraphy assets—from historical plate curation and `callig-ir/2.0` ingestion, through statistical category priors (L1) and master style packs (L2), to unseen character composition, Vision Agent QA, and TrueType (`.ttf`) font compilation under `MITNC-1.0`.

## Four-Plane Architecture

1. **Data Plane (`src/mogu/ir/`, `src/mogu/store/`, `src/mogu/ingest/`)**
   - Canonical `callig-ir/2.0` single-glyph & `yanshi-fit` PlateIR adapter (`plate_adapter.py`).
   - Content-addressed blob storage (`os/v2/blobs/`) and SQLite index (`os/v2/index.sqlite`) with provenance-grade gating (`authentic`, `tracing_copy`, `later_copy`, `imitation_A`, `synthetic`).
2. **Statistical & Composition Plane (`src/mogu/stats/`, `src/mogu/compose/`)**
   - **L0**: 10,200-character structural chassis (`os/v2/layer0_structural/chassis_10k.jsonl`).
   - **L1**: 5-script category priors (`kai`, `running`, `clerical`, `seal`, `cursive`) with Hungarian stroke alignment, learned component boxes, and degeneracy auditing.
   - **L2**: Anti-pollution master `style_pack.json` with robust statistics, component-slot tokens, empirical-Bayes shrinkage, and outlier isolation.
   - **Compose**: `style_fit_request/1.0` builder and schema-locked `agent_constraints/1.0` generator.
3. **Vision Plane (`src/mogu/vision/`)**
   - Pluggable `httpx`-backed VLM providers with deterministic SHA256 disk caching (`prompt_sha256`, `model`, `provider`, `temperature`, `seed`, image hashes), raw response logging, and concurrent batching.
   - Five specialized roles: `curator` (with classical auto-cropper & original-pixel coordinate rescaling), `fit_critic`, `blind_rank`, `style_auditor`, and `font_qa`, plus a `HumanReviewQueue` for escalations.
4. **Font & Orchestration Plane (`src/mogu/font/`, `src/mogu/orchestrator/`)**
   - Asymmetric stroke ribbon outlining (`width_left_em` / `width_right_em`), boolean polygon union, charset-filtered TTF compilation with contour caching, full paginated specimen rendering, and FreeType raster ink verification.
   - Dual-protocol `YanshiFitRunner` supporting both real `yanshi-fit` CLI flags and `v2_request` JSON protocols, plus end-to-end `pipeline plate`, `pipeline unseen`, and `pipeline font` orchestrators.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v

# Migrate L0 structural chassis
python -m mogu.cli migrate l0

# Bridge harvested Stage 2 corpus strokes into canonical GlyphIR (gitignored IR files)
python -m mogu.cli corpus ingest-glyphs --out corpus/harvested/corpus_bridge_summary.json

# Build and audit L1 five-script skeletons
python -m mogu.cli stats build-category --all-scripts --full-charset
python -m mogu.cli stats audit --script kai

# Build L2 style packs for all Stage 3 master assets
python -m mogu.cli stats build-style --all-corpus

# Run golden calibration benchmark
python -m mogu.cli benchmark run --suite golden

# Validate a GlyphIR or yanshi-fit PlateIR
python -m mogu.cli validate ir --path path/to/plate_ir.json

# Compile and QA a TrueType font
python -m mogu.cli font build --master ouyang_xun --charset gb2312 --weight Regular
python -m mogu.cli font qa --build-id <build_id> --render-only
```

## External Corpus Registry (metadata-only, no image binaries)

Open-license calligraphy metadata, character ground truth, bounding boxes and provenance can be
harvested and registered into SQLite without committing or storing any image bytes:

```bash
# Harvest ALL valid records from HCSU + CalliTrain + CalliBench (or use --limit 100000 for a subset)
python -m mogu.cli corpus harvest --all --import-db \
  --out corpus/harvested/mogu_corpus_full.jsonl.gz

# Query CalliBench VQA/region annotations (Author/Style/Layout/Bilingual/Intent/Region)
python -m mogu.cli corpus annotations --config Author --limit 5

# Re-import a snapshot (replaces previous corpus snapshot cleanly)
python -m mogu.cli corpus import --path corpus/harvested/mogu_corpus_100k.jsonl.gz --replace

# Coverage statistics and filtered queries
python -m mogu.cli corpus stats
python -m mogu.cli corpus query --char 永 --script running --limit 5
```

See `docs/CORPUS_DATA_GUIDE.md` for schema, license attribution, image-reference policy and the
current full snapshot coverage report ('HCSU + CalliTrain + CalliBench').

## License

`MITNC-1.0` — see `LICENSE`.
