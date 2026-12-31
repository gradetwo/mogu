# Script-native fallback fonts

Fonts in this directory are **last-resort skeleton sources** for the per-script
canonical fallback hierarchy:

1. clean corpus-derived canonical skeleton (`os_v2/layer1_categories/<script>/skeleton.jsonl`
   rows without `evidence.canonical_medians`; if overwritten, the best accepted
   raw observation is recovered directly from `index.sqlite` + GlyphIR);
2. script-native font skeleton from `registry/reference/script_fonts/<script>/`
   (or `$MOGU_SCRIPT_FONTS_DIR/<script>/`, or `os_v2/reference/script_fonts/<script>/`);
3. legacy MakeMeAHanzi-derived fallback only when neither source above exists.

Only use fonts whose licenses permit derivative work in the target distribution
(OFL-1.1 fonts are suitable; check reserved font names and include notices).
Do not commit binary font files to the main repository. Suggested open sources:

- `running/`: Zhi Mang Xing (志莽行书, OFL-1.1), MasaFont (正风毛笔, OFL)
- `cursive/`: Liu Jian Mao Cao (刘建毛草, OFL-1.1), Long Cang (龙藏, OFL-1.1)
- `clerical/`: licensed clerical font with derivative/skeleton-extraction permission
- `seal/`: licensed seal font with derivative/skeleton-extraction permission
- `kai/`: optional Ma Shan Zheng / LXGW WenKai (OFL)

The extractor rasterizes the glyph at 1024 px, skeletonizes it, prunes short
spurs, traces long strokes through junctions along the straightest path, and
maps the result into the 1000-em IR box. It is never preferred over a clean
corpus canonical skeleton.
