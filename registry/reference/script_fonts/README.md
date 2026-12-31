# Bundled script-native fallback fonts

These fonts ship with the repository so a fresh checkout has a working
last-resort skeleton source without any manual server-side font setup.  They
are only used for the per-script canonical fallback hierarchy:

1. clean corpus-derived canonical skeleton (`os_v2/layer1_categories/<script>/skeleton.jsonl`
   rows without `evidence.canonical_medians`; if overwritten, the best accepted
   raw observation is recovered directly from `index.sqlite` + GlyphIR);
2. script-native font skeleton from `$MOGU_SCRIPT_FONTS_DIR/<script>/`,
   `os_v2/reference/script_fonts/<script>/`, or
   `registry/reference/script_fonts/<script>/`;
3. legacy MakeMeAHanzi-derived fallback only when neither source above exists.

Bundled fonts:

- `running/ZhiMangXing-Regular.ttf` — Zhi Mang Xing / 志莽行书, SIL OFL 1.1.
- `cursive/LiuJianMaoCao-Regular.ttf` — Liu Jian Mao Cao / 刘建毛草, SIL OFL 1.1.
- `clerical/eduLi-v3.0-2019-06.ttf` — TW-MOE-Li / 教育部隸書 v3.0 (Taiwan MOE;
  see `clerical/moe-tw-fonts-NOTICE.md`); traditional character set, so only
  covered characters are used and simplified fallbacks fall through to lower tiers.
- `seal/JFZSKSealScript.ttf` — Jingfeng Zhongshan King Seal Script V3 /
  敬峰中山王篆, SIL OFL 1.1 (see `seal/JFZSKSealScript-OFL.txt`).

`MOGU_SCRIPT_FONTS_DIR` overrides the bundled directory (when set, only that
directory is scanned), so a server can supply additional or newer fonts without
changing the repo.
