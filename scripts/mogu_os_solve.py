#!/usr/bin/env python3
"""
Mogu Calligraphy OS — Glyph Resolution Planner CLI
Resolves any target character list for a given Layer 1 Calligrapher DNA through:
  Layer 2 Verbatim -> Layer 2 Sub-Char Radical Harvest (+ Cross-Pos Transfer + Trad->Simp)
  -> Layer 1 Historical Base + Residual DNA -> Verbatim/Inferred Harmonization -> Delta Override.
"""
import argparse, json
from pathlib import Path
import mogu_os_bootstrap as boot

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
OS_DIR = ROOT / "os"


def blend_dna(dna, base):
    lam = dna.get("sample_stats", {}).get("residual_shrinkage_lambda", 1.0)
    if base is None:
        return dna["structure"], lam
    bs, ds = base["structure"], dna["structure"]
    eff = {
        "aspect_ratio_mean": round((1 - lam) * bs["aspect_ratio_mean"] + lam * ds["aspect_ratio_mean"], 3),
        "zhonggong_ratio": round((1 - lam) * bs["zhonggong_ratio"] + lam * ds["zhonggong_ratio"], 3),
        "kangjian_deg_mean": round((1 - lam) * bs["kangjian_deg_mean"] + lam * ds["kangjian_deg_mean"], 2),
    }
    return eff, lam


def main():
    ap = argparse.ArgumentParser(description="Resolve characters via Mogu 3-Layer Calligraphy OS")
    ap.add_argument("--dna", default="os/layer1/calligraphers/huizong_nongfang_scarce40.json")
    ap.add_argument("--chars", default="穠柏江海风马龙之為")
    args = ap.parse_args()

    dna_path = ROOT / args.dna
    dna = json.loads(dna_path.read_text(encoding="utf-8"))
    base = None
    if dna.get("inherits_base"):
        bname = dna["inherits_base"].split("/", 1)[1]
        bp = OS_DIR / f"layer1/bases/{bname}.json"
        if bp.exists():
            base = json.loads(bp.read_text(encoding="utf-8"))

    l0 = json.loads((OS_DIR / "layer0/calligraphic_variants.json").read_text(encoding="utf-8"))
    t2s_rev = {x["simp"]: x["trad"] for x in l0["trad_to_simp_radicals"]}
    ids_map = boot.load_ids_map()

    cid = dna["dna_id"].split("/", 1)[1]
    harv_p = OS_DIR / f"layer2/harvested/{cid}.json"
    harv = json.loads(harv_p.read_text(encoding="utf-8")) if harv_p.exists() else {}
    rad_bank = {r["radical"]: r for r in harv.get("harvested_radicals", [])}

    # Load verbatim char set from source_corpora
    verbatim = set()
    for fn in dna.get("sample_stats", {}).get("source_corpora", []):
        cp = ROOT / "corpus" / fn
        if cp.exists():
            for line in open(cp, encoding="utf-8"):
                if line.strip():
                    verbatim.add(json.loads(line).get("char", ""))

    # Load delta overrides if present
    delta_map = {}
    for dp in (OS_DIR / "overrides").glob("*.delta.json"):
        dd = json.loads(dp.read_text(encoding="utf-8"))
        if dd.get("calligrapher_dna_id") == dna["dna_id"] or cid.startswith("huizong"):
            for item in dd.get("delta_overrides", []):
                delta_map[item["char"]] = item["ops"]

    eff_struct, lam = blend_dna(dna, base)
    print(f"DNA: {dna['display_name']} | inherits: {dna.get('inherits_base')} | lambda={lam}")
    print(f"Effective Structure: AR={eff_struct['aspect_ratio_mean']} zhonggong={eff_struct['zhonggong_ratio']} kangjian={eff_struct['kangjian_deg_mean']}°")
    print(f"Harmonization: taming={dna['harmonization']['verbatim_taming']} | jitter={dna['harmonization']['inferred_jitter']}\n")

    for ch in args.chars:
        ids_str = ids_map.get(ch, ch)
        comps = boot.parse_ids_components(ids_str)
        ops = delta_map.get(ch, [])
        if ch in verbatim:
            mode = "LAYER2_VERBATIM"
            detail = f"direct manuscript glyph + taming={dna['harmonization']['verbatim_taming']['center_pull']}"
        else:
            hits, transfers, simp_hits = [], [], []
            if ch in t2s_rev and (t2s_rev[ch] in rad_bank or t2s_rev[ch] in verbatim):
                simp_hits.append(f"{t2s_rev[ch]}->{ch}")
            for comp, slot in comps:
                if comp in rad_bank:
                    rinfo = rad_bank[comp]
                    if slot in rinfo.get("observed_slots", []):
                        hits.append(f"{comp}@{slot}")
                    else:
                        transfers.append(f"{comp}({rinfo['slot']}->{slot})")
                elif comp in t2s_rev and t2s_rev[comp] in rad_bank:
                    simp_hits.append(f"{t2s_rev[comp]}->{comp}")
            has_unencoded = "{" in ids_str
            whole_t2s = ch in t2s_rev and (t2s_rev[ch] in rad_bank or t2s_rev[ch] in verbatim)
            total_cov = len(hits) + len(transfers) + len(simp_hits)
            if whole_t2s:
                mode = "LAYER2_TRAD2SIMP"
            elif total_cov >= len(comps) and comps and not has_unencoded:
                mode = "LAYER2_HARVEST_FULL"
            elif total_cov > 0:
                mode = "LAYER2_PARTIAL+BASE"
            else:
                mode = "LAYER1_BASE_RESIDUAL"
            detail = f"ids={ids_str} hits={hits} xfer={transfers} t2s={simp_hits}"
        delta_tag = f" | DELTA({len(ops)} ops)" if ops else ""
        print(f"  {ch}  [{mode:20s}] {detail}{delta_tag}")


if __name__ == "__main__":
    main()
