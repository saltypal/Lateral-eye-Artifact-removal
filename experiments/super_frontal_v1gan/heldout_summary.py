"""Combine heldout_{raw,hp}_fold0..4.json: 53 recordings, each scored once by a fold that never saw it.

Every setting (k) is picked per fold on that fold's validation recordings, never on test.
  python heldout_summary.py   ->  results/kaggle_heldout/heldout_summary.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R, T = Path("results/kaggle_heldout"), Path("results/teammate_baselines")
ASRS = ("ASR", "Juggler ASR", "ASR (clean_rawdata)", "rASR", "rASR-windowed", "Adaptive ASR", "E-ASR")
FAM = ["EOG regression [est]", "gated EOG regression [est]", "EOG regression [real]"] + [g + n for n in ASRS for g in ("", "gated ")]


def load(p, f):
    """One fold: the ASR + Juggler run, with the rows of the variant runs added. Shared rows must be identical."""
    j = json.loads((R / p / f"heldout_{p}_fold{f}.json").read_text())
    for tag in ("variants", "easr"):
        q = R / f"variants_{p}" / f"heldout_{p}_{tag}_fold{f}.json"
        if not q.exists():
            print("missing", q); continue
        v = json.loads(q.read_text()); assert v["recordings"] == j["recordings"]
        for a, b in ((j, v), (j["val"], v["val"])):
            for n in set(a["rows"]) & set(b["rows"]):
                assert abs(a["rows"][n]["whole"]["snr"] - b["rows"][n]["whole"]["snr"]) < 1e-2, (p, f, n)
            a["rows"].update(b["rows"]); a["clean_input_change"].update(b["clean_input_change"])
    return j


def main():
    out = dict(note="held-out, 53 recordings, 477 windows; mean over recordings (9 windows each); k picked on validation per fold")
    F = {p: [load(p, f) for f in range(5)] for p in ("raw", "hp")}

    def rec(p, names, g="whole"):
        d = {}
        for j, n in zip(F[p], names):
            d.update(zip(j["recordings"], j["rows"][n]["per_recording"][g]))
        assert sorted(d) == list(range(53))
        return np.array([d[r] for r in range(53)])

    def pick(p, fam, pat):
        """Row name per fold: the k with the best validation whole-head SNR."""
        names = []
        for j in F[p]:
            c = [fam] if "regression" in fam else [f"{fam} k={k}" for k in ((17,) if "E-ASR" in fam else j["ks"])]
            names.append(pat.format(max(c, key=lambda n: j["val"]["rows"][pat.format(n)]["whole"]["snr"])))
        return names

    global FAM  # noqa: PLW0603  keep only methods present in every fold
    FAM = [f for f in FAM if "regression" in f or all(any(n.startswith(f"{f} k=") for n in j["rows"]) for p in F for j in F[p])]

    def cell(p, names):
        return {g: round(float(rec(p, names, g).mean()), 3) for g in ("frontal", "back", "whole")} | dict(rows=sorted(set(names)))

    def paired(a, b):
        return dict(gain_db=float((a - b).mean()), won=int((a > b).sum()), n=53, p=float(wilcoxon(a - b).pvalue))

    for p in F:
        o = out[p] = dict(raw=cell(p, ["raw"] * 5), whole_head={}, regional={}, clean_input={}, best_back_by_validation={})
        for fam in FAM:
            o["whole_head"][fam] = cell(p, pick(p, fam, "{} whole head"))
            n = pick(p, fam, "{} whole head")
            w = [j["windows"] for j in F[p]]
            o["clean_input"][fam] = {g: float(np.average([j["clean_input_change"][x.replace(" whole head", "")][g] for j, x in zip(F[p], n)], weights=w))
                                     for g in ("front", "back")}
        for m in ("none", "est", "real"):
            base = [f"SF-GAN [{m}] + back unchanged"] * 5; b = rec(p, base)
            o["regional"][m] = {"back unchanged": cell(p, base)}
            for fam in FAM:
                n = pick(p, fam, f"SF-GAN [{m}] + {{}} back"); o["regional"][m][fam] = cell(p, n) | dict(vs_back_unchanged=paired(rec(p, n), b))
        cand = [f for f in FAM if "[real]" not in f]                 # which back method would validation have chosen?
        names = []
        for i, j in enumerate(F[p]):
            c = [pick(p, f, "SF-GAN [none] + {} back")[i] for f in cand] + ["SF-GAN [none] + back unchanged"]
            names.append(max(c, key=lambda n: j["val"]["rows"][n]["whole"]["snr"]))
        o["best_back_by_validation"] = cell(p, names) | dict(per_fold=names, vs_back_unchanged=paired(rec(p, names), rec(p, ["SF-GAN [none] + back unchanged"] * 5)))
        wh = {f: rec(p, pick(p, f, "{} whole head")) for f in cand}; me = rec(p, names)
        o["regional_vs_whole_head"] = {f: paired(me, v) for f, v in wh.items()}
        o["detector"] = {k: float(np.average([j["detector"][k] for j in F[p]], weights=[j["windows"] for j in F[p]])) for k in ("fires_contaminated", "fires_clean")}

    # do the ASR rows reproduce the teammate's own scores? (hp protocol, their chosen k, all 53 recordings, frontal and back)
    out["reproduces_teammate"] = {}
    for n, h in (("ASR", "asr_calibfree"), ("Juggler ASR", "juggler_asr"), ("ASR (clean_rawdata)", "asr"), ("rASR", "rasr"),
                 ("rASR-windowed", "rasr_windowed"), ("Adaptive ASR", "adaptive_asr"), ("E-ASR", "easr")):
        if n in FAM:
            t = json.loads((T / f"{h}.json").read_text()); row = [f"{n} k={int(t['k'])} whole head"] * 5
            for g, key in (("frontal", "klados"), ("back", "back")):
                d = {}
                for q in range(5):
                    pr = t[key][str(q)]["per_recording"]; d.update(zip(pr["recs"], pr["snr"]))
                diff = np.abs(rec("hp", row, g) - np.array([d[r] for r in range(53)]))
                out["reproduces_teammate"][f"{n} {g}"] = dict(max_db=float(diff.max()), mean_db=float(diff.mean()))

    # frontal channels, everything scored after the same 0.5 Hz high-pass
    fr = {"raw, then high-pass": rec("raw", ["raw, then high-pass"] * 5, "frontal"),
          "check: raw windows joined, then high-pass": rec("raw", ["check: raw windows joined, then high-pass"] * 5, "frontal")}
    for m in ("none", "est", "real"):
        fr[f"SF-GAN [{m}], then high-pass"] = rec("raw", [f"SF-GAN [{m}], then high-pass"] * 5, "frontal")
        fr[f"high-pass, then SF-GAN [{m}]"] = rec("hp", [f"SF-GAN [{m}] + back unchanged"] * 5, "frontal")
    base = {}
    for f in sorted(T.glob("*.json")):
        k = json.loads(f.read_text())["klados"]; d = {}; si = {}
        for q in range(5):
            pr = k[str(q)]["per_recording"]; d.update(zip(pr["recs"], pr["snr"])); si.update(zip(pr["recs"], pr["snr_in"]))
        assert sorted(d) == list(range(53))
        base[f.stem] = (np.array([d[r] for r in range(53)]), np.array([si[r] for r in range(53)]))
    raw_f = rec("raw", ["raw"] * 5, "frontal"); gan_f = {m: rec("raw", [f"SF-GAN [{m}] + back unchanged"] * 5, "frontal") for m in ("none", "est")}
    out["frontal_high_passed"], out["frontal_unfiltered"] = {k: round(float(v.mean()), 3) for k, v in fr.items()}, {}
    out["frontal_pairs"] = {}
    for n, (v, si) in base.items():
        hp = np.allclose(si, fr["raw, then high-pass"], atol=2e-2)
        assert hp or np.allclose(si, raw_f, atol=2e-2), n             # same windows in, or pairing means nothing
        out["frontal_high_passed" if hp else "frontal_unfiltered"][n] = round(float(v.mean()), 3)
        mine = {k: x for k, x in fr.items() if "SF-GAN" in k and "real" not in k} if hp else {f"SF-GAN [{m}]": x for m, x in gan_f.items()}
        out["frontal_pairs"][n] = {k: paired(x, v) for k, x in mine.items()}
    (R / "heldout_summary.json").write_text(json.dumps(out, indent=1))

    # the file the paper builder reads (docs/ieee_report/build_final_report.py)
    KEY = {"ASR": "asrpy", "ASR (clean_rawdata)": "asr_cr", "rASR": "rasr", "rASR-windowed": "rasr_win",
           "Adaptive ASR": "adaptive", "Juggler ASR": "juggler", "E-ASR": "easr"}
    val = lambda c: {"frontal": c["frontal"], "non-frontal": c["back"], "whole": c["whole"]}  # noqa: E731
    o, none = out["raw"], "SF-GAN [none] + back unchanged"
    before, after = rec("hp", [none] * 5), rec("raw", ["SF-GAN [none], then high-pass"] * 5)
    paper = dict(note=out["note"], back_unchanged=val(o["regional"]["none"]["back unchanged"]), raw=val(o["raw"]), variants={},
                 est_reg_back=val(o["regional"]["none"]["EOG regression [est]"]) | dict(
                     clean_back=o["clean_input"]["EOG regression [est]"]["back"],
                     vs_back_unchanged=o["regional"]["none"]["EOG regression [est]"]["vs_back_unchanged"]),
                 hp_order=dict(note="scored against high-passed clean EEG; back = high-passed, otherwise unchanged, in both orders",
                               filter_only=val(cell("raw", ["raw, then high-pass"] * 5)), before=val(cell("hp", [none] * 5)),
                               after=val(cell("raw", ["SF-GAN [none], then high-pass"] * 5)), after_vs_before_whole=paired(after, before)))
    for n, k in KEY.items():
        if n not in FAM:
            continue
        g = o["regional"]["none"]["gated " + n]
        paper["variants"][k] = dict(regional=val(o["regional"]["none"][n]), wholehead=val(o["whole_head"][n]),
                                    clean_back=o["clean_input"][n]["back"], k_rows=o["regional"]["none"][n]["rows"],
                                    vs_back_unchanged=o["regional"]["none"][n]["vs_back_unchanged"],
                                    gated=val(g) | dict(clean_back=o["clean_input"]["gated " + n]["back"], vs_back_unchanged=g["vs_back_unchanged"]))
    q = Path(__file__).resolve().parents[2] / "results" / "asr_variants" / "asr_variants.json"
    if Path.cwd() == Path(__file__).resolve().parent:  # not when testing on mock files elsewhere
        q.parent.mkdir(parents=True, exist_ok=True); q.write_text(json.dumps(paper, indent=1))
    else:
        print("paper file (not written):", json.dumps(paper)[:1500])
    print("FRONT, high-passed", json.dumps(out["frontal_high_passed"], indent=1)); print("FRONT, unfiltered", out["frontal_unfiltered"])
    for n, d in out["frontal_pairs"].items():
        print(f"{n:22s}", {k: (round(x["gain_db"], 2), x["won"], f"{x['p']:.0e}") for k, x in d.items()})
    print("reproduces teammate (max dB off)", {k: round(v["max_db"], 2) for k, v in out["reproduces_teammate"].items()})
    for p in F:
        o = out[p]; print("==", p, "raw", o["raw"], "detector", o["detector"])
        for f in FAM:
            r = o["regional"]["none"][f]; print(f"{f:28s} whole-head {o['whole_head'][f]['whole']:6.2f} | SF-GAN none + it back {r['whole']:6.2f} "
                  f"(vs unchanged {r['vs_back_unchanged']['gain_db']:+.2f}, {r['vs_back_unchanged']['won']}/53, p {r['vs_back_unchanged']['p']:.0e}) clean back {o['clean_input'][f]['back']:.3f}")
        print("SF-GAN + back unchanged", {m: o["regional"][m]["back unchanged"]["whole"] for m in ("none", "est", "real")}); print("validation picks", o["best_back_by_validation"])


if __name__ == "__main__":
    main()
