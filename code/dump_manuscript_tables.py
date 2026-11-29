"""
Extract and print all exact verified numbers from JSON experiment outputs
for 100% traceable manuscript table construction (zero manual transcription errors).
"""
import os
import json
import numpy as np

RES_DIR = r".\p0_experiments\results"

def lj(name):
    p = os.path.join(RES_DIR, name)
    return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else {}

e5 = lj("e5_e6_table1_results.json")
e1_cf = lj("e1_closed_form_results.json")
e1_nn = lj("e1_neural_gpu_results.json")
e234 = lj("e2_e3_e4_results.json")
ra = lj("route_a_tale_8kernels_results.json")
a3 = lj("route_a_e7_e9_e11_e13_results.json")
fsq_nn = lj("e8_foursquare_neural_gpu.json")

print("=== TABLE 1: E13 EMPIRICAL PREDICTIVE LIFT & NULL-MODEL PEAK TESTS ===")
e13 = a3.get("e13_empirical_lift_and_nulls", {})
for ds in ("MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports", "Foursquare-TKY", "Gowalla"):
    d = e13[ds]
    f = d["fits_log_excess_lift"]
    nt = d["null_model_peak_tests"]
    nt1 = nt.get("1d_peak_vs_gap_shuffle", None)
    nt7g = nt["7d_peak_vs_gap_shuffle"]
    nt7d = nt["7d_peak_vs_dow_preserving"]
    s1 = f"{nt1['obs_ratio']:.2f} ({nt1['p_emp']:.3f})" if nt1 else "N/A"
    print(
        f"{ds:15s} | R2: Exp={f['Pure_Exp']['R2']:.3f} TALE={f['TALE_Clipped']['R2']:.3f} "
        f"PL={f['Simple_PowerLaw']['R2']:.3f} SE={f['Stretched_Exp']['R2']:.3f} "
        f"Log={f['Log_Decay']['R2']:.3f} ML={f['ML_Exact']['R2']:.3f} | "
        f"AIC: Exp={f['Pure_Exp']['AIC']:.1f} TALE={f['TALE_Clipped']['AIC']:.1f} PL={f['Simple_PowerLaw']['AIC']:.1f} "
        f"Log={f['Log_Decay']['AIC']:.1f} ML={f['ML_Exact']['AIC']:.1f} | "
        f"1d={s1} | 7d={nt7g['obs_ratio']:.2f} (gap p={nt7g['p_emp']:.3f}, DOW={nt7d['null_mean']:.2f} p={nt7d['p_emp']:.2f})"
    )

print("\n=== TABLE 2: MAIN COMPARISON (E1: 5 ORIGINAL DATASETS, CLOSED-FORM + 14 GPU NEURAL) ===")
ds5 = ("MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports")
cf_models = ["Pop", "GF-CF", "BSPM", "EASE", "Time-ItemKNN", "STAN", "S-Walk", "SLIST_Official", "TALE_Official"]
for m in cf_models:
    row = [f"{m:16s}"]
    for ds in ds5:
        v = e1_cf[ds][m]
        row.append(f"{v['Recall@10']:6.3f}/{v['NDCG@10']:6.3f}")
    print(" | ".join(row))
# Also print TALE+ML_Exact & TALE+Log_Decay from Route A
for kn in ("Pure_Exp", "TALE_Clipped", "Log_Decay", "Stretched_Exp", "ML_Exact"):
    row = [f"TALE+{kn:11s}"]
    for ds in ds5:
        v = ra[ds]["masked_results"][kn]
        row.append(f"{v['Recall@10']:6.3f}/{v['NDCG@10']:6.3f}")
    print(" | ".join(row))

print("--- 14 GPU Neural Baselines (mean ± std across 3 seeds) ---")
nn_models = ["GRU4Rec", "SASRec", "BERT4Rec", "TiSASRec", "DuoRec", "FMLP-Rec", "FEARec", "BSARec", "TiCoSeRec", "LRURec", "Mamba4Rec", "TiM4Rec", "HSR", "FuXi-gamma"]
for m in nn_models:
    row = [f"{m:16s}"]
    for ds in ds5:
        v = e1_nn[ds][m]
        row.append(f"{v['Recall@10_mean']:5.2f}±{v['Recall@10_std']:.2f}/{v['NDCG@10_mean']:5.2f}±{v['NDCG@10_std']:.2f}")
    print(" | ".join(row))

print("\n=== TABLE 3: ROUTE A CORE — OFFICIAL TALE x 8 KERNELS ACROSS ALL 7 DATASETS ===")
ds7 = ("MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports", "Foursquare-TKY", "Gowalla")
k8 = ["Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K4", "Multi_Exp_K8", "ML_Exact"]
print("-- Masked Evaluation (NDCG@10 / Recall@10) --")
for kn in k8:
    row = [f"{kn:16s}"]
    for ds in ds7:
        v = ra[ds]["masked_results"][kn]
        row.append(f"{v['NDCG@10']:6.3f}({v['Recall@10']:5.2f})")
    print(" | ".join(row))

print("-- Unmasked Repeat-Consumption Evaluation (NDCG@10 / Recall@10 / Recall@20) --")
for kn in k8:
    row = [f"{kn:16s}"]
    for ds in ("KuaiRec", "Foursquare-TKY", "Gowalla"):
        v = ra[ds]["unmasked_results"][kn]
        row.append(f"{v['NDCG@10']:6.3f}/{v['Recall@10']:6.3f}/{v['Recall@20']:6.3f}")
    print(" | ".join(row))

print("\n=== TABLE 4: STATISTICAL SIGNIFICANCE (WILCOXON + HOLM + 95% CI, ML_EXACT VS RIVALS) ===")
for ds in ds7:
    st = ra[ds]["masked_stats_ML_vs_rivals"]
    print(f"[{ds} Masked]")
    for r in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K8"):
        s = st[r]
        print(f"  vs {r:15s}: diff={s['abs_diff']:+.4f} ({s['rel_diff_pct']:+.2f}%) CI={s['ci95_abs']} d={s['cohen_d']:+.4f} p_H={s['p_wilcoxon_holm']:.2e}")
for ds in ("Foursquare-TKY", "Gowalla"):
    st = ra[ds]["unmasked_stats_ML_vs_rivals"]
    print(f"[{ds} Unmasked]")
    for r in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K8"):
        s = st[r]
        print(f"  vs {r:15s}: diff={s['abs_diff']:+.4f} ({s['rel_diff_pct']:+.2f}%) CI={s['ci95_abs']} d={s['cohen_d']:+.4f} p_H={s['p_wilcoxon_holm']:.2e}")

print("\n=== TABLE 5: E3 PERIODIC MODULATION CONTROLS (5 ORIGINAL + FOURSQUARE-TKY) ===")
for ds in ds5:
    v = e234[ds]["e3_oscillator_controls"]["variants"]
    print(f"{ds:15s} | NoOsc={v['No_Osc']['NDCG@10']:6.3f} Full={v['Full_Osc']['NDCG@10']:6.3f} EnvOnly={v['Envelope_Only']['NDCG@10']:6.3f} 1d={v['Single_1d']['NDCG@10']:6.3f} 7d={v['Single_7d']['NDCG@10']:6.3f} Rand3={v['Random_Period_Avg3']['NDCG@10']:6.3f} ShufTS={v['Shuffled_TS_FullOsc']['NDCG@10']:6.3f}")
vf = ra["Foursquare-TKY"]["foursquare_osc_control"]["unmasked"]
r3 = np.mean([vf[f"Random_Per_{i}"]["NDCG@10"] for i in (1, 2, 3)])
print(f"{'FSQ-TKY (Unm)':15s} | NoOsc={vf['No_Osc']['NDCG@10']:6.3f} Full={vf['Full_Osc_1d_7d']['NDCG@10']:6.3f} EnvOnly={vf['Envelope_Only']['NDCG@10']:6.3f} 1d={vf['Single_1d']['NDCG@10']:6.3f} 7d={vf['Single_7d']['NDCG@10']:6.3f} Rand3={r3:6.3f}")

print("\n=== TABLE 6: E6 4-REGIME LEAKAGE x QUADRATURE AUDIT ===")
for ds in ds5:
    reg = e5["e5_tau_and_e6_leakage"][ds]["regimes"]
    td = e5["e5_tau_and_e6_leakage"][ds]["tau_distribution"]
    r_str = " ".join([f"{k}={v['FracOsc_Full']['NDCG@10']:.3f}" for k, v in reg.items()])
    print(f"{ds:15s} | tau0={td['tau0_days']:.5f}d p50={td['x_prof_tr']['p50']:.2f} p90={td['x_prof_tr']['p90']:.1f} p99={td['x_prof_tr']['p99']:.1f} gt1000={td['x_prof_tr']['pct_gt_1000']:.1f}% | {r_str}")

print("\n=== TABLE 7: E4 FAIR INDEPENDENTLY RETUNED ABLATIONS (DUAL-BRANCH) ===")
for ds in ds5:
    ab = e234[ds]["e4_ablation_sensitivity"]["ablations"]
    print(f"{ds:15s} | " + " ".join([f"{k}={v['NDCG@10']:.3f}" for k, v in ab.items()]))

print("\n=== TABLE 8: E7(a) GLOBAL TEMPORAL SPLIT (ALL 7 DATASETS) ===")
e7 = a3["e7_global_temporal_split"]
for ds in ds7:
    d = e7[ds]
    m = d["masked"]
    line = f"{ds:15s} (n={d['n_test_users']:5d}) | SLIST={m['SLIST_Official']['NDCG@10']:.3f} Exp={m['Pure_Exp']['NDCG@10']:.3f} TALE={m['TALE_Clipped']['NDCG@10']:.3f} PL={m['Simple_PowerLaw']['NDCG@10']:.3f} SE={m['Stretched_Exp']['NDCG@10']:.3f} Log={m['Log_Decay']['NDCG@10']:.3f} ML={m['ML_Exact']['NDCG@10']:.3f}"
    if d["unmasked"]:
        u = d["unmasked"]
        line += f" || Unm: Exp={u['Pure_Exp']['NDCG@10']:.3f} TALE={u['TALE_Clipped']['NDCG@10']:.3f} PL={u['Simple_PowerLaw']['NDCG@10']:.3f} SE={u['Stretched_Exp']['NDCG@10']:.3f} Log={u['Log_Decay']['NDCG@10']:.3f} ML={u['ML_Exact']['NDCG@10']:.3f}"
    print(line)

print("\n=== TABLE 9: E8 FOURSQUARE-TKY & GOWALLA CLOSED-FORM BASELINES ===")
for ds in ("Foursquare-TKY", "Gowalla"):
    print(ds, {k: (v["Recall@10"], v["NDCG@10"]) for k, v in ra[ds]["e8_closed_form_baselines"].items()})
if fsq_nn and "Foursquare-TKY" in fsq_nn:
    print("Foursquare-TKY Neural GPU:", {k: (v["NDCG@10_mean"], v.get("unmasked_NDCG@10_mean")) for k, v in fsq_nn["Foursquare-TKY"].items()})

print("\n=== TABLE 10: BEST KERNEL CONFIGS (TALE BACKBONE) ===")
for ds in ds7:
    bc = ra[ds]["base_tale_cfg"]
    print(f"{ds:15s} | reg={bc['reg_weight']} beta={bc['beta']} tau_inf={bc['tau_inf']} win={bc['window_days']} tau0={bc['tau0']:.5f}")
    for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "ML_Exact"):
        c = ra[ds]["masked_results"][kn]["best_cfg"]
        print(f"    M:{kn:15s} -> tau={c['tau_train']:.5g}, p={c['param']}, t={ra[ds]['masked_results'][kn]['time_sec']:.2f}s")

print("\n=== TABLE S1: E5 QUADRATURE ERROR AUDIT ===")
for p in e5["e5_quadrature_audit"]["points"]:
    if p["alpha"] in (0.5, 0.65, 0.8) and p["x"] in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1e8):
        print(f"a={p['alpha']:.2f} x={p['x']:9.1g}  ref={p['ref_quad1e12']:.4e}  q24_err={p['rel_err_old24']:.2e}  exact_err={p['rel_err_exact']:.2e}")

print("\n=== TABLE S4: E2 DUAL-BRANCH 9-KERNEL REPLACEMENT (NO OSC) ===")
for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K4", "Multi_Exp_K8", "ML_Exact", "ML_Quad24_Old"):
    vals = [f"{e234[ds]['e2_kernel_replacement']['without_osc'][kn]['NDCG@10']:6.3f}" for ds in ds5]
    print(f"{kn:16s}  " + "  ".join(vals))

