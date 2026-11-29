import os
import json

RES = r".\p0_experiments\results"
e56 = json.load(open(os.path.join(RES, "e5_e6_table1_results.json"), encoding="utf-8"))
e234 = json.load(open(os.path.join(RES, "e2_e3_e4_results.json"), encoding="utf-8"))
e1cf = json.load(open(os.path.join(RES, "e1_closed_form_results.json"), encoding="utf-8"))
e1nn = json.load(open(os.path.join(RES, "e1_neural_gpu_results.json"), encoding="utf-8"))
tk = json.load(open(os.path.join(RES, "tale_backbone_kernel_test.json"), encoding="utf-8"))

datasets = ["MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports"]

print("=== E1 FULL TABLE (NDCG@10 / Recall@10) ===")
for m in ["Pop", "GF-CF", "BSPM", "EASE", "Time-ItemKNN", "STAN", "S-Walk", "SLIST_Official", "TALE_Official"]:
    row = [f"{e1cf[ds][m]['NDCG@10']:.3f} / {e1cf[ds][m]['Recall@10']:.2f}" for ds in datasets]
    print(f"{m:15s} | " + " | ".join(row))
print("-" * 105)
for m in ["GRU4Rec", "SASRec", "BERT4Rec", "TiSASRec", "DuoRec", "FMLP-Rec", "FEARec", "BSARec", "TiCoSeRec", "LRURec", "Mamba4Rec", "TiM4Rec", "HSR", "FuXi-gamma"]:
    row = [f"{e1nn[ds][m]['NDCG@10_mean']:.3f}±{e1nn[ds][m]['NDCG@10_std']:.3f} ({e1nn[ds][m]['Recall@10_mean']:.2f})" for ds in datasets]
    print(f"{m:15s} | " + " | ".join(row))
print("-" * 105)
row_fo = [f"{e234[ds]['e4_ablation_sensitivity']['ablations']['Full_Retuned']['NDCG@10']:.3f} / {e234[ds]['e4_ablation_sensitivity']['ablations']['Full_Retuned']['Recall@10']:.2f}" for ds in datasets]
print(f"{'FracOsc(NoLk)':15s} | " + " | ".join(row_fo))
row_tk = [f"{tk[ds]['results']['ML_Exact']['NDCG@10']:.3f} / {tk[ds]['results']['ML_Exact']['Recall@10']:.2f}" if ds in tk else "N/A" for ds in datasets]
print(f"{'TALE+ML_Exact':15s} | " + " | ".join(row_tk))

print("\n=== E4 RETUNED ABLATION STATS (Full - Ablated, Holm-Wilcoxon) ===")
for ds in datasets:
    st = e234[ds]["e4_ablation_sensitivity"]["stats_Full_vs_ablations"]
    ab = e234[ds]["e4_ablation_sensitivity"]["ablations"]
    print(f"{ds}: Full={ab['Full_Retuned']['NDCG@10']:.3f}")
    for k in ["wo_Fractional", "wo_Oscillator", "wo_DirTrans", "wo_LocalMarkov", "wo_PopDebias", "wo_LocalNorm", "wo_PosDecay"]:
        print(f"  {k:15s}: val={ab[k]['NDCG@10']:.3f} | Full-Abl={st[k]['abs_diff']:+.4f} | p_W={st[k]['p_wilcoxon']:.2e} | p_Holm={st[k]['p_wilcoxon_holm']:.2e}")
