import os

# cegah thread BLAS/OpenMP bentrok antar worker proses
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import glob
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from core import (
    HIST_TYPES,
    OBJ_NAMES,
    build_histograms,
    extract_thresholds,
    get_search_config,
    list_bsds_ids,
    load_bsds_sample,
    make_objective,
    run_ekgsa,
    run_single_image,
    segment,
)

METRIC_COLS = ["BDE", "PRI", "VoI", "GCE", "SSIM", "FSIM", "RMSE", "PSNR", "NCC", "AD", "MD", "NAE", "opt_time_s"]


def _worker(task):
    img_id, data_dir, split, k_list, n_runs, max_iter, alpha, base_seed, per_img_dir = task
    t0 = time.time()
    rows = run_single_image(
        img_id=img_id,
        data_dir=data_dir,
        split=split,
        k_list=k_list,
        n_runs=n_runs,
        max_iter=max_iter,
        alpha=alpha,
        base_seed=base_seed,
    )
    out_csv = os.path.join(per_img_dir, f"{img_id}.csv")
    tmp_csv = out_csv + ".tmp"
    pd.DataFrame(rows).to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, out_csv)
    return img_id, len(rows), time.time() - t0


def merge_results(per_img_dir, out_file):
    files = sorted(glob.glob(os.path.join(per_img_dir, "*.csv")))
    if not files:
        print("Belum ada file hasil per citra untuk digabung.")
        return None
    dfs = [pd.read_csv(f, dtype={"image": str}) for f in files]
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(out_file, index=False)
    print(f"Gabungan selesai: {len(files)} citra ({len(df_all):,} baris) -> {out_file}")
    return df_all


def generate_reports_and_figures(df_all, data_dir, split, out_dir, max_iter=1000, alpha=0.5, seed=42):
    if df_all is None or df_all.empty:
        return

    tbl_dir = os.path.join(out_dir, "tables")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(tbl_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # rata-rata 10 run per citra (unit sampel statistik = 1 citra)
    df_per_img = (
        df_all.groupby(["image", "k", "level", "hist", "objective", "method"], as_index=False)[METRIC_COLS]
        .mean()
    )
    k_vals = sorted(df_per_img["k"].unique())
    n_imgs = df_per_img["image"].nunique()
    k_plot = 4 if 4 in k_vals else k_vals[-1]

    # 1. Ekspor tabel rekap Mean, Std, dan uji Wilcoxon berpasangan per k
    proposed = "2D_nlm-fuzzy"
    key_metrics = ["BDE", "PRI", "VoI", "GCE", "SSIM", "FSIM", "PSNR"]

    for kv in k_vals:
        sub = df_per_img[df_per_img["k"] == kv]
        grp = sub.groupby(["hist", "objective"], sort=False)[METRIC_COLS]
        grp.mean().round(4).to_csv(os.path.join(tbl_dir, f"summary_mean_k{kv}.csv"))
        grp.std().round(4).to_csv(os.path.join(tbl_dir, f"summary_std_k{kv}.csv"))

        if n_imgs >= 2:
            ref_df = sub[sub["method"] == proposed].set_index("image")
            rows_w = []
            for m_name in [f"{h}-{o}" for h in HIST_TYPES for o in OBJ_NAMES if f"{h}-{o}" != proposed]:
                cmp_df = sub[sub["method"] == m_name].set_index("image").loc[ref_df.index]
                row = {"vs_method": m_name}
                for col in key_metrics:
                    diff = ref_df[col].values - cmp_df[col].values
                    p_val = 1.0 if np.all(diff == 0) else wilcoxon(diff).pvalue
                    row[f"{col}_diff"] = float(np.mean(diff))
                    row[f"{col}_p"] = float(p_val)
                rows_w.append(row)
            pd.DataFrame(rows_w).round(6).to_csv(
                os.path.join(tbl_dir, f"wilcoxon_vs_{proposed}_k{kv}.csv"), index=False
            )

    # 2. Fig 1, Fig 2, Fig 3 pada 1 citra sampel (citra pertama di hasil)
    sample_id = sorted(df_per_img["image"].unique())[0]
    img_rgb, gray_u8, gt_list = load_bsds_sample(sample_id, data_dir=data_dir, split=split)
    hists = build_histograms(gray_u8)

    # Fig 1: citra, filter Local Mean & NLM, serta 3 histogram
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title(f"Asli ({sample_id})")
    axes[0, 1].imshow(hists["mean_u8"], cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Filter Local Mean (3x3)")
    axes[0, 2].imshow(hists["nlm_u8"], cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("Filter Non-Local Mean (NLM)")
    axes[1, 0].bar(np.arange(256), hists["1D"], width=1.0, color="steelblue")
    axes[1, 0].set_title("Histogram 1D")
    axes[1, 0].set_xlabel("Intensitas")
    axes[1, 1].imshow(np.log1p(hists["2D_mean"] * 1e5), cmap="viridis", origin="lower")
    axes[1, 1].set_title("Histogram 2D Local Mean")
    axes[1, 1].set_xlabel("Local Mean")
    axes[1, 1].set_ylabel("Grayscale")
    axes[1, 2].imshow(np.log1p(hists["2D_nlm"] * 1e5), cmap="viridis", origin="lower")
    axes[1, 2].set_title("Histogram 2D NLM")
    axes[1, 2].set_xlabel("NLM")
    axes[1, 2].set_ylabel("Grayscale")
    for c in range(3):
        axes[0, c].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_histograms.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # jalankan 1x pada sampel untuk visualisasi 12 metode & kurva konvergensi (k_plot)
    visuals = {}
    for ht in HIST_TYPES:
        P = hists[ht]
        for obj in OBJ_NAMES:
            fit_fn = make_objective(obj, P, alpha=alpha)
            dim, low, up, sm = get_search_config(P.ndim, obj, k_plot)
            _, lbest, hist_conv = run_ekgsa(
                fit_fn, k_thr=k_plot, dim=dim, low=low, up=up,
                sort_mode=sm, max_iter=max_iter, seed=seed
            )
            thr = extract_thresholds(lbest, P.ndim, obj)
            _, seg_label = segment(gray_u8, thr)
            visuals[(ht, obj)] = (seg_label, thr, hist_conv)

    # Fig 2: grid visual 12 metode
    fig, axes = plt.subplots(3, 5, figsize=(17, 9.5))
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title(f"Asli ({sample_id})")
    axes[1, 0].imshow(gray_u8, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Grayscale")
    axes[2, 0].imshow(gt_list[0], cmap="tab20")
    axes[2, 0].set_title("Ground Truth #1")
    for r, ht in enumerate(HIST_TYPES):
        for c, obj in enumerate(OBJ_NAMES):
            seg_label, thr, _ = visuals[(ht, obj)]
            ax = axes[r, c + 1]
            ax.imshow(seg_label, cmap="jet")
            ax.set_title(f"{ht}-{obj}\nt={thr.tolist()}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    plt.suptitle(f"Perbandingan Visual 12 Metode ({k_plot + 1}-Level) pada BSDS500 {sample_id}", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_visual_12methods.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: kurva konvergensi eKGSA
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    colors_h = {"1D": "tab:gray", "2D_mean": "tab:blue", "2D_nlm": "tab:red"}
    for ax, obj in zip(axes, OBJ_NAMES):
        for ht in HIST_TYPES:
            _, _, hist_conv = visuals[(ht, obj)]
            ax.semilogx(np.arange(1, len(hist_conv) + 1), hist_conv, lw=2, color=colors_h[ht], label=ht)
        ax.set_title(f"Konvergensi {obj.upper()} ({k_plot + 1}-Level)")
        ax.set_xlabel("Iterasi (skala log)")
        ax.set_ylabel("Best-so-far Fitness")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.suptitle(f"Kurva Konvergensi eKGSA pada BSDS500 {sample_id}", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"fig3_convergence_k{k_plot}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: tren 6 metrik utama terhadap k
    plot_metrics = [("PRI", "PRI (↑)"), ("BDE", "BDE (↓)"), ("SSIM", "SSIM (↑)"),
                    ("FSIM", "FSIM (↑)"), ("PSNR", "PSNR (↑)"), ("VoI", "VoI (↓)")]
    ls_map = {"1D": ":", "2D_mean": "--", "2D_nlm": "-"}
    color_map = {"otsu": "tab:blue", "kapur": "tab:orange", "renyi": "tab:green", "fuzzy": "tab:red"}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (col, title) in zip(axes.ravel(), plot_metrics):
        for ht in HIST_TYPES:
            for obj in OBJ_NAMES:
                sub = df_per_img[(df_per_img["hist"] == ht) & (df_per_img["objective"] == obj)]
                y = [sub[sub["k"] == kv][col].mean() for kv in k_vals]
                lw = 2.4 if (ht == "2D_nlm" and obj == "fuzzy") else 1.4
                ax.plot(k_vals, y, marker="o", ls=ls_map[ht], color=color_map[obj], lw=lw, label=f"{ht}-{obj}")
        ax.set_title(title)
        ax.set_xticks(k_vals)
        ax.set_xlabel("Jumlah Threshold (k)")
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    plt.suptitle(f"Tren Performa 12 Kombinasi pada BSDS500 {split} ({n_imgs} Citra)", fontsize=13)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    plt.savefig(os.path.join(fig_dir, "fig4_metric_trends_k.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: heatmap matriks interaksi 3 Histogram x 4 Objektif untuk setiap k
    hm_metrics = [
        ("PRI", "PRI (↑)", "YlGn"),
        ("BDE", "BDE (↓)", "YlOrRd"),
        ("SSIM", "SSIM (↑)", "YlGn"),
        ("FSIM", "FSIM (↑)", "YlGn"),
        ("PSNR", "PSNR (↑)", "YlGn"),
        ("VoI", "VoI (↓)", "YlOrRd"),
    ]
    for kv in k_vals:
        sub_k = df_per_img[df_per_img["k"] == kv]
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
        for ax, (col, title, cmap) in zip(axes.ravel(), hm_metrics):
            piv = (
                sub_k.pivot_table(index="hist", columns="objective", values=col, aggfunc="mean")
                .reindex(index=HIST_TYPES, columns=OBJ_NAMES)
            )
            im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(OBJ_NAMES)))
            ax.set_xticklabels(OBJ_NAMES)
            ax.set_yticks(range(len(HIST_TYPES)))
            ax.set_yticklabels(HIST_TYPES)
            ax.set_title(title)

            vmin, vmax = piv.values.min(), piv.values.max()
            mid = 0.5 * (vmin + vmax)
            for i in range(len(HIST_TYPES)):
                for j in range(len(OBJ_NAMES)):
                    val = piv.values[i, j]
                    txt_col = "white" if val > mid + 0.25 * (vmax - vmin) else "black"
                    ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.suptitle(f"Matriks Interaksi 3 Histogram × 4 Objektif (BSDS500 {split} {n_imgs} Citra, k={kv})", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"fig5_interaction_heatmap_k{kv}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 6: boxplot sebaran lintas citra (k_plot) & waktu komputasi vs k
    methods_order = [f"{h}-{o}" for h in HIST_TYPES for o in OBJ_NAMES]
    sub_k = df_per_img[df_per_img["k"] == k_plot]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for ax, (col, title) in zip([axes[0, 0], axes[0, 1], axes[1, 0]],
                                [("PRI", f"Distribusi PRI (↑) | k={k_plot}"),
                                 ("BDE", f"Distribusi BDE (↓) | k={k_plot}"),
                                 ("PSNR", f"Distribusi PSNR (↑) | k={k_plot}")]):
        data_box = [sub_k[sub_k["method"] == m][col].values for m in methods_order]
        bp = ax.boxplot(data_box, patch_artist=True, showfliers=False)
        for patch, m in zip(bp["boxes"], methods_order):
            patch.set_facecolor("#e76f51" if m == "2D_nlm-fuzzy" else ("#2a9d8f" if m == "2D_nlm-renyi" else "#a8dadc"))
        ax.set_title(title)
        ax.set_xticks(range(1, len(methods_order) + 1))
        ax.set_xticklabels(methods_order, rotation=40, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    ax_t = axes[1, 1]
    for ht in HIST_TYPES:
        for obj in OBJ_NAMES:
            sub = df_per_img[(df_per_img["hist"] == ht) & (df_per_img["objective"] == obj)]
            y = [sub[sub["k"] == kv]["opt_time_s"].mean() for kv in k_vals]
            lw = 2.4 if (ht == "2D_nlm" and obj == "fuzzy") else 1.4
            ax_t.plot(k_vals, y, marker="o", ls=ls_map[ht], color=color_map[obj], lw=lw, label=f"{ht}-{obj}")
    ax_t.set_title("Waktu Optimasi eKGSA per Run (detik)")
    ax_t.set_xticks(k_vals)
    ax_t.set_xlabel("Jumlah Threshold (k)")
    ax_t.set_ylabel("Detik / run")
    ax_t.grid(alpha=0.3)
    ax_t.legend(ncol=3, fontsize=7.5, loc="upper left")

    plt.suptitle(f"Sebaran Performa ({n_imgs} Citra) & Efisiensi Waktu Komputasi", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"fig6_boxplot_and_time_k{k_plot}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Tabel rekap & Wilcoxon tersimpan di: {tbl_dir}")
    print(f"Seluruh grafik paper (300 dpi) tersimpan di: {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description="Runner eksperimen BSDS500 full factorial (12 metode)")
    parser.add_argument("--data-dir", default="dataset/BSDS500", help="Folder dataset BSDS500")
    parser.add_argument("--split", default="test", choices=["test", "train", "val"], help="Split BSDS500")
    parser.add_argument("--k", nargs="+", type=int, default=[2, 3, 4, 5], help="Daftar jumlah threshold k")
    parser.add_argument("--runs", type=int, default=10, help="Jumlah independent runs per citra")
    parser.add_argument("--max-iter", type=int, default=1000, help="Maksimal iterasi eKGSA")
    parser.add_argument("--alpha", type=float, default=0.5, help="Parameter alpha entropi Renyi")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="Jumlah proses CPU")
    parser.add_argument("--out-dir", default="results", help="Folder output CSV, tabel, dan grafik")
    parser.add_argument("--start", type=int, default=0, help="Indeks awal citra (opsional untuk bagi tugas)")
    parser.add_argument("--end", type=int, default=None, help="Indeks akhir citra (opsional)")
    parser.add_argument("--merge-only", action="store_true", help="Hanya gabungkan CSV per citra & generate tabel/grafik")
    parser.add_argument("--no-figures", action="store_true", help="Lewati pembuatan tabel & grafik otomatis di akhir")
    args = parser.parse_args()

    per_img_dir = os.path.join(args.out_dir, f"per_image_{args.split}")
    os.makedirs(per_img_dir, exist_ok=True)
    merged_csv = os.path.join(args.out_dir, f"bsds500_{args.split}_{args.runs}runs.csv")

    if args.merge_only:
        df_all = merge_results(per_img_dir, merged_csv)
        if not args.no_figures:
            generate_reports_and_figures(df_all, args.data_dir, args.split, args.out_dir, args.max_iter, args.alpha, args.seed)
        return

    all_ids = list_bsds_ids(args.data_dir, split=args.split)
    target_ids = all_ids[args.start : args.end]

    # lewati citra yang checkpoint CSV-nya sudah selesai
    todo_ids = [
        img_id for img_id in target_ids
        if not os.path.exists(os.path.join(per_img_dir, f"{img_id}.csv"))
    ]
    done_before = len(target_ids) - len(todo_ids)

    print(f"Dataset BSDS500 ({args.split}) | Target: {len(target_ids)} citra | Sudah selesai: {done_before} | Sisa: {len(todo_ids)}")
    print(f"Konfigurasi: k={args.k} | runs={args.runs} | max_iter={args.max_iter} | workers={args.workers}")

    if todo_ids:
        tasks = [
            (img_id, args.data_dir, args.split, tuple(args.k), args.runs, args.max_iter, args.alpha, args.seed, per_img_dir)
            for img_id in todo_ids
        ]

        t_start = time.time()
        completed = 0

        if args.workers == 1:
            for task in tasks:
                img_id, nrows, dt = _worker(task)
                completed += 1
                elapsed = time.time() - t_start
                eta_min = (elapsed / completed) * (len(tasks) - completed) / 60.0
                print(f"[{done_before + completed}/{len(target_ids)}] {img_id} ({nrows} baris, {dt:.1f}s) | ETA: {eta_min:.1f} menit")
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    img_id, nrows, dt = fut.result()
                    completed += 1
                    elapsed = time.time() - t_start
                    eta_min = (elapsed / completed) * (len(tasks) - completed) / 60.0
                    print(f"[{done_before + completed}/{len(target_ids)}] {img_id} ({nrows} baris, {dt:.1f}s) | ETA: {eta_min:.1f} menit")

        print(f"\nBatch selesai dalam {(time.time() - t_start) / 60.0:.1f} menit.")

    df_all = merge_results(per_img_dir, merged_csv)
    if not args.no_figures:
        generate_reports_and_figures(df_all, args.data_dir, args.split, args.out_dir, args.max_iter, args.alpha, args.seed)


if __name__ == "__main__":
    main()
