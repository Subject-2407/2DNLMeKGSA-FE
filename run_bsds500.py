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
import pandas as pd

from core import list_bsds_ids, run_single_image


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
        return
    dfs = [pd.read_csv(f, dtype={"image": str}) for f in files]
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(out_file, index=False)
    print(f"Gabungan selesai: {len(files)} citra ({len(df_all)} baris) -> {out_file}")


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
    parser.add_argument("--out-dir", default="results", help="Folder output CSV")
    parser.add_argument("--start", type=int, default=0, help="Indeks awal citra (opsional untuk bagi tugas)")
    parser.add_argument("--end", type=int, default=None, help="Indeks akhir citra (opsional)")
    parser.add_argument("--merge-only", action="store_true", help="Hanya gabungkan CSV per citra yang sudah ada")
    args = parser.parse_args()

    per_img_dir = os.path.join(args.out_dir, f"per_image_{args.split}")
    os.makedirs(per_img_dir, exist_ok=True)
    merged_csv = os.path.join(args.out_dir, f"bsds500_{args.split}_{args.runs}runs.csv")

    if args.merge_only:
        merge_results(per_img_dir, merged_csv)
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

    if not todo_ids:
        merge_results(per_img_dir, merged_csv)
        return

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
    merge_results(per_img_dir, merged_csv)


if __name__ == "__main__":
    main()
