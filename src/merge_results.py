from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_RESULTS_DIR = ROOT_DIR / "results" / "raw"
PROCESSED_RESULTS_DIR = ROOT_DIR / "results" / "processed"
MERGED_CSV_PATH = PROCESSED_RESULTS_DIR / "merged_results.csv"
SUMMARY_CSV_PATH = PROCESSED_RESULTS_DIR / "benchmark_summary.csv"

TOOLS = ["pandas", "polars", "dask"]
DATASET_ORDER = ["100k", "1m", "full"]
OPERATION_ORDER = ["read", "filter", "aggregation", "groupby"]
SUCCESS_STATUSES = {"success", "passed"}

REQUIRED_COLUMNS = [
    "tool",
    "dataset",
    "dataset_size",
    "operation",
    "repeat",
    "wall_time_seconds",
    "cpu_time_seconds",
    "memory_mb",
    "memory_metric",
    "result_rows",
    "result_sum",
    "result_groups",
    "validation_status",
]


def read_tool_csv(tool: str) -> pd.DataFrame:
    """Membaca hasil mentah satu tool dan memverifikasi kelengkapan kolom."""
    csv_path = RAW_RESULTS_DIR / tool / "benchmark_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Berkas hasil untuk {tool} belum tersedia: {csv_path}")

    frame = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Kolom wajib kurang pada hasil {tool}: {missing}")

    # Paksa label tool mengikuti folder sumber untuk menjaga konsistensi penggabungan.
    frame["tool"] = tool
    print(f"  [OK] {tool}: {len(frame)} baris dimuat")
    return frame


def apply_canonical_sort(frame: pd.DataFrame, include_repeat: bool = False) -> pd.DataFrame:
    """Mengurutkan baris berdasarkan urutan baku tool, dataset, dan operasi."""
    ordered = frame.copy()
    ordered["tool"] = pd.Categorical(ordered["tool"], categories=TOOLS, ordered=True)
    ordered["dataset"] = pd.Categorical(ordered["dataset"], categories=DATASET_ORDER, ordered=True)
    ordered["operation"] = pd.Categorical(ordered["operation"], categories=OPERATION_ORDER, ordered=True)

    sort_keys = ["tool", "dataset", "operation"]
    if include_repeat:
        sort_keys.append("repeat")

    ordered = ordered.sort_values(by=sort_keys).reset_index(drop=True)
    for col in ("tool", "dataset", "operation"):
        ordered[col] = ordered[col].astype(str)
    return ordered


def combine_raw_results() -> pd.DataFrame:
    """Menggabungkan hasil CSV seluruh tool ke satu berkas terurut."""
    print("Menggabungkan hasil mentah benchmark:")
    frames = [read_tool_csv(tool) for tool in TOOLS]
    merged = apply_canonical_sort(pd.concat(frames, ignore_index=True), include_repeat=True)

    PROCESSED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED_CSV_PATH, index=False)
    print(f"Hasil gabungan tersimpan di {MERGED_CSV_PATH} ({len(merged)} baris, {len(TOOLS)} tool).")
    return merged


def build_summary_table(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung rata-rata, simpangan baku sampel, dan hitungan status validasi per kombinasi."""
    working = merged_df.copy()
    group_cols = ["tool", "dataset", "dataset_size", "operation"]
    metric_cols = ["wall_time_seconds", "cpu_time_seconds", "memory_mb"]

    for col in metric_cols:
        working[col] = pd.to_numeric(working[col], errors="coerce")

    normalized_status = (
        working["validation_status"].fillna("").astype(str).str.strip().str.lower()
    )
    working["_ok"] = normalized_status.isin(SUCCESS_STATUSES)

    grouped = working.groupby(group_cols, dropna=False)
    means = grouped[metric_cols].mean().add_suffix("_mean")
    stds = grouped[metric_cols].std(ddof=1).add_suffix("_std")
    repeats = grouped["repeat"].count().rename("repeat_count")
    statuses = grouped["_ok"].agg(
        success_count="sum",
        failed_count=lambda flags: int((~flags).sum()),
    )

    summary = pd.concat([means, stds, repeats, statuses], axis=1).reset_index()
    for int_col in ("repeat_count", "success_count", "failed_count"):
        summary[int_col] = summary[int_col].fillna(0).astype(int)

    summary = apply_canonical_sort(summary, include_repeat=False)
    summary.to_csv(SUMMARY_CSV_PATH, index=False)
    print(f"Ringkasan statistik tersimpan di {SUMMARY_CSV_PATH} ({len(summary)} kelompok).")
    return summary


def main() -> None:
    merged_df = combine_raw_results()
    print()
    summary_df = build_summary_table(merged_df)
    print("\nPratinjau ringkasan:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
