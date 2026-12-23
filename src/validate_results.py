from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_RESULTS_DIR = ROOT_DIR / "results" / "raw"
PROCESSED_RESULTS_DIR = ROOT_DIR / "results" / "processed"
TOOL_REPORT_PATH = PROCESSED_RESULTS_DIR / "tool_validation_report.csv"
CROSS_REPORT_PATH = PROCESSED_RESULTS_DIR / "validation_report.csv"

TOOLS = ["pandas", "polars", "dask"]
EXPECTED_DATASETS = ["100k", "1m", "full"]
EXPECTED_OPERATIONS = ["read", "filter", "aggregation", "groupby"]
EXPECTED_REPEATS = [1, 2, 3, 4, 5]
EXPECTED_RECORDS_PER_TOOL = len(EXPECTED_DATASETS) * len(EXPECTED_OPERATIONS) * len(EXPECTED_REPEATS)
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

# result_rows tidak dibandingkan pada aggregation dan groupby karena tidak relevan dan bisa kosong.
OPERATION_METRICS: dict[str, list[str]] = {
    "read": ["result_rows"],
    "filter": ["result_rows"],
    "aggregation": ["result_sum"],
    "groupby": ["result_groups", "result_sum"],
}


def load_csv_for_tool(tool: str) -> pd.DataFrame:
    """Membaca berkas CSV mentah milik satu tool dan memastikan kolom wajib hadir."""
    csv_path = RAW_RESULTS_DIR / tool / "benchmark_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Berkas hasil {tool} belum ditemukan: {csv_path}")

    frame = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Kolom wajib hilang pada {tool}: {missing}")
    return frame


def find_experiment_gaps(frame: pd.DataFrame, tool: str) -> tuple[int, int]:
    """Menghitung jumlah kombinasi dataset, operasi, dan iterasi yang hilang atau berlebih."""
    expected = {
        (dataset, operation, repeat)
        for dataset in EXPECTED_DATASETS
        for operation in EXPECTED_OPERATIONS
        for repeat in EXPECTED_REPEATS
    }
    observed = set(zip(frame["dataset"], frame["operation"], frame["repeat"]))
    missing = expected - observed
    extra = observed - expected

    if missing:
        print(f"  [WARN] {tool}: {len(missing)} kombinasi tidak ditemukan")
    if extra:
        print(f"  [WARN] {tool}: {len(extra)} kombinasi di luar rancangan")
    return len(missing), len(extra)


def count_duplicate_runs(frame: pd.DataFrame, tool: str) -> int:
    """Menghitung baris yang berbagi identitas eksperimen yang sama."""
    duplicate_rows = int(frame.duplicated(subset=["dataset", "operation", "repeat"], keep=False).sum())
    if duplicate_rows:
        print(f"  [WARN] {tool}: {duplicate_rows} baris terindikasi duplikat")
    return duplicate_rows


def check_metric_bounds(frame: pd.DataFrame, tool: str) -> list[str]:
    """Memeriksa agar metrik numerik finite dan tidak bernilai negatif."""
    checked_cols = [
        "dataset_size",
        "repeat",
        "wall_time_seconds",
        "cpu_time_seconds",
        "memory_mb",
    ]
    findings: list[str] = []

    for col in checked_cols:
        series = pd.to_numeric(frame[col], errors="coerce")
        invalid_count = int((series.isna() | ~np.isfinite(series)).sum())
        if invalid_count:
            findings.append(f"{col}: {invalid_count} nilai tidak valid")

    for col in ("wall_time_seconds", "cpu_time_seconds", "memory_mb"):
        series = pd.to_numeric(frame[col], errors="coerce")
        negative_count = int((series < 0).sum())
        if negative_count:
            findings.append(f"{col}: {negative_count} nilai negatif")

    if findings:
        print(f"  [WARN] {tool}: masalah numerik terdeteksi")
        for note in findings:
            print(f"    - {note}")
    return findings


def audit_tool_results(tool: str, frame: pd.DataFrame) -> dict[str, Any]:
    """Memeriksa kelengkapan, duplikasi, status, dan kewajaran angka untuk satu tool."""
    print(f"\nMemeriksa hasil {tool}:")
    issues: list[str] = []

    if len(frame) != EXPECTED_RECORDS_PER_TOOL:
        issues.append(f"Total baris {len(frame)}, target {EXPECTED_RECORDS_PER_TOOL}")

    if not (frame["tool"] == tool).all():
        issues.append("Terdapat nilai kolom tool yang tidak cocok dengan nama folder")

    normalized_status = frame["validation_status"].fillna("").astype(str).str.strip().str.lower()
    failed_count = int((~normalized_status.isin(SUCCESS_STATUSES)).sum())
    if failed_count:
        issues.append(f"{failed_count} baris memiliki status selain passed/success")

    missing_count, extra_count = find_experiment_gaps(frame, tool)
    if missing_count:
        issues.append(f"{missing_count} kombinasi eksperimen hilang")
    if extra_count:
        issues.append(f"{extra_count} kombinasi eksperimen tidak dikenal")

    duplicates = count_duplicate_runs(frame, tool)
    if duplicates:
        issues.append(f"{duplicates} baris duplikat")

    issues.extend(check_metric_bounds(frame, tool))
    status = "success" if not issues else "failed"
    print(f"  Status: {status}")
    for note in issues:
        print(f"    - {note}")

    return {
        "tool": tool,
        "total_records": len(frame),
        "expected_records": EXPECTED_RECORDS_PER_TOOL,
        "failed_records": failed_count,
        "missing_experiments": missing_count,
        "unexpected_experiments": extra_count,
        "duplicate_rows": duplicates,
        "status": status,
        "issues": "; ".join(issues),
    }


def compare_across_tools(tool_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Membandingkan kesetaraan nilai keluaran operasi antar-tool pada tiap kombinasi."""
    print("\nMembandingkan kesetaraan hasil antar-tool:")
    combined = pd.concat(tool_frames.values(), ignore_index=True)
    records: list[dict[str, Any]] = []

    for (dataset, operation, repeat), group in combined.groupby(
        ["dataset", "operation", "repeat"], dropna=False
    ):
        present_tools = int(group["tool"].nunique())
        entry: dict[str, Any] = {
            "dataset": dataset,
            "operation": operation,
            "repeat": repeat,
            "tools_present": present_tools,
            "status": "success",
            "details": "",
        }

        if present_tools != len(TOOLS):
            entry["status"] = "failed"
            entry["details"] = "Data tool belum lengkap"
            records.append(entry)
            continue

        metrics = OPERATION_METRICS.get(operation)
        if metrics is None:
            entry["status"] = "failed"
            entry["details"] = f"Operasi tidak dikenali: {operation}"
            records.append(entry)
            continue

        mismatches: list[str] = []
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            if values.isna().all():
                mismatches.append(f"{metric}: seluruh nilai kosong")
                continue
            if values.isna().any():
                mismatches.append(f"{metric}: sebagian nilai kosong")
                continue

            if metric == "result_sum":
                # Toleransi kecil dipakai karena urutan penjumlahan float antar engine bisa berbeda.
                arr = values.to_numpy(dtype=float)
                equal = bool(np.allclose(arr, arr[0], rtol=1e-6, atol=1e-6, equal_nan=False))
            else:
                equal = bool(values.nunique() == 1)

            if not equal:
                mismatches.append(f"{metric}: berbeda antar-tool")

        if mismatches:
            entry["status"] = "failed"
            entry["details"] = "; ".join(mismatches)
        records.append(entry)

    report_df = pd.DataFrame(records)
    passed = int((report_df["status"] == "success").sum())
    failed = int((report_df["status"] == "failed").sum())
    print(f"  Kombinasi diperiksa: {len(report_df)} | lolos: {passed} | gagal: {failed}")
    return report_df


def main() -> None:
    print("Validasi hasil benchmark dimulai.")
    PROCESSED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    loaded_frames: dict[str, pd.DataFrame] = {}
    tool_summaries: list[dict[str, Any]] = []

    for tool in TOOLS:
        try:
            frame = load_csv_for_tool(tool)
            loaded_frames[tool] = frame
            tool_summaries.append(audit_tool_results(tool, frame))
        except Exception as exc:
            print(f"  [ERROR] {tool}: {exc}")
            tool_summaries.append(
                {
                    "tool": tool,
                    "total_records": 0,
                    "expected_records": EXPECTED_RECORDS_PER_TOOL,
                    "failed_records": 0,
                    "missing_experiments": None,
                    "unexpected_experiments": None,
                    "duplicate_rows": None,
                    "status": "failed",
                    "issues": str(exc),
                }
            )

    pd.DataFrame(tool_summaries).to_csv(TOOL_REPORT_PATH, index=False)
    print(f"\nLaporan per tool tersimpan di {TOOL_REPORT_PATH}")

    if len(loaded_frames) == len(TOOLS):
        cross_df = compare_across_tools(loaded_frames)
        cross_df.to_csv(CROSS_REPORT_PATH, index=False)
        print(f"Laporan kesetaraan antar-tool tersimpan di {CROSS_REPORT_PATH}")
    else:
        print("Perbandingan antar-tool dilewati karena belum semua berkas hasil tersedia.")

    print("Validasi selesai.")


if __name__ == "__main__":
    main()
