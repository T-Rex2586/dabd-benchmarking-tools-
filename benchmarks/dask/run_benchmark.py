from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dask.dataframe as dd
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.benchmark_utils import (
    REPEATS,
    build_result_row,
    ensure_datasets_exist,
    profile_task,
    resolve_dataset_paths,
    save_results_csv,
)

TOOL_NAME = os.getenv("TOOL_NAME", "dask")
OUTPUT_FILE = Path(
    os.getenv(
        "RESULTS_PATH",
        str(ROOT_DIR / "results" / "raw" / "dask" / "benchmark_results.csv"),
    )
)
SCHEDULER = "threads"

OperationResult = tuple[Any, dict[str, Any]]
OperationFn = Callable[[Path], OperationResult]


def op_read(path: Path) -> OperationResult:
    frame = dd.read_parquet(path).compute(scheduler=SCHEDULER)
    return frame, {"result_rows": len(frame), "result_sum": None, "result_groups": None}


def op_filter(path: Path) -> OperationResult:
    # Baca ulang dari disk agar waktu yang dicatat mencerminkan eksekusi penuh.
    ddf = dd.read_parquet(path)
    filtered = ddf[ddf["trip_distance"] > 0].compute(scheduler=SCHEDULER)
    return filtered, {"result_rows": len(filtered), "result_sum": None, "result_groups": None}


def op_aggregation(path: Path) -> OperationResult:
    ddf = dd.read_parquet(path)
    total = ddf["trip_distance"].sum().compute(scheduler=SCHEDULER)
    total_value = float(total) if total is not None and not math.isnan(float(total)) else None
    return total_value, {"result_rows": None, "result_sum": total_value, "result_groups": None}


def op_groupby(path: Path) -> OperationResult:
    ddf = dd.read_parquet(path)
    grouped = (
        ddf.groupby("PULocationID")["trip_distance"]
        .sum()
        .compute(scheduler=SCHEDULER)
        .reset_index()
    )
    grouped.columns = ["PULocationID", "trip_distance_sum"]
    non_null = grouped["trip_distance_sum"].dropna()
    grand_total = float(non_null.sum()) if not non_null.empty else None
    return grouped, {"result_rows": None, "result_sum": grand_total, "result_groups": len(grouped)}


OPERATIONS: dict[str, OperationFn] = {
    "read": op_read,
    "filter": op_filter,
    "aggregation": op_aggregation,
    "groupby": op_groupby,
}


def verify_output(operation: str, output: Any, row_count: int, metrics: dict[str, Any]) -> None:
    """Memastikan hasil operasi Dask sesuai dengan ukuran dan batasan data."""
    if operation == "read":
        if len(output) != row_count:
            raise ValueError(f"Jumlah baris baca tidak cocok: diharapkan {row_count}, terbaca {len(output)}.")
        if "trip_distance" not in output.columns:
            raise ValueError("Kolom trip_distance tidak tersedia pada hasil pembacaan.")
    elif operation == "filter":
        if len(output) > row_count:
            raise ValueError("Jumlah baris hasil filter melebihi ukuran dataset awal.")
        if not (output["trip_distance"] > 0).all():
            raise ValueError("Masih terdapat baris dengan trip_distance <= 0 atau bernilai kosong.")
        if len(output) != metrics["result_rows"]:
            raise ValueError("Metrik result_rows tidak sesuai dengan panjang DataFrame filter.")
    elif operation == "aggregation":
        total = metrics["result_sum"]
        if total is not None and not math.isfinite(total):
            raise ValueError("Nilai agregasi trip_distance tidak finite.")
    elif operation == "groupby":
        if not output["PULocationID"].is_unique:
            raise ValueError("Ditemukan duplikasi kunci PULocationID pada hasil groupby.")
        if len(output) != metrics["result_groups"]:
            raise ValueError("Metrik result_groups tidak sesuai dengan jumlah baris groupby.")


def execute_suite() -> list[dict[str, Any]]:
    """Menjalankan seluruh kombinasi dataset, operasi, dan pengulangan untuk Dask."""
    dataset_paths = resolve_dataset_paths()
    ensure_datasets_exist(dataset_paths)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"File keluaran sudah tersedia: {OUTPUT_FILE}. "
            "Simpan arsipnya terlebih dahulu sebelum memulai run baru."
        )

    print(f"Konfigurasi Dask: {len(dataset_paths)} dataset, {REPEATS} iterasi, scheduler={SCHEDULER}")

    rows: list[dict[str, Any]] = []
    for label, path in dataset_paths.items():
        row_count = pq.ParquetFile(path).metadata.num_rows
        print(f"\nDataset {label} ({row_count:,} baris)")

        for op_name, op_fn in OPERATIONS.items():
            for run_idx in range(1, REPEATS + 1):
                print(f"[{TOOL_NAME}] {label} | {op_name} | iterasi {run_idx}/{REPEATS}")
                (output, metrics), wall_s, cpu_s, mem_mb = profile_task(lambda fn=op_fn, p=path: fn(p))
                verify_output(op_name, output, row_count, metrics)

                rows.append(
                    build_result_row(
                        tool=TOOL_NAME,
                        dataset=label,
                        dataset_size=row_count,
                        operation=op_name,
                        repeat=run_idx,
                        wall_time=wall_s,
                        cpu_time=cpu_s,
                        memory_mb=mem_mb,
                        result_rows=metrics["result_rows"],
                        result_sum=metrics["result_sum"],
                        result_groups=metrics["result_groups"],
                        validation_status="passed",
                    )
                )
                print(f"  wall={wall_s:.4f}s | cpu={cpu_s:.4f}s | delta peak RSS={mem_mb:.2f} MB")

    save_results_csv(rows, OUTPUT_FILE)
    print(f"\nBenchmark {TOOL_NAME} selesai ({len(rows)} record).")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Pengujian kinerja Dask pada dataset NYC Yellow Taxi.")
    parser.parse_args()
    try:
        execute_suite()
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
