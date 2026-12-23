from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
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

TOOL_NAME = os.getenv("TOOL_NAME", "polars")
OUTPUT_FILE = Path(
    os.getenv(
        "RESULTS_PATH",
        str(ROOT_DIR / "results" / "raw" / "polars" / "benchmark_results.csv"),
    )
)

OperationResult = tuple[Any, dict[str, Any]]
OperationFn = Callable[[Path], OperationResult]


def load_parquet(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def op_read(path: Path) -> OperationResult:
    frame = load_parquet(path)
    return frame, {"result_rows": frame.height, "result_sum": None, "result_groups": None}


def op_filter(path: Path) -> OperationResult:
    # Pembacaan ulang ikut dihitung agar perbandingan waktu end-to-end tetap adil.
    frame = load_parquet(path)
    filtered = frame.filter(pl.col("trip_distance") > 0)
    return filtered, {"result_rows": filtered.height, "result_sum": None, "result_groups": None}


def op_aggregation(path: Path) -> OperationResult:
    frame = load_parquet(path)
    total = frame.select(pl.col("trip_distance").sum()).item()
    total_value = float(total) if total is not None else None
    return total, {"result_rows": None, "result_sum": total_value, "result_groups": None}


def op_groupby(path: Path) -> OperationResult:
    frame = load_parquet(path)
    grouped = (
        frame.group_by("PULocationID", maintain_order=True)
        .agg(pl.col("trip_distance").sum())
        .rename({"trip_distance": "trip_distance_sum"})
    )
    grand_total = grouped.select(pl.col("trip_distance_sum").sum()).item()
    total_value = float(grand_total) if grand_total is not None else None
    return grouped, {"result_rows": None, "result_sum": total_value, "result_groups": grouped.height}


OPERATIONS: dict[str, OperationFn] = {
    "read": op_read,
    "filter": op_filter,
    "aggregation": op_aggregation,
    "groupby": op_groupby,
}


def verify_output(operation: str, output: Any, path: Path, metrics: dict[str, Any]) -> None:
    """Memastikan hasil tiap operasi memenuhi asumsi dasar dataset."""
    if operation == "read":
        expected = pq.ParquetFile(path).metadata.num_rows
        if output.height != expected:
            raise ValueError(f"Jumlah baris baca tidak cocok: diharapkan {expected}, terbaca {output.height}.")
        if "trip_distance" not in output.columns:
            raise ValueError("Kolom trip_distance tidak tersedia pada hasil pembacaan.")
    elif operation == "filter":
        if not isinstance(output, pl.DataFrame):
            raise TypeError("Keluaran filter seharusnya berupa DataFrame Polars.")
        if output.filter(~(pl.col("trip_distance") > 0)).height > 0:
            raise ValueError("Masih terdapat baris dengan trip_distance <= 0 atau bernilai kosong.")
        if output.height != metrics["result_rows"]:
            raise ValueError("Metrik result_rows tidak sesuai dengan tinggi DataFrame filter.")
    elif operation == "aggregation":
        total = metrics["result_sum"]
        if total is not None and not math.isfinite(total):
            raise ValueError("Nilai agregasi trip_distance tidak finite.")
    elif operation == "groupby":
        if not isinstance(output, pl.DataFrame):
            raise TypeError("Keluaran groupby seharusnya berupa DataFrame Polars.")
        if output.get_column("PULocationID").n_unique() != output.height:
            raise ValueError("Ditemukan duplikasi kunci PULocationID pada hasil groupby.")
        if output.height != metrics["result_groups"]:
            raise ValueError("Metrik result_groups tidak sesuai dengan jumlah baris groupby.")


def execute_suite() -> list[dict[str, Any]]:
    """Menjalankan seluruh kombinasi dataset, operasi, dan pengulangan untuk Polars."""
    dataset_paths = resolve_dataset_paths()
    ensure_datasets_exist(dataset_paths)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"File keluaran sudah tersedia: {OUTPUT_FILE}. "
            "Simpan arsipnya terlebih dahulu sebelum memulai run baru."
        )

    rows: list[dict[str, Any]] = []
    for label, path in dataset_paths.items():
        row_count = pq.ParquetFile(path).metadata.num_rows
        print(f"\nDataset {label} ({row_count:,} baris)")

        for op_name, op_fn in OPERATIONS.items():
            for run_idx in range(1, REPEATS + 1):
                print(f"[{TOOL_NAME}] {label} | {op_name} | iterasi {run_idx}/{REPEATS}")
                (output, metrics), wall_s, cpu_s, mem_mb = profile_task(lambda fn=op_fn, p=path: fn(p))
                verify_output(op_name, output, path, metrics)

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
                    )
                )
                print(f"  wall={wall_s:.4f}s | cpu={cpu_s:.4f}s | delta peak RSS={mem_mb:.2f} MB")

    save_results_csv(rows, OUTPUT_FILE)
    print(f"\nBenchmark {TOOL_NAME} selesai ({len(rows)} record).")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Pengujian kinerja Polars pada dataset NYC Yellow Taxi.")
    parser.parse_args()
    try:
        execute_suite()
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
