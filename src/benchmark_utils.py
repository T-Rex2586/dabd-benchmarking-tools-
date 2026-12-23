from __future__ import annotations

import csv
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import psutil

T = TypeVar("T")

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "processed"

DATASET_SPECS: dict[str, str] = {
    "100k": "taxi_100k.parquet",
    "1m": "taxi_1m.parquet",
    "full": "taxi_full.parquet",
}

REPEATS = int(os.getenv("REPEATS", "5"))

RESULT_SCHEMA = [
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


def resolve_dataset_paths(data_dir: Path | None = None) -> dict[str, Path]:
    """Memetakan nama ukuran dataset ke path Parquet aktif."""
    base_dir = data_dir if data_dir is not None else Path(os.getenv("DATA_DIR", str(DEFAULT_DATA_DIR)))
    return {label: base_dir / filename for label, filename in DATASET_SPECS.items()}


def ensure_datasets_exist(dataset_paths: dict[str, Path]) -> None:
    """Memastikan seluruh file dataset yang dibutuhkan tersedia sebelum benchmark."""
    absent = [str(path) for path in dataset_paths.values() if not path.is_file()]
    if absent:
        listed = "\n".join(f"  - {item}" for item in absent)
        raise FileNotFoundError(f"Dataset belum lengkap. File yang hilang:\n{listed}")


def profile_task(
    task: Callable[[], T],
    interval_seconds: float = 0.005,
) -> tuple[T, float, float, float]:
    """Menjalankan fungsi lalu mengembalikan hasil, wall time, CPU time, dan delta peak RSS (MB)."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds harus bernilai positif.")

    proc = psutil.Process(os.getpid())
    baseline_rss = proc.memory_info().rss
    # Disimpan dalam list agar dapat diperbarui dari thread pemantau RSS.
    peak_rss = [baseline_rss]
    finished = threading.Event()

    def poll_rss() -> None:
        while not finished.is_set():
            try:
                current = proc.memory_info().rss
                if current > peak_rss[0]:
                    peak_rss[0] = current
            except psutil.Error:
                pass
            finished.wait(interval_seconds)

    monitor = threading.Thread(target=poll_rss, daemon=True)
    monitor.start()

    # Pengukuran dilakukan dalam proses yang sama sehingga RSS awal ikut memengaruhi delta.
    wall_t0 = time.perf_counter()
    cpu_t0 = time.process_time()
    try:
        output = task()
    finally:
        wall_t1 = time.perf_counter()
        cpu_t1 = time.process_time()
        finished.set()
        monitor.join()
        try:
            final_rss = proc.memory_info().rss
            if final_rss > peak_rss[0]:
                peak_rss[0] = final_rss
        except psutil.Error:
            pass

    wall_elapsed = wall_t1 - wall_t0
    cpu_elapsed = cpu_t1 - cpu_t0
    peak_delta_mb = max(0.0, (peak_rss[0] - baseline_rss) / (1024 * 1024))
    return output, wall_elapsed, cpu_elapsed, peak_delta_mb


def build_result_row(
    *,
    tool: str,
    dataset: str,
    dataset_size: int,
    operation: str,
    repeat: int,
    wall_time: float,
    cpu_time: float,
    memory_mb: float,
    result_rows: int | None = None,
    result_sum: float | None = None,
    result_groups: int | None = None,
    validation_status: str = "passed",
) -> dict[str, Any]:
    """Menyusun satu baris hasil sesuai skema CSV benchmark."""
    return {
        "tool": tool,
        "dataset": dataset,
        "dataset_size": dataset_size,
        "operation": operation,
        "repeat": repeat,
        "wall_time_seconds": wall_time,
        "cpu_time_seconds": cpu_time,
        "memory_mb": memory_mb,
        "memory_metric": "sampled_peak_rss_delta",
        "result_rows": result_rows,
        "result_sum": result_sum,
        "result_groups": result_groups,
        "validation_status": validation_status,
    }


def save_results_csv(rows: list[dict[str, Any]], destination: Path) -> None:
    """Menulis daftar hasil benchmark ke file CSV tanpa menimpa keluaran lama."""
    if not rows:
        raise ValueError("Daftar hasil kosong, tidak ada data untuk ditulis.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Cegah penimpaan agar hasil eksperimen sebelumnya tidak hilang tanpa sengaja.
    if destination.exists():
        raise FileExistsError(
            f"Berkas keluaran sudah ada di {destination}. "
            "Pindahkan atau ganti nama berkas lama sebelum menjalankan ulang."
        )

    expected_keys = set(RESULT_SCHEMA)
    for row in rows:
        missing_keys = expected_keys - row.keys()
        if missing_keys:
            raise ValueError(f"Kolom tidak lengkap pada record: {sorted(missing_keys)}")

    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_SCHEMA)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Keluaran tersimpan di {destination} ({len(rows)} baris).")
