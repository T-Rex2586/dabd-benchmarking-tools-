from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
RAW_PARQUET_PATH = RAW_DATA_DIR / "yellow_tripdata_2026-07.parquet"

SUBSET_TARGETS: dict[str, int | None] = {
    "taxi_100k.parquet": 100_000,
    "taxi_1m.parquet": 1_000_000,
    "taxi_full.parquet": None,
}

BATCH_SIZE = 100_000
REQUIRED_COLUMNS = {"trip_distance", "PULocationID"}


def inspect_source_file(source_path: Path) -> pq.ParquetFile:
    """Membuka file Parquet sumber dan memeriksa metadata serta kolom wajib."""
    if not source_path.exists():
        raise FileNotFoundError(f"Berkas sumber belum ada: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path sumber harus berupa berkas: {source_path}")

    parquet_file = pq.ParquetFile(source_path)
    if parquet_file.metadata is None:
        raise ValueError("Metadata file Parquet tidak terbaca.")
    if parquet_file.metadata.num_rows <= 0:
        raise ValueError("File sumber kosong dan tidak memiliki baris data.")

    schema = parquet_file.schema_arrow
    missing = REQUIRED_COLUMNS - set(schema.names)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada sumber: {sorted(missing)}")

    print("Ringkasan sumber:")
    print(f"  Lokasi     : {source_path}")
    print(f"  Baris      : {parquet_file.metadata.num_rows:,}")
    print(f"  Kolom      : {len(schema.names)}")
    print(f"  Row groups : {parquet_file.metadata.num_row_groups}")
    print(f"\nSkema Arrow:\n{schema}\n")
    return parquet_file


def extract_leading_rows(
    source_path: Path,
    target_path: Path,
    row_limit: int,
    batch_size: int,
) -> int:
    """Menyalin row_limit baris pertama sesuai urutan Parquet tanpa pengacakan."""
    reader = pq.ParquetFile(source_path)
    available_rows = reader.metadata.num_rows
    if row_limit > available_rows:
        raise ValueError(
            f"Target {row_limit:,} baris melampaui isi sumber ({available_rows:,} baris)."
        )

    written = 0
    with pq.ParquetWriter(target_path, schema=reader.schema_arrow, compression="snappy") as writer:
        for batch in reader.iter_batches(batch_size=batch_size):
            remaining = row_limit - written
            if remaining <= 0:
                break
            chunk = batch.slice(offset=0, length=min(batch.num_rows, remaining))
            if chunk.num_rows > 0:
                writer.write_batch(chunk)
                written += chunk.num_rows
            if written >= row_limit:
                break

    if written != row_limit:
        raise RuntimeError(f"Jumlah baris tertulis tidak cocok: target {row_limit:,}, hasil {written:,}.")
    return written


def verify_parquet_output(target_path: Path, expected_rows: int, expected_schema: pa.Schema) -> None:
    """Memeriksa kesesuaian jumlah baris dan skema file Parquet hasil preprocessing."""
    if not target_path.exists():
        raise FileNotFoundError(f"Berkas keluaran tidak ditemukan: {target_path}")

    produced = pq.ParquetFile(target_path)
    actual_rows = produced.metadata.num_rows
    if actual_rows != expected_rows:
        raise ValueError(
            f"Jumlah baris pada {target_path.name} tidak cocok: "
            f"diharapkan {expected_rows:,}, ditemukan {actual_rows:,}."
        )
    if not produced.schema_arrow.equals(expected_schema, check_metadata=True):
        raise ValueError(f"Skema {target_path.name} berubah dari file sumber.")

    print(f"  [OK] {target_path.name}: {actual_rows:,} baris, {len(produced.schema_arrow.names)} kolom")


def prepare_datasets(overwrite: bool = False, batch_size: int = BATCH_SIZE) -> None:
    """Membangun subset 100k, 1m, dan salinan penuh di folder processed."""
    if batch_size <= 0:
        raise ValueError("Nilai --batch-size harus lebih besar dari nol.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    source = inspect_source_file(RAW_PARQUET_PATH)
    source_rows = source.metadata.num_rows
    source_schema = source.schema_arrow

    for filename, target in SUBSET_TARGETS.items():
        if target is not None and target > source_rows:
            raise ValueError(
                f"{filename} membutuhkan {target:,} baris, sedangkan sumber hanya berisi {source_rows:,} baris."
            )

    existing = [PROCESSED_DATA_DIR / name for name in SUBSET_TARGETS if (PROCESSED_DATA_DIR / name).exists()]
    if existing and not overwrite:
        names = "\n".join(f"  - {path.name}" for path in existing)
        raise FileExistsError(
            f"Berkas hasil berikut sudah tersedia:\n{names}\n"
            "Jalankan kembali dengan flag --overwrite jika ingin menimpanya."
        )

    print("Memulai pembentukan dataset:")
    for filename, target in SUBSET_TARGETS.items():
        output_path = PROCESSED_DATA_DIR / filename
        expected_rows = source_rows if target is None else target
        print(f"\nMenyiapkan {filename}")

        if target is None:
            shutil.copy2(RAW_PARQUET_PATH, output_path)
            print("  Metode: salinan utuh dari sumber")
        else:
            count = extract_leading_rows(RAW_PARQUET_PATH, output_path, target, batch_size)
            print(f"  Metode: prefix berurutan ({count:,} baris)")

        verify_parquet_output(output_path, expected_rows, source_schema)

    print(f"\nSeluruh dataset tersimpan di {PROCESSED_DATA_DIR}.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Siapkan subset Parquet NYC Yellow Taxi (100k, 1m, full) dari data mentah."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Timpa berkas hasil di folder processed apabila sudah ada.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Ukuran batch pembacaan saat memotong subset (default: {BATCH_SIZE:,}).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        prepare_datasets(overwrite=args.overwrite, batch_size=args.batch_size)
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
