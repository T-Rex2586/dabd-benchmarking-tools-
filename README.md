# DABD Benchmarking Tools

Perangkat eksperimen untuk membandingkan waktu eksekusi, waktu CPU, dan pemakaian memori antara Pandas, Polars, dan Dask pada dataset Parquet NYC Yellow Taxi. Setiap library dijalankan di container Docker terpisah agar batasan resource tetap seragam, sedangkan JupyterLab dipakai hanya untuk membaca dan memvisualisasikan keluaran CSV.

## Struktur direktori

- `benchmarks/`: Dockerfile dan skrip runner untuk `pandas`, `polars`, dan `dask`.
- `analysis/`: Dockerfile dan daftar dependensi JupyterLab.
- `src/generate_data.py`: pembuat subset `100k`, `1m`, dan salinan penuh (`full`).
- `src/benchmark_utils.py`: utilitas pengukuran waktu, sampling peak RSS, dan penulis CSV.
- `src/validate_results.py`: pemeriksaan kelengkapan hasil tiap tool dan kesetaraan keluaran antar-tool.
- `src/merge_results.py`: penggabung CSV mentah beserta statistik rata-rata dan simpangan baku.
- `notebooks/benchmark.ipynb`: notebook analisis dan grafik dari berkas CSV hasil.
- `data/raw/`: lokasi dataset Parquet sumber (tidak ikut disimpan di Git).
- `data/processed/`: hasil preprocessing subset Parquet (tidak ikut disimpan di Git).
- `results/raw/`: berkas CSV mentah dari masing-masing container benchmark.
- `results/processed/`: berkas gabungan, ringkasan statistik, dan laporan validasi.

## Persiapan dataset

Simpan berkas `yellow_tripdata_2026-07.parquet` ke dalam folder `data/raw/`, lalu buat subset preprocessing dengan menjalankan:

```powershell
python src/generate_data.py
```

Gunakan flag `--overwrite` jika ingin mengganti berkas subset yang sudah ada, atau `--batch-size` untuk mengatur jumlah baris per batch pembacaan.

## Validasi konfigurasi dan build image

```powershell
docker compose config --quiet
docker compose build
```

## Menjalankan benchmark

Jalankan ketiga container secara bergantian agar alokasi CPU (`2.0`) dan memori (`4g`) tidak saling berebut:

```powershell
docker compose --profile benchmark run --rm pandas-benchmark
docker compose --profile benchmark run --rm polars-benchmark
docker compose --profile benchmark run --rm dask-benchmark
```

Secara default setiap operasi (`read`, `filter`, `aggregation`, `groupby`) diulang 5 kali pada tiap ukuran dataset dan ditulis ke `results/raw/<tool>/benchmark_results.csv`.

## Validasi dan penggabungan hasil

Setelah ketiga berkas CSV mentah tersedia, jalankan pemeriksaan validasi lalu gabungkan hasilnya:

```powershell
python src/validate_results.py
python src/merge_results.py
```

Keluaran tersimpan di `results/processed/` (`tool_validation_report.csv`, `validation_report.csv`, `merged_results.csv`, dan `benchmark_summary.csv`).

## Membuka JupyterLab

```powershell
docker compose up -d jupyter-analysis
docker compose logs jupyter-analysis
```

Akses `http://localhost:8888/lab` lewat browser dan tempel token yang tampil pada log container.

## Catatan metodologi

Eksekusi secara berurutan penting agar beban host antar-run tidak mengganggu hasil pengukuran. Karena seluruh skrip ini disiapkan sebagai kerangka pengujian, periksa ulang skema kolom dataset sumber, konsistensi metrik `result_rows`/`result_sum`/`result_groups`, serta hasil laporan validasi sebelum menyertakan angka ke dalam laporan atau publikasi.
