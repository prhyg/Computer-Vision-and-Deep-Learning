"""Pertemuan 9: mencatat eksperimen PJ1 ke MLflow TANPA melatih ulang, dan (opsional) mengukur FPS.

Skrip ini mencari setiap folder eksperimen yang berisi args.yaml dan results.csv, di:
  hasil_praktik/<eksperimen>/       (keluaran 06_latih_bandingkan.py)
  runs/detect/<eksperimen>/         (keluaran bawaan Ultralytics)
  atau folder lain lewat --folder
Lalu mencatat setiap eksperimen sebagai satu run MLflow: parameter, metrik, kurva per epoch, artefak, dan best.pt.

Bagian yang TIDAK wajib ada (skrip tetap jalan dan memberi peringatan bila tidak ada):
  hasil_praktik_<NIM>.csv   -> bila tidak ada, metrik akhir diambil dari epoch terbaik di results.csv
  hasil_praktik_<NIM>.txt   -> bila tidak ada, sidik jari dihitung ulang dari folder dataset (--dataset)
  weights/best.pt           -> bila tidak ada, run diberi tanda peringatan

Pemakaian (dari folder proyek PJ1):
  pip install mlflow
  python 08_catat_mlflow.py --nim 4222401003
  python 08_catat_mlflow.py --nim 4222401003 --ukur-fps                  # ukur FPS di CPU laptop
  python 08_catat_mlflow.py --nim 4222401003 --ukur-fps --device 0       # ukur FPS di GPU / Jetson
  mlflow ui                                                              # buka http://127.0.0.1:5000
Menjalankan ulang aman: run lama dengan nama yang sama diganti, tidak dobel.
"""
import argparse
import csv
import hashlib
import os
import platform
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
import yaml

p = argparse.ArgumentParser()
p.add_argument("--nim", required=True)
p.add_argument("--folder", default=None, help="folder berisi eksperimen (default: cari hasil_praktik/ lalu runs/detect/)")
p.add_argument("--dataset", default="dataset_v1", help="folder dataset, untuk menghitung sidik jari bila .txt tidak ada")
p.add_argument("--experiment", default=None, help="nama experiment MLflow (default: pj1-<NIM>)")
p.add_argument("--ukur-fps", action="store_true", help="ukur latency dan FPS dari best.pt (batch 1)")
p.add_argument("--device", default="cpu", help="perangkat untuk ukur FPS: cpu, 0 (GPU), dll.")
p.add_argument("--perangkat", default=None, help="nama perangkat untuk tag, misal 'Jetson Orin Nano' (default: nama komputer)")
args = p.parse_args()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
exp = mlflow.set_experiment(args.experiment or f"pj1-{args.nim}")


def peringatan(teks):
    print(f"  ! {teks}")


def baca_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def angka(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def sidik_jari_dataset(root):
    """Hash isi label (deteksi) atau daftar file gambar (klasifikasi) untuk sidik jari dataset."""
    h = hashlib.sha256()
    root = Path(root)
    files = sorted((root / "labels").rglob("*.txt"))
    if files:
        for f in files:
            h.update(f.read_bytes())
        return h.hexdigest()[:12].upper()
    # fallback klasifikasi: hash daftar path+ukuran file di train/val/test
    img_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imgs = sorted(
        p for split in ("train", "val", "test")
        for p in (root / split).rglob("*")
        if p.is_file() and p.suffix.lower() in img_ext
    )
    if not imgs:
        imgs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in img_ext)
    for f in imgs:
        rel = f.relative_to(root).as_posix()
        h.update(f"{rel}\t{f.stat().st_size}\n".encode())
    return h.hexdigest()[:12].upper() if imgs else None


# --- 1. Cari folder eksperimen ---
kandidat = [Path(args.folder)] if args.folder else [
    Path("hasil_praktik"), Path("hasil_praktik_klasifikasi"), Path("runs/detect"), Path("runs/classify"),
]
eksperimen = []
for root in kandidat:
    if root.is_dir():
        eksperimen += [d for d in sorted(root.iterdir()) if (d / "args.yaml").exists() and (d / "results.csv").exists()]
if not eksperimen:
    raise SystemExit("Tidak ada folder eksperimen (berisi args.yaml dan results.csv) di " + ", ".join(map(str, kandidat))
                     + ". Pakai --folder untuk menunjuk folder yang benar.")
print(f"Ditemukan {len(eksperimen)} eksperimen: {', '.join(d.name for d in eksperimen)}")

# --- 2. Ringkasan dan sidik jari (opsional) ---
ringkas, sidik, terpilih = {}, None, ""
kandidat_csv = [Path(f"hasil_praktik_{args.nim}.csv"), Path(f"hasil_praktik_klasifikasi_{args.nim}.csv")]
kandidat_txt = [Path(f"hasil_praktik_{args.nim}.txt"), Path(f"hasil_praktik_klasifikasi_{args.nim}.txt")]
f_csv = next((p for p in kandidat_csv if p.exists()), kandidat_csv[0])
f_txt = next((p for p in kandidat_txt if p.exists()), kandidat_txt[0])
if f_csv.exists():
    ringkas = {r.get("eksperimen", ""): r for r in baca_csv(f_csv)}
else:
    peringatan(f"{f_csv.name} tidak ada; metrik akhir diambil dari epoch terbaik di results.csv")
if f_txt.exists():
    teks = f_txt.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"sidik jari label:\s*([0-9A-F]+)", teks)
    sidik = m.group(1) if m else None
    m = re.search(r"Model terpilih.*?:\s*(\S+)", teks)
    terpilih = m.group(1) if m else ""
if not sidik:
    sidik = sidik_jari_dataset(args.dataset)
    if sidik:
        print(f"Sidik jari dihitung dari {args.dataset}/labels: {sidik}")
    else:
        sidik = "tidak-diketahui"
        peringatan("sidik jari dataset tidak ditemukan; pakai --dataset untuk menunjuk folder dataset")

try:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
except Exception:
    commit = "bukan-repo-git"


def ukur_fps(bobot, imgsz, folder_gambar, n=50, pemanasan=10):
    from ultralytics import YOLO
    gambar = sorted(p for p in Path(folder_gambar).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:n]
    if not gambar:
        return None
    model = YOLO(str(bobot))
    for g in gambar[:pemanasan]:
        model.predict(str(g), imgsz=imgsz, device=args.device, verbose=False)
    waktu = []
    for g in gambar:
        t0 = time.perf_counter()
        model.predict(str(g), imgsz=imgsz, device=args.device, verbose=False)
        waktu.append((time.perf_counter() - t0) * 1000)
    waktu.sort()
    rata = sum(waktu) / len(waktu)
    return rata, waktu[int(0.95 * (len(waktu) - 1))], 1000 / rata


# --- 3. Catat setiap eksperimen ---
for folder in eksperimen:
    nama = folder.name
    print(f"\n[{nama}]")
    a = yaml.safe_load(open(folder / "args.yaml", encoding="utf-8")) or {}
    rows = baca_csv(folder / "results.csv")
    kolom_map = next((k for k in (rows[0] if rows else {}) if k.startswith("metrics/mAP50-95")), None)
    kolom_acc = next((k for k in (rows[0] if rows else {}) if k.startswith("metrics/accuracy_top1")), None)
    task = a.get("task", "classify" if kolom_acc else "detect")

    # Hapus run lama dengan nama yang sama supaya tidak dobel
    lama = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{nama}'")
    for rid in lama.get("run_id", []):
        mlflow.delete_run(rid)

    with mlflow.start_run(run_name=nama):
        mlflow.log_params({k: a[k] for k in ["model", "epochs", "imgsz", "batch", "seed", "pretrained",
                                             "optimizer", "lr0", "lrf", "hsv_h", "hsv_v", "mosaic", "fliplr",
                                             "erasing", "auto_augment", "cos_lr", "amp"] if k in a})
        r = ringkas.get(nama)
        mlflow.set_tags({"nim": args.nim, "dataset_sidik_jari": sidik, "git_commit": commit,
                         "perubahan": r.get("perubahan", "-") if r else "-",
                         "task": str(task),
                         "terpilih": str(nama == terpilih)})

        # Metrik akhir: dari ringkasan bila ada, kalau tidak dari epoch terbaik di results.csv
        if r and (angka(r.get("mAP50-95")) is not None or angka(r.get("top1")) is not None):
            # ambil semua metrik yang tersedia dari ringkasan (deteksi & klasifikasi)
            metrik = {
                "val_mAP50": r.get("mAP50"),
                "val_mAP50_95": r.get("mAP50-95"),
                "val_precision": r.get("precision"),
                "val_recall": r.get("recall"),
                "val_accuracy_top1": r.get("top1"),
                "val_accuracy_top5": r.get("top5"),
                "val_loss": r.get("val_loss"),
                "inferensi_ms_val": r.get("inferensi_ms"),
                "waktu_latih_menit": r.get("waktu_latih_menit"),
            }
        elif kolom_map:
            best = max(rows, key=lambda x: angka(x.get(kolom_map)) or -1)
            g = lambda awal: next((best[k] for k in best if k.startswith(awal)), None)
            metrik = {"val_mAP50": g("metrics/mAP50("), "val_mAP50_95": g("metrics/mAP50-95"),
                      "val_precision": g("metrics/precision"), "val_recall": g("metrics/recall")}
            mlflow.set_tag("sumber_metrik", f"results.csv epoch {best.get('epoch')}")
        elif kolom_acc:
            best = max(rows, key=lambda x: angka(x.get(kolom_acc)) or -1)
            g = lambda awal: next((best[k] for k in best if k.startswith(awal)), None)
            metrik = {"val_accuracy_top1": g("metrics/accuracy_top1"), "val_accuracy_top5": g("metrics/accuracy_top5"),
                      "val_loss": g("val/loss"), "train_loss": g("train/loss")}
            mlflow.set_tag("sumber_metrik", f"results.csv epoch {best.get('epoch')}")
        else:
            metrik = {}
            peringatan("kolom metrik (mAP/accuracy) tidak ditemukan di results.csv")
        metrik = {k: angka(v) for k, v in metrik.items() if angka(v) is not None}
        mlflow.log_metrics(metrik)

        # Kurva per epoch (nama kolom berbeda antar versi YOLO, jadi dicari dengan awalan)
        kurva = [
            # deteksi
            ("train/box_loss", "train_box_loss"), ("val/box_loss", "val_box_loss"),
            ("metrics/mAP50-95", "epoch_mAP50_95"), ("metrics/mAP50(B)", "epoch_mAP50"),
            ("metrics/precision(B)", "epoch_precision"), ("metrics/recall(B)", "epoch_recall"),
            # klasifikasi
            ("train/loss", "train_loss"), ("val/loss", "val_loss"),
            ("metrics/accuracy_top1", "epoch_accuracy_top1"), ("metrics/accuracy_top5", "epoch_accuracy_top5"),
        ]
        for row in rows:
            step = int(angka(row.get("epoch")) or 0)
            for awal, nama_m in kurva:
                k = next((k for k in row if k == awal or k.startswith(awal)), None)
                if k and angka(row[k]) is not None:
                    mlflow.log_metric(nama_m, angka(row[k]), step=step)

        # Artefak
        for f in ["args.yaml", "results.csv", "results.png"]:
            if (folder / f).exists():
                mlflow.log_artifact(str(folder / f), artifact_path="training")
        for f in folder.glob("*.png"):
            if f.name.startswith(("confusion_matrix", "BoxPR", "BoxF1", "PR_curve", "F1_curve")):
                mlflow.log_artifact(str(f), artifact_path="evaluasi")

        bobot = folder / "weights" / "best.pt"
        if bobot.exists():
            mlflow.log_artifact(str(bobot), artifact_path="weights")
            if args.ukur_fps:
                data_ref = Path(a.get("data", ""))
                folder_val = None
                if data_ref.is_file():
                    d = yaml.safe_load(open(data_ref, encoding="utf-8")) or {}
                    base = Path(d.get("path") or data_ref.parent)
                    folder_val = base / d.get("val", "") if d.get("val") else None
                elif data_ref.is_dir():
                    # klasifikasi: data bisa berupa folder dataset langsung
                    for calon in [data_ref / "val", data_ref / "test", data_ref]:
                        if calon.exists():
                            folder_val = calon
                            break
                folder_val = folder_val if folder_val and folder_val.exists() else Path(args.dataset)
                hasil = ukur_fps(bobot, int(a.get("imgsz", 640)), folder_val)
                if hasil:
                    lat, p95, fps = hasil
                    mlflow.log_metrics({"latency_ms": lat, "latency_p95_ms": p95, "fps": fps})
                    mlflow.set_tags({"perangkat_fps": args.perangkat or f"{platform.node()} ({args.device})"})
                    print(f"  FPS {fps:.1f} | latency {lat:.1f} ms | p95 {p95:.1f} ms")
                else:
                    peringatan("tidak ada gambar untuk mengukur FPS; pakai --dataset")
        else:
            mlflow.set_tag("peringatan", "best.pt tidak ditemukan; model tidak bisa dipakai ulang")
            peringatan("best.pt tidak ditemukan di weights/")
        ringkas_metrik = metrik.get('val_mAP50_95', metrik.get('val_accuracy_top1', '?'))
        label_metrik = "mAP50-95" if 'val_mAP50_95' in metrik else ("accuracy_top1" if 'val_accuracy_top1' in metrik else "metrik")
        print(f"  tercatat: {label_metrik} val = {ringkas_metrik}")

print("\nSelesai. Jalankan 'mlflow ui' lalu buka http://127.0.0.1:5000 (mode Model training).")
