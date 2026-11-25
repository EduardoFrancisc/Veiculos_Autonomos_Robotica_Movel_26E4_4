"""
Baixa uma amostra do dataset coletado no Udacity Self-Driving Car Simulator.

O repositório espelho contém driving_log.csv e frames das câmeras center/left/right.
Este script baixa apenas a câmera central, pois o exercício usa uma imagem frontal
por registro. Por padrão, baixa 2.500 registros escolhidos aleatoriamente do CSV
original (mantendo aproximadamente a distribuição de steering). Use --limit 0
para tentar baixar todos os registros disponíveis.

Execução:
    python download_udacity_dataset.py --limit 2500

Fonte:
    https://github.com/YSHDK/car-sim-data
"""
import argparse
import csv
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

CSV_URL = "https://raw.githubusercontent.com/YSHDK/car-sim-data/master/driving_log.csv"
IMAGE_URL = "https://raw.githubusercontent.com/YSHDK/car-sim-data/master/IMG/"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "udacity"
IMG_DIR = OUT / "IMG"

def read_source_rows():
    request = Request(CSV_URL, headers={"User-Agent": "Udacity-DL-Classroom/1.0"})
    with urlopen(request, timeout=60) as response:
        content = response.read().decode("utf-8", errors="replace")
    rows = []
    for raw in csv.reader(io.StringIO(content)):
        if len(raw) < 7:
            continue
        try:
            steering = float(raw[3].strip())
            throttle = float(raw[4].strip())
            brake = float(raw[5].strip())
            speed = float(raw[6].strip())
        except (ValueError, IndexError):
            continue
        filename = Path(raw[0].strip()).name
        if filename:
            rows.append({
                "filename": filename,
                "steering": steering,
                "throttle": throttle,
                "brake": brake,
                "speed": speed
            })
    return rows

def download_one(record):
    filename = record["filename"]
    destination = IMG_DIR / filename
    if destination.exists() and destination.stat().st_size > 0:
        return record, True, "cached"
    url = IMAGE_URL + filename
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "Udacity-DL-Classroom/1.0"})
            with urlopen(request, timeout=30) as response:
                data = response.read()
            if len(data) < 1000:
                raise IOError("arquivo inesperadamente pequeno")
            destination.write_bytes(data)
            return record, True, "downloaded"
        except Exception as exc:
            if attempt == 2:
                return record, False, str(exc)
            time.sleep(1.0 + attempt)
    return record, False, "erro desconhecido"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2500,
                        help="quantidade de frames center; 0 baixa todos")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_source_rows()
    if args.limit > 0 and len(rows) > args.limit:
        rows = random.Random(args.seed).sample(rows, args.limit)
    print(f"Registros selecionados: {len(rows)}")

    successful = []
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(download_one, row) for row in rows]
        for i, future in enumerate(as_completed(futures), 1):
            record, ok, status = future.result()
            if ok:
                successful.append(record)
            else:
                failures.append((record["filename"], status))
            if i % 100 == 0 or i == len(futures):
                print(f"Processados {i}/{len(futures)} | disponíveis: {len(successful)} | falhas: {len(failures)}")

    csv_path = OUT / "driving_log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["center", "left", "right", "steering", "throttle", "brake", "speed"])
        for row in successful:
            writer.writerow([
                f"IMG/{row['filename']}", "", "",
                row["steering"], row["throttle"], row["brake"], row["speed"]
            ])

    print("\\nDataset preparado:", OUT)
    print("Imagens center baixadas/disponíveis:", len(successful))
    print("CSV:", csv_path)
    if failures:
        with open(OUT / "falhas_download.txt", "w", encoding="utf-8") as f:
            for name, error in failures:
                f.write(f"{name}\\t{error}\\n")
        print("Falhas registradas em falhas_download.txt")
    if len(successful) < 100:
        print("ATENÇÃO: menos de 100 imagens. Verifique a conexão e tente novamente.")

if __name__ == "__main__":
    main()
