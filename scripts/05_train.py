#!/usr/bin/env python3
"""Ajusta um dos quatro modelos YOLOv8.

Os quatro usam o mesmo numero de imagens, as mesmas epocas, os mesmos
hiperparametros e a mesma semente; so muda o conjunto de treino.

Uso:
    python scripts/05_train.py --model baseline
    python scripts/05_train.py --model methodA
    python scripts/05_train.py --model methodB
    python scripts/05_train.py --model upper
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ensure_dir, get_logger, load_config

DATA_YAML = {
    "baseline": "clean_train",
    "methodA": "methodA",
    "methodB": "methodB",
    "upper": "rain_train",
}

DESCRIPTION = {
    "baseline": "imagens limpas (controla o efeito do treino extra)",
    "methodA": "limpas + chuva 2D (OpenCV)",
    "methodB": "limpas + chuva modulada por profundidade",
    "upper": "chuva real (limite superior)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(DATA_YAML))
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None, help="0, cpu, mps... (padrao: automatico)")
    parser.add_argument("--weights", default=None, help="sobrescrever o checkpoint inicial")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    logger = get_logger()

    train_cfg = cfg["train"]
    dataset_dir = cfg["paths"]["data_dir"] / DATA_YAML[args.model]
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(
            f"{data_yaml} nao existe. Rode 03_build_splits.py"
            + (" e 04_generate_rain.py" if args.model in ("methodA", "methodB") else "")
        )

    images_dir = dataset_dir / "images"
    n_images = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
    if n_images == 0:
        raise SystemExit(f"Nenhuma imagem em {images_dir}")

    from ultralytics import YOLO

    weights = args.weights or train_cfg["weights"]
    logger.info("Modelo %s (%s)", args.model, DESCRIPTION[args.model])
    logger.info("%d imagens | pesos iniciais %s", n_images, weights)

    run_name = args.model
    yolo = YOLO(weights)
    yolo.train(
        data=str(data_yaml),
        epochs=args.epochs or int(train_cfg["epochs"]),
        imgsz=args.imgsz or int(train_cfg["imgsz"]),
        batch=args.batch or int(train_cfg["batch"]),
        patience=int(train_cfg["patience"]),
        seed=int(train_cfg["seed"]),
        deterministic=True,
        workers=int(train_cfg["workers"]),
        project=str(cfg["paths"]["runs_dir"]),
        name=run_name,
        exist_ok=True,
        device=args.device if args.device is not None else train_cfg.get("device"),
        pretrained=True,
        val=True,
        plots=True,
        verbose=True,
    )

    # Com project/name/exist_ok fixos o diretorio e deterministico; nao depende
    # do valor de retorno de train(), que varia entre versoes do Ultralytics.
    save_dir = Path(cfg["paths"]["runs_dir"]) / run_name
    logger.info("Concluido. Saida em %s", save_dir)
    logger.info("Melhor checkpoint: %s", save_dir / "weights" / "best.pt")

    # Guarda os argumentos efetivos junto do resultado (necessario para a Secao 4).
    effective = {
        "model": args.model,
        "description": DESCRIPTION[args.model],
        "n_images": n_images,
        "data_yaml": str(data_yaml),
        "weights": weights,
        "epochs": args.epochs or int(train_cfg["epochs"]),
        "imgsz": args.imgsz or int(train_cfg["imgsz"]),
        "batch": args.batch or int(train_cfg["batch"]),
        "patience": int(train_cfg["patience"]),
        "seed": int(train_cfg["seed"]),
    }
    with open(save_dir / "effective_args.json", "w", encoding="utf-8") as handle:
        json.dump(effective, handle, indent=2, ensure_ascii=False)

    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        target = ensure_dir(cfg["paths"]["results_dir"]) / "training"
        ensure_dir(target)
        shutil.copy2(results_csv, target / f"{args.model}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
