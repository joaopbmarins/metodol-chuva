#!/usr/bin/env python3
"""Conta imagens do BDD100K por condicao climatica e escreve as listas de nomes.

Le tanto o release de 2018 (um JSON por imagem, com clima e caixas juntos)
quanto o par ``bdd100k_labels_images_*.json`` + ``det_20/det_*.json``. Neste
ultimo caso, registra quantas imagens de cada clima tem rotulo de deteccao; no
formato de 2018 todas tem. As imagens sem rotulo sao descartadas em 03.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ensure_dir, get_logger, iter_image_records, load_config, write_list


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="caminho alternativo do config.yaml")
    return parser.parse_args()


def slug(weather: str) -> str:
    return weather.strip().lower().replace(" ", "_")


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    logger = get_logger()

    manifests = ensure_dir(cfg["paths"]["manifests_dir"])

    clean_weather = {w.strip().lower() for w in cfg["dataset"]["clean_weather"]}
    rain_weather = {w.strip().lower() for w in cfg["dataset"]["rain_weather"]}

    rows: list[dict] = []
    summary: dict[str, dict[str, int]] = {}

    for split in ("train", "val"):
        by_weather: Counter[str] = Counter()
        by_weather_with_det: Counter[str] = Counter()
        names_by_weather: dict[str, list[str]] = {}
        det_names: set[str] = set()
        n_total = 0

        for record in iter_image_records(cfg, split):
            name = record["name"]
            weather = record["weather"]
            n_total += 1
            by_weather[weather] += 1
            names_by_weather.setdefault(weather, []).append(name)
            if record["has_det_labels"]:
                det_names.add(name)
                by_weather_with_det[weather] += 1

        no_weather = by_weather.get("unknown", 0)
        if no_weather:
            logger.warning("%s: %d imagens sem atributo de clima", split, no_weather)

        for weather, count in sorted(by_weather.items(), key=lambda kv: -kv[1]):
            rows.append(
                {
                    "split": split,
                    "weather": weather,
                    "images": count,
                    "with_det_labels": by_weather_with_det.get(weather, 0),
                }
            )
            write_list(manifests / f"{split}_{slug(weather)}.txt", names_by_weather[weather])

        def collect(group: set[str], tag: str) -> list[str]:
            collected: list[str] = []
            for weather in sorted(group):
                collected.extend(
                    name for name in names_by_weather.get(weather, []) if name in det_names
                )
            write_list(manifests / f"{split}_{tag}.txt", collected)
            return collected

        clean_names = collect(clean_weather, "clean")
        rain_names = collect(rain_weather, "rainy")
        summary[split] = {
            "total": n_total,
            "clean": len(clean_names),
            "rainy": len(rain_names),
        }

        logger.info(
            "%s: %d imagens | limpo=%d | chuva=%d (com rotulo de deteccao)",
            split,
            n_total,
            len(clean_names),
            len(rain_names),
        )

    csv_path = manifests / "weather_counts.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "weather", "images", "with_det_labels"])
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Contagem salva em %s", csv_path)
    logger.info("Listas salvas em %s", manifests)

    needed_train = cfg["dataset"]["n_train"]
    if summary.get("train", {}).get("clean", 0) < needed_train * 1.15:
        logger.warning(
            "Poucas imagens limpas no treino (%d) para n_train=%d; ajuste n_train no config.",
            summary["train"]["clean"],
            needed_train,
        )
    if summary.get("train", {}).get("rainy", 0) < needed_train:
        logger.warning(
            "Chuva real no treino (%d) menor que n_train=%d: o limite superior usara menos imagens.",
            summary["train"]["rainy"],
            needed_train,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
