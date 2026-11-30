#!/usr/bin/env python3
"""Converte as caixas do BDD100K (release 2018 ou det_20) para o formato YOLO.

Saida: ``data/work/labels_yolo/{train,val}/<stem>.txt`` com linhas
``classe cx cy w h`` normalizadas por largura e altura da imagem.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    canonical_category,
    classes_from,
    ensure_dir,
    get_logger,
    iter_image_records,
    load_config,
    stem_of,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--verify-size",
        type=int,
        default=0,
        metavar="N",
        help="confere a resolucao de N imagens contra dataset.image_size",
    )
    return parser.parse_args()


def verify_sizes(cfg: dict, split: str, n: int, logger) -> None:
    images_dir = cfg["paths"]["bdd_root"] / "images" / "100k" / split
    expected = tuple(cfg["dataset"]["image_size"])
    found = 0
    mismatched = 0
    for path in sorted(images_dir.glob("*.jpg"))[:n]:
        image = cv2.imread(str(path))
        if image is None:
            continue
        found += 1
        if (image.shape[1], image.shape[0]) != expected:
            mismatched += 1
            logger.warning(
                "%s tem %dx%d (esperado %dx%d)",
                path.name,
                image.shape[1],
                image.shape[0],
                expected[0],
                expected[1],
            )
    if found == 0:
        logger.error("Nenhuma imagem encontrada em %s", images_dir)
    elif mismatched == 0:
        logger.info("%s: %d imagens conferidas, todas em %dx%d", split, found, *expected)


def convert_split(cfg: dict, split: str, logger) -> dict:
    classes = list(classes_from(cfg))
    class_index = {name: idx for idx, name in enumerate(classes)}
    width, height = cfg["dataset"]["image_size"]

    out_dir = ensure_dir(cfg["paths"]["work_dir"] / "labels_yolo" / split)

    box_counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    n_images = 0
    n_boxes = 0

    for entry in iter_image_records(cfg, split):
        name = entry["name"]
        if not name:
            continue
        lines: list[str] = []
        for label in entry["objects"]:
            raw_category = label.get("category")
            category = canonical_category(raw_category)
            if category not in class_index:
                skipped[str(raw_category)] += 1
                continue
            box = label.get("box2d")
            if not box:
                skipped["sem_box2d"] += 1
                continue

            x1 = max(0.0, min(float(box["x1"]), width))
            y1 = max(0.0, min(float(box["y1"]), height))
            x2 = max(0.0, min(float(box["x2"]), width))
            y2 = max(0.0, min(float(box["y2"]), height))
            w = x2 - x1
            h = y2 - y1
            if w < 1.0 or h < 1.0:
                skipped["caixa_degenerada"] += 1
                continue

            cx = (x1 + x2) / 2.0 / width
            cy = (y1 + y2) / 2.0 / height
            lines.append(
                f"{class_index[category]} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}"
            )
            box_counts[category] += 1
            n_boxes += 1

        (out_dir / f"{stem_of(name)}.txt").write_text("\n".join(lines), encoding="utf-8")
        n_images += 1

    logger.info("%s: %d imagens, %d caixas convertidas", split, n_images, n_boxes)
    if skipped:
        logger.info("  descartes: %s", dict(skipped))
    logger.info("  por classe: %s", dict(box_counts))

    return {
        "split": split,
        "images": n_images,
        "boxes": n_boxes,
        "by_class": dict(box_counts),
        "skipped": dict(skipped),
    }


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    logger = get_logger()

    if args.verify_size:
        for split in ("train", "val"):
            verify_sizes(cfg, split, args.verify_size, logger)

    stats = [convert_split(cfg, split, logger) for split in ("train", "val")]

    stats_path = ensure_dir(cfg["paths"]["work_dir"]) / "conversion_stats.json"
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
    logger.info("Estatisticas em %s", stats_path)

    empty = [s["split"] for s in stats if s["boxes"] == 0]
    if empty:
        logger.error("Nenhuma caixa convertida em: %s", empty)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
