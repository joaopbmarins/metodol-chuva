#!/usr/bin/env python3
"""Monta os conjuntos de treino e teste e os data.yaml do Ultralytics.

Estrutura gerada em ``data/``:

    clean_train/{images,labels}   base de baseline, A e B
    clean_val/{images,labels}     holdout, validacao dos quatro modelos
    rain_train/{images,labels}    limite superior
    rain_test/{images,labels}     teste em chuva real
    clean_test/{images,labels}    teste em clima limpo (m_limpo)
    methodA/{images,labels}       rotulos do clean_train; imagens geradas em 04
    methodB/{images,labels}       idem

As imagens sao symlinks para o BDD100K (use --copy se o sistema nao suportar).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    classes_from,
    ensure_dir,
    get_logger,
    link_or_copy,
    load_config,
    read_list,
    resolve_optional,
    stem_of,
    write_list,
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--copy", action="store_true", help="copiar imagens em vez de symlink")
    return parser.parse_args()


def build_dataset(
    dst: Path,
    names: list[str],
    images_dir: Path,
    labels_dir: Path,
    copy: bool,
    logger,
) -> int:
    if dst.exists():
        for sub in ("images", "labels"):
            target = dst / sub
            if target.exists():
                for child in target.iterdir():
                    if child.is_symlink() or child.is_file():
                        child.unlink()
    ensure_dir(dst / "images")
    ensure_dir(dst / "labels")

    missing = 0
    for name in names:
        stem = stem_of(name)
        src_image = images_dir / name
        src_label = labels_dir / f"{stem}.txt"
        if not src_image.exists() or not src_label.exists():
            missing += 1
            continue
        link_or_copy(src_image, dst / "images" / name, copy=copy)
        link_or_copy(src_label, dst / "labels" / f"{stem}.txt", copy=copy)

    if missing:
        logger.warning("%s: %d imagens ignoradas por falta de arquivo", dst.name, missing)
    return len(names) - missing


def write_data_yaml(dst: Path, train: str, val: Path, classes: list[str]) -> None:
    content = {
        "path": str(dst.resolve()),
        "train": train,
        "val": str(val.resolve()),
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    with open(dst / "data.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(content, handle, sort_keys=False, allow_unicode=True)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    logger = get_logger()

    ds = cfg["dataset"]
    paths = cfg["paths"]
    manifests = paths["manifests_dir"]
    data_dir = ensure_dir(paths["data_dir"])

    labels_train = paths["work_dir"] / "labels_yolo" / "train"
    labels_val = paths["work_dir"] / "labels_yolo" / "val"
    images_train = paths["bdd_root"] / "images" / "100k" / "train"
    images_val = paths["bdd_root"] / "images" / "100k" / "val"

    if not labels_train.exists() or not labels_val.exists():
        raise SystemExit(
            "Rotulos YOLO ausentes. Rode 02_convert_labels.py antes de montar os conjuntos."
        )

    def available(names: list[str], labels_dir: Path, images_dir: Path) -> list[str]:
        kept, dropped = [], 0
        for name in names:
            if (labels_dir / f"{stem_of(name)}.txt").exists() and (images_dir / name).exists():
                kept.append(name)
            else:
                dropped += 1
        if dropped:
            logger.warning("%d imagens descartadas (sem imagem ou sem rotulo)", dropped)
        return kept

    clean_train_pool = available(read_list(manifests / "train_clean.txt"), labels_train, images_train)
    rain_train_pool = available(read_list(manifests / "train_rainy.txt"), labels_train, images_train)
    rain_val_pool = available(read_list(manifests / "val_rainy.txt"), labels_val, images_val)
    clean_val_pool = available(read_list(manifests / "val_clean.txt"), labels_val, images_val)

    if not clean_train_pool:
        raise SystemExit(
            "Nenhuma imagem limpa encontrada. Rode 01_count_rain.py e confira o bdd_root."
        )

    exclude_path = resolve_optional(cfg, ds.get("exclude_test"))
    excludes = set(read_list(exclude_path)) if exclude_path else set()
    if excludes:
        logger.info("Excluindo %d imagens do teste (exclude_test)", len(excludes))

    rng = random.Random(int(ds.get("split_seed", 2026)))
    rng.shuffle(clean_train_pool)
    rng.shuffle(rain_train_pool)
    rng.shuffle(rain_val_pool)
    rng.shuffle(clean_val_pool)

    n_train = int(ds["n_train"])
    n_hold = max(1, round(n_train * float(ds.get("val_fraction", 0.1))))
    n_test = int(ds["n_test"])

    if len(clean_train_pool) < n_train + n_hold:
        raise SystemExit(
            f"Imagens limpas insuficientes: {len(clean_train_pool)} < {n_train + n_hold}. "
            "Reduza dataset.n_train no config."
        )
    if len(rain_train_pool) < n_train:
        logger.warning(
            "Chuva real no treino insuficiente (%d < %d): o limite superior usara %d imagens",
            len(rain_train_pool),
            n_train,
            len(rain_train_pool),
        )

    clean_train = clean_train_pool[:n_train]
    clean_val = clean_train_pool[n_train : n_train + n_hold]
    rain_train = rain_train_pool[:n_train]

    rain_test = [n for n in rain_val_pool if n not in excludes][:n_test]
    clean_test = [n for n in clean_val_pool if n not in excludes][:n_test]

    if len(rain_test) < n_test:
        logger.warning(
            "Apenas %d imagens de chuva no val (pedido: %d). "
            "O teste sera menor e os intervalos de confianca mais largos.",
            len(rain_test),
            n_test,
        )
    if len(clean_test) < n_test:
        logger.warning("Apenas %d imagens limpas no val (pedido: %d)", len(clean_test), n_test)

    overlap = set(clean_train) & set(rain_test)
    if overlap:
        raise SystemExit(f"Vazamento entre treino e teste: {len(overlap)} imagens")

    sources = {
        "clean_train": (clean_train, images_train, labels_train),
        "clean_val": (clean_val, images_train, labels_train),
        "rain_train": (rain_train, images_train, labels_train),
        "rain_test": (rain_test, images_val, labels_val),
        "clean_test": (clean_test, images_val, labels_val),
    }

    counts = {}
    for name, (names, images_dir, labels_dir) in sources.items():
        counts[name] = build_dataset(
            data_dir / name, names, images_dir, labels_dir, args.copy, logger
        )
        write_list(manifests / f"split_{name}.txt", names)
        logger.info("%s: %d imagens", name, counts[name])

    # A e B reaproveitam os rotulos do clean_train; as imagens vem do script 04.
    for method in ("methodA", "methodB"):
        dst = ensure_dir(data_dir / method)
        ensure_dir(dst / "images")
        labels_out = ensure_dir(dst / "labels")
        for child in labels_out.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink()
        for name in clean_train:
            src = labels_train / f"{stem_of(name)}.txt"
            if src.exists():
                link_or_copy(src, labels_out / f"{stem_of(name)}.txt", copy=args.copy)
        logger.info("%s: rotulos preparados (%d); imagens serao geradas por 04", method, len(clean_train))

    classes = list(classes_from(cfg))
    write_data_yaml(data_dir / "clean_train", "images", data_dir / "clean_val" / "images", classes)
    write_data_yaml(data_dir / "rain_train", "images", data_dir / "clean_val" / "images", classes)
    write_data_yaml(data_dir / "methodA", "images", data_dir / "clean_val" / "images", classes)
    write_data_yaml(data_dir / "methodB", "images", data_dir / "clean_val" / "images", classes)
    write_data_yaml(data_dir / "clean_val", "images", data_dir / "clean_val" / "images", classes)
    write_data_yaml(data_dir / "rain_test", "images", data_dir / "rain_test" / "images", classes)
    write_data_yaml(data_dir / "clean_test", "images", data_dir / "clean_test" / "images", classes)

    summary = {
        "counts": counts,
        "n_train": n_train,
        "n_holdout": n_hold,
        "n_test": n_test,
        "excluded": len(excludes),
        "seed": ds.get("split_seed", 2026),
    }
    summary_path = ensure_dir(paths["results_dir"]) / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    logger.info("Resumo em %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
