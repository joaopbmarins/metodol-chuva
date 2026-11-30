"""Utilidades compartilhadas pelos scripts do experimento.

Todos os caminhos do config.yaml sao resolvidos a partir da pasta experimento/.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Carrega o YAML e converte a secao ``paths`` em Paths absolutos."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.exists():
        raise SystemExit(f"Configuracao nao encontrada: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    cfg["root"] = ROOT
    resolved = {}
    for key, value in cfg.get("paths", {}).items():
        candidate = Path(value).expanduser()
        resolved[key] = candidate if candidate.is_absolute() else (ROOT / candidate)
    cfg["paths"] = resolved
    return cfg


def get_logger(name: str = "experimento") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dir(path: str | os.PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_list(path: str | os.PathLike) -> list[str]:
    """Le uma lista de nomes de arquivo (uma por linha, '#' comenta)."""
    path = Path(path)
    if not path.exists():
        return []
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(line)
    return items


def write_list(path: str | os.PathLike, items: Iterable[str]) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    items = list(items)
    path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")
    return path


def link_or_copy(src: str | os.PathLike, dst: str | os.PathLike, copy: bool = False) -> None:
    """Cria um symlink (padrao) ou copia o arquivo, ignorando destino existente."""
    src, dst = Path(src), Path(dst)
    if dst.exists() or dst.is_symlink():
        return
    ensure_dir(dst.parent)
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            # Alguns sistemas de arquivos nao suportam symlink; cai para copia.
            shutil.copy2(src, dst)


def stem_of(name: str) -> str:
    """Nome sem extensao (o BDD100K usa .jpg)."""
    return Path(name).stem


# O release de 2018 usa nomes diferentes para tres classes do det_20.
CATEGORY_ALIASES = {
    "person": "pedestrian",
    "bike": "bicycle",
    "motor": "motorcycle",
}


def canonical_category(category: str | None) -> str | None:
    """Converte `person/bike/motor` para os nomes das 10 classes do artigo."""
    if category is None:
        return None
    name = str(category).strip()
    return CATEGORY_ALIASES.get(name, name)


def image_name(name: str | None) -> str:
    """Garante extensao de imagem: o release 2018 guarda so o uuid."""
    if not name:
        return ""
    name = str(name).strip()
    if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return name
    return f"{name}.jpg"


def _per_image_dir(cfg: dict, split: str) -> Path | None:
    """Localiza `labels/100k/<split>` (release 2018, um JSON por imagem)."""
    candidates = []
    labels_root = cfg["paths"].get("labels_root")
    if labels_root:
        candidates.extend([Path(labels_root) / "100k" / split, Path(labels_root) / split])
    bdd_labels = Path(cfg["paths"]["bdd_root"]) / "labels"
    candidates.extend([bdd_labels / "100k" / split, bdd_labels / split])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def label_source(cfg: dict, split: str) -> tuple[str, Path]:
    """Detecta o formato de rotulos disponivel para o split.

    Retorna ``("per_image_2018", dir)`` ou ``("det_20", labels_dir)``.
    """
    per_image = _per_image_dir(cfg, split)
    if per_image is not None:
        n_files = sum(1 for _ in per_image.glob("*.json"))
        if n_files:
            return "per_image_2018", per_image

    labels_dir = Path(cfg["paths"]["bdd_root"]) / "labels"
    weather_path = labels_dir / f"bdd100k_labels_images_{split}.json"
    det_path = labels_dir / "det_20" / f"det_{split}.json"
    if weather_path.exists() and det_path.exists():
        return "det_20", labels_dir

    checked = [str(p) for p in [per_image, weather_path, det_path] if p is not None]
    raise SystemExit(
        f"Nenhum rotulo encontrado para o split '{split}'. Verifiquei:\n  "
        + "\n  ".join(checked)
        + "\nConfigure paths.labels_root ou paths.bdd_root no config.yaml."
    )


def _objects_from_entry(entry: dict) -> list[dict]:
    """Achata `frames[*].objects`; aceita tambem `labels` no nivel raiz."""
    objects: list[dict] = []
    for frame in entry.get("frames") or []:
        objects.extend(frame.get("objects") or [])
    if not objects:
        objects.extend(entry.get("labels") or [])
    return objects


def _iter_per_image(directory: Path) -> Iterator[dict]:
    for path in sorted(directory.glob("*.json")):
        with open(path, "r", encoding="utf-8") as handle:
            entry = json.load(handle)
        attributes = entry.get("attributes") or {}
        yield {
            "name": image_name(entry.get("name") or path.stem),
            "weather": str(attributes.get("weather") or "unknown").strip().lower(),
            "objects": _objects_from_entry(entry),
            "has_det_labels": True,
            "source": path,
        }


def _iter_det_20(cfg: dict, split: str, labels_dir: Path) -> Iterator[dict]:
    weather_path = labels_dir / f"bdd100k_labels_images_{split}.json"
    det_path = labels_dir / "det_20" / f"det_{split}.json"
    with open(weather_path, "r", encoding="utf-8") as handle:
        weather_entries = json.load(handle)
    with open(det_path, "r", encoding="utf-8") as handle:
        det_entries = json.load(handle)

    det_by_name = {}
    for entry in det_entries:
        name = image_name(entry.get("name"))
        if name:
            det_by_name[name] = entry

    for entry in weather_entries:
        name = image_name(entry.get("name"))
        if not name:
            continue
        attributes = entry.get("attributes") or {}
        det_entry = det_by_name.get(name) or {}
        yield {
            "name": name,
            "weather": str(attributes.get("weather") or "unknown").strip().lower(),
            "objects": list(det_entry.get("labels") or []),
            "has_det_labels": name in det_by_name,
            "source": weather_path,
        }


def iter_image_records(cfg: dict, split: str) -> Iterator[dict]:
    """Itera imagens com clima, caixas e nome de arquivo ja normalizados.

    Detecta automaticamente entre o release de 2018 (um JSON por imagem, com
    `frames[*].objects`) e o formato antigo (`bdd100k_labels_images_*.json` +
    `det_20/det_*.json`).
    """
    source, path = label_source(cfg, split)
    get_logger().info("%s: rotulos em %s (%s)", split, path, source)
    if source == "per_image_2018":
        yield from _iter_per_image(path)
    else:
        yield from _iter_det_20(cfg, split, path)


def resolve_optional(cfg: dict, value: str | None) -> Path | None:
    """Resolve um caminho opcional relativo a raiz do projeto."""
    if not value:
        return None
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else (Path(cfg["root"]) / candidate)


def fmt(value: float, digits: int = 4) -> str:
    """Formata numero para tabela; usa virgula decimal (padrao do artigo)."""
    if value is None:
        return "-"
    try:
        if value != value:  # NaN
            return "-"
    except TypeError:
        return "-"
    return f"{value:.{digits}f}".replace(".", ",")


def classes_from(cfg: dict) -> Sequence[str]:
    return list(cfg["dataset"]["classes"])
