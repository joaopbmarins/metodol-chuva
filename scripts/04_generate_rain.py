#!/usr/bin/env python3
"""Gera chuva sintetica pelo metodo A (2D) ou B (modulada por profundidade).

Os dois metodos compartilham o mesmo pipeline e a mesma semente por imagem: os
riscos caem nas mesmas posicoes, com os mesmos angulos e as mesmas opacidades.
A unica diferenca e que em B o comprimento e a espessura de cada risco sao
escalados pela profundidade no ponto de ancoragem, normalizados pela media de
``s`` para que o comprimento medio continue igual ao de A. Assim a comparacao
isola a correlacao tamanho x profundidade, e nao a quantidade de chuva.

Uso:
    python scripts/04_generate_rain.py --method A
    python scripts/04_generate_rain.py --method B --device 0 --batch 16
    python scripts/04_generate_rain.py --preview 5     # amostras para inspecao
    python scripts/04_generate_rain.py --depth-check data/bdd100k/images/100k/train/xxx.jpg
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ensure_dir, get_logger, load_config, read_list, stem_of


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--method", choices=["A", "B"], default=None)
    parser.add_argument("--limit", type=int, default=0, help="processar apenas as N primeiras imagens")
    parser.add_argument("--resume", action="store_true", help="pular imagens ja geradas")
    parser.add_argument("--preview", type=int, default=0, help="gerar N amostras comparativas")
    parser.add_argument("--depth-check", default=None, metavar="IMAGEM", help="testar o sentido do mapa de profundidade")
    parser.add_argument("--out-dir", default=None, help="sobrescrever o diretorio de saida")
    parser.add_argument("--device", default=None, help="0, cuda:0, cpu... (padrao: automatico)")
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="imagens por passo de inferencia de profundidade (padrao: config)",
    )
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Sementes e intensidade
# --------------------------------------------------------------------------- #
def name_seed(name: str, base_seed: int) -> int:
    digest = hashlib.sha1(f"{base_seed}:{name}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# --------------------------------------------------------------------------- #
# Riscos
# --------------------------------------------------------------------------- #
def build_streaks(width: int, height: int, rng: np.random.Generator, rain_cfg: dict, depth=None):
    """Sorteia os riscos. ``depth`` (0 = perto) ativa a modulacao do metodo B."""
    n_streaks = int(rain_cfg["_intensity"])
    angle0 = float(rng.uniform(*rain_cfg["angle_deg"]))

    streaks = []
    for _ in range(n_streaks):
        angle = angle0 + float(rng.normal(0.0, float(rain_cfg["angle_jitter"])))
        length = float(rng.uniform(*rain_cfg["length_px"]))
        thickness = float(rng.uniform(*rain_cfg["thickness_px"]))
        opacity = float(rng.uniform(*rain_cfg["opacity"]))
        cx = float(rng.uniform(0.0, width))
        cy = float(rng.uniform(0.0, height))
        streaks.append([cx, cy, angle, length, thickness, opacity])

    if depth is not None:
        scales = np.array(
            [depth_scale(depth, streak[0], streak[1], rain_cfg) for streak in streaks],
            dtype=np.float64,
        )
        mean_scale = float(scales.mean()) if len(scales) else 1.0
        if mean_scale > 1e-6:
            scales /= mean_scale  # mantem o comprimento medio igual ao do metodo A
        max_length = float(rain_cfg.get("max_length_px", 110.0))
        for streak, scale in zip(streaks, scales):
            streak[3] = min(streak[3] * float(scale), max_length)
            streak[4] = max(1.0, streak[4] * float(scale))

    return angle0, streaks


def depth_scale(depth: np.ndarray, x: float, y: float, rain_cfg: dict) -> float:
    height, width = depth.shape[:2]
    xi = int(np.clip(x, 0, width - 1))
    yi = int(np.clip(y, 0, height - 1))
    d = float(depth[yi, xi])  # 0 = perto, 1 = longe
    dcfg = rain_cfg["depth"]
    s_min = float(dcfg["scale_min"])
    s_max = float(dcfg["scale_max"])
    return s_min + (s_max - s_min) * (1.0 - d)


def directional_kernel(angle_deg: float, size: int) -> np.ndarray:
    """Kernel de desfoque de movimento na direcao da chuva."""
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[:, size // 2] = 1.0
    matrix = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (size, size))
    total = float(kernel.sum())
    return kernel / total if total > 0 else kernel


def render(img: np.ndarray, angle0: float, streaks, rain_cfg: dict) -> np.ndarray:
    height, width = img.shape[:2]
    color = tuple(float(c) for c in rain_cfg["color"])
    layer = np.zeros_like(img, dtype=np.float32)
    alpha = np.zeros((height, width), dtype=np.float32)

    for cx, cy, angle, length, thickness, opacity in streaks:
        radians = np.deg2rad(angle)
        dx = 0.5 * length * np.sin(radians)
        dy = 0.5 * length * np.cos(radians)
        p1 = (int(round(cx - dx)), int(round(cy - dy)))
        p2 = (int(round(cx + dx)), int(round(cy + dy)))
        t = max(1, int(round(thickness)))
        premul = tuple(c * float(opacity) for c in color)
        cv2.line(layer, p1, p2, premul, t, cv2.LINE_AA)
        cv2.line(alpha, p1, p2, float(opacity), t, cv2.LINE_AA)

    blur = int(rain_cfg.get("motion_blur", 0))
    if blur > 1:
        kernel = directional_kernel(angle0, blur)
        layer = cv2.filter2D(layer, -1, kernel)
        alpha = cv2.filter2D(alpha, -1, kernel)

    a = np.clip(alpha, 0.0, 1.0)[..., None]
    out = img.astype(np.float32) * (1.0 - a) + layer
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Profundidade
# --------------------------------------------------------------------------- #
def resolve_device(requested=None):
    """Converte o pedido em algo que o pipeline do transformers aceita."""
    if requested not in (None, ""):
        if str(requested).lower() in ("cpu", "-1"):
            return -1
        if str(requested).isdigit():
            return int(requested)
        return str(requested)

    import torch

    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return -1


def load_depth_pipeline(model_id: str, logger, device=None):
    from transformers import pipeline

    resolved = resolve_device(device)
    try:
        pipe = pipeline("depth-estimation", model=model_id, device=resolved)
    except Exception as exc:  # noqa: BLE001 - fallback para CPU
        logger.warning("Falha ao carregar em %s (%s); usando CPU", resolved, exc)
        pipe = pipeline("depth-estimation", model=model_id, device=-1)
    logger.info("Depth Anything carregado (%s, device=%s)", model_id, resolved)
    return pipe


def depth_from_output(out: dict, width: int, height: int) -> np.ndarray:
    """Extrai a profundidade relativa de uma saida do pipeline, no tamanho da imagem."""
    predicted = out.get("predicted_depth")
    if predicted is None:
        depth = np.asarray(out["depth"], dtype=np.float32)
        return cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)

    import torch.nn.functional as F

    tensor = predicted
    if tensor.dim() == 2:
        tensor = tensor[None, None]
    elif tensor.dim() == 3:
        tensor = tensor[None]
    tensor = tensor.float()
    tensor = F.interpolate(tensor, size=(height, width), mode="bicubic", align_corners=False)
    return tensor[0, 0].detach().cpu().numpy().astype(np.float32)


def predict_depth(pipe, img: np.ndarray) -> np.ndarray:
    """Profundidade relativa de uma imagem. Maior = mais perto (Depth Anything)."""
    from PIL import Image

    height, width = img.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return depth_from_output(pipe(pil), width, height)


def predict_depth_batch(pipe, images: list[np.ndarray]) -> list[np.ndarray]:
    """Versao em lote: um unico forward para varias imagens (ganho grande em GPU)."""
    from PIL import Image

    if len(images) == 1:
        return [predict_depth(pipe, images[0])]

    pils = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images]
    outputs = pipe(pils)
    if isinstance(outputs, dict):
        outputs = [outputs]
    return [
        depth_from_output(out, img.shape[1], img.shape[0])
        for out, img in zip(outputs, images)
    ]


def normalize_depth(pred: np.ndarray, depth_cfg: dict) -> np.ndarray:
    """Converte para distancia normalizada: 0 = perto, 1 = longe."""
    low = np.percentile(pred, float(depth_cfg["percentile_low"]))
    high = np.percentile(pred, float(depth_cfg["percentile_high"]))
    norm = np.clip((pred - low) / max(high - low, 1e-6), 0.0, 1.0)
    if depth_cfg.get("orientation", "larger_is_near") == "larger_is_near":
        return 1.0 - norm
    return norm


# --------------------------------------------------------------------------- #
# Execucao
# --------------------------------------------------------------------------- #
def generate_image(img, name: str, seed: int, rain_cfg: dict, depth=None):
    """Aplica a chuva. ``depth`` ja vem normalizado (0 = perto) ou None para o metodo A."""
    rng = np.random.default_rng(name_seed(name, seed))
    height, width = img.shape[:2]

    # Primeiro sorteio: intensidade. Igual em A e B porque a ordem e a mesma.
    intensity = int(rng.choice(np.asarray(rain_cfg["intensities"], dtype=np.int64)))
    local_cfg = dict(rain_cfg)
    local_cfg["_intensity"] = intensity

    angle0, streaks = build_streaks(width, height, rng, local_cfg, depth=depth)
    out = render(img, angle0, streaks, local_cfg)
    return out, intensity


def depth_check(path: Path, cfg: dict, logger, device=None) -> int:
    rain_cfg = cfg["rain"]
    img = cv2.imread(str(path))
    if img is None:
        logger.error("Nao foi possivel ler %s", path)
        return 1

    pipe = load_depth_pipeline(rain_cfg["depth"]["model"], logger, device)
    pred = predict_depth(pipe, img)
    height = pred.shape[0]
    top = float(pred[: height // 4].mean())
    bottom = float(pred[-height // 4 :].mean())

    logger.info("Profundidade media no topo da imagem:    %.3f", top)
    logger.info("Profundidade media na base da imagem:    %.3f", bottom)
    if bottom > top:
        logger.info("=> maior = mais PERTO. Use orientation: larger_is_near (correto para estrada).")
    else:
        logger.warning("=> maior = mais LONGE. Use orientation: larger_is_far e revise o config.")

    norm = normalize_depth(pred, rain_cfg["depth"])
    viz = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / "samples")
    cv2.imwrite(str(out_dir / "depth_check.png"), viz)
    logger.info("Mapa de distancia (0 = perto) salvo em %s", out_dir / "depth_check.png")
    return 0


def preview(cfg: dict, count: int, logger, device=None, batch: int = 8) -> int:
    paths = cfg["paths"]
    rain_cfg = cfg["rain"]
    out_dir = ensure_dir(Path(paths["results_dir"]) / "samples")
    names = read_list(paths["manifests_dir"] / "split_clean_train.txt")[:count]
    if not names:
        names = read_list(paths["manifests_dir"] / "train_clean.txt")[:count]

    pipe = load_depth_pipeline(rain_cfg["depth"]["model"], logger, device)
    images_dir = paths["bdd_root"] / "images" / "100k" / "train"

    images = []
    for name in names:
        img = cv2.imread(str(images_dir / name))
        if img is None:
            logger.warning("Imagem ilegivel: %s", name)
            continue
        images.append((name, img))

    if not images:
        logger.error("Nenhuma imagem valida para a previa")
        return 1

    preds = predict_depth_batch(pipe, [img for _, img in images])

    for (name, img), pred in zip(images, preds):
        depth = normalize_depth(pred, rain_cfg["depth"])
        img_a, intensity = generate_image(img, name, rain_cfg["seed"], rain_cfg)
        img_b, _ = generate_image(img, name, rain_cfg["seed"], rain_cfg, depth=depth)

        resized_a = cv2.resize(img_a, (640, 360), interpolation=cv2.INTER_AREA)
        resized_b = cv2.resize(img_b, (640, 360), interpolation=cv2.INTER_AREA)
        original = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)

        top = np.hstack([original, resized_a, resized_b])
        cv2.putText(top, "limpo", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(top, "A (2D)", (650, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(top, "B (prof.)", (1290, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        stem = stem_of(name)
        cv2.imwrite(str(out_dir / f"{stem}_640.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out_dir / f"{stem}_full_A.jpg"), img_a, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out_dir / f"{stem}_full_B.jpg"), img_b, [cv2.IMWRITE_JPEG_QUALITY, 92])
        logger.info("%s (intensidade %d riscos) -> %s", name, intensity, out_dir)

    logger.info(
        "Confira se os riscos continuam visiveis em 640 px. Se sumirem, aumente "
        "rain.thickness_px ou train.imgsz."
    )
    return 0


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    logger = get_logger()

    if args.depth_check:
        return depth_check(Path(args.depth_check), cfg, logger, args.device)

    rain_cfg = cfg["rain"]
    batch_size = max(1, int(args.batch or rain_cfg["depth"].get("batch", 8)))

    if args.preview:
        return preview(cfg, args.preview, logger, args.device, batch_size)
    if not args.method:
        raise SystemExit("Informe --method A, --method B, --preview N ou --depth-check IMAGEM.")

    paths = cfg["paths"]
    method = args.method

    out_dir = Path(args.out_dir) if args.out_dir else paths["data_dir"] / f"method{method}" / "images"
    out_dir = ensure_dir(out_dir)

    names = read_list(paths["manifests_dir"] / "split_clean_train.txt")
    if not names:
        names = read_list(paths["manifests_dir"] / "train_clean.txt")
    if not names:
        raise SystemExit("Lista de treino limpo vazia. Rode 01 e 03 antes.")
    if args.limit:
        names = names[: args.limit]

    images_dir = paths["bdd_root"] / "images" / "100k" / "train"

    pipe = None
    if method == "B":
        pipe = load_depth_pipeline(rain_cfg["depth"]["model"], logger, args.device)

    quality = int(rain_cfg.get("jpeg_quality", 92))
    written = 0
    pending = [n for n in names if not (args.resume and (out_dir / n).exists())]
    skipped = len(names) - len(pending)
    if skipped:
        logger.info("%d imagens ja existentes, pulando", skipped)

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]

        images: list[np.ndarray] = []
        valid: list[str] = []
        for name in chunk:
            img = cv2.imread(str(images_dir / name))
            if img is None:
                logger.warning("Imagem ilegivel, pulando: %s", name)
                continue
            images.append(img)
            valid.append(name)

        depths = None
        if pipe is not None and images:
            preds = predict_depth_batch(pipe, images)
            depths = [normalize_depth(pred, rain_cfg["depth"]) for pred in preds]

        for index, (name, img) in enumerate(zip(valid, images)):
            depth = depths[index] if depths is not None else None
            out, _intensity = generate_image(img, name, rain_cfg["seed"], rain_cfg, depth=depth)
            cv2.imwrite(str(out_dir / name), out, [cv2.IMWRITE_JPEG_QUALITY, quality])
            written += 1

        done = min(start + batch_size, len(pending))
        logger.info("%d/%d imagens", done, len(pending))

    meta = {
        "method": method,
        "images": written,
        "skipped": skipped,
        "seed": rain_cfg["seed"],
        "batch": batch_size,
        "params": {k: v for k, v in rain_cfg.items() if k != "depth"},
        "depth": rain_cfg["depth"] if method == "B" else None,
        "out_dir": str(out_dir),
    }
    meta_path = ensure_dir(paths["results_dir"]) / f"generation_{method}.json"
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    logger.info("Metodo %s: %d imagens em %s", method, written, out_dir)
    logger.info("Parametros salvos em %s", meta_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
