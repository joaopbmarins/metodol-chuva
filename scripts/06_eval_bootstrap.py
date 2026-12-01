#!/usr/bin/env python3
"""Avalia os modelos em chuva real e em clima limpo e calcula a fracao recuperada.

Etapas:
1. Infere as deteccoes de cada modelo nos dois conjuntos de teste (cache em npz).
2. Calcula mAP50-95, mAP50 e AP por classe.
3. Bootstrap por imagens (reamostragem com reposicao) para os intervalos de confianca.
4. Calcula F_queda e F_real e escreve as tabelas da Secao 5.

Uso:
    python scripts/06_eval_bootstrap.py
    python scripts/06_eval_bootstrap.py --bootstrap 200 --limit 100
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ap_eval import BootstrapEvaluator
from common import (
    classes_from,
    ensure_dir,
    fmt,
    get_logger,
    load_config,
    read_list,
    stem_of,
)

MODELS = ("baseline", "methodA", "methodB", "upper")
LABEL = {
    "baseline": "Baseline (treino limpo)",
    "methodA": "Método A (chuva 2D)",
    "methodB": "Método B (chuva com profundidade)",
    "upper": "Limite superior (chuva real)",
}
SETS = ("rain_test", "clean_test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--bootstrap", type=int, default=None, help="numero de reamostragens")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    parser.add_argument("--limit", type=int, default=0, help="usar so N imagens por conjunto (teste rapido)")
    parser.add_argument("--force", action="store_true", help="ignorar o cache de predicoes")
    parser.add_argument(
        "--checkpoint",
        default="best",
        choices=("best", "last"),
        help="checkpoint avaliado (o cache de predicoes e por checkpoint)",
    )
    parser.add_argument("--verify", action="store_true", help="comparar o mAP local com o yolo val")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=None, help="batch de inferencia (sobrescreve config)")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Anotacoes
# --------------------------------------------------------------------------- #
def load_gt(labels_dir: Path, names: list[str], n_classes: int, image_size) -> list[dict]:
    width, height = image_size
    gt = []
    for name in names:
        path = labels_dir / f"{stem_of(name)}.txt"
        by_class: dict[int, list[list[float]]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls = int(parts[0])
                cx, cy, w, h = (float(v) for v in parts[1:])
                by_class.setdefault(cls, []).append(
                    [
                        (cx - w / 2.0) * width,
                        (cy - h / 2.0) * height,
                        (cx + w / 2.0) * width,
                        (cy + h / 2.0) * height,
                    ]
                )
        gt.append({cls: np.asarray(boxes, dtype=np.float32) for cls, boxes in by_class.items()})
    return gt


# --------------------------------------------------------------------------- #
# Predicoes
# --------------------------------------------------------------------------- #
def predict_set(weights: Path, names: list[str], images_dir: Path, cfg: dict, cache: Path, force: bool, logger, device=None, batch=None):
    eval_cfg = cfg["eval"]
    batch_size = max(1, int(batch if batch is not None else eval_cfg.get("batch", 1)))
    meta = {
        "weights": str(weights),
        "n": len(names),
        "conf": float(eval_cfg["conf"]),
        "iou": float(eval_cfg["iou"]),
        "max_det": int(eval_cfg["max_det"]),
        "batch": batch_size,
        "imgsz": int(eval_cfg["imgsz"]),
    }

    if cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as data:
            stored = json.loads(str(data["meta"]))
            if stored == meta:
                return (
                    data["boxes"],
                    data["conf"],
                    data["cls"],
                    data["img"],
                )
            logger.info("Cache desatualizado em %s; recalculando", cache.name)

    import gc
    import torch
    from ultralytics import YOLO

    logger.info("Inferindo %d imagens com %s (batch=%d)", len(names), weights.parent.parent.name, batch_size)
    model = YOLO(str(weights))
    name_to_index = {name: idx for idx, name in enumerate(names)}
    sources = [str(images_dir / name) for name in names]

    boxes_all, conf_all, cls_all, img_all = [], [], [], []
    # Ultralytics treats a Python list source as a single batch of size len(source),
    # ignoring batch=...; chunking here enforces the configured batch_size.
    for start in range(0, len(sources), batch_size):
        chunk = sources[start : start + batch_size]
        for result in model.predict(
            source=chunk,
            conf=float(eval_cfg["conf"]),
            iou=float(eval_cfg["iou"]),
            max_det=int(eval_cfg["max_det"]),
            batch=len(chunk),
            imgsz=int(eval_cfg["imgsz"]),
            device=device,
            stream=True,
            verbose=False,
        ):
            index = name_to_index.get(Path(result.path).name)
            if index is None:
                continue
            box = result.boxes
            if box is None or len(box) == 0:
                continue
            xyxy = box.xyxy.cpu().numpy().astype(np.float32)
            boxes_all.append(xyxy)
            conf_all.append(box.conf.cpu().numpy().astype(np.float32))
            cls_all.append(box.cls.cpu().numpy().astype(np.int64))
            img_all.append(np.full(len(xyxy), index, dtype=np.int64))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if boxes_all:
        boxes = np.concatenate(boxes_all)
        conf = np.concatenate(conf_all)
        cls = np.concatenate(cls_all)
        img = np.concatenate(img_all)
    else:
        boxes = np.zeros((0, 4), np.float32)
        conf = np.zeros(0, np.float32)
        cls = np.zeros(0, np.int64)
        img = np.zeros(0, np.int64)

    ensure_dir(cache.parent)
    np.savez(cache, boxes=boxes, conf=conf, cls=cls, img=img, meta=json.dumps(meta))
    return boxes, conf, cls, img


def to_per_image(boxes, conf, cls, img, n_images: int) -> list[tuple]:
    dets = [(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))] * n_images
    dets = list(dets)
    for i in range(n_images):
        mask = img == i
        if mask.any():
            dets[i] = (boxes[mask], conf[mask], cls[mask])
    return dets


# --------------------------------------------------------------------------- #
# Saidas
# --------------------------------------------------------------------------- #
def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_results_table(path: Path, rows: list[dict]) -> None:
    lines = [
        "% Gerado por 06_eval_bootstrap.py",
        "% Requer \\usepackage{booktabs} (a classe acmart ja carrega).",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Desempenho do YOLOv8 em chuva real (split de valida\\c{c}\\~ao do BDD100K).",
        "    Intervalos de confian\\c{c}a de 95\\% obtidos por bootstrap sobre as imagens.}",
        "  \\label{tab:resultados}",
        "  \\begin{tabular}{lcc}",
        "    \\toprule",
        "    Modelo & mAP\\textsubscript{50-95} [IC 95\\%] & mAP\\textsubscript{50} \\\\",
        "    \\midrule",
    ]
    for row in rows:
        if row["set"] != "rain_test":
            continue
        cell = f"{fmt(row['map50_95'])} [{fmt(row['map50_95_lo'], 3)}; {fmt(row['map50_95_hi'], 3)}]"
        lines.append(f"    {LABEL[row['model']]} & {cell} & {fmt(row['map50'])} \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_fraction_table(path: Path, rows: list[dict]) -> None:
    lines = [
        "% Gerado por 06_eval_bootstrap.py",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Fra\\c{c}\\~ao da queda recuperada pelos m\\'etodos de chuva sint\\'etica.",
        "    Valores entre colchetes: intervalo de confian\\c{c}a de 95\\%.}",
        "  \\label{tab:fracao}",
        "  \\begin{tabular}{lcc}",
        "    \\toprule",
        "    Modelo & F\\textsubscript{queda} & F\\textsubscript{real} \\\\",
        "    \\midrule",
    ]
    for row in rows:
        queda = f"{fmt(row['f_queda'], 3)} [{fmt(row['f_queda_lo'], 3)}; {fmt(row['f_queda_hi'], 3)}]"
        real = f"{fmt(row['f_real'], 3)} [{fmt(row['f_real_lo'], 3)}; {fmt(row['f_real_hi'], 3)}]"
        lines.append(f"    {LABEL[row['model']]} & {queda} & {real} \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator is None or numerator is None:
        return float("nan")
    if not np.isfinite(denominator) or abs(denominator) < 1e-9:
        return float("nan")
    return float(numerator / denominator)


def verify_against_ultralytics(
    cfg: dict, models, sets, point: dict, logger, device=None, checkpoint: str = "best"
) -> None:
    """Compara o mAP calculado aqui com o ``yolo val`` do Ultralytics.

    Serve para validar o avaliador local: se as duas implementacoes concordarem,
    o bootstrap esta medindo a mesma metrica que o restante do artigo cita.
    """
    from ultralytics import YOLO

    for model in models:
        weights = cfg["paths"]["runs_dir"] / model / "weights" / f"{checkpoint}.pt"
        if not weights.exists() or model not in point:
            continue
        for set_name in sets:
            data_yaml = cfg["paths"]["data_dir"] / set_name / "data.yaml"
            if not data_yaml.exists() or set_name not in point[model]:
                continue
            yolo = YOLO(str(weights))
            metrics = yolo.val(
                data=str(data_yaml),
                split="val",
                imgsz=int(cfg["eval"]["imgsz"]),
                conf=float(cfg["eval"]["conf"]),
                iou=float(cfg["eval"]["iou"]),
                max_det=int(cfg["eval"]["max_det"]),
                device=device,
                verbose=False,
            )
            reference = float(metrics.box.map)
            reference50 = float(metrics.box.map50)
            local = point[model][set_name]
            logger.info(
                "[verify] %s / %s: local mAP50-95=%.4f | yolo=%.4f (dif=%.4f)",
                model,
                set_name,
                local["map50_95"],
                reference,
                local["map50_95"] - reference,
            )
            logger.info(
                "[verify] %s / %s: local mAP50=%.4f | yolo=%.4f",
                model,
                set_name,
                local["map50"],
                reference50,
            )


# --------------------------------------------------------------------------- #
# Principal
# --------------------------------------------------------------------------- #
def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    logger = get_logger()

    classes = list(classes_from(cfg))
    n_classes = len(classes)
    results_dir = ensure_dir(cfg["paths"]["results_dir"])
    preds_dir = ensure_dir(results_dir / "preds")
    tables_dir = ensure_dir(results_dir / "tables")

    n_boot = args.bootstrap or int(cfg["eval"]["bootstrap"])
    boot_seed = int(cfg["eval"]["bootstrap_seed"])
    image_size = cfg["dataset"]["image_size"]

    # Conjuntos de teste
    gt_by_set = {}
    names_by_set = {}
    for set_name in args.sets:
        dataset_dir = cfg["paths"]["data_dir"] / set_name
        names = read_list(cfg["paths"]["manifests_dir"] / f"split_{set_name}.txt")
        if not names:
            names = sorted(p.name for p in (dataset_dir / "images").iterdir())
        if args.limit:
            names = names[: args.limit]
        if not names:
            raise SystemExit(f"Conjunto vazio: {set_name}. Rode 03_build_splits.py")
        names_by_set[set_name] = names
        gt_by_set[set_name] = load_gt(dataset_dir / "labels", names, n_classes, image_size)
        logger.info("%s: %d imagens", set_name, len(names))

    # Base comum: classes com pelo menos uma anotacao em TODOS os conjuntos
    # avaliados. A media macro por conjunto usa as classes anotadas em cada
    # conjunto (convencao do AP por classe), o que deixa o numero de classes
    # diferente entre eles; a base comum permite comparar limpo x chuva sobre
    # as mesmas classes.
    common_mask = np.ones(n_classes, dtype=bool)
    for set_name in args.sets:
        totals = np.zeros(n_classes, dtype=np.float64)
        for g in gt_by_set[set_name]:
            for cls, boxes in g.items():
                totals[int(cls)] += len(boxes)
        common_mask &= totals > 0
    common_classes = [classes[i] for i in range(n_classes) if common_mask[i]]
    logger.info(
        "Base comum: %d classes (%s)",
        len(common_classes),
        ", ".join(common_classes) or "nenhuma",
    )

    # Predicoes + avaliadores
    evaluators: dict[str, dict[str, BootstrapEvaluator]] = {}
    point: dict[str, dict[str, dict]] = {}
    for model in args.models:
        weights = cfg["paths"]["runs_dir"] / model / "weights" / f"{args.checkpoint}.pt"
        if not weights.exists():
            logger.warning("Checkpoint ausente para %s (%s); modelo ignorado", model, weights)
            continue
        evaluators[model] = {}
        point[model] = {}
        for set_name in args.sets:
            # O nome do cache leva o checkpoint apenas quando nao e "best",
            # para manter validos os caches ja gerados pela rodada principal.
            ckpt_tag = "" if args.checkpoint == "best" else f"__{args.checkpoint}"
            cache = preds_dir / f"{model}__{set_name}{ckpt_tag}.npz"
            boxes, conf, cls, img = predict_set(
                weights,
                names_by_set[set_name],
                cfg["paths"]["data_dir"] / set_name / "images",
                cfg,
                cache,
                args.force,
                logger,
                device=args.device,
                batch=args.batch,
            )
            dets = to_per_image(boxes, conf, cls, img, len(names_by_set[set_name]))
            evaluator = BootstrapEvaluator(gt_by_set[set_name], dets, n_classes)
            evaluators[model][set_name] = evaluator
            multiplicity = BootstrapEvaluator.unit_multiplicity(len(dets))
            point[model][set_name] = evaluator.summarize(multiplicity)
            logger.info(
                "%s em %s: mAP50-95=%.4f mAP50=%.4f",
                model,
                set_name,
                point[model][set_name]["map50_95"],
                point[model][set_name]["map50"],
            )

    if "baseline" not in evaluators or "rain_test" not in evaluators["baseline"]:
        raise SystemExit("O baseline em rain_test e obrigatorio para calcular a fracao recuperada.")

    if args.verify:
        verify_against_ultralytics(
            cfg,
            args.models,
            args.sets,
            point,
            logger,
            device=args.device,
            checkpoint=args.checkpoint,
        )

    # Bootstrap pareado: a mesma reamostragem para todos os modelos em cada conjunto.
    logger.info("Bootstrap com %d reamostragens", n_boot)
    rng = np.random.default_rng(boot_seed)
    boot: dict[str, dict[str, list[dict]]] = {
        model: {set_name: [] for set_name in evaluators[model]} for model in evaluators
    }
    multiplicities = {}
    for set_name in args.sets:
        n = len(gt_by_set[set_name])
        multiplicities[set_name] = np.full(n, 1.0 / n)

    for _ in range(n_boot):
        mults = {
            set_name: rng.multinomial(
                len(gt_by_set[set_name]), multiplicities[set_name]
            ).astype(np.float64)
            for set_name in args.sets
        }
        for model, by_set in evaluators.items():
            for set_name, evaluator in by_set.items():
                boot[model][set_name].append(evaluator.summarize(mults[set_name]))

    def ci(values: list[float]) -> tuple[float, float]:
        array = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
        if array.size == 0:
            return float("nan"), float("nan")
        return float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))

    # Metricas com IC
    metric_rows = []
    for model in evaluators:
        for set_name in evaluators[model]:
            for metric in ("map50_95", "map50", "precision", "recall", "f1"):
                values = [entry[metric] for entry in boot[model][set_name]]
                low, high = ci(values)
                metric_rows.append(
                    {
                        "model": model,
                        "set": set_name,
                        "metric": metric,
                        "value": point[model][set_name][metric],
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

    # Delta vs baseline (diferenca pareada com IC bootstrap)
    _baseline = "baseline"
    for model in evaluators:
        if model == _baseline:
            continue
        for set_name in evaluators[model]:
            if set_name not in evaluators.get(_baseline, {}):
                continue
            for metric in ("map50_95", "map50"):
                point_val = (
                    point[model][set_name][metric]
                    - point[_baseline][set_name][metric]
                )
                delta_series = [
                    boot[model][set_name][i][metric]
                    - boot[_baseline][set_name][i][metric]
                    for i in range(n_boot)
                ]
                low, high = ci(delta_series)
                metric_rows.append(
                    {
                        "model": model,
                        "set": set_name,
                        "metric": f"delta_{metric}_vs_baseline",
                        "value": point_val,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

    # ------------------------------------------------------------------ #
    # Base comum (classes anotadas nos dois conjuntos) e queda limpo->chuva
    # ------------------------------------------------------------------ #
    def _nanmean(values) -> float:
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0 or np.all(np.isnan(array)):
            return float("nan")
        return float(np.nanmean(array))

    # rotulo -> ("metrica agregada do summarize", chave) ou ("AP por classe", chave)
    ACCESS = {
        "map50_95": ("agg", "map50_95"),
        "map50": ("agg", "map50"),
        "map50_95_common9": ("pc", "per_class"),
        "map50_common9": ("pc", "per_class50"),
    }

    def series_for(model: str, set_name: str, label: str) -> tuple[float, list[float]]:
        """Valor pontual e serie bootstrap de uma metrica (comum ou nao)."""
        kind, key = ACCESS[label]
        if kind == "agg":
            point_val = float(point[model][set_name][key])
            series = [float(entry[key]) for entry in boot[model][set_name]]
        else:
            point_val = _nanmean(point[model][set_name][key][common_mask])
            series = [
                _nanmean(entry[key][common_mask]) for entry in boot[model][set_name]
            ]
        return point_val, series

    def series_or_nan(model: str, set_name: str, label: str) -> tuple[float, list[float]]:
        if model in evaluators and set_name in evaluators[model]:
            return series_for(model, set_name, label)
        return float("nan"), [float("nan")] * n_boot

    # Valores na base comum, por modelo e conjunto
    for model in evaluators:
        for set_name in evaluators[model]:
            for label in ("map50_95_common9", "map50_common9"):
                value, series = series_for(model, set_name, label)
                low, high = ci(series)
                metric_rows.append(
                    {
                        "model": model,
                        "set": set_name,
                        "metric": label,
                        "value": value,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

    # Delta vs baseline na base comum (pareado: mesma reamostragem)
    for model in evaluators:
        if model == _baseline:
            continue
        for set_name in evaluators[model]:
            if set_name not in evaluators.get(_baseline, {}):
                continue
            for label in ("map50_95_common9", "map50_common9"):
                value, series = series_for(model, set_name, label)
                base_value, base_series = series_for(_baseline, set_name, label)
                delta_series = [v - b for v, b in zip(series, base_series)]
                low, high = ci(delta_series)
                metric_rows.append(
                    {
                        "model": model,
                        "set": set_name,
                        "metric": f"delta_{label}_vs_baseline",
                        "value": value - base_value,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

    # Queda chuva - limpo: os dois conjuntos tem imagens diferentes, entao as
    # reamostragens sao independentes entre eles (mesmo protocolo de bootstrap,
    # draws distintos por conjunto dentro de cada iteracao).
    both_sets = all(s in names_by_set for s in ("rain_test", "clean_test"))
    if both_sets:
        for model in evaluators:
            if not all(s in evaluators[model] for s in ("rain_test", "clean_test")):
                continue
            for label in ACCESS:
                rain_val, rain_series = series_for(model, "rain_test", label)
                clean_val, clean_series = series_for(model, "clean_test", label)
                drop_series = [r - c for r, c in zip(rain_series, clean_series)]
                low, high = ci(drop_series)
                metric_rows.append(
                    {
                        "model": model,
                        "set": "rain-clean",
                        "metric": f"drop_{label}",
                        "value": rain_val - clean_val,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

    # Diferenca pareada entre os dois metodos sinteticos (B - A). A e B sao
    # avaliados nas mesmas imagens, entao a mesma multiplicidade e aplicada aos
    # dois modelos dentro de cada reamostragem.
    if "methodA" in evaluators and "methodB" in evaluators:
        for set_name in evaluators["methodA"]:
            if set_name not in evaluators["methodB"]:
                continue
            for label in ACCESS:
                a_val, a_series = series_for("methodA", set_name, label)
                b_val, b_series = series_for("methodB", set_name, label)
                diff_series = [b - a for b, a in zip(b_series, a_series)]
                low, high = ci(diff_series)
                metric_rows.append(
                    {
                        "model": "methodB-methodA",
                        "set": set_name,
                        "metric": f"delta_{label}_B_minus_A",
                        "value": b_val - a_val,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

    # Fracao recuperada
    def get(model: str, set_name: str, key: str, index: int | None = None) -> float:
        if index is None:
            return point.get(model, {}).get(set_name, {}).get(key, float("nan"))
        series = boot.get(model, {}).get(set_name, [])
        if index >= len(series):
            return float("nan")
        return series[index][key]

    has_upper = "upper" in evaluators and "rain_test" in evaluators.get("upper", {})
    fraction_rows = []
    for model in ("methodA", "methodB"):
        if model not in evaluators:
            continue
        m_limpo = get("baseline", "clean_test", "map50_95")
        m_chuva = get("baseline", "rain_test", "map50_95")
        m_real = get("upper", "rain_test", "map50_95") if has_upper else float("nan")
        m_method = get(model, "rain_test", "map50_95")

        f_queda = safe_ratio(m_method - m_chuva, m_limpo - m_chuva)
        f_real = safe_ratio(m_method - m_chuva, m_real - m_chuva) if has_upper else float("nan")

        queda_series, real_series = [], []
        for i in range(n_boot):
            b_limpo = get("baseline", "clean_test", "map50_95", i)
            b_chuva = get("baseline", "rain_test", "map50_95", i)
            b_real = get("upper", "rain_test", "map50_95", i) if has_upper else float("nan")
            b_method = get(model, "rain_test", "map50_95", i)
            queda_series.append(safe_ratio(b_method - b_chuva, b_limpo - b_chuva))
            real_series.append(safe_ratio(b_method - b_chuva, b_real - b_chuva))

        queda_lo, queda_hi = ci(queda_series)
        real_lo, real_hi = ci(real_series)

        # Mesmas contas restritas a base comum (classes anotadas nos dois
        # conjuntos), para comparar limpo x chuva sobre as mesmas classes.
        c_limpo, c_limpo_s = series_or_nan(
            "baseline", "clean_test", "map50_95_common9"
        )
        c_chuva, c_chuva_s = series_or_nan(
            "baseline", "rain_test", "map50_95_common9"
        )
        c_real, c_real_s = series_or_nan("upper", "rain_test", "map50_95_common9")
        c_method, c_method_s = series_or_nan(model, "rain_test", "map50_95_common9")

        f_queda_c = safe_ratio(c_method - c_chuva, c_limpo - c_chuva)
        f_real_c = safe_ratio(c_method - c_chuva, c_real - c_chuva)
        queda_c_series = [
            safe_ratio(m - c, l - c)
            for m, c, l in zip(c_method_s, c_chuva_s, c_limpo_s)
        ]
        real_c_series = [
            safe_ratio(m - c, r - c) for m, c, r in zip(c_method_s, c_chuva_s, c_real_s)
        ]
        queda_c_lo, queda_c_hi = ci(queda_c_series)
        real_c_lo, real_c_hi = ci(real_c_series)

        fraction_rows.append(
            {
                "model": model,
                "f_queda": f_queda,
                "f_queda_lo": queda_lo,
                "f_queda_hi": queda_hi,
                "f_real": f_real,
                "f_real_lo": real_lo,
                "f_real_hi": real_hi,
                "f_queda_common9": f_queda_c,
                "f_queda_common9_lo": queda_c_lo,
                "f_queda_common9_hi": queda_c_hi,
                "f_real_common9": f_real_c,
                "f_real_common9_lo": real_c_lo,
                "f_real_common9_hi": real_c_hi,
            }
        )

    # AP por classe com IC (chuva real)
    per_class_rows = []
    for model in evaluators:
        if "rain_test" not in evaluators[model]:
            continue
        ap_point = point[model]["rain_test"]["per_class"]
        ap_boot = np.array(
            [entry["per_class"] for entry in boot[model]["rain_test"]], dtype=np.float64
        )
        for index, class_name in enumerate(classes):
            if index >= ap_point.shape[0]:
                continue
            column = ap_boot[:, index]
            low, high = ci(list(column))
            per_class_rows.append(
                {
                    "model": model,
                    "class": class_name,
                    "ap50_95": float(ap_point[index]),
                    "ci_low": low,
                    "ci_high": high,
                }
            )

    # Arquivos
    metrics_csv = results_dir / "metrics.csv"
    write_metrics_csv(metrics_csv, metric_rows)

    fraction_csv = results_dir / "fraction.csv"
    write_metrics_csv(fraction_csv, fraction_rows)

    per_class_csv = results_dir / "per_class_ci.csv"
    write_metrics_csv(per_class_csv, per_class_rows)

    table_rows = []
    for row in metric_rows:
        if row["metric"] != "map50_95":
            continue
        map50 = next(
            (
                r["value"]
                for r in metric_rows
                if r["model"] == row["model"]
                and r["set"] == row["set"]
                and r["metric"] == "map50"
            ),
            float("nan"),
        )
        table_rows.append(
            {
                "model": row["model"],
                "set": row["set"],
                "map50_95": row["value"],
                "map50_95_lo": row["ci_low"],
                "map50_95_hi": row["ci_high"],
                "map50": map50,
            }
        )

    write_results_table(tables_dir / "secao5_resultados.tex", table_rows)
    if fraction_rows:
        write_fraction_table(tables_dir / "secao5_fracao.tex", fraction_rows)

    summary = {
        "n_bootstrap": n_boot,
        "bootstrap_seed": boot_seed,
        "models": list(evaluators),
        "sets": args.sets,
        "common_classes": common_classes,
        "images": {name: len(names) for name, names in names_by_set.items()},
        "metrics": metric_rows,
        "fraction": fraction_rows,
    }
    with open(results_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    # Resumo no terminal
    logger.info("=" * 70)
    for row in table_rows:
        p = point[row["model"]][row["set"]]["precision"]
        r = point[row["model"]][row["set"]]["recall"]
        f1 = point[row["model"]][row["set"]]["f1"]
        logger.info(
            "%-28s %-10s mAP50-95=%.4f [%.4f; %.4f]  mAP50=%.4f  P=%.4f  R=%.4f  F1=%.4f",
            LABEL[row["model"]],
            row["set"],
            row["map50_95"],
            row["map50_95_lo"],
            row["map50_95_hi"],
            row["map50"],
            p,
            r,
            f1,
        )
    for row in fraction_rows:
        logger.info(
            "%-28s F_queda=%.3f [%.3f; %.3f]  F_real=%.3f [%.3f; %.3f]",
            LABEL[row["model"]],
            row["f_queda"],
            row["f_queda_lo"],
            row["f_queda_hi"],
            row["f_real"],
            row["f_real_lo"],
            row["f_real_hi"],
        )
    logger.info("=" * 70)
    logger.info("Tabelas LaTeX em %s", tables_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
