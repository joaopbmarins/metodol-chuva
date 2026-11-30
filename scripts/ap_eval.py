"""Calculo de AP/mAP com suporte a bootstrap por imagens.

O Ultralytics so devolve mAP agregado, o que nao permite reamostrar imagens.
Aqui a correspondencia deteccao<->anotacao e feita uma vez por limiar de IoU e o
resultado e guardado como um vetor (imagem, confianca, acerto). Reamostrar
imagens passa a ser apenas uma soma ponderada pela multiplicidade de cada imagem,
o que reproduz exatamente o bootstrap com reposicao.

A implementacao segue o COCO: AP com 101 pontos de recall, sem limite de area e
sem tratamento de crowd (o BDD100K nao tem anotacoes crowd).
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 1.0, 0.05), 2)  # 0.50 ... 0.95


def iou_1_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU entre uma caixa xyxy e um conjunto de caixas xyxy."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float64)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_box = max((box[2] - box[0]), 0) * max((box[3] - box[1]), 0)
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0, None
    )
    union = area_box + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """AP no estilo COCO (101 pontos de recall, envelope de precisao)."""
    if len(recall) == 0:
        return float("nan")
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    grid = np.linspace(0.0, 1.0, 101)
    idx = np.clip(np.searchsorted(mrec, grid, side="left"), 0, len(mpre) - 1)
    return float(np.mean(mpre[idx]))


class BootstrapEvaluator:
    """Pre-computa a correspondencia e permite metricas ponderadas por imagem.

    Parameters
    ----------
    gt:
        Lista (uma por imagem) de dicts ``{classe: array (n, 4) xyxy}``.
    dets:
        Lista (uma por imagem) de tuplas ``(boxes (n,4) xyxy, conf (n,), cls (n,))``.
    n_classes:
        Numero de classes do dataset.
    """

    def __init__(
        self,
        gt: List[Dict[int, np.ndarray]],
        dets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        n_classes: int,
        iou_thresholds: Sequence[float] = IOU_THRESHOLDS,
    ) -> None:
        self.n_classes = int(n_classes)
        self.iou_thresholds = np.asarray(iou_thresholds, dtype=np.float64)
        self.n_img = len(gt)
        if len(dets) != self.n_img:
            raise ValueError("gt e dets precisam ter o mesmo numero de imagens")

        self.n_gt = np.zeros((self.n_img, self.n_classes), dtype=np.float64)
        for i, g in enumerate(gt):
            for cls, boxes in g.items():
                self.n_gt[i, int(cls)] = len(boxes)

        # Para cada limiar: por classe, vetores (imagem, conf, acerto) ordenados.
        self._data: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for thr in self.iou_thresholds:
            per_class = [[] for _ in range(self.n_classes)]
            for i in range(self.n_img):
                boxes, conf, cls = dets[i]
                if len(boxes) == 0:
                    continue
                order = np.argsort(-conf, kind="stable")
                used = {int(c): np.zeros(len(b), dtype=bool) for c, b in gt[i].items()}
                for j in order:
                    c = int(cls[j])
                    hit = False
                    g = gt[i].get(c)
                    if g is not None and len(g):
                        ious = iou_1_to_many(boxes[j], g)
                        ious = np.where(used[c], -1.0, ious)
                        best = int(np.argmax(ious))
                        if ious[best] >= thr:
                            used[c][best] = True
                            hit = True
                    per_class[c].append((i, float(conf[j]), hit))

            packed = []
            for entries in per_class:
                if not entries:
                    packed.append(
                        (
                            np.zeros(0, dtype=np.int64),
                            np.zeros(0, dtype=np.float64),
                            np.zeros(0, dtype=bool),
                        )
                    )
                    continue
                img_idx = np.array([e[0] for e in entries], dtype=np.int64)
                confs = np.array([e[1] for e in entries], dtype=np.float64)
                hits = np.array([e[2] for e in entries], dtype=bool)
                order = np.argsort(-confs, kind="stable")
                packed.append((img_idx[order], confs[order], hits[order]))
            self._data.append(packed)

    def per_class_ap(self, multiplicity: np.ndarray) -> np.ndarray:
        """AP por classe em cada limiar de IoU -> array (n_limiares, n_classes).

        Classes sem nenhuma anotacao no conjunto (ou na reamostragem) recebem
        NaN e ficam de fora da media macro do mAP.
        """
        mult = np.asarray(multiplicity, dtype=np.float64)
        if mult.shape != (self.n_img,):
            raise ValueError("multiplicity precisa ter uma entrada por imagem")
        ap = np.full((len(self.iou_thresholds), self.n_classes), np.nan, dtype=np.float64)
        gt_totals = mult @ self.n_gt  # (n_classes,)

        for ti, packed in enumerate(self._data):
            for c in range(self.n_classes):
                total = float(gt_totals[c])
                if total <= 0:
                    # Classe sem exemplo (nesta reamostragem): fica NaN e e
                    # ignorada pela media macro, mesmo que haja deteccoes.
                    continue
                img_idx, _conf, hits = packed[c]
                if len(hits) == 0:
                    ap[ti, c] = 0.0
                    continue
                weights = mult[img_idx]
                cum_tp = np.cumsum(hits * weights)
                cum_all = np.cumsum(weights)
                cum_fp = cum_all - cum_tp
                recall = cum_tp / total
                precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
                ap[ti, c] = ap_101(recall, precision)
        return ap

    def precision_recall_at_max_f1(self, multiplicity: np.ndarray) -> dict:
        """P, R e F1 no ponto de maximo F1 (IoU=0.50, macro sobre classes).

        Calcula a curva precisao x revocacao a IoU=0.50 para cada classe
        e encontra o limiar de confianca que maximiza o F1 por classe.
        A metrica final e a media macro dessas maximas (mesma convencao do mAP).

        Returns
        -------
        dict com chaves ``precision``, ``recall`` e ``f1``.
        """
        mult = np.asarray(multiplicity, dtype=np.float64)
        gt_totals = mult @ self.n_gt  # (n_classes,)
        packed_at50 = self._data[0]   # indice 0 = IoU 0.50

        best_p: list[float] = []
        best_r: list[float] = []

        for c in range(self.n_classes):
            total = float(gt_totals[c])
            if total <= 0:
                continue
            img_idx, confs, hits = packed_at50[c]
            if len(confs) == 0:
                best_p.append(0.0)
                best_r.append(0.0)
                continue
            weights = mult[img_idx]
            cum_tp = np.cumsum(hits.astype(np.float64) * weights)
            cum_all = np.cumsum(weights)
            cum_fp = cum_all - cum_tp
            P = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            R = cum_tp / total
            f1 = 2.0 * P * R / np.maximum(P + R, 1e-12)
            idx = int(np.argmax(f1))
            best_p.append(float(P[idx]))
            best_r.append(float(R[idx]))

        if not best_p:
            return {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}

        p_macro = float(np.mean(best_p))
        r_macro = float(np.mean(best_r))
        f1_macro = 2.0 * p_macro * r_macro / max(p_macro + r_macro, 1e-12)
        return {"precision": p_macro, "recall": r_macro, "f1": f1_macro}

    def summarize(self, multiplicity: np.ndarray) -> dict:
        """mAP50-95, mAP50, AP por classe, precisao, revocacao e F1 para uma reamostragem."""
        ap = self.per_class_ap(multiplicity)
        prf = self.precision_recall_at_max_f1(multiplicity)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            map50_95 = float(np.nanmean(ap))
            map50 = float(np.nanmean(ap[0]))
            per_class = np.nanmean(ap, axis=0)
        return {
            "map50_95": map50_95,
            "map50": map50,
            "per_class": per_class,
            # AP por classe no limiar 0.50 (mesma convencao NaN de per_class):
            # permite recompor o mAP50 sobre qualquer subconjunto de classes.
            "per_class50": ap[0].copy(),
            "precision": prf["precision"],
            "recall": prf["recall"],
            "f1": prf["f1"],
        }

    @staticmethod
    def unit_multiplicity(n_img: int) -> np.ndarray:
        return np.ones(n_img, dtype=np.float64)
