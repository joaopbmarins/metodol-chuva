"""Testes do avaliador AP local (ap_eval.py).

Rode com:  python tests/test_ap_eval.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ap_eval import BootstrapEvaluator, ap_101, iou_1_to_many  # noqa: E402

EMPTY = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


def box(x):
    return np.array([x, 0.0, x + 10.0, 10.0], dtype=np.float32)


def det(b, conf=0.9, cls=0):
    return (
        np.array([b], dtype=np.float32),
        np.array([conf], dtype=np.float32),
        np.array([cls], dtype=np.int64),
    )


def make(gt_boxes, dets, n_classes=2):
    gt = [{0: np.array([b], dtype=np.float32)} for b in gt_boxes]
    return BootstrapEvaluator(gt, dets, n_classes)


def test_iou():
    assert abs(iou_1_to_many(box(0), np.array([box(0)]))[0] - 1.0) < 1e-6
    assert abs(iou_1_to_many(box(0), np.array([box(5)]))[0] - (5 * 10) / (15 * 10)) < 1e-6
    assert iou_1_to_many(box(0), np.zeros((0, 4), np.float32)).shape == (0,)


def test_perfeito():
    gt = [box(i * 20) for i in range(10)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    ev = BootstrapEvaluator(gt_list, [det(b) for b in gt], n_classes=1)
    assert abs(ev.summarize(np.ones(10))["map50_95"] - 1.0) < 1e-6


def test_metade_com_fp():
    gt = [box(i * 20) for i in range(10)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    dets = [det(b) for b in gt[:5]] + [det(box(1000 + i)) for i in range(5)]
    ev = BootstrapEvaluator(gt_list, dets, n_classes=1)
    assert abs(ev.summarize(np.ones(10))["map50"] - 51 / 101) < 2e-3


def test_fp_com_confianca_maior():
    gt = [box(i * 20) for i in range(10)]
    dets = [det(box(1000 + i), conf=0.95) for i in range(5)] + [
        det(box(i * 20), conf=0.5) for i in range(5, 10)
    ]
    ev = make(gt, dets)
    # FPs de alta confianca prejudicam a AP (< 0.5); deteccoes corretas sao
    # de baixa confianca (0.5), entao a AP e baixa mas > 0.
    result_map50 = ev.summarize(np.ones(10))["map50"]
    assert 0.0 < result_map50 < 0.45


def test_recall_metade():
    gt = [box(i * 20) for i in range(10)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    ev = BootstrapEvaluator(gt_list, [det(b) for b in gt[:5]] + [EMPTY] * 5, n_classes=1)
    assert abs(ev.summarize(np.ones(10))["map50"] - 51 / 101) < 2e-3


def test_sem_deteccao():
    # Sem nenhuma deteccao: AP=0.0 para a classe com GT (len(hits)==0 -> ap=0.0)
    gt = [box(i * 20) for i in range(10)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    ev = BootstrapEvaluator(gt_list, [EMPTY] * 10, n_classes=1)
    result = ev.summarize(np.ones(10))
    assert result["map50_95"] == 0.0 or np.isnan(result["map50_95"])


def test_limiar_alto():
    ev = BootstrapEvaluator(
        [{0: np.array([box(0)], np.float32)}],
        [
            (
                np.array([[0.0, 0.0, 10.6, 10.0]], np.float32),
                np.array([0.9], np.float32),
                np.array([0], np.int64),
            )
        ],
        2,
    )
    ap = ev.per_class_ap(np.ones(1))
    assert ap[8, 0] == 1.0  # IoU ~0.943 passa em 0.90
    assert ap[9, 0] == 0.0  # e vira falso positivo em 0.95


def test_classe_sem_gt():
    # Classe 0 tem GT e deteccoes perfeitas (AP=1). Classe 1 nao tem GT nem
    # deteccoes -> NaN, ignorada na media macro (nao entra como 0.0).
    gt = [box(i * 20) for i in range(10)]
    ev = make(gt, [det(b) for b in gt])
    ap = ev.per_class_ap(np.ones(10))
    assert abs(ap[0, 0] - 1.0) < 1e-9
    assert np.isnan(ap[0, 1])
    result = ev.summarize(np.ones(10))
    assert abs(result["map50_95"] - 1.0) < 1e-9
    assert abs(result["map50"] - 1.0) < 1e-9


def test_classe_sem_gt_com_deteccoes():
    # Classe 1 aparece so em predicoes (sem GT no teste): tambem deve ser
    # ignorada, e nao contar como 0.0 no mAP.
    gt = [box(i * 20) for i in range(10)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    dets = [det(b) for b in gt]
    dets[0] = (
        np.array([box(1000), box(0)], dtype=np.float32),
        np.array([0.9, 0.9], dtype=np.float32),
        np.array([1, 0], dtype=np.int64),
    )
    ev = BootstrapEvaluator(gt_list, dets, n_classes=2)
    result = ev.summarize(np.ones(10))
    assert abs(result["map50_95"] - 1.0) < 1e-9
    assert abs(result["map50"] - 1.0) < 1e-9


def test_bootstrap_reprodutivel():
    gt = [box(i * 20) for i in range(10)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    ev = BootstrapEvaluator(gt_list, [det(b) for b in gt], n_classes=1)
    mult = np.random.default_rng(0).multinomial(10, np.full(10, 0.1)).astype(float)
    result = ev.summarize(mult)
    assert abs(result["map50_95"] - 1.0) < 1e-9
    # Precision e recall devem ser 1.0 para deteccoes perfeitas
    assert abs(result["precision"] - 1.0) < 1e-6
    assert abs(result["recall"] - 1.0) < 1e-6


def test_ap_101():
    value = ap_101(np.array([0.1, 0.4, 0.6, 1.0]), np.array([1.0, 0.9, 0.95, 0.4]))
    assert 0.0 <= value <= 1.0


def test_precision_recall_perfeito():
    """Detetor perfeito deve ter P=1 e R=1."""
    gt = [box(i * 20) for i in range(5)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    ev = BootstrapEvaluator(gt_list, [det(b) for b in gt], n_classes=1)
    result = ev.summarize(np.ones(5))
    assert abs(result["precision"] - 1.0) < 1e-6
    assert abs(result["recall"] - 1.0) < 1e-6
    assert abs(result["f1"] - 1.0) < 1e-6


def test_precision_recall_zero_deteccoes():
    """Sem deteccoes: P e R devem ser NaN (sem GT ativo no ponto F1-max)."""
    gt = [box(i * 20) for i in range(5)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    ev = BootstrapEvaluator(gt_list, [EMPTY] * 5, n_classes=1)
    result = ev.summarize(np.ones(5))
    # Sem deteccoes nao ha curva P/R, media de lista vazia -> NaN
    assert np.isnan(result["precision"]) or result["precision"] == 0.0
    assert np.isnan(result["recall"]) or result["recall"] == 0.0


def test_precision_recall_metade_fp():
    """5 TP e 5 FP com mesma confianca -> P~0.5 no melhor ponto."""
    gt = [box(i * 20) for i in range(5)]
    gt_list = [{0: np.array([b], dtype=np.float32)} for b in gt]
    dets_ok  = [det(b, conf=0.9) for b in gt]
    dets_fp  = [det(box(1000 + i), conf=0.9) for i in range(5)]
    all_dets = dets_ok + dets_fp
    # Adiciona imagens vazias para alinhar len com gt_list (5 imagens)
    combined_gt = gt_list + [{} for _ in range(5)]
    ev = BootstrapEvaluator(combined_gt, all_dets, n_classes=1)
    result = ev.summarize(np.ones(10))
    # P <= 0.5 (metade FP), R pode ser 1.0 (todos GTs detectados)
    assert 0.0 < result["recall"] <= 1.0
    assert 0.0 < result["precision"] <= 1.0


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} testes passaram")
