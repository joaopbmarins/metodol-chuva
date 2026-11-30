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
    ev = make(gt, [det(b) for b in gt])
    assert abs(ev.summarize(np.ones(10))["map50_95"] - 1.0) < 1e-6


def test_metade_com_fp():
    gt = [box(i * 20) for i in range(10)]
    dets = [det(b) for b in gt[:5]] + [det(box(1000 + i)) for i in range(5)]
    ev = make(gt, dets)
    assert abs(ev.summarize(np.ones(10))["map50"] - 51 / 101) < 2e-3


def test_fp_com_confianca_maior():
    gt = [box(i * 20) for i in range(10)]
    dets = [det(box(1000 + i), conf=0.95) for i in range(5)] + [
        det(box(i * 20), conf=0.5) for i in range(5, 10)
    ]
    ev = make(gt, dets)
    assert 0.2 < ev.summarize(np.ones(10))["map50"] < 0.45


def test_recall_metade():
    gt = [box(i * 20) for i in range(10)]
    ev = make(gt, [det(b) for b in gt[:5]] + [EMPTY] * 5)
    assert abs(ev.summarize(np.ones(10))["map50"] - 51 / 101) < 2e-3


def test_sem_deteccao():
    gt = [box(i * 20) for i in range(10)]
    ev = make(gt, [EMPTY] * 10)
    assert np.isnan(ev.summarize(np.ones(10))["map50_95"])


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
    gt = [box(i * 20) for i in range(10)]
    ev = make(gt, [det(b) for b in gt])
    assert np.isnan(ev.per_class_ap(np.ones(10))[0, 1])


def test_bootstrap_reprodutivel():
    gt = [box(i * 20) for i in range(10)]
    ev = make(gt, [det(b) for b in gt])
    mult = np.random.default_rng(0).multinomial(10, np.full(10, 0.1)).astype(float)
    assert abs(ev.summarize(mult)["map50_95"] - 1.0) < 1e-9


def test_ap_101():
    value = ap_101(np.array([0.1, 0.4, 0.6, 1.0]), np.array([1.0, 0.9, 0.95, 0.4]))
    assert 0.0 <= value <= 1.0


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} testes passaram")
