"""Read the published metrics from the frozen VNAT test experiment."""

import json
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from traffic_classifier.ml.final_evaluation import DEFAULT_PROTOCOL
from traffic_classifier.ml.prefix_study import DEFAULT_OUTPUT
from traffic_classifier.prediction_statistics import TrafficClass
from traffic_classifier.vnat_groups import CLASSES


class TestModelResult(TypedDict):
    macro_f1: float
    calls_correct: int
    confusion_matrix: list[list[int]]


class TestComparison(TypedDict):
    n: int
    flows: int
    calls: int
    class_order: list[TrafficClass]
    cnn: TestModelResult
    random_forest: TestModelResult


def read_test_comparison(
    report_path: Path = DEFAULT_OUTPUT / "test.json",
    protocol_path: Path = DEFAULT_PROTOCOL,
) -> TestComparison:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    report = json.loads(report_path.read_bytes())
    n = protocol["selected_cnn_n"]
    if (
        report["split"] != "test"
        or report["protocol_sha256"] != sha256(protocol_bytes).hexdigest()
        or report["manifest_sha256"] != protocol["manifest_sha256"]
        or report["selected_cnn_n"] != n
    ):
        raise ValueError("Test report does not match the frozen protocol.")

    flows = protocol["test_rules"]["flows"]
    calls = protocol["test_rules"]["support_by_class"]["voice"]
    selected = report["lengths"][str(n)]
    voice = CLASSES.index("voice")
    models: dict[str, TestModelResult] = {}
    for model in ("cnn", "random_forest"):
        metrics = selected[model]["all"]
        matrix = metrics["confusion_matrix"]
        if (
            tuple(metrics["class_order"]) != CLASSES
            or metrics["support"] != flows
            or len(matrix) != len(CLASSES)
            or any(len(row) != len(CLASSES) for row in matrix)
            or sum(matrix[voice]) != calls
            or sum(map(sum, matrix)) != flows
        ):
            raise ValueError("Test metrics are inconsistent with the frozen protocol.")
        models[model] = {
            "macro_f1": metrics["macro_f1"],
            "calls_correct": matrix[voice][voice],
            "confusion_matrix": matrix,
        }

    return {
        "n": n,
        "flows": flows,
        "calls": calls,
        "class_order": list(CLASSES),
        "cnn": models["cnn"],
        "random_forest": models["random_forest"],
    }
