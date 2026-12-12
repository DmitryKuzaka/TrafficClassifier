"""Export labeled VNAT validation prefixes for the local web demo."""

import json
from typing import TypedDict

import numpy as np
import torch

from traffic_classifier.forest_inference import load_forest_predictor
from traffic_classifier.inference import load_predictor
from traffic_classifier.ml.baseline import summarize_prefixes
from traffic_classifier.ml.dataset import DEFAULT_BUNDLE, MAX_PACKETS, Bundle, load_bundle
from traffic_classifier.ml.prefix_study import DEFAULT_OUTPUT, predict_cnn
from traffic_classifier.prediction_statistics import FlowPackets, TrafficClass
from traffic_classifier.vnat_groups import CLASSES

DEMO_FILE = DEFAULT_OUTPUT / "demo-examples.json"


class DemoExample(TypedDict):
    id: str
    category: TrafficClass
    packets: FlowPackets


def example(data: Bundle, index: int, n: int, name: str) -> DemoExample:
    sizes, directions, gaps = data.features[index, :, :n]
    return {
        "id": name,
        "category": CLASSES[data.labels[index]],
        "packets": {
            "offsets_us": np.rint(gaps.astype(np.float64) * 1000)
            .astype(np.int64)
            .cumsum()
            .tolist(),
            "sizes_bytes": sizes.astype(int).tolist(),
            "directions": directions.astype(int).tolist(),
        },
    }


def build_examples() -> list[DemoExample]:
    torch.set_num_threads(2)
    cnn = load_predictor()
    forest = load_forest_predictor(cnn.n)
    data = load_bundle(DEFAULT_BUNDLE, "validation")
    cnn_classes = predict_cnn(cnn.bundle, data)
    forest_classes = forest.estimator.predict(summarize_prefixes(data, cnn.n))
    both_correct = (cnn_classes == data.labels) & (forest_classes == data.labels)
    complete_prefix = data.mask[:, cnn.n - 1]

    def first(mask: np.ndarray, name: str) -> int:
        rows = np.flatnonzero(mask)
        if not len(rows):
            raise ValueError(f"No validation example available for {name}.")
        return int(rows[0])

    examples = []
    for label, name in enumerate(CLASSES):
        row = first((data.labels == label) & both_correct & complete_prefix, name)
        examples.append(example(data, row, cnn.n, name))
    voice = CLASSES.index("voice")
    different = (data.labels == voice) & (forest_classes == voice) & (cnn_classes != voice)
    row = first(different & complete_prefix, "disagreement")
    examples.append(example(data, row, cnn.n, "disagreement"))

    row = first(data.mask[:, MAX_PACKETS - 1] & both_correct, "long flow")
    for count in (16, 32, MAX_PACKETS):
        examples.append(example(data, row, count, f"long-{count}"))
    return examples


def read_demo_examples() -> list[DemoExample]:
    return json.loads(DEMO_FILE.read_text(encoding="utf-8"))


def main() -> None:
    examples = build_examples()
    DEMO_FILE.write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(examples)} labeled validation examples to {DEMO_FILE}")


if __name__ == "__main__":
    main()
