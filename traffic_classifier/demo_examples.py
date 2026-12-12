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
        rows = np.flatnonzero(data.labels == label)
        rows = rows[np.lexsort((rows, ~complete_prefix[rows], ~both_correct[rows]))]
        prefixes = data.features[rows, :, : cnn.n].reshape(len(rows), 3 * cnn.n)
        counts = data.mask[rows, : cnn.n].sum(axis=1)
        _, unique = np.unique(np.column_stack((prefixes, counts)), axis=0, return_index=True)
        for number, index in enumerate(np.sort(unique)[:3], start=1):
            example_id = name if number == 1 else f"{name}-{number}"
            examples.append(example(data, int(rows[index]), int(counts[index]), example_id))
    voice = CLASSES.index("voice")
    different = (data.labels == voice) & (forest_classes == voice) & (cnn_classes != voice)
    row = first(different & complete_prefix, "disagreement")
    examples.append(example(data, row, cnn.n, "disagreement"))

    row = first(data.mask[:, MAX_PACKETS - 1] & both_correct, "long flow")
    examples.append(example(data, row, MAX_PACKETS, f"long-{MAX_PACKETS}"))
    return examples


def read_demo_examples() -> list[DemoExample]:
    examples = json.loads(DEMO_FILE.read_text(encoding="utf-8"))
    # Ignore the two shorter copies in demo files exported before the list was simplified.
    return [item for item in examples if item["id"] not in ("long-16", "long-32")]


def main() -> None:
    examples = build_examples()
    DEMO_FILE.write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(examples)} labeled validation examples to {DEMO_FILE}")


if __name__ == "__main__":
    main()
