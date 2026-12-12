"""Use the frozen Random Forest on the same packet window as the site CNN."""

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from traffic_classifier.inference import PacketInput, Prediction, encode_packet_input
from traffic_classifier.ml.baseline import summarize_prefixes
from traffic_classifier.ml.dataset import Bundle
from traffic_classifier.ml.final_evaluation import DEFAULT_PROTOCOL
from traffic_classifier.ml.prefix_study import DEFAULT_OUTPUT
from traffic_classifier.vnat_groups import CLASSES


@dataclass(frozen=True)
class ForestPredictor:
    estimator: RandomForestClassifier
    n: int
    model_id: str
    import_id: str
    manifest_sha256: str

    def predict(self, packets: PacketInput) -> Prediction:
        features, mask = encode_packet_input(packets, self.n)
        bundle = Bundle(
            features=features[None, :, :],
            mask=mask[None, :],
            labels=np.array([-1]),
            flow_ids=np.array([""]),
            split="inference",
            manifest_sha256=self.manifest_sha256,
            import_id=self.import_id,
        )
        scores = self.estimator.predict_proba(summarize_prefixes(bundle, self.n))[0]
        return Prediction(
            category=CLASSES[int(scores.argmax())],
            scores=dict(zip(CLASSES, scores.tolist(), strict=True)),
            model_id=self.model_id,
            n=self.n,
            observed_packets=int(mask.sum()),
        )


def load_forest_predictor(
    n: int, protocol_path: Path = DEFAULT_PROTOCOL, study_dir: Path = DEFAULT_OUTPUT
) -> ForestPredictor:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    content = (study_dir / "forest" / f"n{n}.joblib").read_bytes()
    digest = sha256(content).hexdigest()
    if digest != protocol["lengths"][str(n)]["forest_sha256"]:
        raise ValueError("Forest differs from the version recorded in the protocol.")
    artifact = joblib.load(BytesIO(content))
    estimator = artifact["estimator"]
    if tuple(estimator.classes_) != tuple(range(len(CLASSES))):
        raise ValueError("Unexpected Random Forest class order.")
    return ForestPredictor(
        estimator=estimator,
        n=n,
        model_id=f"random-forest-v1-n{n}-{digest}",
        import_id=protocol["import_id"],
        manifest_sha256=protocol["manifest_sha256"],
    )
