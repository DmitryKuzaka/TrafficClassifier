import hashlib
from dataclasses import replace
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from traffic_classifier import batch_predictions, import_vnat
from traffic_classifier.api import app as api
from traffic_classifier.clickhouse_client import connect
from traffic_classifier.inference import Predictor
from traffic_classifier.ml.cnn import PacketCNN
from traffic_classifier.ml.model_bundle import ModelBundle
from traffic_classifier.ml.normalization import Normalizer
from traffic_classifier.prediction_statistics import RunNotFound, prediction_statistics


def test_statistics_reports_unavailable_database(monkeypatch):
    def unavailable():
        raise OSError("temporary database outage")

    monkeypatch.setattr(api, "connect", unavailable)
    with TestClient(api.create_app(lambda: None)) as client:
        response = client.get("/api/v1/statistics")
        assert response.status_code == 503
        assert response.json()["detail"] == "ClickHouse statistics are unavailable."
        assert client.get("/api/v1/statistics", params={"n": 9}).status_code == 422
        assert client.get("/api/v1/runs").status_code == 503


def make_predictor(n):
    return Predictor(
        ModelBundle(
            PacketCNN().eval(), Normalizer(n, (0.0, 0.0), (1.0, 1.0), "i", "s"), f"model-{n}"
        )
    )


@pytest.mark.clickhouse
def test_import_predict_recover_and_report(tmp_path, monkeypatch):
    source = tmp_path / "small.h5"
    source.write_bytes(b"test vnats")
    monkeypatch.setattr(
        import_vnat, "RELEASE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()
    )
    frame = pd.DataFrame(
        {
            "file_names": [
                "nonvpn_youtube_capture1.pcap",
                "nonvpn_voip_capture1.pcap",
                "nonvpn_scp_capture1.pcap",
            ],
            "timestamps": [[1.0, 1.01], [2.0], [3601.0, 3601.01, 3601.02]],
            "sizes": [[100, 200], [300], [400, 500, 600]],
            "directions": [[1, 0], [1], [1, 0, 1]],
        }
    )
    monkeypatch.setattr(import_vnat, "read_vnat", lambda _: frame)
    monkeypatch.setattr(import_vnat, "LOCK_DIR", tmp_path)
    monkeypatch.setattr(batch_predictions, "LOCK_DIR", tmp_path)
    database = "tc_test_" + uuid4().hex
    with connect() as admin:
        admin.command(f"CREATE DATABASE {database}")
        try:
            monkeypatch.setenv("CLICKHOUSE_DATABASE", database)
            with TestClient(api.create_app(lambda: None)) as client:
                assert client.get("/api/v1/runs").json() == []
            with connect() as reader, connect() as writer:
                import_vnat.run_import(writer, source, None)
                predictor = make_predictor(8)
                predict_rows = batch_predictions.predict_rows

                def interrupted(reader, writer, predictor, run):
                    predict_rows(reader, writer, predictor, replace(run, limit=1))
                    raise RuntimeError("interrupted before completion")

                with monkeypatch.context() as scoped:
                    scoped.setattr(batch_predictions, "predict_rows", interrupted)
                    with pytest.raises(RuntimeError, match="interrupted before completion"):
                        batch_predictions.run_batch(reader, writer, predictor)
                with pytest.raises(RunNotFound):
                    prediction_statistics(reader)
                with TestClient(api.create_app(lambda: None)) as client:
                    assert client.get("/api/v1/runs").json() == []

                run = batch_predictions.run_batch(reader, writer, predictor)
                expected = prediction_statistics(reader, run_id=run.run_id)
                assert batch_predictions.run_batch(reader, writer, predictor) == run
                another = batch_predictions.run_batch(reader, writer, make_predictor(16))
                assert another.run_id != run.run_id
                writer.command(
                    "INSERT INTO prediction_runs "
                    "SELECT * FROM prediction_runs "
                    "WHERE run_id = {id:String} AND status = 'completed'",
                    parameters={"id": another.run_id},
                )
                assert expected["totals"] == {
                    "flows": 3,
                    "packets": 6,
                    "observed_packets": 6,
                    "bytes": 2100,
                }
                assert len(expected["bytes_by_start_hour_utc"]) == 2
                assert prediction_statistics(reader, n=8) == expected
                assert (
                    prediction_statistics(reader, model_id="model-16")["totals"]
                    == expected["totals"]
                )

            with TestClient(api.create_app(lambda: predictor)) as client:
                completed = client.get("/api/v1/runs").json()
                assert [item["run_id"] for item in completed] == [another.run_id, run.run_id]
                assert [(item["n"], item["flow_count"]) for item in completed] == [(16, 3), (8, 3)]
                assert all(item["completed_at"].endswith("Z") for item in completed)
                assert (
                    client.get("/api/v1/statistics", params={"run_id": run.run_id}).json()
                    == expected
                )
                assert (
                    client.get("/api/v1/statistics", params={"run_id": "0" * 64}).status_code == 404
                )
                assert (
                    client.get("/api/v1/statistics", params={"run_id": "malformed"}).status_code
                    == 422
                )
                url = f"/api/v1/runs/{run.run_id}/flows"
                labels = expected["known_labels"]
                truth = labels["class_order"][0]
                winner = labels["class_order"][labels["confusion_matrix"][0].index(1)]
                params = {"actual": truth, "predicted": winner, "limit": 1}
                response = client.get(url, params=params)
                assert response.status_code == 200
                (flow,) = response.json()
                assert flow["packets"] == {
                    "offsets_us": [0, 10000],
                    "sizes_bytes": [100, 200],
                    "directions": [1, 0],
                }
                assert flow["packet_count"] == 2
                assert flow["scores"][winner] == max(flow["scores"].values())
                assert client.get(url, params={**params, "offset": 1}).json() == []
                assert client.get(url, params={**params, "actual": "missing"}).status_code == 422
                assert (
                    client.get(f"/api/v1/runs/{'0' * 64}/flows", params=params).status_code == 404
                )
        finally:
            admin.command(f"DROP DATABASE {database}")
