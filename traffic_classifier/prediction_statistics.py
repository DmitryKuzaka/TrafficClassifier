"""Read aggregates for a single completed historical prediction run."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, TypedDict

from clickhouse_connect.driver.client import Client

from traffic_classifier.ml.packets import clean_packets
from traffic_classifier.schema import SQL_DIR
from traffic_classifier.vnat_groups import CLASSES, PREFIX_LENGTHS


class RunNotFound(ValueError):
    """There is no completed run for the filters."""


@dataclass(frozen=True)
class CompletedRun:
    run_id: str
    model_id: str
    n: int
    flow_count: int
    completed_at: datetime


TrafficClass = Literal["video", "voice", "file_transfer"]


class FlowPackets(TypedDict):
    offsets_us: list[int]
    sizes_bytes: list[int]
    directions: list[int]


class RunFlow(TypedDict):
    flow_id: str
    packet_count: int
    scores: dict[str, float]
    packets: FlowPackets


def run_flows(
    client: Client,
    run_id: str,
    actual: TrafficClass,
    predicted: TrafficClass,
    limit: int,
    offset: int,
) -> list[RunFlow]:
    if (
        not client.command("EXISTS TABLE prediction_runs")
        or not client.query(
            "SELECT 1 FROM prediction_runs WHERE run_id = {run_id:String} AND status = 'completed' LIMIT 1",
            parameters={"run_id": run_id},
        ).result_rows
    ):
        raise RunNotFound("No completed prediction run matches the filters.")

    rows = client.query(
        """
        SELECT toString(p.flow_id), f.packet_count, p.score_video, p.score_voice, p.score_file_transfer,
               arraySlice(f.arrival_offsets_us, 1, p.observed_packets),
               arraySlice(f.packet_sizes_bytes, 1, p.observed_packets),
               arraySlice(f.directions, 1, p.observed_packets)
        FROM predictions AS p
        INNER JOIN flows AS f ON p.import_id = f.import_id AND p.flow_id = f.flow_id
        WHERE p.run_id = {run_id:String} AND f.traffic_class = {actual:String}
              AND p.predicted_class = {predicted:String}
        ORDER BY p.flow_id
        LIMIT {limit:UInt64} OFFSET {offset:UInt64}
        """,
        parameters={
            "run_id": run_id,
            "actual": actual,
            "predicted": predicted,
            "limit": limit,
            "offset": offset,
        },
    ).result_rows
    flows: list[RunFlow] = []
    for flow_id, packet_count, video, voice, file, times, sizes, directions in rows:
        packets = clean_packets(times, sizes, directions)
        flows.append(
            {
                "flow_id": flow_id,
                "packet_count": packet_count,
                "scores": dict(zip(CLASSES, (video, voice, file), strict=True)),
                "packets": {
                    "offsets_us": packets.offsets_us,
                    "sizes_bytes": packets.sizes,
                    "directions": packets.directions,
                },
            }
        )
    return flows


class Totals(TypedDict):
    flows: int
    packets: int
    observed_packets: int
    bytes: int


class KnownLabels(TypedDict):
    correct: int
    accuracy: float
    class_order: list[TrafficClass]
    confusion_matrix: list[list[int]]


class PredictionStatistics(TypedDict):
    run_id: str
    import_id: str
    model_id: str
    n: int
    source: Literal["historical_vnat"]
    bytes_basis: Literal["full_flow"]
    period_first_hour_utc: str
    period_last_hour_utc: str
    totals: Totals
    by_predicted_category: dict[str, Totals]
    bytes_by_start_hour_utc: dict[str, dict[str, int]]
    known_labels: KnownLabels


def completed_runs(client: Client) -> list[CompletedRun]:
    if not client.command("EXISTS TABLE prediction_runs"):
        return []

    rows = client.query(
        "SELECT toString(run_id), model_id, n, flow_count, recorded_at "
        "FROM prediction_runs WHERE status = 'completed' "
        "ORDER BY recorded_at DESC, run_id DESC LIMIT 1 BY run_id"
    ).result_rows
    return [
        CompletedRun(run_id, model_id, n, count, recorded_at.replace(tzinfo=UTC))
        for run_id, model_id, n, count, recorded_at in rows
    ]


def prediction_statistics(
    client: Client, *, run_id: str | None = None, model_id: str | None = None, n: int | None = None
) -> PredictionStatistics:
    if n is not None and n not in PREFIX_LENGTHS:
        raise ValueError(f"Expected packet count in {PREFIX_LENGTHS}.")
    if not client.command("EXISTS TABLE prediction_runs"):
        raise RunNotFound("No completed prediction runs. Run the batch prediction command first.")
    conditions = ["status = 'completed'"]
    params = {}
    for column, kind, value in (
        ("run_id", "String", run_id),
        ("model_id", "String", model_id),
        ("n", "UInt8", n),
    ):
        if value is not None:
            conditions.append(f"{column} = {{{column}:{kind}}}")
            params[column] = value

    candidates = client.query(
        "SELECT toString(run_id), toString(import_id), model_id, n, flow_count "
        "FROM prediction_runs WHERE "
        + " AND ".join(conditions)
        + " ORDER BY recorded_at DESC, run_id DESC LIMIT 1",
        parameters=params,
    ).result_rows
    if not candidates:
        raise RunNotFound("No completed prediction run matches the filters.")
    selected, source, model, prefix, expected = candidates[0]
    query = (SQL_DIR / "prediction_statistics.sql").read_text(encoding="utf-8")
    aggregate_rows = client.query(query, parameters={"run_id": selected}).result_rows

    by_category: dict[str, Totals] = {
        label: {"flows": 0, "packets": 0, "observed_packets": 0, "bytes": 0} for label in CLASSES
    }
    by_hour = {}
    index = {label: idx for idx, label in enumerate(CLASSES)}
    confusion = [[0] * len(CLASSES) for _ in CLASSES]
    for hour, predicted, truth, count, packets, observed, size in aggregate_rows:
        by_category[predicted]["flows"] += count
        by_category[predicted]["packets"] += packets
        by_category[predicted]["observed_packets"] += observed
        by_category[predicted]["bytes"] += size
        stamp = hour.replace(tzinfo=UTC).isoformat()
        by_hour.setdefault(stamp, dict.fromkeys(CLASSES, 0))[predicted] += size
        confusion[index[truth]][index[predicted]] += count

    totals: Totals = {
        "flows": sum(category["flows"] for category in by_category.values()),
        "packets": sum(category["packets"] for category in by_category.values()),
        "observed_packets": sum(category["observed_packets"] for category in by_category.values()),
        "bytes": sum(category["bytes"] for category in by_category.values()),
    }
    if not expected or totals["flows"] != expected:
        raise RuntimeError(f"Joined flows do not match completed prediction run {selected}.")
    correct = sum(confusion[i][i] for i in range(len(CLASSES)))
    return {
        "run_id": selected,
        "import_id": source,
        "model_id": model,
        "n": prefix,
        "source": "historical_vnat",
        "bytes_basis": "full_flow",
        "period_first_hour_utc": next(iter(by_hour)),
        "period_last_hour_utc": next(reversed(by_hour)),
        "totals": totals,
        "by_predicted_category": by_category,
        "bytes_by_start_hour_utc": by_hour,
        "known_labels": {
            "correct": correct,
            "accuracy": correct / expected,
            "class_order": list(CLASSES),
            "confusion_matrix": confusion,
        },
    }
