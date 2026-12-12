"""Local HTTP endpoints for a saved packet CNN."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from pickle import UnpicklingError
from typing import Annotated, Literal

from clickhouse_connect.driver.exceptions import ClickHouseError
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from traffic_classifier.clickhouse_client import connect
from traffic_classifier.demo_examples import DemoExample, read_demo_examples
from traffic_classifier.forest_inference import ForestPredictor, load_forest_predictor
from traffic_classifier.inference import PacketInput, Prediction, Predictor, load_predictor
from traffic_classifier.ml.dataset import MAX_PACKETS
from traffic_classifier.ml.packets import InvalidPackets
from traffic_classifier.prediction_statistics import (
    CompletedRun,
    PredictionStatistics,
    RunFlow,
    RunNotFound,
    TrafficClass,
    completed_runs,
    prediction_statistics,
    run_flows,
)
from traffic_classifier.test_comparison import TestComparison, read_test_comparison
from traffic_classifier.vnat_groups import PREFIX_LENGTHS

logger = logging.getLogger(__name__)
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    offsets_us: list[int] = Field(min_length=1, max_length=MAX_PACKETS, examples=[[0, 2000, 5250]])
    sizes_bytes: list[int] = Field(min_length=1, max_length=MAX_PACKETS, examples=[[100, 300, 180]])
    directions: list[int] = Field(min_length=1, max_length=MAX_PACKETS, examples=[[1, 0, 1]])


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_id: str
    n: int


def require_model(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Model is unavailable. Prepare the saved CNN bundle and restart.")
    return predictor


def create_app(
    loader: Callable[[], Predictor] = load_predictor,
    *,
    frontend_dist: Path = FRONTEND_DIST,
    forest_loader: Callable[[int], ForestPredictor] = load_forest_predictor,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.predictor = loader()
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            EOFError,
            UnpicklingError,
        ) as error:
            logger.warning("Could not load the local CNN bundle: %s", error)
        if app.state.predictor is not None:
            try:
                app.state.forest = forest_loader(app.state.predictor.n)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                EOFError,
                AttributeError,
                ImportError,
                UnpicklingError,
            ) as error:
                logger.warning("Could not load the local Random Forest bundle: %s", error)
        yield
        app.state.predictor = None
        app.state.forest = None

    app = FastAPI(title="TrafficClassifier", version="1.0", lifespan=lifespan)
    app.state.predictor = None
    app.state.forest = None

    @app.get("/", include_in_schema=False)
    def open_swagger() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/ready")
    def ready(request: Request) -> ReadyResponse:
        predictor = require_model(request)
        return ReadyResponse(status="ready", model_id=predictor.model_id, n=predictor.n)

    @app.post(
        "/api/v1/predict",
        responses={
            422: {"description": "Invalid packet input"},
            503: {"description": "Model unavailable"},
        },
    )
    def predict(payload: PredictRequest, request: Request) -> Prediction:
        predictor = require_model(request)
        try:
            return predictor.predict(
                PacketInput(payload.offsets_us, payload.sizes_bytes, payload.directions)
            )
        except InvalidPackets as error:
            raise HTTPException(422, str(error)) from error

    @app.post(
        "/api/v1/predict/forest",
        responses={
            422: {"description": "Invalid packet input"},
            503: {"description": "Random Forest unavailable"},
        },
    )
    def predict_forest(payload: PredictRequest, request: Request) -> Prediction:
        forest = request.app.state.forest
        if forest is None:
            raise HTTPException(503, "Random Forest is unavailable.")
        try:
            return forest.predict(
                PacketInput(payload.offsets_us, payload.sizes_bytes, payload.directions)
            )
        except InvalidPackets as error:
            raise HTTPException(422, str(error)) from error

    @app.post(
        "/api/v1/predict/progression",
        responses={
            409: {"description": "The requested model is not loaded"},
            422: {"description": "Invalid packet input"},
            503: {"description": "Model unavailable"},
        },
    )
    def progression(
        payload: PredictRequest,
        request: Request,
        model_id: str,
    ) -> list[Prediction]:
        predictor = require_model(request)
        if predictor.model_id != model_id:
            raise HTTPException(409, "The model used for this run is not loaded.")
        if not len(payload.offsets_us) == len(payload.sizes_bytes) == len(payload.directions):
            raise HTTPException(422, "Packet arrays must have the same length.")
        try:
            return predictor.predict_many(
                [
                    PacketInput(
                        payload.offsets_us[:end],
                        payload.sizes_bytes[:end],
                        payload.directions[:end],
                    )
                    for end in range(1, min(len(payload.offsets_us), predictor.n) + 1)
                ]
            )
        except InvalidPackets as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/v1/runs")
    def list_runs() -> list[CompletedRun]:
        try:
            with connect() as client:
                return completed_runs(client)
        except (ClickHouseError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Could not list completed prediction runs: %s", error)
            raise HTTPException(503, "ClickHouse prediction runs are unavailable.") from error

    @app.get("/api/v1/demo-examples", responses={404: {"description": "VNAT examples unavailable"}})
    def demo_examples() -> list[DemoExample]:
        try:
            return read_demo_examples()
        except (OSError, ValueError) as error:
            logger.warning("Could not read the VNAT examples: %s", error)
            raise HTTPException(404, "VNAT examples are unavailable.") from error

    @app.get(
        "/api/v1/test-comparison",
        responses={404: {"description": "Frozen test results unavailable"}},
    )
    def test_comparison() -> TestComparison:
        try:
            return read_test_comparison()
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("Could not read the frozen test report: %s", error)
            raise HTTPException(404, "Frozen test results are unavailable.") from error

    @app.get(
        "/api/v1/runs/{run_id}/flows",
        responses={
            404: {"description": "Completed run not found"},
            503: {"description": "ClickHouse flows unavailable"},
        },
    )
    def list_run_flows(
        run_id: Annotated[str, PathParam(pattern="^[0-9a-f]{64}$")],
        actual: TrafficClass,
        predicted: TrafficClass,
        limit: Annotated[int, Query(ge=1, le=50)] = 20,
        offset: Annotated[int, Query(ge=0, le=2**53 - 1)] = 0,
    ) -> list[RunFlow]:
        try:
            with connect() as client:
                return run_flows(client, run_id, actual, predicted, limit, offset)
        except RunNotFound as error:
            raise HTTPException(404, str(error)) from error
        except (ClickHouseError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Could not read prediction flows: %s", error)
            raise HTTPException(503, "ClickHouse flows are unavailable.") from error

    @app.get("/api/v1/statistics")
    def statistics(
        run_id: Annotated[str | None, Query(pattern="^[0-9a-f]{64}$")] = None,
        model_id: str | None = None,
        n: int | None = None,
    ) -> PredictionStatistics:
        if n is not None and n not in PREFIX_LENGTHS:
            raise HTTPException(422, f"Expected packet count in {PREFIX_LENGTHS}.")
        try:
            with connect() as client:
                return prediction_statistics(client, run_id=run_id, model_id=model_id, n=n)
        except RunNotFound as error:
            raise HTTPException(404, str(error)) from error
        except (ClickHouseError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Could not read prediction statistics: %s", error)
            raise HTTPException(503, "ClickHouse statistics are unavailable.") from error

    if (frontend_dist / "index.html").is_file():
        app.mount("/app", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app


app = create_app()
