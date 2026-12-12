import { TRAFFIC_CLASSES, type TrafficClass } from "../trafficClasses";
import type { components } from "./schema";

export type PacketSequence = components["schemas"]["PredictRequest"];
export type Prediction = components["schemas"]["Prediction"];
export type CompletedRun = components["schemas"]["CompletedRun"];
export type RunStatistics = components["schemas"]["PredictionStatistics"];
export type RunFlow = components["schemas"]["RunFlow"];
export type TestComparison = components["schemas"]["TestComparison"];
export type DemoExample = components["schemas"]["DemoExample"];
type ReadyResponse = components["schemas"]["ReadyResponse"];

export const MODEL_READINESS_KEY = ["model-readiness"] as const;

const unreachable = "Не удалось связаться с FastAPI. Проверьте, запущен ли сервер.";
const modelErrors: Record<number, string> = {
  422: "API отклонил запрос. Проверьте время, размеры и направления пакетов.",
  503: "Модель недоступна. Проверьте сохранённые веса и перезапустите FastAPI.",
};
const analyticsErrors: Record<number, string> = {
  404: "Выбранный запуск больше недоступен. Обновите список запусков.",
  503: "ClickHouse недоступен. Проверьте, запущена ли база, и повторите запрос.",
};

export async function getDemoExamples(signal?: AbortSignal): Promise<DemoExample[]> {
  const examples = await requestJson<DemoExample[]>("/api/v1/demo-examples", { signal }, {
    404: "Примеры VNAT ещё не подготовлены. Пакеты можно ввести вручную.",
  });
  if (!Array.isArray(examples)) {
    throw new Error("API вернул примеры VNAT в неожиданном формате.");
  }
  return examples;
}

export async function getTestComparison(signal?: AbortSignal): Promise<TestComparison> {
  const result = await requestJson<TestComparison>("/api/v1/test-comparison", { signal }, {
    404: "Отчёт ещё не готов. Сформируйте его командой final_evaluation test из README.",
  });
  if (!isCount(result?.n) || result.n === 0 || !isCount(result.flows) || !isCount(result.calls)
    || !Array.isArray(result.class_order)
    || !TRAFFIC_CLASSES.every((category, index) => result.class_order[index] === category)) {
    throw new Error("API вернул сравнение моделей в неожиданном формате.");
  }
  for (const model of [result.cnn, result.random_forest]) {
    if (!Number.isFinite(model?.macro_f1) || model.macro_f1 < 0 || model.macro_f1 > 1
      || !isCount(model.calls_correct) || model.calls_correct > result.calls
      || !Array.isArray(model.confusion_matrix) || model.confusion_matrix.length !== TRAFFIC_CLASSES.length
      || !model.confusion_matrix.every((row) =>
        Array.isArray(row) && row.length === TRAFFIC_CLASSES.length && row.every(isCount))) {
      throw new Error("API вернул сравнение моделей в неожиданном формате.");
    }
  }
  return result;
}

async function requestJson<Result>(
  path: string,
  options?: RequestInit,
  errors = modelErrors,
): Promise<Result> {
  let response: Response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (options?.signal?.aborted) {
      throw error;
    }
    throw new Error(unreachable, { cause: error });
  }

  if (!response.ok) {
    throw new Error(errors[response.status] ?? `${unreachable} Код ответа: ${response.status}.`);
  }

  try {
    return await response.json() as Result;
  } catch (error) {
    if (options?.signal?.aborted) {
      throw error;
    }
    throw new Error("API вернул ответ в неожиданном формате.", { cause: error });
  }
}

export async function getCompletedRuns(signal?: AbortSignal): Promise<CompletedRun[]> {
  const runs = await requestJson<CompletedRun[]>("/api/v1/runs", { signal }, analyticsErrors);
  if (!Array.isArray(runs) || !runs.every(isCompletedRun)) {
    throw new Error("API вернул список запусков в неожиданном формате.");
  }
  return runs;
}

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function isTimestamp(value: unknown): boolean {
  return typeof value === "string" && Number.isFinite(Date.parse(value));
}

function isCompletedRun(run: CompletedRun): boolean {
  return Boolean(
    run
    && typeof run.run_id === "string" && /^[0-9a-f]{64}$/.test(run.run_id)
    && typeof run.model_id === "string" && run.model_id.trim()
    && isCount(run.n) && run.n > 0
    && isCount(run.flow_count)
    && isTimestamp(run.completed_at),
  );
}

export async function getRunStatistics(runId: string, signal?: AbortSignal): Promise<RunStatistics> {
  const params = new URLSearchParams({ run_id: runId });
  const statistics = await requestJson<RunStatistics>(
    `/api/v1/statistics?${params}`,
    { signal },
    analyticsErrors,
  );
  if (statistics?.run_id !== runId) {
    throw new Error("API вернул сводку для другого запуска.");
  }
  const totals = statistics.totals;
  const labels = statistics.known_labels;
  const order = labels?.class_order;
  const matrix = labels?.confusion_matrix;
  if (
    !isCount(totals?.flows) || !isCount(totals.packets)
    || !isCount(totals.observed_packets) || !isCount(totals.bytes)
    || !TRAFFIC_CLASSES.every((category) =>
      isCount(statistics.by_predicted_category?.[category]?.flows))
    || statistics.bytes_basis !== "full_flow"
    || !isTimestamp(statistics.period_first_hour_utc)
    || !isTimestamp(statistics.period_last_hour_utc)
    || !Array.isArray(order) || order.length !== TRAFFIC_CLASSES.length
    || !TRAFFIC_CLASSES.every((category) => order.includes(category))
    || !Array.isArray(matrix) || matrix.length !== order.length
    || !matrix.every((row) => Array.isArray(row) && row.length === order.length && row.every(isCount))
    || !isCount(labels.correct)
    || !Number.isFinite(labels.accuracy) || labels.accuracy < 0 || labels.accuracy > 1
  ) {
    throw new Error("API вернул сводку запуска в неожиданном формате.");
  }
  return statistics;
}

export async function getModelReadiness(signal?: AbortSignal): Promise<ReadyResponse> {
  const ready = await requestJson<ReadyResponse>("/ready", { signal });
  if (
    ready?.status !== "ready"
    || typeof ready.model_id !== "string"
    || ready.model_id.trim() === ""
    || !Number.isInteger(ready.n)
    || ready.n < 1
  ) {
    throw new Error("На указанном адресе не найден API TrafficClassifier.");
  }
  return ready;
}

export async function predictTraffic(
  packets: PacketSequence, signal?: AbortSignal, model: "cnn" | "forest" = "cnn",
): Promise<Prediction> {
  const isForest = model === "forest";
  const result = await requestJson<Prediction>(isForest ? "/api/v1/predict/forest" : "/api/v1/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(packets),
    signal,
  }, isForest ? {
    ...modelErrors,
    503: "Random Forest недоступен. Проверьте файл модели и перезапустите FastAPI.",
  } : modelErrors);

  if (!isPrediction(result)) {
    throw new Error("API вернул ответ модели в неожиданном формате.");
  }
  return result;
}

function validScores(scores: Prediction["scores"] | undefined): boolean {
  return TRAFFIC_CLASSES.every((category) => {
    const score = scores?.[category];
    return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
  });
}

function isPrediction(result: Prediction): boolean {
  return validScores(result?.scores)
    && TRAFFIC_CLASSES.some((category) => category === result.category)
    && typeof result.model_id === "string" && result.model_id.trim() !== ""
    && Number.isInteger(result.n)
    && Number.isInteger(result.observed_packets)
    && result.observed_packets >= 1 && result.observed_packets <= result.n;
}

export async function getRunFlows(
  runId: string,
  actual: TrafficClass,
  predicted: TrafficClass,
  limit: number,
  offset: number,
  signal?: AbortSignal,
): Promise<RunFlow[]> {
  const params = new URLSearchParams({ actual, predicted, limit: String(limit), offset: String(offset) });
  const flows = await requestJson<RunFlow[]>(`/api/v1/runs/${runId}/flows?${params}`, { signal }, analyticsErrors);
  if (!Array.isArray(flows) || !flows.every((flow) => {
    const packets = flow?.packets;
    return typeof flow?.flow_id === "string" && validScores(flow.scores)
      && isCount(flow.packet_count)
      && Array.isArray(packets?.offsets_us) && packets.offsets_us.every(isCount)
      && Array.isArray(packets.sizes_bytes) && packets.sizes_bytes.every(isCount)
      && Array.isArray(packets.directions) && packets.directions.every((value) => value === 0 || value === 1)
      && packets.offsets_us.length > 0 && packets.offsets_us.length <= flow.packet_count
      && packets.offsets_us.length === packets.sizes_bytes.length
      && packets.offsets_us.length === packets.directions.length;
  })) {
    throw new Error("API вернул список потоков в неожиданном формате.");
  }
  return flows;
}

export async function getProgression(
  modelId: string, packets: PacketSequence, signal?: AbortSignal,
): Promise<Prediction[]> {
  const params = new URLSearchParams({ model_id: modelId });
  const result = await requestJson<Prediction[]>(`/api/v1/predict/progression?${params}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(packets),
    signal,
  }, {
    ...modelErrors,
    409: "Для графика нужно загрузить модель, которая выполнила этот запуск.",
  });
  if (!Array.isArray(result) || result.length !== packets.sizes_bytes.length
    || !result.every((step, index) =>
      isPrediction(step) && step.model_id === modelId && step.observed_packets === index + 1)) {
    throw new Error("API вернул график прогнозов в неожиданном формате.");
  }
  return result;
}
