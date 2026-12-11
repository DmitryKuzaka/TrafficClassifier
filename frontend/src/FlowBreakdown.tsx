import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { getProgression, getRunFlows, type RunFlow } from "./api/client";
import { classLabels, shortClassLabels, TRAFFIC_CLASSES, type TrafficClass } from "./trafficClasses";
import styles from "./FlowBreakdown.module.css";

const pageSize = 20;
const integer = new Intl.NumberFormat("ru-RU");
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });
const milliseconds = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 3 });

type Props = {
  runId: string;
  modelId: string;
  actual: TrafficClass;
  predicted: TrafficClass;
  count: number;
};

export function FlowBreakdown({ runId, modelId, actual, predicted, count }: Props) {
  const [offset, setOffset] = useState(0);
  const [selectedId, setSelectedId] = useState<string>();
  const flows = useQuery({
    queryKey: ["run-flows", runId, actual, predicted, offset],
    queryFn: ({ signal }) => getRunFlows(runId, actual, predicted, pageSize, offset, signal),
    retry: false,
  });
  const selected = flows.data?.find((flow) => flow.flow_id === selectedId) ?? flows.data?.[0];

  function changePage(next: number) {
    setSelectedId(undefined);
    setOffset(next);
  }

  return (
    <section className={styles.panel} id="flow-breakdown" aria-labelledby="breakdown-title">
      <h3 id="breakdown-title">{classLabels[actual]} → {classLabels[predicted]}</h3>
      {flows.isPending && <p role="status">Загружаем потоки…</p>}
      {flows.isError && <p role="alert">{flows.error.message} <button type="button" onClick={() => void flows.refetch()}>Повторить</button></p>}
      {flows.data?.length === 0 && <p>Потоки не найдены.</p>}
      {selected && (
        <>
          <div className={styles.controls}>
            <label>
              Поток
              <select value={selected.flow_id} onChange={(event) => setSelectedId(event.target.value)}>
                {flows.data?.map((flow, index) => (
                  <option key={flow.flow_id} value={flow.flow_id}>
                    {integer.format(offset + index + 1)} · {flow.flow_id.slice(0, 10)} · {integer.format(flow.packet_count)} пакетов
                  </option>
                ))}
              </select>
            </label>
            {count > pageSize && (
              <nav className={styles.pages} aria-label="Страницы списка потоков">
                <button type="button" disabled={offset === 0} onClick={() => changePage(offset - pageSize)}>Назад</button>
                <span>{integer.format(offset + 1)}–{integer.format(offset + (flows.data?.length ?? 0))} из {integer.format(count)}</span>
                <button type="button" disabled={offset + pageSize >= count} onClick={() => changePage(offset + pageSize)}>Дальше</button>
              </nav>
            )}
          </div>
          <FlowDetails key={selected.flow_id} flow={selected} modelId={modelId} />
        </>
      )}
    </section>
  );
}

function FlowDetails({ flow, modelId }: { flow: RunFlow; modelId: string }) {
  const { packets } = flow;
  const progression = useQuery({
    queryKey: ["prediction-progression", modelId, flow.flow_id, packets],
    queryFn: ({ signal }) => getProgression(modelId, packets, signal),
    retry: false,
  });

  return (
    <div className={styles.details}>
      <div>
        <h4>Первые пакеты</h4>
        <p>Сохранённые оценки запуска</p>
        <ul className={styles.legend}>
          {TRAFFIC_CLASSES.map((category) => (
            <li key={category} data-category={category}>{classLabels[category]} {percent.format(flow.scores[category])}</li>
          ))}
        </ul>
        <table className={styles.table} aria-label="Первые пакеты">
          <thead>
            <tr><th scope="col">№</th><th scope="col">Размер, байт</th><th scope="col">Пауза, мс</th><th scope="col">Направление</th></tr>
          </thead>
          <tbody>
            {packets.sizes_bytes.map((size, index) => (
              <tr key={index}>
                <th scope="row">{index + 1}</th>
                <td>{integer.format(size)}</td>
                <td>{milliseconds.format((packets.offsets_us[index] - (packets.offsets_us[index - 1] ?? 0)) / 1000)}</td>
                <td>{packets.directions[index] === 1 ? "Как у первого" : "Обратно"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <section aria-labelledby="progression-title">
        <h4 id="progression-title">Прогноз после каждого пакета</h4>
        {progression.isPending && <p role="status">Считаем оценки…</p>}
        {progression.isError && <p role="alert">{progression.error.message} <button type="button" onClick={() => void progression.refetch()}>Повторить</button></p>}
        {progression.data && (
          <>
            <p>Каждый столбец показывает оценки после указанного числа пакетов.</p>
            <ul className={styles.legend}>
              {TRAFFIC_CLASSES.map((category) => <li key={category} data-category={category}>{classLabels[category]}</li>)}
            </ul>
            <div className={styles.graph} aria-hidden="true">
              {progression.data.map((step) => (
                <div key={step.observed_packets} className={styles.column}>
                  <div className={styles.stack}>
                    {TRAFFIC_CLASSES.map((category) => (
                      <div key={category} data-category={category} style={{ height: `${step.scores[category] * 100}%` }} />
                    ))}
                  </div>
                  <span>{step.observed_packets}</span>
                </div>
              ))}
            </div>
            <table className={styles.table} aria-label="Оценки по числу пакетов">
              <thead>
                <tr>
                  <th scope="col">Пакетов</th>
                  {TRAFFIC_CLASSES.map((category) => <th key={category} scope="col">{shortClassLabels[category]}</th>)}
                </tr>
              </thead>
              <tbody>
                {progression.data.map((step) => (
                  <tr key={step.observed_packets}>
                    <th scope="row">{step.observed_packets}</th>
                    {TRAFFIC_CLASSES.map((category) => (
                      <td key={category} data-winner={step.category === category}>
                        {percent.format(step.scores[category])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </section>
    </div>
  );
}
