import { useQuery } from "@tanstack/react-query";

import { getTestComparison } from "./api/client";
import { classLabels, shortClassLabels } from "./trafficClasses";
import panel from "./AnalyticsView.module.css";
import chart from "./RunSummary.module.css";

const integer = new Intl.NumberFormat("ru-RU");
const plurals = new Intl.PluralRules("ru-RU");
const flowForms: Partial<Record<Intl.LDMLPluralRule, string>> = { one: "поток", few: "потока" };
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 2 });

export function TestComparisonPanel() {
  const comparison = useQuery({
    queryKey: ["test-comparison"],
    queryFn: ({ signal }) => getTestComparison(signal),
    retry: false,
  });
  const result = comparison.data;

  return (
    <section className={panel.panel} aria-labelledby="test-comparison-title">
      <div className={panel.toolbar}>
        <h2 id="test-comparison-title">
          Качество на отложенном тесте
          {result && ` · ${integer.format(result.flows)} ${flowForms[plurals.select(result.flows)] ?? "потоков"}`}
        </h2>
        {comparison.isError && <button type="button" onClick={() => void comparison.refetch()}>Повторить</button>}
      </div>
      {comparison.isPending && <p role="status">Загружаем результаты теста…</p>}
      {comparison.isError && <p role="alert" className={panel.error}>{comparison.error.message}</p>}
      {result && (
        <>
          <p className={chart.axis}>
            VNAT · до {result.n} пакетов на поток
          </p>
          <p className={chart.axis} id="test-matrix-axes">
            В матрицах строки — известный класс, столбцы — прогноз.
          </p>
          <div className={`${chart.charts} ${panel.comparisonCharts}`}>
            {([
              ["1D-CNN", result.cnn],
              ["Random Forest", result.random_forest],
            ] as const).map(([name, model]) => (
              <section key={name} className={chart.chart} aria-label={name}>
                <h3>{name}</h3>
                <p className={chart.accuracy}>Macro-F1 <strong>{percent.format(model.macro_f1)}</strong></p>
                <p className={chart.accuracy}>Распознано звонков <strong>{model.calls_correct} из {result.calls}</strong></p>
                <table className={chart.matrix} aria-label={`Матрица ошибок ${name}`} aria-describedby="test-matrix-axes">
                  <thead>
                    <tr>
                      <td />
                      {result.class_order.map((category) => <th scope="col" key={category} aria-label={classLabels[category]}>{shortClassLabels[category]}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {result.class_order.map((category, row) => (
                      <tr key={category}>
                        <th scope="row" aria-label={classLabels[category]}>{shortClassLabels[category]}</th>
                        {result.class_order.map((prediction, column) => (
                          <td key={prediction} data-correct={row === column}>{integer.format(model.confusion_matrix[row][column])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
