import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import { AnalyticsView } from "./AnalyticsView";
import { MODEL_READINESS_KEY, type PacketSequence, predictTraffic } from "./api/client";
import { ModelStatus, useModelReadiness } from "./ModelStatus";
import { PacketEditor } from "./PacketEditor";
import { PredictionPanel } from "./PredictionPanel";
import type { TrafficClass } from "./trafficClasses";
import styles from "./App.module.css";

function getSection() {
  return window.location.hash === "#analytics" ? "analytics" : "recognition";
}

export function App() {
  const [section, setSection] = useState(getSection);
  const [runId, setRunId] = useState<string | null>(null);
  const [knownClass, setKnownClass] = useState<TrafficClass | null>(null);
  const analytics = section === "analytics";
  const readiness = useModelReadiness();
  const queryClient = useQueryClient();
  const requestController = useRef<AbortController | null>(null);
  const prediction = useMutation({
    mutationFn: ({ packets, signal }: { packets: PacketSequence; signal: AbortSignal }) =>
      Promise.allSettled([predictTraffic(packets, signal), predictTraffic(packets, signal, "forest")]),
    networkMode: "always",
    onSettled: async (_result, _error, { signal }) => {
      if (signal.aborted) {
        return;
      }
      await queryClient.cancelQueries({ queryKey: MODEL_READINESS_KEY });
      if (!signal.aborted) {
        void queryClient.invalidateQueries({ queryKey: MODEL_READINESS_KEY });
      }
    },
  });

  useEffect(() => () => requestController.current?.abort(), []);

  useEffect(() => {
    function handleHashChange() {
      setSection(getSection());
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  function requestPrediction(packets: PacketSequence) {
    requestController.current?.abort();
    const controller = new AbortController();
    requestController.current = controller;
    prediction.mutate({ packets, signal: controller.signal });
  }

  function changePackets(category: TrafficClass | null) {
    requestController.current?.abort();
    requestController.current = null;
    setKnownClass(category);
    prediction.reset();
  }

  return (
    <>
      <header className={styles.header}>
        <div className={styles.headerInner}>
          <a className={styles.brand} href="#recognition">
            <span className={styles.brandMark} aria-hidden="true">
              <span />
              <span />
              <span />
            </span>
            Traffic<span>Classifier</span>
          </a>
          <nav className={styles.navigation} aria-label="Разделы">
            <a href="#recognition" aria-current={!analytics ? "page" : undefined}>Распознавание</a>
            <a href="#analytics" aria-current={analytics ? "page" : undefined}>Аналитика</a>
          </nav>
          <ModelStatus readiness={readiness} />
        </div>
      </header>

      <main className={styles.main}>
        <div hidden={analytics}>
          <div className={styles.intro}>
            <h1>Распознавание трафика</h1>
            <p>Узнайте тип трафика по первым пакетам сетевого потока.</p>
          </div>

          <div className={styles.workspace}>
            <section className={`${styles.panel} ${styles.editorPanel}`} aria-labelledby="packets-title">
              <PacketEditor
                onPredict={requestPrediction}
                onPacketsChange={changePackets}
                packetWindow={readiness.data?.n}
                isPending={prediction.isPending}
              />
            </section>

            {["1D-CNN", "Random Forest"].map((title, index) => {
              const answer = prediction.data?.[index];
              const id = `prediction-title-${index}`;
              return (
                <section key={title} className={styles.panel} aria-labelledby={id}>
                  <PredictionPanel
                    title={title}
                    titleId={id}
                    result={answer?.status === "fulfilled" ? answer.value : undefined}
                    knownClass={knownClass}
                    error={answer?.status === "rejected" ? (answer.reason as Error).message : undefined}
                    isPending={prediction.isPending}
                  />
                </section>
              );
            })}
          </div>
        </div>
        {analytics && (
          <>
            <div className={styles.intro}>
              <h1>Аналитика трафика</h1>
              <p>Исторические потоки VNAT и результаты пакетного распознавания.</p>
            </div>
            <AnalyticsView runId={runId} onRunChange={setRunId} />
          </>
        )}
      </main>
    </>
  );
}
