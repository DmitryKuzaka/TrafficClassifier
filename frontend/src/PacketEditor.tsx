import { useQuery } from "@tanstack/react-query";
import { type FormEvent, useLayoutEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";

import { getDemoExamples, type DemoExample, type PacketSequence } from "./api/client";

import {
  blankPacket,
  rowsFromPackets,
  MAX_PACKETS,
  type PacketRow,
  type RowErrors,
  validatePackets,
} from "./packetRows";
import styles from "./PacketEditor.module.css";
import { classLabels, shortClassLabels, type TrafficClass } from "./trafficClasses";

function exampleLabel(example: DemoExample): string {
  const category = shortClassLabels[example.category];
  if (example.id === "disagreement") {
    return `Модели расходятся · ${category}`;
  }
  if (example.id.startsWith("long-")) {
    return `Длинный поток · ${example.packets.sizes_bytes.length} пакетов · ${category}`;
  }
  const number = example.id.split("-")[1] ?? "1";
  return `${category} №${number}`;
}

type PacketFieldsProps = {
  index: number;
  row: PacketRow;
  errors?: RowErrors;
  onChange: (patch: Partial<PacketRow>) => void;
  onRemove: () => void;
};

function PacketFields({ index, row, errors, onChange, onRemove }: PacketFieldsProps) {
  const first = index === 0;
  const number = index + 1;
  const timeName = `time-${row.id}`;
  const sizeName = `size-${row.id}`;

  return (
    <div className={styles.row} role="group" aria-label={`Пакет ${number}`}>
      <span className={styles.number} aria-hidden="true">{number}</span>
      <div className={styles.field}>
        <label htmlFor={timeName} className={styles.label}>Время, мс</label>
        <input
          id={timeName}
          name={timeName}
          inputMode="decimal"
          autoComplete="off"
          readOnly={first}
          tabIndex={first ? -1 : undefined}
          value={row.timeMs}
          onChange={(event) => onChange({ timeMs: event.target.value })}
          aria-invalid={Boolean(errors?.timeMs)}
          aria-describedby={errors?.timeMs ? `${timeName}-error` : undefined}
        />
        {errors?.timeMs && <span className={styles.error} id={`${timeName}-error`}>{errors.timeMs}</span>}
      </div>
      <div className={styles.field}>
        <label htmlFor={sizeName} className={styles.label}>Размер, байт</label>
        <input
          id={sizeName}
          name={sizeName}
          inputMode="numeric"
          autoComplete="off"
          value={row.sizeBytes}
          onChange={(event) => onChange({ sizeBytes: event.target.value })}
          aria-invalid={Boolean(errors?.sizeBytes)}
          aria-describedby={errors?.sizeBytes ? `${sizeName}-error` : undefined}
        />
        {errors?.sizeBytes && <span className={styles.error} id={`${sizeName}-error`}>{errors.sizeBytes}</span>}
      </div>
      <div className={`${styles.field} ${styles.direction}`}>
        <label htmlFor={`direction-${row.id}`} className={styles.label}>Направление</label>
        <select
          id={`direction-${row.id}`}
          disabled={first}
          value={row.direction}
          onChange={(event) => onChange({ direction: event.target.value === "1" ? 1 : 0 })}
        >
          <option value="1">Как у первого пакета</option>
          <option value="0">В обратную сторону</option>
        </select>
      </div>
      {!first && (
        <button
          className={styles.remove}
          type="button"
          onClick={onRemove}
          aria-label={`Удалить пакет ${number}`}
        >
          <span aria-hidden="true">×</span>
        </button>
      )}
    </div>
  );
}

function focusField(form: HTMLFormElement | null, name: string) {
  const field = form?.elements.namedItem(name);
  if (field instanceof HTMLInputElement) {
    field.focus();
  }
}

type PacketEditorProps = {
  onPredict: (packets: PacketSequence) => void;
  onEdit: () => void;
  isPending: boolean;
};

export function PacketEditor({ onPredict, onEdit, isPending }: PacketEditorProps) {
  const [rows, setRows] = useState<readonly PacketRow[]>(() => [blankPacket(0, true)]);
  const [exampleId, setExampleId] = useState("");
  const [knownClass, setKnownClass] = useState<TrafficClass | null>(null);
  const examples = useQuery({ queryKey: ["vnat-examples"], queryFn: ({ signal }) => getDemoExamples(signal), retry: false });
  const selectedExample = examples.data?.find((example) => example.id === exampleId) ?? examples.data?.[0];
  const [submitted, setSubmitted] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const nextId = useRef(1);
  const pendingFocus = useRef<string | null>(null);
  const validation = validatePackets(rows);
  const errors = submitted && !validation.ok ? validation.errors : undefined;

  useLayoutEffect(() => {
    if (pendingFocus.current !== null) {
      focusField(form.current, pendingFocus.current);
      pendingFocus.current = null;
    }
  }, [rows]);

  function loadExample() {
    if (!selectedExample) {
      return;
    }
    const examplePackets = rowsFromPackets(selectedExample.packets);
    onEdit();
    nextId.current = examplePackets.length;
    setSubmitted(false);
    setKnownClass(selectedExample.category);
    setRows(examplePackets);
  }

  function editPackets() {
    setKnownClass(null);
    onEdit();
  }

  function addPacket() {
    if (rows.length >= MAX_PACKETS) {
      return;
    }
    editPackets();
    const id = nextId.current++;
    pendingFocus.current = `time-${id}`;
    setRows((current) => [...current, blankPacket(id)]);
  }

  function updatePacket(id: number, patch: Partial<PacketRow>) {
    editPackets();
    setRows((current) => current.map((row) => row.id === id ? { ...row, ...patch } : row));
  }

  function removePacket(index: number) {
    editPackets();
    const target = rows[index + 1] ?? rows[index - 1];
    pendingFocus.current = `size-${target.id}`;
    setRows((current) => current.filter((_, position) => position !== index));
  }

  function clearPackets() {
    editPackets();
    nextId.current = 1;
    pendingFocus.current = "size-0";
    setSubmitted(false);
    setRows([blankPacket(0, true)]);
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isPending) {
      return;
    }
    if (validation.ok) {
      onPredict(validation.packets);
      return;
    }

    flushSync(() => setSubmitted(true));
    const row = rows.find(({ id }) => validation.errors[id]);
    if (row !== undefined) {
      const firstIssue = validation.errors[row.id].timeMs ? "time" : "size";
      focusField(form.current, `${firstIssue}-${row.id}`);
    }
  }

  return (
    <form className={styles.editor} ref={form} onSubmit={submit} noValidate>
      <div className={styles.heading}>
        <h2 id="packets-title">Пакеты потока</h2>
      </div>
      {examples.isPending && <p className={styles.hint} role="status">Загружаем примеры VNAT…</p>}
      {examples.isError && <p className={styles.hint} role="status">{examples.error.message}</p>}
      {selectedExample && (
        <>
          <div className={styles.examples}>
            <label>
              Пример из VNAT
              <select value={selectedExample.id} onChange={(event) => setExampleId(event.target.value)}>
                {examples.data?.map((example) => <option key={example.id} value={example.id}>{exampleLabel(example)}</option>)}
              </select>
            </label>
            <button className={styles.demo} type="button" onClick={loadExample}>Загрузить пример</button>
          </div>
          <p className={styles.hint} aria-live="polite">
            Ответ выбранного примера — <strong>{classLabels[selectedExample.category]}</strong>
          </p>
        </>
      )}
      {knownClass && <p className={styles.hint}>Известный класс загруженных пакетов — <strong>{classLabels[knownClass]}</strong></p>}
      <p className={styles.hint}>Время каждого пакета отсчитывается от первого.</p>
      <div className={styles.table}>
        <div className={styles.columns} aria-hidden="true">
          <span>№</span>
          <span>Время, мс</span>
          <span>Размер, байт</span>
          <span>Направление</span>
        </div>
        {rows.map((row, index) => (
          <PacketFields
            key={row.id}
            index={index}
            row={row}
            errors={errors?.[row.id]}
            onChange={(patch) => updatePacket(row.id, patch)}
            onRemove={() => removePacket(index)}
          />
        ))}
      </div>

      <div className={styles.rowActions}>
        <button className={styles.secondary} type="button" onClick={addPacket} disabled={rows.length >= MAX_PACKETS}>
          <span aria-hidden="true">+</span> Добавить пакет
        </button>
        <span className={styles.count}>Пакетов: {rows.length} / {MAX_PACKETS}</span>
      </div>
      {errors && <p className={styles.feedback} role="alert">Исправьте отмеченные поля.</p>}

      <div className={styles.footer}>
        <button className={styles.primary} type="submit" disabled={isPending}>
          {isPending ? "Распознаём…" : "Распознать"}
        </button>
        <button className={styles.secondary} type="button" onClick={clearPackets}>Очистить</button>
      </div>
    </form>
  );
}
