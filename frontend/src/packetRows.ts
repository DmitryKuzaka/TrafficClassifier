import type { PacketSequence } from "./api/client";

export const MAX_PACKETS = 64;

export type PacketRow = {
  id: number;
  timeMs: string;
  sizeBytes: string;
  direction: 0 | 1;
};

type Field = "timeMs" | "sizeBytes";
export type RowErrors = Partial<Record<Field, string>>;

type Validation =
  | { ok: true; packets: PacketSequence }
  | { ok: false; errors: Record<number, RowErrors> };

export function blankPacket(id: number, first = false): PacketRow {
  return {
    id,
    timeMs: first ? "0" : "",
    sizeBytes: "",
    direction: 1,
  };
}

export const examplePackets: readonly PacketRow[] = [
  { id: 0, timeMs: "0", sizeBytes: "100", direction: 1 },
  { id: 1, timeMs: "2", sizeBytes: "300", direction: 0 },
  { id: 2, timeMs: "5,250", sizeBytes: "180", direction: 1 },
];

function demoRows(times: number[], sizes: number[], directions: (0 | 1)[]): PacketRow[] {
  return sizes.map((size, id) => ({
    id,
    timeMs: String(times[id]),
    sizeBytes: String(size),
    direction: directions[id],
  }));
}

// Short bursts of data separated by a pause, with a small packet in the reverse direction.
const burstSizes = [84, 1250, 1440, 1380, 84, 1210, 1440, 560];
const longExampleRows = Array.from({ length: MAX_PACKETS }, (_, id): PacketRow => {
  const burst = Math.floor(id / burstSizes.length);
  const position = id % burstSizes.length;
  return {
    id,
    timeMs: String(burst * 75 + position * 3),
    sizeBytes: String(burstSizes[position]),
    direction: position === 0 || position === 4 ? 1 : 0,
  };
});

export const packetExamples = [
  { label: "Короткий поток", rows: examplePackets },
  { label: "Видео", rows: demoRows([0, 33, 57, 88, 121, 146, 168, 209], [60, 80, 450, 120, 240, 300, 60, 200], [1, 0, 0, 0, 1, 0, 1, 0]) },
  { label: "Голосовой звонок", rows: demoRows([0, 2400, 2900, 5300, 8700, 11800, 17000, 17000.02], [80, 80, 80, 80, 80, 80, 84, 84], [1, 1, 1, 1, 1, 1, 1, 1]) },
  { label: "Передача файла", rows: demoRows([0, 7, 13, 19], [100, 60, 60, 1200], [1, 1, 1, 0]) },
  { label: "Модели расходятся", rows: demoRows([0, 10, 16, 33], [60, 60, 120, 450], [1, 0, 0, 1]) },
  ...[16, 32, MAX_PACKETS].map((count) => ({
    label: `Длинный поток · ${count} пакетов`,
    rows: longExampleRows.slice(0, count),
  })),
];

function toMicroseconds(value: string): number | null {
  const text = value.trim();
  if (!/^(?:\d+|\d*[.,]\d{1,3})$/.test(text)) {
    return null;
  }

  const [whole, fraction = ""] = text.split(/[.,]/);
  const offset = Number(whole) * 1000 + Number(fraction.padEnd(3, "0"));
  return Number.isSafeInteger(offset) ? offset : null;
}

function toSize(value: string): number | null {
  const text = value.trim();
  const size = Number(text);
  return /^\d+$/.test(text) && size <= 2 ** 32 - 1 ? size : null;
}

export function validatePackets(rows: readonly PacketRow[]): Validation {
  const errors: Record<number, RowErrors> = {};
  const packets: PacketSequence = { offsets_us: [], sizes_bytes: [], directions: [] };
  let previousOffset = 0;

  for (const row of rows) {
    const time = toMicroseconds(row.timeMs);
    const size = toSize(row.sizeBytes);
    const issues: RowErrors = {};

    if (time === null) {
      issues.timeMs = "Укажите время в мс, до трёх знаков после запятой.";
    } else if (time < previousOffset) {
      issues.timeMs = "Время не может быть меньше предыдущего.";
    } else {
      previousOffset = time;
    }

    if (size === null) {
      issues.sizeBytes = "Укажите целый размер от 0 до 4 294 967 295 байт.";
    }

    if (time === null || size === null || issues.timeMs) {
      errors[row.id] = issues;
      continue;
    }

    packets.offsets_us.push(time);
    packets.sizes_bytes.push(size);
    packets.directions.push(row.direction);
  }

  return Object.keys(errors).length > 0 ? { ok: false, errors } : { ok: true, packets };
}
