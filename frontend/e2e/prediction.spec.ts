import { expect, type Request, test } from "@playwright/test";

import type { DemoExample, Prediction } from "../src/api/client";
import { classLabels, TRAFFIC_CLASSES } from "../src/trafficClasses";

const url = process.env.TRAFFICCLASSIFIER_WEB_URL || "http://127.0.0.1:8000/app/";
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });

test.use({ channel: "chrome", viewport: { width: 360, height: 900 } });

const models = [
  { title: "1D-CNN", path: "/api/v1/predict" },
  { title: "Random Forest", path: "/api/v1/predict/forest" },
] as const;

test("На мобильном экране обе модели распознают один и тот же пример", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && models.some((model) => model.path === path)) {
      requests.push(path);
    }
  });

  await page.goto(url);
  await expect(page.getByText("Модель готова", { exact: true })).toBeVisible();
  const demoResponse = await page.request.get(new URL("/api/v1/demo-examples", url).href);
  expect(demoResponse.ok()).toBe(true);
  const demos: DemoExample[] = await demoResponse.json();
  const demo = demos.find((example) => example.id === "video")!;
  await page.getByRole("combobox", { name: "Пример из VNAT" }).selectOption(demo.id);

  const predict = page.getByRole("button", { name: "Распознать", exact: true });
  await predict.click();
  await expect(page.getByText("Исправьте отмеченные поля.")).toBeVisible();
  await expect(page.getByRole("group", { name: "Пакет 1" }).getByLabel("Размер, байт")).toBeFocused();

  await page.getByRole("button", { name: "Загрузить пример" }).press("Enter");
  const responses = models.map(({ path }) => page.waitForResponse((reply) => {
    const request: Request = reply.request();
    return request.method() === "POST" && new URL(request.url()).pathname === path;
  }));
  await predict.press("Enter");

  const replies = await Promise.all(responses);
  for (const [model, reply] of models.map((model, index) => [model, replies[index]] as const)) {
    expect(reply.status()).toBe(200);
    expect(reply.request().postDataJSON()).toEqual(demo.packets);
    const prediction: Prediction = await reply.json();
    const panel = page.getByRole("region", { name: model.title });
    await expect(panel.getByRole("status")).toHaveText(`Предсказанный тип: ${classLabels[prediction.category]}`);
    await expect(panel.getByText("Класс VNAT — Видео")).toBeVisible();
    await expect(panel.getByText(`${prediction.observed_packets} из ${prediction.n} пакетов`)).toBeVisible();
    await expect(panel.getByText(prediction.model_id, { exact: true })).toBeVisible();
    const scores = panel.getByRole("listitem");
    await expect(scores).toHaveCount(TRAFFIC_CLASSES.length);
    for (const [index, category] of TRAFFIC_CLASSES.entries()) {
      await expect(scores.nth(index)).toContainText(classLabels[category]);
      await expect(scores.nth(index)).toContainText(percent.format(prediction.scores[category]));
    }
  }
  expect(requests.sort()).toEqual(models.map(({ path }) => path).sort());
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole("group", { name: "Пакет 1", exact: true }).getByLabel("Размер, байт").fill("101");
  await expect(page.getByText(/Класс VNAT —/)).toHaveCount(0);
});

test("Длинный пример отправляется целиком, а обе модели используют первые восемь пакетов", async ({ page }) => {
  await page.goto(url);
  await expect(page.getByText("Модель готова", { exact: true })).toBeVisible();
  const picker = page.getByRole("combobox", { name: "Пример из VNAT" });
  await expect(picker.locator('option[value^="long-"]')).toHaveCount(1);
  await picker.selectOption("long-64");
  await expect(page.getByText("Обе модели используют до 8 первых пакетов.")).toBeVisible();
  await expect(page.getByText("Ответ выбранного примера — Видео")).toBeVisible();
  await page.getByRole("button", { name: "Загрузить пример" }).click();
  await expect(page.getByRole("group", { name: /^Пакет \d+$/ })).toHaveCount(64);

  const responses = models.map(({ path }) => page.waitForResponse((response) =>
    response.request().method() === "POST" && new URL(response.url()).pathname === path));
  await page.getByRole("button", { name: "Распознать", exact: true }).click();
  const replies = await Promise.all(responses);
  for (const [index, reply] of replies.entries()) {
    expect(reply.status()).toBe(200);
    expect(reply.request().postDataJSON().sizes_bytes).toHaveLength(64);
    const prediction: Prediction = await reply.json();
    expect(prediction.observed_packets).toBe(8);
    await expect(page.getByRole("region", { name: models[index].title }).getByText("8 из 8 пакетов")).toBeVisible();
  }
});

test("Карточки различают совпадение и ошибку, а после редактирования показывают только прогноз", async ({ page }) => {
  await page.goto(url);
  const picker = page.getByRole("combobox", { name: "Пример из VNAT" });
  await expect(picker.locator("option")).toHaveCount(11);
  for (const number of [1, 2, 3]) {
    await picker.selectOption({ label: `Видео №${number}` });
    await expect(page.getByText("Ответ выбранного примера — Видео")).toBeVisible();
  }
  await picker.selectOption("disagreement");
  await expect(page.getByText("Ответ выбранного примера — Голосовой звонок")).toBeVisible();
  await expect(page.getByText(/Класс VNAT —/)).toHaveCount(0);
  await page.getByRole("button", { name: "Загрузить пример" }).click();
  const predict = page.getByRole("button", { name: "Распознать", exact: true });
  await predict.click();
  const cnn = page.getByRole("region", { name: "1D-CNN" });
  const forest = page.getByRole("region", { name: "Random Forest" });
  await expect(forest.getByRole("status")).toHaveText("Предсказанный тип: Голосовой звонок");
  await expect(cnn.getByRole("status")).toHaveText(/^Предсказанный тип: (Видео|Передача файла)$/);
  for (const card of [cnn, forest]) {
    await expect(card.getByText("Класс VNAT — Голосовой звонок")).toBeVisible();
  }
  await expect(cnn.getByText("Ошибка", { exact: true })).toBeVisible();
  await expect(forest.getByText("Совпало", { exact: true })).toBeVisible();
  await picker.selectOption("video");
  await expect(page.getByText("Ответ выбранного примера — Видео")).toBeVisible();
  await expect(cnn.getByText("Класс VNAT — Голосовой звонок")).toBeVisible();

  await page.getByRole("group", { name: "Пакет 1", exact: true }).getByLabel("Размер, байт").fill("101");
  await predict.click();
  await expect(forest.getByText("Оценки классов")).toBeVisible();
  await expect(page.getByText(/Класс VNAT —/)).toHaveCount(0);
  await expect(page.getByText(/^(Совпало|Ошибка)$/)).toHaveCount(0);
});

test("Аналитика отдельно подписывает отложенный тест и исторические запуски", async ({ page }) => {
  await page.goto(url);
  await page.getByRole("link", { name: "Аналитика" }).click();
  await expect(page.getByRole("heading", { name: /Качество на отложенном тесте · 1\s993 потока/ })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Исторические запуски VNAT" })).toBeVisible();
});
