# TrafficClassifier

Учебный проект по ранней классификации сетевого трафика. По размерам, направлениям и паузам между первыми пакетами программа определяет тип потока — **видео, голосовой звонок или передача файла**.

Две модели получают один и тот же поток. Собственная **1D-CNN** на PyTorch анализирует последовательность пакетов, а **Random Forest** из scikit-learn работает со сводными признаками. В веб-интерфейсе обе модели используют **до восьми первых пакетов**.

## Что показывает приложение

- **Распознавание.** Введи пакеты или выбери размеченный пример из VNAT. Сайт покажет прогнозы обеих моделей и отметит, совпали ли они с известным классом.
- **Аналитика.** Сравни результаты моделей на отложенном тесте. В исторических запусках можно открыть конкретный поток из матрицы ошибок и посмотреть, как менялся прогноз 1D-CNN после каждого пакета.

![Прогнозы 1D-CNN и Random Forest для одного звонка](assets/screenshots/recognition.png)

![Матрицы ошибок на отложенной выборке VNAT](assets/screenshots/test-comparison.png)

## Данные и результаты

Из [датасета VNAT](https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat) использовали **18 497 потоков без VPN** трёх выбранных классов. Данные разделили по группам захватов: 14 094 потока для обучения, 2 410 для валидации и 1 993 для итогового теста. Это позволяет проверять модели на записях, которые не участвовали в обучении.

| Первые N пакетов | Macro-F1 1D-CNN | Macro-F1 Random Forest |
|---:|---:|---:|
| **8** | 91,47% | 97,51% |
| 16 | 89,19% | 97,80% |
| 32 | 88,89% | 97,80% |
| 64 | 86,32% | 97,80% |

Окно на восемь пакетов выбрали по валидации 1D-CNN. На итоговом тесте с этим окном CNN распознала **66 из 102 звонков**, а Random Forest — **101 из 102**. Все 102 тестовых звонка относятся к одному захвату. Macro-F1 усредняет F1 по классам с одинаковым весом, хотя передач файлов в выборке заметно больше, чем звонков.

## Запуск с готовыми моделями

GitHub содержит исходный код и команды для воспроизведения эксперимента. Для запуска с готовыми моделями положи следующие файлы в корень клона с сохранением путей:

| Файл | Назначение |
|---|---|
| `docs/prefix-study-protocol.json` | Выбранное окно и версии моделей |
| `artifacts/prefix-study-v1/cnn/n8/model.pt` | Обученная 1D-CNN |
| `artifacts/prefix-study-v1/forest/n8.joblib` | Обученный Random Forest |
| `artifacts/prefix-study-v1/demo-examples.json` | Размеченные примеры в форме |
| `artifacts/prefix-study-v1/test.json` | Сравнение моделей на отложенном тесте |

Если этих файлов ещё нет, их можно получить по разделу [«Воспроизведение эксперимента»](#воспроизведение-эксперимента).

В Windows запусти Docker Desktop. Из корня проекта создай `.env` из шаблона, если его ещё нет:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Задай в `.env` значение `CLICKHOUSE_PASSWORD`, затем запусти приложение:

```powershell
docker compose up -d --wait --build
```

Открой [веб-интерфейс](http://127.0.0.1:8000/app/). Порт задаётся через `TRAFFICCLASSIFIER_PORT` в `.env`, по умолчанию используется 8000. Для исторических запусков нужен импорт VNAT в ClickHouse. Классификация вручную и просмотр готовых результатов теста доступны сразу после запуска с соответствующими файлами.

## Воспроизведение эксперимента

Понадобятся Python 3.13, `uv` и Docker Compose. Скачай `VNAT_Dataframe_release_1.h5` с [официальной страницы VNAT](https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat) и положи его в `data/`. После настройки `.env` выполни из корня проекта:

```powershell
uv sync --locked
docker compose up -d --wait clickhouse
uv run --locked -m traffic_classifier.import_vnat data/VNAT_Dataframe_release_1.h5
uv run --locked -m traffic_classifier.ml.vnat_split
uv run --locked -m traffic_classifier.ml.dataset
uv run --locked -m traffic_classifier.ml.normalization
uv run --locked -m traffic_classifier.ml.prefix_study
uv run --locked -m traffic_classifier.ml.forest_study
uv run --locked -m traffic_classifier.ml.final_evaluation freeze
uv run --locked -m traffic_classifier.ml.final_evaluation test
uv run --locked -m traffic_classifier.ml.study_plot
uv run --locked -m traffic_classifier.demo_examples
```

Команда `freeze` сохраняет протокол выбранной модели. Команда `test` проверяет зафиксированные модели на отложенных захватах. Модели, метрики, графики и демопримеры сохраняются в `artifacts/prefix-study-v1/`.

Чтобы заполнить блок «Исторические запуски VNAT» после импорта, выполни пакетное распознавание:

```powershell
uv run --locked -m traffic_classifier.batch_predictions --limit 64
uv run --locked -m traffic_classifier.batch_predictions --limit 256
```

## Архитектура

```mermaid
flowchart LR
    P["Первые пакеты потока"] --> X["Размеры, направления, паузы"]
    X --> C["1D-CNN · последовательность и маска"]
    X --> R["Random Forest · сводные признаки"]
    C --> Y["Оценки трёх классов"]
    R --> Y
```

FastAPI принимает признаки и возвращает прогнозы. React и TypeScript отображают форму и результаты. ClickHouse хранит импортированные потоки и прогнозы пакетных запусков. В режиме ручного распознавания модели получают признаки напрямую из запроса.

- [Слои 1D-CNN](traffic_classifier/ml/cnn.py) и [цикл обучения](traffic_classifier/ml/training.py).
- [Сводные признаки и обучение Random Forest](traffic_classifier/ml/baseline.py).
- [Метрики и итоговая проверка](traffic_classifier/ml/final_evaluation.py).
- [Маршруты FastAPI](traffic_classifier/api/app.py) и [SQL-запросы ClickHouse](sql/).

## Разработка и проверки

Для запуска приложения напрямую нужны Node.js 24 и Python-окружение из предыдущего раздела.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
uv run --locked uvicorn traffic_classifier.api.app:app --host 127.0.0.1 --port 8000
```

[Swagger](http://127.0.0.1:8000/docs) описывает маршруты `POST /api/v1/predict` для CNN и `POST /api/v1/predict/forest` для Random Forest. `GET /ready` показывает модель CNN и её рабочее окно.

```powershell
uv run --locked pytest -q -m "not clickhouse"
npm.cmd --prefix frontend run test:e2e
```

Для всех Python-тестов запусти ClickHouse и убери фильтр `-m "not clickhouse"`. Браузерные тесты используют Chrome и запущенное приложение с готовыми моделями, демопримерами и отчётом по тесту. Если приложение работает на другом порту, задай `TRAFFICCLASSIFIER_WEB_URL` с полным адресом, например `http://127.0.0.1:8001/app/`.

<details>
<summary>Vite, HTML-отчёт и пробное окно</summary>

- Для разработки фронтенда запусти `npm.cmd --prefix frontend run dev` рядом с FastAPI. Vite проксирует запросы к порту 8000. Для другого порта задай `TRAFFICCLASSIFIER_API_URL`.
- Чтобы обновить типы API, из `frontend/` выполни `npm.cmd run api:types -- http://127.0.0.1:8000/openapi.json`.
- После пакетного распознавания команда `uv run --locked -m traffic_classifier.prediction_report` сохраняет HTML-сводку в `artifacts/prediction-report.html`.
- Команда `uv run --locked -m traffic_classifier.preview` открывает пробное окно CNN с примерами из валидационной выборки. Нужен Tkinter.

</details>
