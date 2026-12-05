# Big Data Analytics — прогнозирование оттока абонентов

Индивидуальный проект Университета Иннополис. Автор: Андрей Ильин.

Цель — ранжировать абонентов по риску оттока (`churned`) для приоритизации удержания. Проект использует синтетические телекоммуникационные данные учебного генератора TDG: CDR, обращения (Tickets) и телеметрию сети. Признаки подготовлены в предыдущих практиках средствами Pandas и Spark. Финальный пакетный конвейер обучает Random Forest, сохраняет модель и публикует метрики в PostgreSQL и Metabase.

**[Презентация защиты — 6 слайдов](docs/defense.pptx)** · [Протокол проверок](docs/final_verification.md)

## Архитектура

```mermaid
flowchart TD
  subgraph PREP["Практики 1–5: подготовка и исследования в ноутбуках"]
    CDR["CDR: события связи"] --> CLEAN["Профилирование, очистка, типизация"]
    TICK["Tickets: обращения"] --> CLEAN
    TEL["Telemetry: показатели узлов"] --> CLEAN
    CLEAN --> AGG["Пакетная агрегация: Pandas / Spark"]
    AGG --> FE["Объединение по абоненту и основному узлу; признаки"]
    FE --> F["features.parquet"]
    TRUTH["Разметка TDG"] --> Y["churn_truth.csv"]
    F --> STUDY["Сравнение моделей, EDA"]
    Y --> STUDY
  end
  F --> DVC["DVC: MD5 и версии двух файлов"]
  Y --> DVC
  DVC <-->|push / pull| GD[(Google Drive: DVC remote)]
  subgraph COMPOSE["Docker Compose 6.2: пакетный запуск с готовых данных"]
    IN["data: Parquet + CSV, read-only"] --> JOIN["Ключи и метки, join 1:1"]
    JOIN --> QC["Pandera / Quality Gates"]
    QC --> SPLIT["Split 60/20/20; scaler fit на train"]
    SPLIT --> RF["Random Forest"]
    RF --> EVAL["Оценка validation / test"]
    RF --> ART["Модель, scaler, признаки, metrics.json"]
    EVAL --> ART
    SPLIT --> ART
    EVAL --> PG[("PostgreSQL: model_runs")]
    PG --> BI["Metabase: метрики и история"]
    ART --> ML[("MLflow: SQLite и артефакты")]
    EVAL --> ML
    CFG["config.json"] --> SPLIT
    CFG --> RF
    CFG --> ML
  end
  DVC -->|dvc pull / проверка MD5| IN
  GIT["Git: код и конфигурация"] --> CI["GitHub Actions: pytest, Docker build, Compose config"]
  GIT --> CFG
  CI -.->|проверяет код и сборку, не production-деплой| COMPOSE
```

Docker 6.2 начинается с двух версионированных файлов и не повторяет подготовку сырых CDR, Tickets и Telemetry. GitHub Actions проверяет код, образ и конфигурацию, но не выполняет промышленный деплой.

## Установка и восстановление данных

Требуются Python 3.11, Git и Docker Compose v2. Команды для Linux / Cloud Shell:

```bash
git clone https://github.com/Andreyfdp/BigData6_Homework.git
cd BigData6_Homework
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install "dvc[gdrive]>=3,<4" gdown
```

В Git хранятся манифесты DVC, а не датасеты. Исходный `dvc push` выполнен в Colab через смонтированный [Google Drive](https://drive.google.com/drive/folders/18nZpiUIm6e2ZrjeUSRqCi87-2mZ0HpQc). Нативный OAuth Google был заблокирован, поэтому для восстановления используется скачивание объектов в локальный DVC remote. Из корня репозитория выполните:

```bash
(
set -e
REMOTE=$(mktemp -d)
mkdir -p "$REMOTE/files/md5/"{a4,34}
gdown 1MYPgM5VQgX0NIemtLWCem1Sd7UPeMGJX -O "$REMOTE/files/md5/a4/f36bafe4cb58552b4b06e1f1f82947"
gdown 18fvnG8dwLdatTeCMgjM_conztbgCez3a -O "$REMOTE/files/md5/34/b0eb547e68226f380aa0e3a0d6482d"
dvc remote add --local --force shared-drive "$REMOTE"
dvc pull -r shared-drive
python -m scripts.verify_data
dvc status
)
```

Восстановление из чистого клона подтверждено 05.12.2026: оба файла получены, MD5 совпадают, `dvc status` — up to date. Монтировать Drive не нужно; общий доступ к папке включён. Скачивание с аккаунта преподавателя отдельно не проверялось.

| Файл | Размер (байт) | MD5 |
|---|---:|---|
| `data/features.parquet` | 20 917 928 | `a4f36bafe4cb58552b4b06e1f1f82947` |
| `data/churn_truth.csv` | 4 378 383 | `34b0eb547e68226f380aa0e3a0d6482d` |

## Запуск

```bash
python -m pytest -v
python -m scripts.verify_data --validate
cp .env.example .env  # только при первой настройке
mkdir -p artifacts
docker compose up --build -d
docker compose logs -f pipeline
```

Проверка результата:

```bash
docker compose ps -a
docker compose exec -T db psql -U churn -d churn -c 'SELECT dataset,n_rows,n_features,test_auc,test_f1 FROM model_runs ORDER BY created_at DESC LIMIT 5;'
curl -fsS http://localhost:3000/api/health
```

Pipeline — одноразовая batch-задача; статус `Exited (0)` означает успешное завершение. PostgreSQL и Metabase продолжают работать. Metabase доступен по адресу `http://localhost:3000` (в Cloud Shell — Web Preview, порт 3000). При первой настройке подключите PostgreSQL: host `db`, port `5432`, database/user `churn`, пароль из `.env`. Карточки дашборда восстанавливаются по [SQL-запросам](docs/metabase_queries.sql). Учебная конфигурация не предназначена для публичного сервера.

Повторный запуск: `docker compose run --rm pipeline`. Остановка: `docker compose down` (тома сохраняются). Для локального запуска без БД: `python -m src.main --config config.json`.

## Данные и результаты

Подготовка включала профилирование, очистку, агрегацию и EDA. После очистки — 8 831 028 CDR и 133 520 обращений; в анализе телеметрии — 1 779 167 записей. Итоговый набор: 198 508 абонентов, 36 числовых признаков, доля оттока 10,35%. Разбиение 60/20/20, seed 42. StandardScaler обучается только на train.

**Сравнение моделей, практика 5.2** (один набор данных и разбиение, отдельный исследовательский запуск):

| Модель | Test ROC-AUC | Test F1 |
|---|---:|---:|
| Random Forest | 0,9767 | 0,7400 |
| XGBoost | 0,9787 | 0,7921 |
| LightGBM | 0,9788 | 0,7937 |
| LightGBM tuned | 0,9793 | 0,7983 |

LightGBM tuned показал лучшее качество в исследовании. В финальном конвейере 6.2 сохранена модель Random Forest; её результаты не смешиваются с результатами практики 5.2.

**Полный запуск Docker Compose, 05.12.2026, коммит `d814742`:** 198 508 записей, 36 признаков, Test ROC-AUC **0,9774**, F1 **0,7234**, время обучения **54,82 с**. Pipeline завершился с кодом 0, PostgreSQL и Metabase работали. [Метрики запуска](docs/docker_metrics.json). После усиления проверок основная модель не переобучалась.

[Дашборд Metabase](docs/dashboard.png) показывает результаты этого запуска; он также представлен на слайде 4. Исторический `metrics.json` относится к smoke test практики 6.1 (400 строк), а [reference_metrics.json](docs/reference_metrics.json) — к отдельному запуску Colab 6.2. Они не являются метриками финального Docker-запуска.

## Артефакты и надёжность

| Артефакт | Назначение |
|---|---|
| `artifacts/best_model.pkl`, `scaler.pkl`, `features.json` | Модель, предобработка и порядок признаков |
| `artifacts/metrics.json`, `pipeline.log` | Метрики и журнал последнего запуска |
| `artifacts/tracking/mlflow.db`, `tracking/mlruns/` | Параметры, контрольные суммы данных и история экспериментов |
| PostgreSQL `model_runs` | История метрик для Metabase |

- Quality Gates: обязательные уникальные ключи, допустимые метки до преобразования типа, join 1:1, проверка Pandera, отказ при пустых данных, недопустимых Inf и отрицательных счётчиках. NaN обычных признаков заполняются нулём по прежней политике. Проверка полного набора данных подтверждена без переобучения модели.
- Retry: до трёх попыток при временных ошибках загрузки или соединения с PostgreSQL, задержки 1 и 2 секунды. Ошибки схемы не повторяются.
- Git, DVC и MLflow фиксируют код, данные и результаты; GitHub Actions на push/PR выполняет pytest, сборку Docker и проверку Compose. **33/33 теста пройдены**, [успешный CI 47540106162](https://github.com/Andreyfdp/BigData6_Homework/actions/runs/47540106162). CI использует тестовые данные, не переобучает основную модель на полном наборе.

## Ограничения и дальнейшее развитие

Данные синтетические. Временная и семантическая утечка полностью не исключены; необходимы независимый временной holdout, проверка горизонта метки и оценка на данных оператора. Прямые копии метки контролируются, но это не доказывает отсутствие косвенной утечки. Версии зависимостей ограничены диапазонами; побитовая воспроизводимость не гарантируется.

Среды: Google Colab для исследования, Google Cloud Shell для полного Docker-запуска, Python 3.11, PostgreSQL 16, Metabase 0.55.6. Точные CPU/RAM не зафиксированы. Внедрение LightGBM, мониторинг дрейфа, планировщик и автоматические алерты — дальнейшая работа, не реализованные возможности. Промышленный деплой не выполнялся.
