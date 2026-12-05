# Big Data Analytics — прогнозирование оттока абонентов

Индивидуальный учебный проект Университета Иннополис. Цель — ранжировать абонентов по риску оттока (`churned`) для приоритизации удержания. CDR, Tickets и Telemetry — синтетические телекоммуникационные данные учебного генератора TDG, не подтверждённая выгрузка оператора.

Финальный конвейер практики 6.2 объединяет подготовленные признаки с метками по `subscriber_key`, проверяет качество, обучает Random Forest и сохраняет модель и метрики. Предыдущие практики выполнялись в ноутбуках; [практика 6.1](project_6.1/README.md) сохранена отдельно. **[Презентация защиты (6 слайдов)](docs/defense.pptx)**.

## Результаты и происхождение метрик

| Запуск | Данные | Test ROC-AUC | Test F1 | Обучение |
|---|---|---:|---:|---:|
| 6.1 Docker, учебный smoke test | 400 синтетических строк | 0.8649 | 0.7765 | 0.324 с |
| Исторический запуск Colab, сохранённый в ноутбуке 6.2 | 198 508 строк, 36 признаков | 0.9769 | 0.7370 | 34.98 с |
| 6.2 Docker Compose, 05.12.2026 | 198 508 строк, 36 признаков | 0.9774 | 0.7234 | 54.82 с |

- [metrics.json](metrics.json) — исходный файл проверки Docker **практики 6.1**, не результат 6.2. Не изменён.
- [reference_metrics.json](docs/reference_metrics.json) — исторические метрики из ячейки 9 Colab, [ноутбук 6.2](notebooks/InnopolisBigData6_2_completed.ipynb); совпадение части значений с практикой 6.1 не означает независимый эксперимент.
- [docker_metrics.json](docs/docker_metrics.json) — фактические показатели запуска Docker 6.2 из предоставленного лога и строки PostgreSQL, Validation ROC-AUC 0.9779. Эти значения относятся к исходному коммиту `d814742`, а не к новому запуску после усиления проверок.

В практике 5.2 сравнивались Random Forest, XGBoost и LightGBM; tuned LightGBM дал Test AUC 0.9793, F1 0.7983 в исследовательском запуске. Финальная эксплуатационная реализация оставлена на Random Forest (разбиение 60/20/20, seed 42); переход на LightGBM — будущая работа, не изменение текущих метрик. Отдельный эксперимент прогноза ERROR на сетевых узлах (72 часа) показал validation ROC-AUC 0.5272 и не готов к применению.

## Установка

Python 3.11, Git, Docker с Compose v2.

```bash
git clone https://github.com/Andreyfdp/BigData6_Homework.git
cd BigData6_Homework
python -m venv .venv
source .venv/bin/activate  # Linux / Cloud Shell
python -m pip install -r requirements.txt
python -m pip install 'dvc[gdrive]>=3,<4'
```

В Colab используйте существующую среду Python, установка в виртуальное окружение не нужна. Версии зависимостей ограничены диапазонами, а не зафиксированы полностью; побитовая воспроизводимость результатов не гарантируется.

## Данные и DVC

В Git находятся два манифеста, а не сами датасеты:

| Файл | Размер (байт) | MD5 |
|---|---:|---|
| `data/features.parquet` | 20 917 928 | `a4f36bafe4cb58552b4b06e1f1f82947` |
| `data/churn_truth.csv` | 4 378 383 | `34b0eb547e68226f380aa0e3a0d6482d` |

По умолчанию remote `gdrive` в `.dvc/config` — файловый путь `/content/drive/MyDrive/BigData/BigData_DVC`. Исторический `dvc push` выполнен в Colab через смонтированный Google Drive. Google заблокировал стандартный OAuth DVC; [официальная документация](https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive) также описывает проблему и вариант с собственным OAuth-клиентом. Нативный remote в этом проекте не подтверждён. Рабочая конфигурация сохранена.

**Доступ преподавателя:** владелец должен предоставить доступ на чтение к папке `BigData_DVC` либо передать её копию по согласованному закрытому каналу. Ссылка/права не публикуются в репозитории. Получатель может добавить ярлык общей папки в My Drive и использовать его фактический путь. Без доступа к двум исходным файлам полный запуск невозможен; тесты работают независимо от закрытых данных.

### Восстановление в Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

В терминале или bash-ячейке из корня свежего клона:

```bash
dvc remote modify --local gdrive url /content/drive/MyDrive/BigData/BigData_DVC
dvc pull data/features.parquet.dvc data/churn_truth.csv.dvc
dvc status
python -m scripts.verify_data --validate
```

Для другого окружения скачайте **всю папку DVC remote** с сохранением структуры `files/md5/...`, укажите её абсолютный путь через `dvc remote modify --local gdrive url /path/to/BigData_DVC`, затем выполните те же команды. Если преподаватель получает непосредственно два оригинальных файла, положите их в `data/` и выполните `python -m scripts.verify_data --validate`. Проверка сравнивает размер и MD5, а затем проверяет контракт данных и разбиение со scaler без обучения модели.

Для чистой проверки восстановления используйте новый `git clone` в отдельную папку (без общего DVC cache), установите зависимости, настройте локальный remote и выполните `dvc pull`. Не удаляйте рабочие данные. Повторный `pull` из нового клона и проверка прав преподавателя требуют доступа к Google Drive; в ходе финального аудита удалённо не подтверждены.

### Нативный Google Drive (необязательная альтернатива)

При наличии собственного OAuth-клиента Google Cloud (Drive API, Desktop client, разрешённый пользователь) можно настроить отдельный локальный remote, не меняя рабочий:

```bash
dvc remote add --local native-drive 'gdrive://FOLDER_ID'
dvc remote modify --local native-drive gdrive_client_id 'YOUR_CLIENT_ID'
dvc remote modify --local native-drive gdrive_client_secret 'YOUR_CLIENT_SECRET'
dvc pull -r native-drive data/features.parquet.dvc data/churn_truth.csv.dvc
python -m scripts.verify_data
```

Замените placeholders локально, не передавайте реальные credentials в историю команд, Git или чат. Авторизацию выполните в своём окружении; в Colab localhost callback может быть недоступен. Если Google блокирует приложение, используйте смонтированный remote. Не отключайте меры защиты Google.

## Запуск

```bash
python -m pytest -v
python -m scripts.verify_data --validate
python -m src.main --config config.json
```

Локальный запуск без `DATABASE_URL` сохраняет модель, метрики и MLflow без публикации в PostgreSQL. Для полного сценария после получения данных:

```bash
cp .env.example .env  # только при первой настройке
mkdir -p artifacts
docker compose config --quiet
docker compose up --build -d
docker compose logs -f pipeline
```

Проверка после завершения:

```bash
docker compose ps -a
docker compose exec -T db psql -U churn -d churn -c 'SELECT dataset,n_rows,n_features,test_auc,test_f1 FROM model_runs ORDER BY created_at DESC LIMIT 5;'
curl -fsS http://localhost:3000/api/health
```

Pipeline — одноразовый batch job; `Exited (0)` означает успех. PostgreSQL и Metabase продолжают работать. Metabase доступен на `http://localhost:3000` (в Cloud Shell — Web Preview, порт 3000). При первой настройке выберите PostgreSQL: host `db`, port `5432`, database/user `churn`, пароль из `.env`. SSL и SSH-туннель не требуются во внутренней Docker-сети данного учебного запуска. Дашборд создаётся при первичной настройке Metabase и сохраняется в его локальном томе; в чистом клоне его можно восстановить по [SQL-запросам](docs/metabase_queries.sql). Не выставляйте учебную конфигурацию в публичную сеть.

Повторный запуск: `docker compose run --rm pipeline`. Остановка: `docker compose down` (тома остаются). Метрики новых запусков добавляются в БД, локальные файлы модели заменяются, история MLflow сохраняется.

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

![Архитектура проекта](docs/architecture.png)

[Отдельная схема с пояснениями](docs/architecture.md). Этапы подготовки данных из практик 1–5 не выполняются контейнером 6.2 повторно.

## Артефакты

| Путь | Назначение |
|---|---|
| `artifacts/best_model.pkl` | Random Forest (последний запуск, не публикация в Git) |
| `artifacts/scaler.pkl` | StandardScaler, fit только на train |
| `artifacts/features.json` | Порядок числовых признаков |
| `artifacts/metrics.json` | Метрики последнего запуска |
| `artifacts/pipeline.log` | Журнал выполнения |
| `artifacts/tracking/mlflow.db` | История экспериментов |
| `artifacts/tracking/mlruns/` | Артефакты отдельных запусков |
| PostgreSQL `model_runs` | Метрики для BI |

## Надёжность и ограничения

- До объединения проверяются обязательные ключи, уникальность абонентов, допустимость меток до преобразования и отсутствие известных прямых колонок-синонимов целевой переменной. Join 1:1 предотвращает размножение строк; несопоставленные ключи учитываются в журнале. Разметка может содержать абонентов без признаков — это ожидаемо для учебного датасета (200 000 меток против 198 508 подготовленных строк).
- Pandera проверяет типы обязательных полей, целевой класс 0/1, неотрицательные счётчики. NULL/пустые ключи, пустые данные и числовые Inf отклоняются. NaN обычных числовых признаков заменяются нулём по прежней политике. Это не универсальная проверка смыслового качества.
- Retry: до трёх попыток, задержки 1 и 2 секунды, для ConnectionError/TimeoutError при загрузке и OperationalError PostgreSQL; постоянные ошибки схемы не повторяются. Git/DVC/MLflow фиксируют код, данные и историю экспериментов. MLflow сохраняет также MD5 обоих файлов.
- CI проверяет pytest, сборку Docker и `docker compose config` на push/PR, без доступа к закрытым данным. Исторический запуск [CI #1](https://github.com/Andreyfdp/BigData6_Homework/actions/runs/47530602233) — success, 11/11 тестов до финальных изменений; новый запуск должен подтвердить расширенную проверку. Локально при финальном аудите прошли 9 независимых тестов; полный набор требует Pandera, PyArrow и MLflow. Сценарий полного запуска проверен ранее на учебных данных, не после новых изменений.
- Временная утечка не исключена: признаки давности звонка рассчитывались относительно 01.01.2026, необходимо сверить окно наблюдения с горизонтом целевой метки. Прямой `churned` исключён, пересечение абонентов предотвращается уникальностью ключей и непересекающимся разбиением. Точное совпадение числового признака с меткой или её инверсией на train логируется как подозрение; признак не удаляется автоматически. Сильные корреляции сами по себе не доказывают утечку. Случайное разбиение не заменяет временной holdout.
- Атомарность сохранения обеспечена для отдельных файлов, но не для всего набора; публикация БД использует `ON CONFLICT (run_id) DO NOTHING`. Каждый новый запуск создаёт новый run_id и историю. Автоматический алертинг, мониторинг дрейфа, планировщик и промышленный деплой **не реализованы**.

Предлагаемые пороги для будущего мониторинга (не автоматизированы): ноль дубликатов ключей, ошибочных меток и Inf — обязательный контроль; отклонение числа строк более чем на 10% от 198 508 — ручная проверка стабильности поставки; test AUC ниже 0.95 или F1 ниже 0.70 — проверить деградацию относительно исторического запуска; время обучения более 120 с — диагностировать инфраструктуру (ориентир примерно вдвое выше 54.82 с, только для сопоставимого окружения). Эти пороги предварительные и не являются статистически валидированным SLA.

## Доказательства запуска

Скриншоты предоставлены автором после фактического запуска 05.12.2026; они относятся к исходной версии `d814742`.

![Metabase: метрики и история](docs/dashboard.png)

![GitHub Actions: исходный успешный CI](docs/ci.png)

Среды: Google Colab для исследования и Google Cloud Shell для полного Docker Compose (точные CPU/RAM не зафиксированы); PostgreSQL 16, Metabase v0.55.6, Python 3.11 внутри образа. Нативный DVC OAuth, независимый временной тест, проверка производительности на другом оборудовании и промышленная нагрузка остаются за рамками проекта.

[Отчёт о финальном аудите](docs/final_verification.md).
