# Архитектура проекта: от источников до результатов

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

Подготовка признаков и исследовательские эксперименты выполнялись ранее в ноутбуках. Docker 6.2 не повторяет обработку сырых CDR, Tickets и Telemetry; он начинается с двух версионированных файлов. Telemetry участвует в признаках оттока через агрегаты по основному узлу абонента; прогноз сетевого ERROR на 72 часа — отдельный эксперимент, не часть этого конвейера. MLflow хранит параметры, контрольные суммы, метрики и артефакты отдельного запуска; PostgreSQL — строки результатов для Metabase. GitHub Actions проверяет исходный код на синтетических данных, собирает образ и проверяет конфигурацию Compose, но не запускает промышленный деплой.

[Графическая версия](architecture.png)
