# Архитектура конвейера 6.2

```mermaid
flowchart TD
  GD[(Google Drive / DVC)] -->|dvc pull| D[features.parquet + churn_truth.csv]
  D --> L[Join: subscriber_key]
  L --> Q[Pandera quality gates]
  Q --> P[Stratified split 60/20/20 + StandardScaler]
  P --> RF[Random Forest]
  RF --> E[Validation / Test metrics]
  P --> A[(Model and scaler files)]
  RF --> A
  E --> A
  E --> M[(MLflow SQLite + run artifacts)]
  A --> M
  E --> PG[(PostgreSQL: model_runs)]
  PG --> BI[Metabase]
  C[config.json] --> P
  C --> RF
  G[GitHub Actions] -.-> T[pytest + Docker build]
  T -.-> RF
```

Docker Compose запускает `pipeline`, `db` и `bi`. Pipeline завершает работу после публикации результатов. Данные монтируются только для чтения; артефакты и данные PostgreSQL/Metabase сохраняются между запусками. Git версионирует код и конфигурацию, DVC — данные, MLflow — запуски модели.
