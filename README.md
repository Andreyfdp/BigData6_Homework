# Big Data 6.2 — прогнозирование оттока абонентов

ML-конвейер объединяет подготовленные признаки с целевой переменной `churned` по `subscriber_key`, проверяет качество данных, обучает Random Forest и сохраняет модель и метрики. Работа продолжает [практику 6.1](project_6.1/README.md).

## Результаты практики

Фактический запуск в Colab 05.12.2026 (см. [ноутбук](notebooks/InnopolisBigData6_2_completed.ipynb) и [метрики](docs/reference_metrics.json)): 198 508 записей, 36 признаков, ROC-AUC на test 0.9769, F1 0.7370, обучение 34.98 с. Стратифицированное разбиение 60/20/20, seed 42. StandardScaler обучается только на train. Это исторические результаты, а не утверждение о результатах нового запуска Docker Compose.

## Установка

Python 3.11, Git, Docker с Compose v2.

```bash
python -m pip install -r requirements.txt
python -m pip install dvc dvc-gdrive
```

## Данные (DVC)

Оригинальные файлы не входят в Git. DVC хранит их контрольные суммы в `data/*.dvc`. В Google Colab подключите Drive и выполните из корня репозитория:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
dvc remote modify --local gdrive url /content/drive/MyDrive/BigData/BigData_DVC
dvc pull
dvc status -c
```

Remote расположен в Google Drive, подключённом как файловая система (Google заблокировал OAuth стандартного приложения DVC). Для другого окружения укажите путь к доступной копии DVC-хранилища через `dvc remote modify --local gdrive url PATH`; либо вручную поместите исходные файлы в `data/` и проверьте `dvc status`. Доступ к закрытому хранилищу предоставляет владелец. Не публикуйте исходные файлы и токены.

## Запуск

```bash
python -m pytest -v
python -m src.main --config config.json
```

Локальный запуск без PostgreSQL сохраняет результаты в файлы и MLflow. Тесты используют синтетические данные и не требуют DVC remote.

## Docker Compose

После получения данных:

```bash
cp .env.example .env
mkdir -p artifacts
docker compose up --build -d
docker compose logs -f pipeline
```

Pipeline — одноразовый batch job; код завершения 0 означает успех. PostgreSQL и Metabase продолжают работать. Проверка:

```bash
docker compose ps -a
docker compose exec -T db psql -U churn -d churn -c 'SELECT dataset,n_rows,n_features,test_auc,test_f1 FROM model_runs ORDER BY created_at DESC LIMIT 5;'
```

Metabase: http://localhost:3000. При первичной настройке добавьте PostgreSQL: host `db`, port `5432`, database `churn`, user `churn`, password из `.env` (по умолчанию `churn_local`). Выберите таблицу `model_runs`, постройте таблицу запусков или график test_auc/test_f1 по created_at. Не выставляйте учебную конфигурацию в публичную сеть. Для демонстрации используйте SSH-туннель или локальный web preview.

Повторный запуск: `docker compose run --rm pipeline`. Остановка: `docker compose down` (тома остаются). Метрики новых запусков добавляются в БД, локальные файлы модели заменяются, история MLflow сохраняется.

## Артефакты

| Путь | Назначение |
|---|---|
| `artifacts/best_model.pkl` | Random Forest |
| `artifacts/scaler.pkl` | StandardScaler |
| `artifacts/features.json` | Порядок признаков |
| `artifacts/metrics.json` | Метрики последнего запуска |
| `artifacts/pipeline.log` | Журнал |
| `artifacts/tracking/mlflow.db` | История экспериментов |
| `artifacts/tracking/mlruns/` | Артефакты отдельных запусков |
| PostgreSQL `model_runs` | Метрики для BI |

## Архитектура

[Схема конвейера (Mermaid)](docs/architecture.md).

## Надёжность

Pytest проверяет предобработку, повторное сохранение, схему входных данных, отрицательные сценарии, retries и полный запуск на синтетической выборке. Pandera отклоняет некорректные данные. Повторные попытки применяются к временным сбоям загрузки и подключения к PostgreSQL, а не к ошибкам качества данных. GitHub Actions выполняет тесты, сборку образа и проверку Compose на push и pull request. CI не использует приватные данные.

Ограничения: статическое разбиение, без проверки временного дрейфа; метрики не являются оценкой эффекта удержания; доступность исходных данных зависит от разрешений Google Drive. Перезапись файлов модели атомарна по отдельным файлам, а не как единая транзакция. Для промышленной эксплуатации нужны планировщик, мониторинг дрейфа, управление секретами и независимая временная валидация.

## Результаты финальной проверки

Конвейер успешно выполнен в Docker Compose
на полном наборе исходных данных 05.12.2026.

| Показатель | Значение |
|---|---:|
| Количество записей | 198 508 |
| Количество признаков | 36 |
| Validation ROC-AUC | 0.9779 |
| Test ROC-AUC | 0.9774 |
| Test F1-score | 0.7234 |
| Время обучения | 54.82 сек |
| Pytest | 11/11 |

### Проверка инфраструктуры

- DVC: данные сохранены на Google Drive через
  смонтированную файловую систему Colab.
- Docker Compose: все три сервиса запущены.
- Pipeline: завершён с кодом 0.
- PostgreSQL: результаты сохранены в model_runs.
- Metabase: подключён к PostgreSQL, создан дашборд
  с метриками и историей обучения.
- MLflow: результаты и артефакты сохранены.
