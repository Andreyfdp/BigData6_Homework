-- PostgreSQL, таблица public.model_runs. В Metabase создайте отдельный SQL-запрос для каждой карточки, визуализация Number.
SELECT ROUND(test_auc::numeric, 4) AS "Test ROC-AUC" FROM model_runs ORDER BY created_at DESC LIMIT 1;
SELECT ROUND(test_f1::numeric, 4) AS "Test F1-score" FROM model_runs ORDER BY created_at DESC LIMIT 1;
SELECT n_rows AS "Записей" FROM model_runs ORDER BY created_at DESC LIMIT 1;
SELECT n_features AS "Признаков" FROM model_runs ORDER BY created_at DESC LIMIT 1;
SELECT ROUND(train_time_sec::numeric, 2) AS "Время обучения, сек" FROM model_runs ORDER BY created_at DESC LIMIT 1;
-- В настройках визуализации установите 4 знака после запятой для AUC и F1.
SELECT created_at AS "Дата запуска", dataset AS "Датасет",
       ROUND(val_auc::numeric, 4) AS "Validation AUC", ROUND(test_auc::numeric, 4) AS "Test AUC",
       ROUND(test_f1::numeric, 4) AS "F1-score", ROUND(train_time_sec::numeric, 2) AS "Время, сек"
FROM model_runs ORDER BY created_at DESC;
