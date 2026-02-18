# ClearML — практическая инструкция (MLOps)

> Краткое и практическое руководство по использованию ClearML в ML‑проектах: трекинг экспериментов, реестр моделей, удалённый запуск, serving и interactive‑сессии.

---

# 1. Подключение ClearML к проекту

## Установка

```bash
uv add clearml
```

или

```bash
pip install clearml
```

---

# 2. Базовое подключение в скрипте обучения

```python
from clearml import Task

# создаёт эксперимент в UI
# project_name — проект в ClearML
# task_name — имя эксперимента

task = Task.init(
    project_name="uber",
    task_name="train_gbr",
)
```

После этого:

* код логируется
* зависимости логируются
* stdout логируется
* git commit логируется

---

# 3. Логирование параметров (гиперпараметров)

```python
params = {
    "data": {"test_size": 0.2, "random_state": 42},
    "model": {"name": "GradientBoostingRegressor", "n_estimators": 200}
}

task.connect(params)
```

В UI → Configuration → Parameters

---

# 4. Логирование метрик

```python
logger = task.get_logger()

logger.report_scalar(
    title="GradientBoostingRegressor",
    series="RMSE",
    value=rmse,
    iteration=0
)
```

UI → Scalars

---

# 5. Логирование таблиц (например describe)

```python
stats = X.describe()

logger.report_table(
    title="Dataset statistics",
    series="describe",
    iteration=0,
    table_plot=stats
)
```

UI → Plots → Tables

---

# 6. Логирование артефактов

## DataFrame / файл / объект

```python
task.register_artifact(
    name="dataset",
    artifact=df,
    metadata={"description": "Uber dataset"}
)
```

UI → Artifacts

---

# 7. Сохранение модели в Model Registry

```python
from clearml import OutputModel

output_model = OutputModel(
    task=task,
    name="GradientBoostingRegressor",
    framework="scikit-learn",
    tags=["uber", "regression"]
)

joblib.dump(model, "model.pkl")
output_model.update_weights("model.pkl")
```

UI → Models

---

# 8. Логирование метрик к модели

```python
output_model.report_scalar(
    title="GradientBoostingRegressor",
    series="RMSE",
    value=rmse,
    iteration=0
)
```

---

# 9. Получение модели из реестра

```python
from clearml import InputModel
import joblib

models = InputModel.query_models(
    project_name="uber",
    only_published=True
)

model = models[0]
local_path = model.get_local_copy()
clf = joblib.load(local_path)
```

---

# 10. Сравнение моделей программно

```python
best_rmse = float("inf")
best_model = None

for m in models:
    clf = joblib.load(m.get_local_copy())
    preds = clf.predict(X_test)
    rmse = mean_squared_error(y_test, preds)

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = m
```

---

# 11. Удалённый запуск на агенте

## ВАЖНО: строка должна быть сразу после Task.init

```python
task = Task.init(project_name="uber", task_name="train")

task.execute_remotely(queue_name="default")
```

Поведение:

* локально код завершится
* агент скачает код
* выполнит обучение
* логи попадут в UI

---

# 12. Запуск нескольких моделей через argparse

```python
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
args = parser.parse_args()

main(args.model)
```

Запуск:

```bash
python train.py --model GradientBoostingRegressor
```

ClearML создаст отдельный эксперимент.

---

# 13. ClearML Serving — деплой модели

## Регистрация endpoint

```bash
clearml-serving --id <SERVING_TASK_ID> model add \
  --engine sklearn \
  --endpoint gbr_pred \
  --name "GradientBoostingRegressor" \
  --project "uber" \
  --preprocess preprocess.py \
  --published
```

---

# 14. Preprocess класс для serving

```python
class Preprocess:
    def preprocess(self, body, state, collect_custom_statistics_fn=None):
        return [[
            body["pickup_latitude"],
            body["pickup_longitude"],
            body["dropoff_latitude"],
            body["dropoff_longitude"],
            body["passenger_count"],
        ]]

    def postprocess(self, data, state, collect_custom_statistics_fn=None):
        return {"y": data.tolist()}
```

---

# 15. Запуск serving контейнера

```bash
docker run \
  -v ~/clearml.conf:/root/clearml.conf \
  -p 8080:8080 \
  -e CLEARML_SERVING_TASK_ID=<ID> \
  clearml-serving-inference:latest
```

Endpoint:

```
http://localhost:8080/serve/<endpoint>
```

---

# 16. Запрос к задеплоенной модели

```bash
curl -X POST http://localhost:8080/serve/gbr_pred \
  -H "Content-Type: application/json" \
  -d '{
    "pickup_latitude": 40.7,
    "pickup_longitude": -73.9,
    "dropoff_latitude": 40.8,
    "dropoff_longitude": -74.0,
    "passenger_count": 1
}'
```

---

# 17. Сравнение локальной и задеплоенной модели

```python
endpoint_pred = endpoint_inference(endpoint, X_test)
local_pred = model.predict(X_test)

np.testing.assert_almost_equal(endpoint_pred, local_pred)
```

---

# 18. ClearML Agent

Запуск:

```bash
clearml-agent daemon --queue default --docker
```

Назначение:

* выполнение экспериментов
* удалённое обучение
* serving
* interactive sessions

---

# 19. clearml-session (VSCode/Jupyter на агенте)

Запуск:

```bash
clearml-session \
  --queue default \
  --docker python:3.11-slim-bookworm \
  --packages "clearml[s3]" \
  --public-ip
```

Результат:

* удалённый VSCode
* удалённый Python
* доступ через браузер

---

# 20. Где что видно в UI

Эксперименты → Projects → Experiments
Модели → Models
Артефакты → Experiments → Artifacts
Метрики → Scalars
Serving → DevOps → Serving
Агенты → Workers & Queues

---

# 21. Типовой pipeline ClearML (MLOps)

1. Train script
2. Task.init
3. Логирование params
4. Логирование метрик
5. OutputModel
6. Publish model
7. Serving deploy
8. Validation
9. Agent execution
10. Session debug

---

# 22. Частые ошибки

## модель не появляется в registry

→ не вызван OutputModel.update_weights

## endpoint не отвечает

→ контейнер serving не запущен

## session pending

→ агент без docker

## S3 upload error

→ неверный bucket / credentials

---

# 23. Минимальный шаблон train скрипта

```python
from clearml import Task, OutputModel


task = Task.init(project_name="uber", task_name="train")
# task.execute_remotely("default")

model = train()

output_model = OutputModel(task=task, name="model")
output_model.update_weights("model.pkl")
```

---

# 24. Минимальный шаблон validation

```python
from clearml import InputModel

model = InputModel(model_id)
clf = joblib.load(model.get_local_copy())
```

---

# 25. Полезные команды CLI

```bash
clearml-agent daemon --queue default --docker
clearml-session
clearml-serving create
clearml-serving model add
```

---

# ✔️ Итог

ClearML покрывает:

* трекинг экспериментов
* реестр моделей
* деплой моделей
* удалённое обучение
* удалённую разработку

И полностью закрывает MLOps‑цикл.
