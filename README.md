# Two-Stage Retail Recommender System

Двухстадийная рекомендательная система для задачи **basket completion** на данных [Instacart Market Basket Analysis](https://www.kaggle.com/competitions/instacart-market-basket-analysis).

Система сначала формирует кандидатов на основе совместных покупок товаров (co-occurrence), затем переупорядочивает их с помощью модели Learning-to-Rank. Проект включает подготовку данных, обучение, оценку качества и API для инференса.

## Технологический стек

- **Python** — основной язык проекта.
- **Polars, Parquet** — обработка и хранение табличных данных.
- **NumPy, SciPy (CSR)** — вычисления и разреженная матрица совместных покупок.
- **LightGBM (LambdaRank)** — ранжирование кандидатов.
- **FastAPI, Pydantic, Uvicorn** — HTTP API.
- **Pytest, Ruff, GitHub Actions** — тестирование, проверка качества кода и CI.

## Структура проекта

```text
.
├── .github/
│   └── workflows/          # CI workflows
├── benchmarks/
│   ├── benchmark_heap.py   # Сравнение алгоритмов Top-K
│   └── evaluate.py         # Оценка рекомендательной системы
├── data/
│   └── sample/             # Небольшой пример данных
├── docs/
│   └── HLD.md              # Целевая архитектура и требования
├── src/
│   ├── api/
│   │   ├── app.py          # FastAPI application и endpoints
│   │   └── main.py         # Инициализация API и загрузка артефактов
│   ├── core/
│   │   ├── heap_selector.py
│   │   └── similarity.py   # Вспомогательные алгоритмы
│   ├── models/
│   │   ├── ranker.py       # LightGBM Ranker
│   │   └── retrieval.py    # Генерация кандидатов
│   └── pipeline/
│       ├── etl.py          # Подготовка исходных данных
│       ├── split.py        # Train/validation/test split
│       ├── matrix_builder.py
│       ├── ranker_dataset.py
│       ├── train_ranker.py
│       ├── catalog.py
│       └── recommender.py  # Объединение стадий рекомендаций
├── tests/
│   ├── unit/
│   └── integration/
├── README.md
├── requirements.txt
└── pyproject.toml
```

Полные исходные данные Instacart и генерируемые артефакты хранятся локально и не включены в репозиторий.

## Установка

```bash
git clone https://github.com/MrMarkus743/two-stage-retail-recsys.git
cd two-stage-retail-recsys

python -m venv .venv
```

Активация окружения:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Установка зависимостей:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Запуск pipeline

Разместите исходные CSV-файлы Instacart в `data/raw/`. Далее выполните этапы подготовки данных и обучения:

```bash
python -m src.pipeline.etl
python -m src.pipeline.split
python -m src.pipeline.matrix_builder
python -m src.pipeline.catalog
python -m src.pipeline.ranker_dataset
python -m src.pipeline.train_ranker
python -m benchmarks.evaluate
```

Запуск API:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Endpoints: `GET /health` и `POST /recommend`.


Сравнение реализаций Top-K:

```bash
python benchmarks/benchmark_heap.py --k 100 --repeats 7
```

## Текущее состояние проекта

Основной экспериментальный pipeline реализован и запускался на полном наборе Instacart: ETL, разбиение данных, построение CSR-матрицы, генерация обучающих примеров, обучение LambdaRank и тестовая оценка. Реализован также FastAPI-интерфейс.

В последнем зафиксированном эксперименте Candidate Recall@100 составил **0.2843**. Retrieval превзошёл popularity baseline по NDCG@5/10/20, однако обученный Ranker пока не улучшил порядок Retrieval. Это определяет основное направление дальнейшей работы — повышение полноты Retrieval и улучшение признаков ранжирования.

Проект остаётся экспериментальной реализацией, не production-ready решением. Масштабирование обработки данных, мониторинг и deployment требуют дальнейшей работы. `docs/HLD.md` сохраняет целевую архитектуру, требования и планируемые компоненты; его содержание не следует трактовать как перечень уже реализованных возможностей.
