<img width="1200" height="480" alt="mlplant-bg" src="https://github.com/user-attachments/assets/0a0877e1-f6a9-4d98-858f-371a32cb2c2d" />

<hr>
mlplant turns an annotated Jupyter notebook into a deploy-ready FastAPI project: inference API,
training pipeline, learned request schema, tests, Docker image, CI and a web UI.
<hr>

## Installation

```bash
pip install mlplant-cli                # CLI
pip install "mlplant-cli[runtime]"     # + FastAPI/pandas/scikit-learn to train and serve in the same env
```

## 60-second tour

```bash
mlplant init demo.ipynb                          # annotated example notebook (Iris, no download)
mlplant build demo.ipynb -o api --ui --docker    # generate + train
mlplant serve api                                # http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"sepal length (cm)": 5.1, "sepal width (cm)": 3.5, "petal length (cm)": 1.4, "petal width (cm)": 0.2}'
# {"prediction":"setosa","probabilities":{"setosa":1.0,"versicolor":0.0,"virginica":0.0},"model":"forest",...}
```

## 1. Annotate your notebook

Mark the cells; the notebook keeps running exactly as before.

```python
import mlplant

mlplant.config()
RANDOM_STATE = 42

mlplant.load_data(target="price", exclude=["id"])    # options tell mlplant what it can't guess
df = pd.read_csv("data/houses.csv")

mlplant.skip()                                       # exploration: ignored by the build
df.describe()

# @mlplant.preprocessing                             # comment form, zero runtime footprint
df["area"] = df["area"].fillna(100)

@mlplant.features                                    # decorator: body still runs in the notebook
def _():
    df["area_per_room"] = df["area"] / df["rooms"]

mlplant.features()
df = pd.get_dummies(df, columns=["city"])            # missing categories are aligned at inference

mlplant.train()                                      # X_train/y_train/X_val/y_val are provided by mlplant;
model = RandomForestRegressor(random_state=RANDOM_STATE).fit(X_train, y_train)   # split in a skip() cell for notebook use
```

Every form works: `mlplant.step()`, `mlplant.step`, `@mlplant.step`, `# @mlplant.step`,
PascalCase (`mlplant.LoadData()`), aliases (`import mlplant as mp`), and cell tags (`mlplant:train`).

| Step | Generated | Purpose |
|---|---|---|
| `config` | `src/config.py` | constants and hyperparameters |
| `load_data` | `src/data_loader.py` | load the training data (options: `target`, `task`, `exclude`, `features`) |
| `preprocessing` | `src/preprocessing.py` | cleaning; runs in training **and** in the API |
| `features` | `src/features.py` | feature engineering; runs in training **and** in the API |
| `train` | `src/trainer.py` | fit one or more estimators (optional: a baseline is trained otherwise) |
| `evaluate` | `src/evaluate.py` | extra metrics on the validation split |
| `predict` | `src/predict.py` | optional custom inference; a typed signature becomes the API contract |
| `skip` | — | exclude a cell and end the sticky step |

Full reference: [docs/annotations.md](docs/annotations.md).

### Several notebooks?

One notebook per stage works too. Point mlplant at the folder (or list the files):

```bash
mlplant build notebooks/ -o api      # 01_load_data.ipynb, 02_eda.ipynb, 03_features.ipynb, 04_train.ipynb, utils.py
```

- Files are read in order (natural sort, or the order you give).
- Unannotated notebooks take their step from their name (`03_feature_engineering` → features), and EDA notebooks are ignored.
- Files passed between notebooks (`to_csv` / `read_csv`) become in-memory data flow, so the API never reads training files.
- Helper modules such as `utils.py` are copied into the project.

See [docs/multi-notebook.md](docs/multi-notebook.md). Try it: `mlplant init demo/ --multi`.

## 2. Build

```bash
mlplant build notebook.ipynb [OPTIONS]

  -o, --output PATH        destination (default ./output)
  --title TEXT             API title          --api-version TEXT   API version
  --port INT / --workers INT
  --docker                 Dockerfile (+ UI build stage), .dockerignore, docker-compose.yml
  --ui                     React UI (served by the API at "/" once built)
  --ci github|gitlab       CI pipeline running the generated tests + container smoke test
  --cloud azure|gcp|aws    deploy/ scripts for Azure ML, Vertex AI or SageMaker (repeatable)
  --mlflow                 track runs (falls back to local SQLite when the server is down)
  --train / --no-train     run train_pipeline.py after generating (default: train)
  --mode flex|strict       strict fails on any warning
  --smoke-test             compile + import the generated app
  -y, --yes                never prompt (CI)
```

What happens during training:

1. `load_data` runs with the notebook folder as working directory, so relative paths work.
2. The target and task are resolved (option > `target_col`/`TARGET` > common names).
3. Preprocessing and features run through **one shared function** also used by the API, so there is no train/serve skew.
4. Data is split (stratified), your estimators are trained, and the best one is selected.
5. mlplant **probes** which raw columns actually change the model input: those, and only those, become the request schema, with real types, examples, ranges and category choices.
6. Models, metadata, metrics and the schema are written to `artifacts/`; ML packages are pinned in `requirements.txt`.

## 3. The generated API

| Endpoint | |
|---|---|
| `GET /health` | liveness |
| `GET /ready` | readiness (503 until the model is loaded) |
| `GET /info` | model card: task, target, classes, metrics, input contract |
| `POST /predict` | one record, with class probabilities |
| `POST /predict/batch` | `{"records": [...]}` |
| `POST /reload` | reload artifacts after retraining |
| `GET /ping`, `POST /invocations` | managed-endpoint conventions (SageMaker, Vertex AI, Azure ML) |
| `GET /docs`, `/redoc` | interactive docs |

Production defaults: env-driven settings, optional `X-API-Key` auth, CORS, GZip,
request IDs and timing headers, 422/503/500 error mapping, a non-root Docker image
with a health check, and a pytest suite. See [docs/deployment.md](docs/deployment.md).

```text
api/
├── main.py  train_pipeline.py  requirements.txt  requirements-dev.txt  README.md  .env.example
├── src/      config, data_loader, preprocessing, features, trainer, evaluate,
│             pipeline, predict, schemas, settings, artifacts, mlplant_runtime
├── artifacts/models/*.joblib  metadata.json  input_schema.json
├── tests/test_api.py
├── Dockerfile  .dockerignore  docker-compose.yml        (--docker)
├── .github/workflows/mlplant-ci.yaml                     (--ci github)
└── ui/                                                   (--ui)
```

## 4. Deploy to the cloud

```bash
mlplant build notebook.ipynb -o api --cloud azure --cloud gcp --cloud aws
python api/deploy/azure/deploy_azure.py plan     # offline check, then: all
```

Each target uses the cloud's official SDK (`azure-ai-ml`, `google-cloud-aiplatform`, `boto3`). It registers a
**versioned model** with a model card (metrics, fingerprint, git commit, package versions) in the cloud's
registry, pushes the generated image and deploys it to the managed endpoint: an Azure ML managed online
endpoint, a Vertex AI endpoint, or a SageMaker endpoint with an approval gate. MLflow or experiment tracking
points at the workspace, SageMaker managed MLflow or Vertex Experiments. The same container runs on all three.
See [docs/cloud-deployment.md](docs/cloud-deployment.md).

## 5. Web UI

`--ui` generates a React 19 + Vite app styled with **Sprout**, mlplant's design system
built exclusively on Radix assets: Radix Primitives, Radix Icons and Radix Colors (jade/sage),
with Bricolage Grotesque, Geist and Geist Mono as fonts. The form is built from `GET /info`:
number fields with training ranges, selects for categories, switches for booleans, and a
pre-filled real example. The result shows probability meters, the response or a cURL
snippet with copy, a model card, light/dark themes and API-key support.
It works down to 375 px. See [docs/design-system.md](docs/design-system.md).

```bash
cd api/ui && npm install && npm run dev     # development (proxies the API)
npm run build                               # production: served by the API at "/"
```

## Other commands

```bash
mlplant inspect notebook.ipynb     # steps, cells, style, options and build-time contract (also folders / many files)
mlplant doctor notebook.ipynb      # preflight checks (--json, --strict, --export-fixes, --apply)
mlplant serve ./api --reload       # run a generated project
mlplant init demo.ipynb            # example notebook (--multi: a folder of stage notebooks)
```

`doctor` flags missing steps, undeclared targets, notebook magics, absolute paths,
config cells with I/O, stateful transforms that would behave differently on single
records, and imports that need manual dependency mapping.

## Configuration file

`mlplant.yaml` next to the notebook provides defaults for `build`:

```yaml
output: ./api
title: Churn API
notebooks: [notebooks/]                # used when `mlplant build` gets no sources
port: 8080
docker: true
ui: true
ci: github
plugins: [my_company.mlplant_plugin]   # pre_build / post_step / post_build hooks
cloud: [azure]                         # + azure:/gcp:/aws: settings, see docs/cloud-deployment.md
```

## Development

```bash
pip install -e ".[dev]"
pytest -q                     # unit + end-to-end (build → train → HTTP)
```

This project follows Spec-Driven Development with GitHub spec-kit: see
[docs/sdd.md](docs/sdd.md), the [constitution](.specify/memory/constitution.md)
and [`specs/`](specs/). Architecture: [docs/architecture.md](docs/architecture.md).
Changes: [CHANGELOG.md](CHANGELOG.md).
