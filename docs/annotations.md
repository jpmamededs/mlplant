# Annotation reference

Annotations tell mlplant which notebook cells form which pipeline step. They never
change what the notebook does when you run it.

## Steps

| Marker | PascalCase | Generated module | Runs during | Receives / returns |
|---|---|---|---|---|
| `mlplant.config()` | `Config` | `src/config.py` | import (train + API) | constants only |
| `mlplant.load_data()` | `LoadData` | `src/data_loader.py` | training | returns the frame(s) and target |
| `mlplant.preprocessing()` | `Preprocessing` | `src/preprocessing.py` | training **and** inference | `df` → `df` |
| `mlplant.features()` | `Features` | `src/features.py` | training **and** inference | `df` → `df` |
| `mlplant.train()` | `Train` | `src/trainer.py` | training | `X_train, y_train, X_val, y_val` → fitted estimators |
| `mlplant.evaluate()` | `Evaluate` | `src/evaluate.py` | after training | `model, X_test, y_test` → metrics |
| `mlplant.artifacts()` | `Artifacts` | `src/artifacts.py` | — | helpers only (mlplant owns persistence) |
| `mlplant.predict()` | `Predict` | `src/predict.py` | inference | optional custom inference |
| `mlplant.skip()` | `Skip` | — | — | excludes the cell, ends the sticky step |

Preprocessing runs before features, both in training and in the API.

## Syntax

All of these mean the same thing:

```python
mlplant.train()                 # marker call (recommended)
mlplant.train                   # bare expression
@mlplant.train                  # decorator on def _(): or a named function
# @mlplant.train                # comment (zero runtime footprint)
# mlplant.train                 # comment without @
mlplant.Train()  /  Train()     # PascalCase
mp.train()                      # after: import mlplant as mp
fit()                           # after: from mlplant import train as fit
```

Jupyter cell tags work too: `mlplant:train`, `mlplant-train`, `mlplant:skip`.

A comment containing only a PascalCase word (`# Features`) is treated as prose,
not as an annotation: write `# @Features` if you mean the marker.

## Options

Options are keyword arguments on any marker; they are read statically at build time
and validated at notebook run time.

```python
mlplant.load_data(target="price", task="regression", exclude=["id"], features=["area", "rooms", "city"])
```

| Option | Meaning |
|---|---|
| `target` | Target column. Recommended: removes all guessing. |
| `task` | `"classification"` or `"regression"`. Default: inferred (non-numeric or ≤ 20 integral values → classification). |
| `exclude` | Raw columns removed before training (ids, leaked columns). |
| `features` | Explicit raw input columns. Disables contract probing. |

## Sticky cells and `skip`

An unannotated cell belongs to the step of the last annotated cell. Use
`mlplant.skip()` for exploration cells: the cell is excluded and following
unannotated cells are ignored until the next annotation.

```python
mlplant.load_data(target="y")
df = pd.read_csv("data/train.csv")

df = df[df.price > 0]          # still load_data (sticky)

mlplant.skip()                 # EDA from here on is ignored
df.describe()
```

## Decorators

**Anonymous wrapper**: the body runs immediately in the notebook's global
namespace (variables stay visible to later cells) and is inlined in the generated module.

```python
@mlplant.features
def _():
    df["area"] = df["width"] * df["height"]
```

Set `MLPLANT_EXECUTE_WRAPPED=0` to disable execution at notebook time.

**Named function**: kept verbatim and used as the step's entry point when it is the
canonical name (`load_data`, `preprocess`, `build_features`, `train`, `evaluate`,
`predict`) or the only public function in the step. mlplant calls it with the
arguments it declares.

```python
@mlplant.features
def add_ratios(frame):
    frame["ratio"] = frame["a"] / frame["b"]
    return frame
```

## What mlplant adapts for you

- Plotting, `print`, `display`, `df.head()` and other display-only statements are
  removed (multi-line calls included; empty blocks get `pass`).
- `%magics` and `!shell` lines are removed.
- In preprocessing/features: the notebook's frame variable (`train_df`, `data`, …) is
  renamed to `df` with the tokenizer; `for df in [train_df, test_df]:` loops are
  unwrapped; `train_test_split`, `y = …`, `X_train, …` lines are dropped; the last
  derived frame (e.g. `X = df[[...]]`) is returned.
- In train: missing estimator imports are added; `eval_set=[(X_val, y_val)]` is
  guarded; CatBoost writes its files under `artifacts/`. The variables `X_train`,
  `y_train`, `X_val`, `y_val`, `X`/`y` (= train split), `X_test`/`y_test`
  (= validation split) and `le` (label encoder) are available.

## Model selection

After the train step runs, every **fitted** estimator in its namespace is a
candidate. The served model is the first of:

1. a string variable `selected_model` / `best_model_name` naming a candidate,
2. a variable called `best_model`,
3. the only candidate,
4. the candidate with the best validation score (balanced accuracy / R²).

Without a train step, mlplant fits a baseline: median/mode imputation + one-hot
encoding + HistGradientBoosting.

## Custom predict

Usually you don't need a predict step: mlplant serves the trained model through
the same transform used in training. Add one for custom logic:

```python
@mlplant.predict
def predict(age: int, city: str = "sp", income: float | None = None):
    score = model.predict_proba(prepare_input({"age": age, "city": city, "income": income}))[0, 1]
    return {"prediction": "approve" if score > 0.7 else "review", "probabilities": {"approve": score}}
```

- A typed signature becomes the API contract (`contract_source = "predict-signature"`).
- A single `data`/`payload` parameter receives the whole record as a dict.
- `model`, `models`, `label_encoder`, `metadata` and every model name are available
  as globals; `prepare_input(record)` returns the aligned model input.
