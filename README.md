# NN Category Classifier

A hierarchical neural network (sparse count/TF-IDF input → EmbeddingBag → dense layers → one head per
level) that predicts the four-level product category (`Level 1 ID` … `Level 4 ID`) from item
descriptions. It replaces `NN-Category-Classifier`, and mirrors the NB repo (`New NB Repo`): the same
folders, notebooks, cleaning, folds, output format and checkpointing, so the two models' predictions can
be combined by the ensemble. Word2Vec, the other network types, the sklearn models, temperature
calibration, thresholds and review flags are gone.

Modules marked identical in `nnclassifier/__init__.py` (cleaning, data, folds, predict, evaluation,
tracking, paths, vectorizers) are copies of the NB repo's; keep them in sync when changing either repo.

## Workflow

| notebook | purpose | writes |
|---|---|---|
| `notebooks/01_pull_and_clean_data.ipynb` | pull (SQL or file) → blacklist → clean, verbosely | `data/<ts>/` |
| `notebooks/02_evaluation.ipynb` | cross-validation, or a grid search of cross-validations, with checkpoints | `outputs/evaluation_<ts>/` |
| `notebooks/03_train_to_deploy.ipynb` | train on the labelled data (minus a validation slice for early stopping) and save the model | `models/model_<ts>/` |
| `notebooks/04_batch_predict.ipynb` | predict uncategorized items with a saved model | `outputs/predictions_<ts>/` |

Every notebook starts with a settings cell. All hyperparameters are written out in the notebook, so
none are hidden as defaults. Each notebook has `USE_MLFLOW = True/False` at the top.

Notebooks 02 and 03 can either use a folder written by notebook 01 (`PREPARED_DATA = "<ts>"` or
`"latest"`) or pull and clean the data themselves in one quiet cell. That cell reports only the row
counts and the token/bigram counts.

### Running on Databricks

1. Clone the repo as a Git folder. The notebooks find the package themselves (no `pip install` needed).
2. SQL queries live in `data/queries/*.sql`. `SQL_QUERY = "labeled_items"` runs
   `data/queries/labeled_items.sql` through `spark.sql`.
3. NLTK and its `words` corpus, and PyTorch, are installed on first use by `nnclassifier/bootstrap.py`
   (Databricks ML runtimes already include PyTorch; for the CPU-only wheel elsewhere, set the environment
   variable `NNCLASSIFIER_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu` first).
   `DEVICE = "auto"` uses a GPU when the cluster has one.
   If `import torch` fails with `cannot import name 'deprecated' from 'typing_extensions'`, the runtime's
   `typing_extensions` is too old for current PyTorch and was already loaded. The package tries to fix this
   itself; if it can't, run this in a cell at the top of the notebook, then run all cells again:

   ```
   %pip install "torch>=2.0" "typing_extensions>=4.10"
   dbutils.library.restartPython()
   ```
4. Run the tests once per cluster/runtime: `%pip install pytest` then `!python -m pytest -q ../tests`.

## Folder structure

```
cleaning/
  cleaning_method_20261015/   one folder per named cleaning method:
    method.yaml               settings (list files, step parameters)
    clean_steps.py            step functions      } byte-for-byte copies of cleaning_repo
    term_lists.py             list readers        }
    cleaning_lists/           units, colors, color abbreviations, sizes, good tokens
data/
  queries/               labeled_items.sql, unlabeled_items.sql
  blacklists/            one-column lists of items to exclude
  <ts>/                  output of notebook 01
models/model_<ts>/       trained models (see below)
nnclassifier/            the Python package used by the notebooks
notebooks/               01-04
outputs/
  evaluation_<ts>/       notebook 02 checkpoints, results, exported OOF predictions, plots
  predictions_<ts>/      notebook 04 predictions + metadata
tests/                   pytest: path scoring, training/resume/save-load (needs torch), cleaning parity, folds
```

Package modules: `paths`, `bootstrap`, `config` (hyperparameters, grid, CV settings), `cleaning`, `data`,
`vectorizers`, `hierarchy` (path index and scoring), `network` (the EmbeddingBag network), `training`
(training loop), `checkpoint` (crash-safe, size-split storage), `model` (NNClassifier), `folds`, `predict`,
`crossval` (CV and grid search), `evaluation` (buckets, plots), `artifacts` (model save/load), `tracking`
(MLflow). The tracking module isn't named `mlflow.py`
because that name would shadow the real `mlflow` package.

## Cleaning

There is one cleaning method, `cleaning_method_20261015`, selected with
`CLEANING_METHOD = "cleaning_method_20261015"`. It is the 13-step procedure from `cleaning_repo`
(`01_clean_data.ipynb`):

1. uppercase
2. new cleaned field
3. repair words split at the field boundary
4. remove record markers
5. remove the first word unless it is an English word or good token (with safeguards)
6. colors → `<COLOR>`
7. standardize units
8. glue units to numbers
9. sizes → `<SIZE>`, then drop stray digits
10. remove punctuation
11. remove rare words
12. collapse repeated placeholders
13. tidy spaces

The code and term lists are unchanged copies. The parameters from that notebook's settings cell live in
`method.yaml`. `tests/test_cleaning.py` checks the output against the original code on a sample of
`sample_spend_data.txt`.

To create another method, copy the folder under a new name, then edit `method.yaml`, the lists or the
code.

**Step 11 vocabulary.** Words kept by step 11 are learned from the training data when notebooks 01-03
clean it. They are then frozen into the cleaner, so notebook 04 applies the training vocabulary
(cleaning_repo's `BUILD_VOCABULARY = False` path). Steps 3 and 5 count words in whatever data is being
cleaned, exactly as in cleaning_repo.

Optional extras, set in the notebook:

- `APPEND_FIELDS = {"Global Vendno": "VEND", "Prodline": "PLINE"}` appends `VEND_<value>` tokens to the
  cleaned description. A field can also be split into several granularities:
  `{"UNSPSC": {"prefix": "UNSPSC", "levels": [2, 4, 6, 8]}}` turns `46181504` into
  `UNSPSC2_46 UNSPSC4_4618 UNSPSC6_461815 UNSPSC8_46181504`. With `APPEND_NULLS_AS_NONE = True`, nulls
  become `VEND_None`; with `False` the marker is skipped for that row.
- `BLACKLIST_FILE` / `BLACKLIST_COL`: items removed before anything else happens. The file's first column
  holds the identifiers (a header line is expected); `BLACKLIST_COL` (default `ID`) is the data column they
  are matched against.

The cleaner (`cleaner.pkl`) is saved with every dataset and every model. It holds the method's code,
lists and settings, the English word list, the learned vocabulary and the append fields. A readable copy
of the method folder and `vocabulary.txt` are saved alongside it. The step code runs from that frozen
copy, so editing `cleaning/` later never changes how an existing model cleans.

**Tokenizing.** Cleaned text is whitespace-separated words such as `<SIZE>IN` and `<COLOR>`. The
`token_pattern` hyperparameter controls how the vectorizer splits it:

- `"whitespace"` (default) keeps each cleaned word as one token.
- `"sklearn"` uses scikit-learn's default, which splits `<SIZE>IN` into `size` + `in` (and `in` is then
  removed as a stop word).

## Model

```
CSR row (feature indices, counts or TF-IDF weights)
  -> EmbeddingBag(mode="sum", per_sample_weights=values) + bias      (= x @ W + b at the non-zeros)
  -> BatchNorm -> ReLU -> Dropout -> [Linear -> BatchNorm -> ReLU -> Dropout] ...
  -> one Linear head per level (classes = path prefixes, as in the NB repo)
```

- **Inputs.** The vectorizer settings are the NB repo's, plus `token_pattern`. The EmbeddingBag takes the
  sparse rows directly, so there is no separate vectorization notebook and nothing is densified.
- **Training.** Cross-entropy summed over the heads (`label_smoothing`, optional `level_loss_weights`).
  The EmbeddingBag table gets sparse gradients and SparseAdam (`sparse_grad = True`); the rest uses AdamW
  (`weight_decay` on the Linear weights only, not on biases, BatchNorm or the EmbeddingBag table). The learning rate is cut by `scheduler_factor` when validation loss stalls for
  `scheduler_patience` epochs. Early stopping watches `early_stopping_metric` (deepest-level validation
  accuracy, or validation loss) with `patience`, and restores the best epoch's weights.
- **Validation slice.** `validation_size` of the training rows, chosen by a hash of the ID (so the
  choice survives a restart and duplicates stay together), are held out for early stopping, both inside
  each cross-validation fold and in notebook 03.
- **Rare paths.** `rare_path_threshold` drops training rows whose path is rarer than the threshold, exactly
  as in the NB repo (applied to the training rows only).

`prediction_mode` controls how the heads are combined. It is applied after training, so it costs nothing
to search over. Only category paths seen in training can be predicted.

| mode | path score (from each head's softmax) | sums to 1? |
|---|---|---|
| `independent` | product of the four heads' probabilities | no (raw product) |
| `conditional` | each head renormalised among the siblings under the path's parent, then multiplied (chain rule) | yes |
| `flattened` | the level-4 head alone; levels 1-3 follow from the only valid path | yes |

Output per level `d` (identical definitions to the NB repo):

- **`Ld Confidence`**: the summed score of all valid paths sharing the predicted path's first `d`
  levels. These are raw softmax scores; nothing is calibrated.
- **`Ld Margin`**: the confidence minus the best competing prefix at that depth. It can be negative.

## Output format (ensemble input)

Out-of-fold predictions (`outputs/evaluation_<ts>/best/oof_predictions.csv`) and batch predictions
(`outputs/predictions_<ts>/predictions_<ts>.csv`) share one comma-separated layout:

```
ID, Vallen ID, [fold], [Actual Level 1-4 ID],
Predicted Level 1-4 ID, [Predicted Level 1-4 Name],
L1-L4 Confidence, L1-L4 Margin, n_tokens, n_known, oov_rate, FullDesc, CleanDesc
```

The OOF file has a JSON sidecar (`oof_predictions.json`) with `n_folds`, `fold_seed`, `fold_key_col` and
`fold_method`. These are the names the Ensemble repo already reads. Folds use the same ID-hash method as
before (`sha1(f"{seed}|{ID}") % n_folds`, defaults 5 folds, seed 0, key `ID`), so they line up with the
NB model's folds. The sidecar says `"model": "neural_network"`.

## Evaluation, checkpoints and resuming

- `GRID_SEARCH = False`: every hyperparameter must be a scalar or a one-element list, and one
  cross-validation is run.
- `GRID_SEARCH = True`: lists are expanded into every combination. Combinations that would give
  identical models are dropped (e.g. `norm` with a count vectorizer).
- `CV_TYPE = "oof"` (default, k-fold out-of-fold) or `"repeated_holdout"`.
- `SAMPLE_FRAC = 0.2` (optional) evaluates on about 20% of items, chosen by a hash of `FOLD_KEY_COL`, so
  the NB and NN repos sample the same items. Use it to explore a grid quickly, then confirm on all rows.

Folds are assigned on the full dataset, so every candidate is evaluated on the same rows. The
rare-path threshold is applied to each fold's **training** part only, as it is in deployment. Every
held-out row is therefore predicted: the OOF file covers all rows, and paths unseen in training count
as errors.

Each (candidate, fold) prediction file is written to disk as soon as it is done, and the fold being
trained is checkpointed after every epoch (`CHECKPOINT_EVERY_MINUTES` to save less often). The dataset
itself is also copied into the evaluation folder. If the session dies, set
`RESUME_FROM = "evaluation_<ts>"` and re-run: finished work is skipped, the interrupted fold resumes from
its last saved epoch (batch order and random state are restored, so the result matches an uninterrupted
run), and nothing is re-pulled. `TIME_BUDGET_HOURS` makes a run stop by itself after the epoch in
progress. `ev.status()` shows each (candidate, fold) as done, in progress or not started. New grid
values added to the notebook are appended to the run.

**Cost.** Candidates that differ only in `prediction_mode` share one trained network per fold. Every
other hyperparameter value multiplies the number of networks to train (a fold took hours on CPU in the
old repo), so explore grids on `SAMPLE_FRAC` first. The results table shows the median best epoch and
total training minutes per candidate.

Checkpoint and weight files are split into parts under 400 MB, because the Databricks workspace mount
rejects larger files.

Bucket tables, the accuracy-and-item-count plots (with a dashed green line at the coverage where
cumulative accuracy reaches `TARGET_ACCURACY`, default 95%) and violin plots (spread across folds) are all
computed from the saved predictions. `BUCKET_WIDTH` can therefore be changed and the cells re-run
without re-fitting.

## Saved model folder

`vectorizer.pkl`, `network.json` + `network.partNNN` (weights and layer sizes), `path_index.pkl`,
`cleaner.pkl`, `cleaning_method_20261015/` (copy), `vocabulary.txt`, `hierarchy_lookup.csv`,
`hyperparameters.json`, `cleaning.json`, `training_data.json` (source, query, blacklist, row counts),
`history.csv` + `training_history.png` (loss and validation accuracy per epoch) and `manifest.json`
(fingerprint, sizes, library versions). Notebook 03 reloads the saved model and checks that it predicts
identically. While training, notebook 03 checkpoints to `models/_training_checkpoint/`: re-run with the
same settings to resume, or set `RESTART_TRAINING = True`.

## MLflow

With `USE_MLFLOW = True` the notebooks log the following:

| notebook | logs |
|---|---|
| 01 | source, cleaning method, row/n-gram counts, metadata, vocabulary |
| 02 | CV settings; one nested run per candidate (parameters, mean accuracy by level, per-fold accuracy as steps); results table; plots |
| 03 | hyperparameters, data summary, per-epoch loss and validation accuracy, the whole model folder |
| 04 | model used, row counts, and accuracy when the data has labels |

`MLFLOW_EXPERIMENT = None` uses each notebook's own experiment. Set a workspace path to collect all
runs in one place.

## What was removed from the old repo

Word2Vec and the token-index network, the dense-input and attention networks, the sklearn models,
temperature/isotonic calibration, thresholds and cascades, `Needs Review` / `Review Reason`, top-k
alternatives, the ambiguity and lookup tools, the vectorization notebook, the exploration notebooks, the
old cleaning recipe (replaced by `cleaning_method_20261015`) and token pruning (`min_token_count`; step 11
of the cleaning method and `min_df` cover it). `min_class_count` is replaced by `rare_path_threshold`
(the same thing, since Level 4 IDs are unique to one path). The old `BLACKLIST_SCOPE = "train"` option was
dropped: blacklisted items are removed entirely, as in the NB repo.
