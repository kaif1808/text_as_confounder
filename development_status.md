# Development Status

## 2026-05-01

- Set up project-local virtual environment at `.venv`.
- Installed sentiment analysis and econometrics tooling, including `transformers`, `huggingface_hub`, `datasets`, `torch`, `statsmodels`, `linearmodels`, and `statspai`.
- Added `requirements.txt` for reproducible installs.
- Added `.gitignore` entries for `.venv`, Python caches, and macOS metadata files.
- Updated `README.md` with setup, activation, installation, and import verification commands.
- Added `scripts/run_finance_sentiment.py` to score the `text` column from `CBS_dataset_v1.0.csv` with `bardsai/finance-sentiment-es-base`.
- Added `tests/test_run_finance_sentiment.py` and ran unit tests (`python -m unittest tests/test_run_finance_sentiment.py`).
- Verified script execution on a 2-row smoke test run with successful model loading and output generation.
- Added batch progress tracking to `scripts/run_finance_sentiment.py` using `tqdm` and a `--no-progress` option.
- Re-ran unit tests and a 2-row smoke test to verify progress output and inference flow.
- Added automatic local `.env` loading in `scripts/run_finance_sentiment.py` and wired `HF_TOKEN` into model/tokenizer loading.
- Added `.env` to `.gitignore`, created local `.env` placeholder, and added `python-dotenv` to `requirements.txt`.
- Re-ran unit tests and a 1-row smoke test to validate `.env` integration does not break inference.
- Added device selection support in `scripts/run_finance_sentiment.py` via `--device {auto,mps,cuda,cpu}`.
- Set `auto` behavior to prefer Apple Silicon `mps`, then `cuda`, then `cpu`, and print selected device at runtime.
- Verified on local smoke test that device resolves to `mps`.
- Updated `scripts/run_finance_sentiment.py` to default to `ProsusAI/finbert` and added `--model-name` override support.
- Added multi-segment sentiment scoring with `--segments-per-doc` so long documents are scored across multiple sections and averaged.
- Expanded unit tests with coverage for text segmentation behavior.
- Integrated `brjoey/CBSI-CentralBank-BERT` as the new default model in `scripts/run_finance_sentiment.py`.
- Added explicit CBSI label normalization to map output IDs to `neutral`, `dovish`, and `hawkish`.
- Expanded unit tests with coverage for label normalization logic.
- Added `scripts/run_finance_sentiment_colab.ipynb`, a Colab-ready notebook version of the sentiment pipeline.
- Included configurable CSV path variables plus an alternative `load_dataset_from_colab_upload()` helper for interactive uploads.
