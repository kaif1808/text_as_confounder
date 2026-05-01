# text_as_confounder

## Python Environment Setup

Create and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies for sentiment analysis and econometrics:

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Quick sanity check:

```bash
python -c "import transformers, huggingface_hub, torch, pandas, statsmodels, linearmodels, statspai; print('ready')"
```

## Sentiment Script

Run sentiment inference on `CBS_dataset_v1.0.csv` using `brjoey/CBSI-CentralBank-BERT`:

```bash
source .venv/bin/activate
python scripts/run_finance_sentiment.py --input CBS_dataset_v1.0.csv --output CBS_dataset_v1.0_with_sentiment.csv --text-col text
```

The script auto-loads a local `.env` file and reads `HF_TOKEN` if present.
By default it uses `--device auto` (prefers `mps` on Apple Silicon, then `cuda`, then `cpu`).
It also uses `--segments-per-doc 3` by default, averaging sentiment across multiple sections of each document instead of only the opening text.
For the CBSI model, outputs are normalized to central-bank labels: `neutral`, `dovish`, `hawkish`.