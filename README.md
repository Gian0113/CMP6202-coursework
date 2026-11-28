# CMP6202 – Predicting Used Car Prices (Craigslist)

Supervised **regression** project: predict the listed price of a used car from its attributes.

## Dataset
- Source: Kaggle, "Used Cars Dataset" by Austin Reese – https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data
- Licence: **CC0: Public Domain**
- The full file (`vehicles.csv`, ~1.4 GB) is **not** stored in this repo. Download it from the link above and place it at `data/raw/vehicles.csv`.
- `src/make_sample.py` creates the reproducible 5,000-row working sample used in the report (`data/processed/vehicles_sample.csv`, committed to the repo).

## How to run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/make_sample.py        # needs data/raw/vehicles.csv
jupyter notebook notebooks/
```
Run the notebooks in order: `01_eda.ipynb`, then `02_modelling.ipynb`.

## Repository structure
```
data/raw/          full Kaggle download (git-ignored)
data/processed/    reproducible sample + any cleaned versions
notebooks/         EDA and modelling notebooks
src/               reusable scripts (sampling, helpers)
figures/           charts exported for the report
report/            coursework report files
practice/          weekly lab notebooks (not part of the assessed pipeline)
```

## Reproducibility
All random operations use `RANDOM_STATE = 42`.

