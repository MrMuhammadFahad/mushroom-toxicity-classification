# Mushroom toxicity classification

Predict **edible vs poisonous** mushrooms from categorical features (UCI / OpenML mushroom dataset). The project trains and compares four scikit-learn models and reports **accuracy**, **precision**, and **recall** (positive class: **poisonous**). A LaTeX report template is included for course submissions.

## Dataset

- **Kaggle (UCI mirror):** [Mushroom Classification (UCIml)](https://www.kaggle.com/datasets/uciml/mushroom-classification)  
- **OpenML (used by the script):** [Dataset 24 – Mushroom](https://www.openml.org/d/24)

The code loads data via `sklearn.datasets.fetch_openml(data_id=24)` (same underlying table as the UCI/Kaggle file).

## Models

| Model | Implementation |
|--------|----------------|
| SVM | `LinearSVC` (linear SVM on one-hot features) |
| k-NN | `KNeighborsClassifier` (k=5, distance weighting) |
| MLP | `MLPClassifier` (hidden layers 32 → 16, ReLU, Adam) |
| RBF network | `Nystroem` (RBF feature map) + `SGDClassifier` (logistic / linear readout) |

## Requirements

- Python 3.10+ (3.11+ recommended)
- See `requirements.txt` (NumPy, pandas, scikit-learn, SciPy)

## Quick start

```bash
cd "Mushroom Toxicity Classification"
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python mushroom_classification.py
```

On the first run, scikit-learn downloads the OpenML dataset (network required).

## Output

After training, the script writes:

- `results/metrics.json` — accuracy, precision, recall per model  
- `results/classification_reports.txt` — per-class `classification_report`  
- `results/dataset_info.txt` — short dataset summary  

Metrics can vary slightly across machines or library versions; re-run the script and refresh the table in `report.tex` if you need an exact match.

## Report (LaTeX)

Compile `report.tex` with `pdflatex` (or use Overleaf). It includes sections for introduction, data, preprocessing, methods, results, discussion, and conclusion, with code snippets aligned to `mushroom_classification.py`.

## Project layout

```
mushroom_classification.py   # Main training and evaluation script
requirements.txt
report.tex                    # LaTeX report
results/                      # Generated metrics (run the script to refresh)
```

## License

The **code** in this repository is provided as-is for educational use. The **UCI mushroom dataset** remains subject to its original [UCI / source terms](https://archive.ics.uci.edu/); do not use any model for real foraging or safety decisions.
