# Spam Email Detection with Deep Learning

Classifies emails as **spam (1)** or **legit (0)**. One script trains a baseline CNN, runs two controlled experiments, picks the final model and evaluates it on held-out data.

## 1. Setup (Windows PowerShell)

You need **64-bit Python 3.12 or newer**. The full run was done on 3.13.

Get the project (the dataset is included in `data/`):

```powershell
git clone https://github.com/luqmanks/deep-learning-group-project
cd deep-learning-group-project
```

| File or folder | What it is |
|---|---|
| `01_data_preparation.ipynb` | Data preparation, preprocessing and EDA |
| `preprocessing.py` | Cleaning functions, written by the notebook |
| `spam_detector.py` | Training and evaluation |
| `data/` | The six source CSV files |
| `processed/` | Cleaned splits, encoded arrays, vocabularies and charts |

Create a virtual environment and install the libraries:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Run

`processed/` is already included, so you can train straight away:

```powershell
python spam_detector.py
```

To rebuild the data (only needed if you change the cleaning), open `01_data_preparation.ipynb` in VS Code with the `.venv` kernel, or run `jupyter notebook`, then choose Run All.

The full run (3 models x 3 seeds) takes about 30 minutes on a 2-core CPU. No GPU is needed.

**Quick run:** set `SEEDS = [0]` near the top of the script. This takes about a third of the time. The CNN and BiLSTM are almost tied, so a one-seed run can pick the BiLSTM as the final model. Use the full run for reported results.

## 3. Output

Tables are printed in the terminal. These files are saved in `results`:

| File | What it shows |
|---|---|
| `learning_curves.png` | Training and validation loss per epoch |
| `final_evaluation.png` | Experiment comparison and confusion matrices |
| `experiments.csv` | Validation scores for every model and seed |
| `misclassified.csv` | Every wrong prediction, most confident first |
| `spam_model.keras`, `vocabulary.txt` | The trained model and its word list |

## 4. Dataset

[Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) (Kaggle): 82,486 emails, 42,891 spam and 39,595 legit.

Reference (IEEE):

> A. Al-Subaiey, M. Al-Thani, N. A. Alam, K. F. Antora, A. Khandakar, and S. A. U. Zaman, "Novel interpretable and robust web-based AI platform for phishing email detection," arXiv:2405.11619, 2024. [Online]. Available: https://arxiv.org/abs/2405.11619

The notebook uses the six source files: `CEAS_08`, `Enron`, `Ling`, `Nazario`, `Nigerian_Fraud` and `SpamAssasin`. It does not use the merged `phishing_email.csv`, because that file does not say which source each email came from. The split and the error analysis need this.

| Part | Emails | Used for |
|---|---|---|
| Train | 47,197 | Learning and building the vocabulary |
| Validation | 10,101 | Early stopping and choosing the model |
| Test | 10,066 | Final evaluation only |
| Unseen source (SpamAssasin) | 4,780 | Final evaluation on a source not used in training |

Cleaning decodes leftover email encodings, removes attachment data, and masks links, email addresses and long numbers. Emails with fewer than 3 words, conflicting labels or the same first 200 words are removed (82,486 rows down to 72,877). Near copies (TF-IDF cosine similarity of 0.9 or more) are kept in the same part, SpamAssasin emails that nearly copy another source are dropped, and validation or test rows whose model input already appears earlier are removed. The baseline reads words only. Experiment 2 also keeps cue tokens (links, addresses, numbers, money signs and "!").

## 5. Experiments

> The numbers in sections 5 to 7 come from the earlier data pipeline. Rerun `spam_detector.py` and update them before using them.

Each experiment changes one thing. Everything else stays the same.

| | Change | Validation F1 (mean ± std, 3 seeds) |
|---|---|---|
| **Baseline** | CNN, letters only | **0.9895 ± 0.0004** |
| Experiment 1 | Architecture: BiLSTM | 0.9890 ± 0.0005 |
| Experiment 2 | Preprocessing: keep links, numbers, money signs and "!" as tokens | 0.9878 ± 0.0009 |

The final model is the baseline CNN. It has the best validation F1 and is simpler than the BiLSTM.

## 6. Final results

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Test set | 0.986 | 0.986 | 0.987 | 0.986 | 0.999 |
| Unseen source | 0.857 | 0.652 | 0.949 | 0.773 | 0.965 |

## 7. Limitations

- The model is weaker on new email sources. It wrongly flags 17.5% of legit emails from the unseen source, compared with 1.5% on the test set.
- Only the first 200 words of each email are read. Sender, attachments and link addresses are not analysed.
- It cannot read encoded (base64) emails.
- Results may differ slightly between computers, even with the same seeds.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope Process Bypass`, then activate again |
| `No matching distribution found for numpy` | Your Python is older than 3.12. Install a newer version and recreate `.venv` |
| `FileNotFoundError: data/CEAS_08.csv` | You are running from another folder. Run commands from the project folder |
| Warnings about oneDNN or "does not support masking" | Safe to ignore |
