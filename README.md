# Ukrainian Grammatical Error Correction
Hayevska Yustyna, NLP Course

Assignment 2: Qwen3-4B with a LoRA adapter that corrects Ukrainian texts. Details are in [report.md](report.md).

## Links

- Kaggle competition: https://www.kaggle.com/competitions/ukrainian-grammatical-error-correction-b-sc-2026-2
- Base model: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Final adapter: https://huggingface.co/hayevska/hw2-ua-gec-lora_uagec_omnigec
- UA-GEC only adapter: https://huggingface.co/hayevska/hw2-ua-gec-lora_uagec
- OmniGEC data: https://huggingface.co/datasets/peterua/OmniGEC-ModelTraining

The published adapters are public.

## How to run

Hardware: one NVIDIA GPU with driver 580 or newer, 8 GB of disk space for the model. Tested on Linux, on a Kaggle T4 (15 GB) with Python 3.13.

```
git clone https://github.com/hayevska/hw2-ua-gec.git
cd hw2-ua-gec
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In two cases, install PyTorch after `activate` and before `requirements.txt`:

- Older driver: `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126`
- Windows: `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130`. Activate with `.venv\Scripts\activate`.

Save this as `example.csv`:

```
id,text
1,"Я дуже люблю читати книги які розповідають про історію."
```

The final model runs twice. The second pass corrects the output of the first:

```
python inference.py --input example.csv --output first_pass.csv
python inference.py --input first_pass.csv --output corrected.csv
```

Input: CSV with the columns `id,text` or `id,source` (as in `test.csv`) and unique ids. Output: a CSV with the columns `id,correction`.

Quick check, only the 2 shortest texts:

```
python inference.py --input example.csv --output check.csv --test-run
```

## Reproduce from scratch

### 1. Data

Put `train.csv` and `test.csv` from the competition into `data/`.

This writes the train and validation sets to `data/`. The analysis is in `01_eda.ipynb`:

```
pip install matplotlib jupyter
python prepare_data.py
```

### 2. Kaggle

Run `kaggle_run.ipynb` with GPU T4 x2, internet on, the competition data as input, and the secret `HF_TOKEN` (a Hugging Face token with write access, session 1 uses it to upload the new adapters to your account).

Run the sessions in order. Set `SESSION` in the settings cell. Use `TEST_RUN = True` for a quick check and `TEST_RUN = False` for the real run. After each real run, unpack the zip into `outputs/`.

| `SESSION` | What it does | Zip |
|---|---|---|
| 1 | baseline, training and scores of both adapters, upload to your Hugging Face account | `results_after_evaluate.zip` |
| 2 | second pass, final submission `submission/submission_pass2.csv` | `results_after_test_second_pass.zip` |
| 3 | test predictions of the UA-GEC only adapter and the base model | `results_after_predict_test.zip` |

Before session 2, copy these files, upload them as a private Kaggle dataset and add it to the notebook input:

```
mkdir -p outputs/first_pass
cp outputs/lora_uagec_omnigec/val_uagec_predictions.csv outputs/first_pass/first_pass_val_uagec_predictions.csv
cp outputs/lora_uagec_omnigec/val_omnigec_predictions.csv outputs/first_pass/first_pass_val_omnigec_predictions.csv
```

Sessions 2 and 3 use the published adapters, not the ones from your session 1.

### 3. Results

Kaggle already saves the scores. To compute them again from the unpacked files:

```
python evaluate.py --run baseline
python evaluate.py --run lora_uagec
python evaluate.py --run lora_uagec_omnigec
python evaluate.py --run second_pass --second-pass
```

The tables and plots are in `02_results.ipynb`.

## Repository layout

```
report.md          report: data, method, experiments, results
requirements.txt   library versions of the Kaggle runs
01_eda.ipynb       data analysis
02_results.ipynb   results tables and plots, built from outputs/
gec.py             shared code: prompt, model loading, generation
metric.py          official metric code from the course
prepare_data.py    builds the train and validation sets
train.py           LoRA training
inference.py       predictions: CSV with id,text -> CSV with id,correction
evaluate.py        predictions + reference file -> metrics
kaggle_run.ipynb   notebook that runs the scripts on Kaggle
data/              lists of selected rows (course data is not committed)
outputs/           one folder per run: metrics, loss log, versions, timing
```

## Attribution

- [UA-GEC](https://github.com/grammarly/ua-gec) by Syvokon et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [OmniGEC](https://huggingface.co/datasets/peterua/OmniGEC-ModelTraining) by Kovalchuk et al., MIT
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) by Qwen, Apache 2.0
