# Assignment 2

We implement a CPU baseline for Subtask 1 (English).

## Environment

- Python 3.12
- scikit-learn 1.9.1

Run all commands from the repository root.

## Prepare the data

Download and extract the dataset into `assignment2/data/`.

```bash
python3 assignment2/prepare_data.py
cp assignment2/data/1_initial-training-data/subtask1/SEMEVAL23_FRAMING_INITIAL_TRAIN-A/labels.txt assignment2/data/prepared/labels.txt
```

The script writes one record per paragraph to `assignment2/data/prepared/train_en.jsonl`. Each record includes the article ID, start and end offsets, text, labels, and split. We sort the article IDs, shuffles them with seed `42`, and uses 10% of the articles for validation. All paragraphs from the same article stay in the same split.

## Training & Prediction

```bash
python assignment2/train_cpu.py
```

## Evaluation

```bash
python assignment2/subtask1/scorer-subtask-1.py \
  -p assignment2/data/val_output/val_predicts.tsv \
  -g assignment2/data/val_output/val_GT.tsv \
  -f assignment2/data/prepared/labels.txt
```
