import csv
import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_FILES = (
    DATA_DIR / "1_initial-training-data/subtask1/SEMEVAL23_FRAMING_INITIAL_TRAIN-B/EN/subtask-1-annotations-with-paragraphs.txt",
    DATA_DIR / "2_training-second-batch-oct-revised/EN/subtask-1-annotations-with-paragraphs.txt",
)


def main():
    examples = []
    for path in TRAIN_FILES:
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in rows:
                if not row:
                    continue
                labels = map(str.strip, row[3:-1])
                examples.append({
                    "article_id": row[0],
                    "start": int(row[1]),
                    "end": int(row[2]),
                    "text": row[-1],
                    "labels": [label for label in labels if label and label != "-"],
                })

    article_ids = sorted({example["article_id"] for example in examples})
    random.Random(42).shuffle(article_ids)
    validation_ids = set(article_ids[:len(article_ids) // 10])

    output = DATA_DIR / "prepared/train_en.jsonl"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        for example in examples:
            example["split"] = "val" if example["article_id"] in validation_ids else "train"
            target.write(json.dumps(example, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
