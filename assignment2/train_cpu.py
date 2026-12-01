import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer

DATA_DIR = Path(__file__).resolve().parent / "data"

TFIDF_NGRAM_RANGE = (1, 1)
TFIDF_MIN_DF = 1
CHARACTER_TFIDF_NGRAM_RANGE = (3, 5)
CHARACTER_TFIDF_MIN_DF = 2

LOGREG_C = 1.0
LOGREG_CLASS_WEIGHT = None
LOGREG_MAX_ITER = 100
LOGREG_THRESHOLD = 0.10

USE_CHARACTER_FEATURES = False


def write_tsv(path, examples, label_sets):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        for example, labels in zip(examples, label_sets):
            writer.writerow([example["article_id"], example["start"], example["end"], *labels])


def main(use_character_features=USE_CHARACTER_FEATURES):
    with (DATA_DIR / "prepared/train_en.jsonl").open(encoding="utf-8") as source:
        examples = [json.loads(line) for line in source]
    train = [example for example in examples if example["split"] == "train"]
    val = [example for example in examples if example["split"] == "val"]

    labels_file = DATA_DIR / "prepared/labels.txt"
    labels = labels_file.read_text(encoding="utf-8-sig").splitlines()
    encoder = MultiLabelBinarizer(classes=labels)
    train_labels = encoder.fit_transform([example["labels"] for example in train])

    vectorizer = TfidfVectorizer(ngram_range=TFIDF_NGRAM_RANGE, min_df=TFIDF_MIN_DF)
    if use_character_features:
        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", char_ngram_range=CHARACTER_TFIDF_NGRAM_RANGE, char_min_df=CHARACTER_TFIDF_MIN_DF
        )
        vectorizer = FeatureUnion([("word", vectorizer), ("char", char_vectorizer)])

    train_features = vectorizer.fit_transform([example["text"] for example in train])
    val_features = vectorizer.transform([example["text"] for example in val])

    classifier = LogisticRegression(
        C=LOGREG_C,
        class_weight=LOGREG_CLASS_WEIGHT,
        max_iter=LOGREG_MAX_ITER,
    )
    model = OneVsRestClassifier(classifier)
    model.fit(train_features, train_labels)
    predictions = encoder.inverse_transform(model.predict_proba(val_features) >= LOGREG_THRESHOLD)

    output_dir = DATA_DIR / "val_output"
    output_dir.mkdir(exist_ok=True)
    write_tsv(output_dir / "val_GT.tsv", val, [example["labels"] for example in val])
    write_tsv(output_dir / "val_predicts.tsv", val, predictions)


if __name__ == "__main__":
    main()
