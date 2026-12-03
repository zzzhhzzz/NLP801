import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

DATA_DIR = Path(__file__).resolve().parent / "data"

TFIDF_NGRAM_RANGE = (1, 1)
TFIDF_MIN_DF = 1
CHARACTER_TFIDF_NGRAM_RANGE = (3, 5)
CHARACTER_TFIDF_MIN_DF = 2

LOGREG_C = 100.0
LOGREG_CLASS_WEIGHT = None
LOGREG_MAX_ITER = 1000
LOGREG_THRESHOLD = 0.1

SVM_C = 1.0
SVM_CLASS_WEIGHT = None
SVM_MAX_ITER = 1000
SVM_THRESHOLD = 0.0

USE_SVM = False
USE_CHARACTER_FEATURES = True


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
            analyzer="char_wb", ngram_range=CHARACTER_TFIDF_NGRAM_RANGE, min_df=CHARACTER_TFIDF_MIN_DF
        )
        vectorizer = FeatureUnion([("word", vectorizer), ("char", char_vectorizer)])

    train_features = vectorizer.fit_transform([example["text"] for example in train])
    val_features = vectorizer.transform([example["text"] for example in val])

    if USE_SVM:
        classifier = LinearSVC(
            C=SVM_C, class_weight=SVM_CLASS_WEIGHT, max_iter=SVM_MAX_ITER
        )
    else:
        classifier = LogisticRegression(
            C=LOGREG_C, class_weight=LOGREG_CLASS_WEIGHT, max_iter=LOGREG_MAX_ITER
        )
    model = OneVsRestClassifier(classifier)
    model.fit(train_features, train_labels)
    if USE_SVM:
        predicted_labels = model.decision_function(val_features) > SVM_THRESHOLD
    else:
        predicted_labels = model.predict_proba(val_features) >= LOGREG_THRESHOLD
    predictions = encoder.inverse_transform(predicted_labels)

    output_dir = DATA_DIR / "val_output"
    output_dir.mkdir(exist_ok=True)
    write_tsv(output_dir / "val_GT.tsv", val, [example["labels"] for example in val])
    write_tsv(output_dir / "val_predicts.tsv", val, predictions)


if __name__ == "__main__":
    main()
