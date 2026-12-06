"""Download the UCI SMS Spam Collection, train three classifiers and save artifacts."""
import json
import pickle
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_PATH = DATA_DIR / "sms_spam_collection.zip"
MAX_WORDS = 20000
MAX_LEN = 100
EPOCHS = 8
BATCH_SIZE = 32
SEED = 42

def load_dataset():
    if not ZIP_PATH.exists():
        print("Downloading UCI SMS Spam Collection...")
        urlretrieve(DATA_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        member = next(n for n in archive.namelist() if n.endswith("SMSSpamCollection"))
        with archive.open(member) as stream:
            frame = pd.read_csv(stream, sep="\t", header=None, names=["label", "message"], encoding="latin-1")
    frame = frame.dropna().drop_duplicates()
    frame["label"] = frame["label"].map({"ham": 0, "spam": 1})
    return frame

def compile_model(model):
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_embedding_model(vocab_size):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(MAX_LEN,)),
        tf.keras.layers.Embedding(vocab_size, 128, mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ], name="dense_embedding")
    return compile_model(model)

def build_bilstm_model(vocab_size):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(MAX_LEN,)),
        tf.keras.layers.Embedding(vocab_size, 128, mask_zero=True),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, dropout=0.2)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ], name="bilstm")
    return compile_model(model)

def build_use_model():
    encoder = hub.KerasLayer(
        "https://tfhub.dev/google/universal-sentence-encoder/4",
        input_shape=[], dtype=tf.string, trainable=False
    )
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(), dtype=tf.string),
        encoder,
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ], name="use")
    return compile_model(model)

def evaluate(model, x_test, y_test, name):
    probs = model.predict(x_test, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist()
    }

def main():
    tf.keras.utils.set_random_seed(SEED)
    data = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data["message"].astype(str), data["label"].astype(int),
        test_size=0.2, random_state=SEED, stratify=data["label"]
    )
    tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(x_train)
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
    train_seq = tf.keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(x_train), maxlen=MAX_LEN, padding="post", truncating="post"
    )
    test_seq = tf.keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(x_test), maxlen=MAX_LEN, padding="post", truncating="post"
    )
    with open(MODEL_DIR / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    y_train_np, y_test_np = y_train.to_numpy(), y_test.to_numpy()
    metrics = {}

    for name, model, train_x, test_x in [
        ("dense_embedding", build_embedding_model(vocab_size), train_seq, test_seq),
        ("bilstm", build_bilstm_model(vocab_size), train_seq, test_seq),
        ("use", build_use_model(), x_train.to_numpy(dtype=str), x_test.to_numpy(dtype=str))
    ]:
        print(f"\nTraining {name}...")
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)]
        model.fit(train_x, y_train_np, validation_split=0.15, epochs=EPOCHS,
                  batch_size=BATCH_SIZE, callbacks=callbacks, verbose=1)
        model.save(MODEL_DIR / f"{name}.keras")
        metrics[name] = evaluate(model, test_x, y_test_np, name)
        print(name, metrics[name])

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\nTraining complete. Models and metrics saved in models/.")

if __name__ == "__main__":
    main()
