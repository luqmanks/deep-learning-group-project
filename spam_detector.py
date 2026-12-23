"""
Spam / phishing email detection with deep learning (Keras).

DATA    kaggle.com/datasets/naserabdullahalam/phishing-email-dataset
        Unzip the six source CSVs into ./data. The merged phishing_email.csv is not used,
        because the split and the error analysis below need to know each email's source.
RUN     pip install tensorflow pandas scikit-learn matplotlib
        python spam_detector.py            -> tables in the terminal, files in ./results
        About 30 minutes on a 2-core CPU. Set SEEDS = [0] for a quick run.

EXPERIMENTS (each changes ONE thing; data split, vocabulary size, loss, optimiser, batch
size, early stopping and random seeds are identical)
        Baseline      TextCNN,  letters only
        Experiment 1  BiLSTM,   letters only         -> effect of ARCHITECTURE
        Experiment 2  TextCNN,  letters + cue tokens -> effect of PREPROCESSING

WHY THESE CHOICES
Model      Spam gives itself away through short phrases ("verify your account"). A TextCNN's
           filters are exactly 3-5 word phrase detectors, so it is a natural baseline. The
           BiLSTM reads the whole email in order, testing whether long context adds anything.
           Both have a similar parameter count, so size does not explain a difference.
Loss       Binary cross-entropy: two classes, probability output. Classes are near balanced
           (about 50/50), so no class weights are needed.
Optimiser  Adam, lr 1e-3: per-parameter step sizes suit embeddings, where rare words get few
           updates.
Training   Batch 128. Dropout 0.5 and early stopping on validation loss (best weights are
           restored) because these models start overfitting after about two epochs.
Metric     F1 selects the model. Precision matters too: a false positive hides a real email.

RESULTS OF OUR RUN (validation F1, mean +/- std over 3 seeds)
        Baseline 0.9895 +/- 0.0004 | Exp 1 0.9890 +/- 0.0005 | Exp 2 0.9878 +/- 0.0009
        Exp 1 ties with the baseline (the gap is about one std): long context adds little.
        Exp 2 is slightly worse, probably because cue tokens use up places in the
        200-word window (not tested separately).
        Final model = baseline CNN: best validation F1, and simpler than the BiLSTM.
        Test F1 0.986, but 0.773 on SpamAssassin, a source it never saw: 17.5% of legit emails
        there are flagged. The test score alone overstates real-world performance.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

DATA, OUT = "data", "results"
SOURCES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]
EXTERNAL = "SpamAssasin"      # never trained on: tests the model on an unseen mail source
MAX_WORDS, MAX_LEN, EMBED = 20_000, 200, 100
BATCH, EPOCHS, SEEDS = 128, 8, [0, 1, 2]

EXPERIMENTS = {
    "Baseline (CNN)":     dict(model="cnn",  text="plain"),
    "Exp 1 (BiLSTM)":     dict(model="lstm", text="plain"),
    "Exp 2 (CNN + cues)": dict(model="cnn",  text="cues"),
}


# ---------------------------------------------------------------- 1. data
def clean(raw, cues=False):
    """Lowercase, keep letters only, keep the first MAX_LEN words. With cues=True, first turn links, email addresses,
    money signs, numbers and '!' into word tokens so that information is not thrown away."""
    s = raw.str.lower()
    if cues:
        for pattern, token in [(r"https?\s*:\s*/\s*/\s*\S*", " tokurl "), (r"[^\s@]{1,64}@\S+", " tokemail "),
                               (r"[$£€]", " tokmoney "), (r"\d+", " toknum "), (r"!", " tokexclaim ")]:
            s = s.str.replace(pattern, token, regex=True)
    return s.str.replace(r"[^a-z]+", " ", regex=True).str.split().str[:MAX_LEN].str.join(" ")


def load_data():
    df = pd.concat([pd.read_csv(f"{DATA}/{s}.csv", usecols=["subject", "body", "label"]).assign(source=s)
                    for s in SOURCES], ignore_index=True)
    raw = df.subject.fillna("") + " " + df.body.fillna("")
    df["plain"], df["cues"] = clean(raw), clean(raw, cues=True)
    df["raw"] = raw

    # Remove emails that are identical once cleaned. The model would see them as the same
    # input, so leaving them in would leak training emails into the test set.
    n, df = len(df), df[(df.plain != "") & ~df.plain.duplicated()]
    print(f"{n:,} emails, {len(df):,} after removing duplicates")

    external = df[df.source == EXTERNAL]
    df = df[df.source != EXTERNAL]
    # 70 / 15 / 15 split, with the same mix of source and label in every part
    train, rest = train_test_split(df, test_size=0.30, random_state=42, stratify=df.source + df.label.astype(str))
    val, test = train_test_split(rest, test_size=0.50, random_state=42, stratify=rest.source + rest.label.astype(str))
    for name, d in [("train", train), ("val", val), ("test", test), ("external", external)]:
        print(f"  {name:<9}{len(d):>7,}  spam {d.label.mean():.1%}")
    return train, val, test, external


# ---------------------------------------------------------------- 2. model
def build(kind):
    words = layers.Input((MAX_LEN,))
    # mask_zero makes the LSTM skip padding. Keras warns that the mask stops there; that is fine.
    x = layers.Embedding(MAX_WORDS, EMBED, mask_zero=(kind == "lstm"))(words)
    if kind == "cnn":     # 3-, 4- and 5-word phrase detectors; keep each one's strongest match
        x = layers.concatenate([layers.GlobalMaxPooling1D()(layers.Conv1D(64, k, activation="relu")(x))
                                for k in (3, 4, 5)])
    else:                 # read the email in both directions; keep the final summary
        x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.5)(x)
    model = keras.Model(words, layers.Dense(1, activation="sigmoid")(x))
    model.compile(keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def metrics(y, p):
    hat = p > 0.5
    return dict(accuracy=accuracy_score(y, hat), precision=precision_score(y, hat),
                recall=recall_score(y, hat), f1=f1_score(y, hat), roc_auc=roc_auc_score(y, p))


# ---------------------------------------------------------------- 3. experiments
def encode(vectorizers, d, text):
    """Emails -> rows of MAX_LEN word ids."""
    return np.asarray(vectorizers[text](tf.constant(d[text].tolist())))


def run_experiments(train, val):
    rows, histories, models, vectorizers = [], {}, {}, {}
    for text in ("plain", "cues"):          # the vocabulary comes from training emails only
        vectorizers[text] = layers.TextVectorization(MAX_WORDS, standardize=None, output_sequence_length=MAX_LEN)
        vectorizers[text].adapt(tf.constant(train[text].tolist()))

    for name, cfg in EXPERIMENTS.items():
        x_train, x_val = [encode(vectorizers, d, cfg["text"]) for d in (train, val)]
        for seed in SEEDS:                  # repeat, so luck is not mistaken for improvement
            keras.utils.set_random_seed(seed)
            model = build(cfg["model"])
            stop = keras.callbacks.EarlyStopping("val_loss", patience=2, restore_best_weights=True)
            h = model.fit(x_train, train.label.values, validation_data=(x_val, val.label.values),
                          batch_size=BATCH, epochs=EPOCHS, callbacks=[stop], verbose=0)
            m = metrics(val.label, model.predict(x_val, batch_size=512, verbose=0).ravel())
            rows.append(dict(experiment=name, seed=seed, best_epoch=int(np.argmin(h.history["val_loss"])) + 1,
                             params=model.count_params(), **m))
            print(f"  {name:<20} seed {seed}  val F1 {m['f1']:.4f}", flush=True)
            if seed == SEEDS[0]:
                histories[name], models[name] = h.history, model
    return pd.DataFrame(rows), histories, models, vectorizers


# ---------------------------------------------------------------- 4. plots
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.size": 10,
                     "axes.titlesize": 11, "axes.titlelocation": "left"})


def plot_learning_curves(histories):
    fig, axes = plt.subplots(1, len(histories), figsize=(12, 3.6), sharey=True, layout="constrained")
    for ax, (name, h) in zip(axes, histories.items()):
        epochs, best = range(1, len(h["loss"]) + 1), int(np.argmin(h["val_loss"]))
        ax.plot(epochs, h["loss"], color=BLUE, lw=2, marker="o", label="Training")
        ax.plot(epochs, h["val_loss"], color=ORANGE, lw=2, marker="o", label="Validation")
        ax.axvline(best + 1, color=INK, lw=1, ls=":", label="Epoch kept")
        ax.set(title=name, xlabel="Epoch", xticks=list(epochs))
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(frameon=False)
    fig.savefig(f"{OUT}/learning_curves.png", dpi=160)


def plot_final(name, results, test, external):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    order = list(EXPERIMENTS)[::-1]
    for i, e in enumerate(order):
        f1 = results[results.experiment == e].f1
        axes[0].scatter(f1, [i] * len(f1), s=60, color=BLUE, alpha=0.6)
        axes[0].text(f1.mean(), i + 0.18, f"mean {f1.mean():.4f}", ha="center", color=INK)
    axes[0].set(title="Validation F1 (one dot per seed)", yticks=range(len(order)), yticklabels=order,
                ylim=(-0.5, len(order) - 0.3), xlabel="F1")
    axes[0].grid(axis="x", color=GRID)
    for ax, d, title in [(axes[1], test, f"Test set, {name}"),
                         (axes[2], external, f"Unseen source ({EXTERNAL}), same model")]:
        cm = confusion_matrix(d.label, d.prob > 0.5)
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (r, c), n in np.ndenumerate(cm):
            ax.text(c, r, f"{n:,}\n{share[r, c]:.1%}", ha="center", va="center",
                    color="white" if share[r, c] > 0.5 else "black")
        ax.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=["Legit", "Spam"],
               yticklabels=["Legit", "Spam"], xlabel="Predicted", ylabel="Actual")
    fig.savefig(f"{OUT}/final_evaluation.png", dpi=160)


# ---------------------------------------------------------------- 5. run everything
def main():
    os.makedirs(OUT, exist_ok=True)
    train, val, test, external = load_data()

    print("\nTraining")
    results, histories, models, vectorizers = run_experiments(train, val)
    results.to_csv(f"{OUT}/experiments.csv", index=False)
    by_experiment = results.groupby("experiment", sort=False)
    summary = by_experiment[["accuracy", "precision", "recall", "f1", "roc_auc"]].mean()
    summary["f1_std"] = by_experiment["f1"].std()
    print("\nValidation results, mean over seeds\n", summary.round(4).to_string())

    # The final model is chosen on VALIDATION F1; only now are the held-out sets opened, once.
    best = summary.f1.idxmax()
    model, text = models[best], EXPERIMENTS[best]["text"]
    print(f"\nFinal model: {best}")
    test, external = [d.assign(prob=model.predict(encode(vectorizers, d, text), batch_size=512, verbose=0).ravel())
                      for d in (test, external)]
    print(pd.DataFrame({"test": metrics(test.label, test.prob),
                        f"unseen source ({EXTERNAL})": metrics(external.label, external.prob)}).round(4).to_string())

    # Error analysis: where the mistakes are, and the ones the model was most sure about
    both = pd.concat([test, external])
    both["error"] = np.where((both.prob > 0.5) == both.label, "correct",
                             np.where(both.label == 1, "missed spam", "false alarm"))
    print("\nErrors by source\n", pd.crosstab(both.source, both.error).to_string())
    wrong = both[both.error != "correct"].copy()
    wrong["confidence"] = (wrong.prob - 0.5).abs() * 2
    wrong["snippet"] = wrong.raw.str.split().str.join(" ").str[:300]
    wrong.sort_values("confidence", ascending=False)[["source", "error", "prob", "snippet"]].to_csv(
        f"{OUT}/misclassified.csv", index=False)

    plot_learning_curves(histories)
    plot_final(best, results, test, external)
    model.save(f"{OUT}/spam_model.keras")
    with open(f"{OUT}/vocabulary.txt", "w", encoding="utf-8") as f:     # word order = the model's word ids
        f.write("\n".join(vectorizers[text].get_vocabulary()))
    print(f"\nPlots, tables, mistakes and the model are in ./{OUT}")


if __name__ == "__main__":
    main()
