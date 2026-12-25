"""
Spam / phishing email detection with deep learning (Keras).

DATA    Prepared by 01_data_preparation.ipynb and read from ./processed. Run that notebook first.
        The result numbers below come from the earlier data pipeline and need a new run.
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
import json
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

PREPARED, OUT = "processed", "results"
EXTERNAL = "SpamAssasin"      # never trained on: tests the model on an unseen mail source
from preprocessing import MAX_LEN
MAX_WORDS, EMBED = 20_000, 100
BATCH, EPOCHS, SEEDS = 128, 8, [0, 1, 2]

EXPERIMENTS = {
    "Baseline (CNN)":     dict(model="cnn",  text="plain"),
    "Exp 1 (BiLSTM)":     dict(model="lstm", text="plain"),
    "Exp 2 (CNN + cues)": dict(model="cnn",  text="cues"),
}


# ---------------------------------------------------------------- 1. data
def load_data():
    """Reads what 01_data_preparation.ipynb saved. All cleaning and splitting happens there."""
    if not os.path.exists(f"{PREPARED}/sequences.npz"):
        raise SystemExit("Run 01_data_preparation.ipynb first: processed/sequences.npz is missing.")
    arrays = np.load(f"{PREPARED}/sequences.npz")
    splits = {}
    for name in ("train", "val", "test", "external"):
        d = pd.read_csv(f"{PREPARED}/{name}.csv", keep_default_na=False)
        assert (d.label.values == arrays[f"y_{name}"]).all(), f"{name}: csv and sequences differ"
        splits[name] = d
        print(f"  {name:<9}{len(d):>7,}  spam {d.label.mean():.1%}")
    return splits, arrays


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
def run_experiments(train, val, arrays):
    rows, histories, models = [], {}, {}
    for name, cfg in EXPERIMENTS.items():
        x_train, x_val = [arrays[f"X_{cfg['text']}_{split}"] for split in ("train", "val")]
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
    return pd.DataFrame(rows), histories, models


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
    splits, arrays = load_data()
    train, val, test, external = [splits[n] for n in ("train", "val", "test", "external")]

    print("\nTraining")
    results, histories, models = run_experiments(train, val, arrays)
    results.to_csv(f"{OUT}/experiments.csv", index=False)
    by_experiment = results.groupby("experiment", sort=False)
    summary = by_experiment[["accuracy", "precision", "recall", "f1", "roc_auc"]].mean()
    summary["f1_std"] = by_experiment["f1"].std()
    print("\nValidation results, mean over seeds\n", summary.round(4).to_string())

    # The final model is chosen on VALIDATION F1; only now are the held-out sets opened, once.
    best = summary.f1.idxmax()
    model, text = models[best], EXPERIMENTS[best]["text"]
    print(f"\nFinal model: {best}")
    test, external = [d.assign(prob=model.predict(arrays[f"X_{text}_{name}"], batch_size=512, verbose=0).ravel())
                      for name, d in (("test", test), ("external", external))]
    print(pd.DataFrame({"test": metrics(test.label, test.prob),
                        f"unseen source ({EXTERNAL})": metrics(external.label, external.prob)}).round(4).to_string())

    # Error analysis: where the mistakes are, and the ones the model was most sure about
    both = pd.concat([test, external], ignore_index=True)
    both["error"] = np.where((both.prob > 0.5) == both.label, "correct",
                             np.where(both.label == 1, "missed spam", "false alarm"))
    print("\nErrors by source\n", pd.crosstab(both.source, both.error).to_string())
    wrong = both[both.error != "correct"].copy()
    wrong["confidence"] = (wrong.prob - 0.5).abs() * 2
    wrong["snippet"] = wrong.text.str.split().str.join(" ").str[:300]
    wrong.sort_values("confidence", ascending=False)[["source", "error", "prob", "snippet"]].to_csv(
        f"{OUT}/misclassified.csv", index=False)

    plot_learning_curves(histories)
    plot_final(best, results, test, external)
    model.save(f"{OUT}/spam_model.keras")
    with open(f"{PREPARED}/vocab_{text}.json", encoding="utf-8") as f:
        words = list(json.load(f))
    with open(f"{OUT}/vocabulary.txt", "w", encoding="utf-8") as f:     # word order = the model's word ids
        f.write("\n".join(words))
    print(f"\nPlots, tables, mistakes and the model are in ./{OUT}")


if __name__ == "__main__":
    main()
