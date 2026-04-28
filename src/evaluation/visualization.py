import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc


class Visualizer:

    # =====================
    # CONFUSION MATRICES
    # =====================
    @staticmethod
    def plot_confusion_grid(y_true, model_outputs, thresholds):

        n = len(model_outputs)
        cols = 3
        rows = int(np.ceil(n / cols))

        plt.figure(figsize=(15, 8))

        for i, (name, probs) in enumerate(model_outputs.items()):
            t = thresholds.get(name, 0.5)
            preds = (probs > t).astype(int)

            cm = confusion_matrix(y_true, preds)
            cm_norm = cm / cm.sum(axis=1, keepdims=True)

            plt.subplot(rows, cols, i + 1)
            plt.imshow(cm_norm, cmap="Blues")

            for x in range(2):
                for y in range(2):
                    plt.text(y, x, f"{cm_norm[x, y]:.2f}",
                             ha="center", va="center")

            plt.title(name)
            plt.xticks([0, 1], ["Paraphrase", "Drift"])
            plt.yticks([0, 1], ["Paraphrase", "Drift"])

        plt.tight_layout()
        plt.show()

    # =====================
    # ROC CURVES
    # =====================
    @staticmethod
    def plot_roc_curves(y_true, model_outputs):

        plt.figure(figsize=(8, 6))

        for name, probs in model_outputs.items():
            fpr, tpr, _ = roc_curve(y_true, probs)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve Comparison")
        plt.legend()
        plt.grid()
        plt.show()

    # =====================
    # METRICS TABLE
    # =====================
    @staticmethod
    def plot_metrics_table(results_dict):

        cols = ["acc", "precision", "recall", "f1", "auc"]

        data = []
        row_labels = []

        for name, metrics in results_dict.items():
            row_labels.append(name)
            data.append([metrics[c] for c in cols])

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis("off")

        table = ax.table(
            cellText=np.round(data, 3),
            rowLabels=row_labels,
            colLabels=cols,
            loc="center"
        )

        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)

        plt.title("Model Performance Comparison")
        plt.show()

    # =====================
    # FIXED THRESHOLD COMPARISON
    # =====================
    @staticmethod
    def plot_fixed_thresholds_comparison(results_dict):

        thresholds = []
        f1_scores = []

        for name, metrics in results_dict.items():
            if "Fixed" in name:
                t = float(name.split("-")[1])
                thresholds.append(t)
                f1_scores.append(metrics["f1"])

        thresholds = np.array(thresholds)
        f1_scores = np.array(f1_scores)

        idx = np.argsort(thresholds)
        thresholds = thresholds[idx]
        f1_scores = f1_scores[idx]

        plt.figure(figsize=(6, 4))
        plt.plot(thresholds, f1_scores, marker="o")

        for x, y in zip(thresholds, f1_scores):
            plt.text(x, y, f"{y:.3f}", ha="left", va="bottom")

        plt.xlabel("Threshold")
        plt.ylabel("F1 Score")
        plt.title("Fixed Threshold Comparison")
        plt.grid()
        plt.show()

    # =====================
    # ADAPTIVE THRESHOLD CURVE
    # =====================
    @staticmethod
    def plot_adaptive_threshold_curve(y_true, probs):

        thresholds = np.linspace(0.1, 0.9, 50)
        f1_scores = []

        for t in thresholds:
            preds = (probs > t).astype(int)

            tp = ((preds == 1) & (y_true == 1)).sum()
            fp = ((preds == 1) & (y_true == 0)).sum()
            fn = ((preds == 0) & (y_true == 1)).sum()

            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)

            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            f1_scores.append(f1)

        f1_scores = np.array(f1_scores)

        best_idx = np.argmax(f1_scores)
        best_t = thresholds[best_idx]

        plt.figure(figsize=(6, 4))
        plt.plot(thresholds, f1_scores)

        plt.axvline(
            best_t,
            color="red",
            linestyle="--",
            label=f"Best={best_t:.3f}"
        )

        plt.xlabel("Threshold")
        plt.ylabel("F1 Score")
        plt.title("Adaptive Threshold Selection")
        plt.legend()
        plt.grid()
        plt.show()

    # =====================
    # DATASET DISTRIBUTION (COUNT)
    # =====================
    @staticmethod
    def plot_dataset_distribution(df):

        counts = df["target"].value_counts().sort_index()

        labels = ["Paraphrase", "Drift"]
        values = counts.values

        plt.figure(figsize=(5, 4))
        bars = plt.bar(labels, values)

        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                str(val),
                ha="center",
                va="bottom"
            )

        plt.title("Dataset Distribution")
        plt.ylabel("Number of samples")
        plt.show()

    # =====================
    # DATASET DISTRIBUTION (%)
    # =====================
    @staticmethod
    def plot_dataset_distribution_percent(df):

        counts = df["target"].value_counts(normalize=True).sort_index()

        labels = ["Paraphrase", "Drift"]
        values = counts.values

        plt.figure(figsize=(5, 4))
        bars = plt.bar(labels, values)

        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.2f}",
                ha="center",
                va="bottom"
            )

        plt.title("Dataset Distribution (%)")
        plt.ylabel("Proportion")
        plt.show()

    # =====================
    # PREDICTION DISTRIBUTION
    # =====================
    @staticmethod
    def plot_prediction_distribution(probs, y_true):

        plt.figure(figsize=(6, 4))

        plt.hist(probs[y_true == 0], bins=30, alpha=0.5, label="Paraphrase")
        plt.hist(probs[y_true == 1], bins=30, alpha=0.5, label="Drift")

        plt.xlabel("Predicted Probability")
        plt.ylabel("Count")
        plt.title("Prediction Distribution")
        plt.legend()
        plt.show()
