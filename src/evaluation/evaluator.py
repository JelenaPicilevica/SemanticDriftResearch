from sklearn.metrics import roc_auc_score


class Evaluator:

    @staticmethod
    def evaluate(name, y_true, probs, threshold=0.5):

        # predictions
        preds = (probs > threshold).astype(int)

        # ---------- basic ----------
        acc = (preds == y_true).mean()

        # ---------- confusion ----------
        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        tn = ((preds == 0) & (y_true == 0)).sum()
        fn = ((preds == 0) & (y_true == 1)).sum()

        # ---------- precision / recall ----------
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)

        # ---------- F1 ----------
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # ---------- ROC-AUC ----------
        try:
            auc = roc_auc_score(y_true, probs)
        except:
            auc = 0.5

        # ---------- diagnostic ----------
        pos_rate = preds.mean()

        # ---------- print ----------
        print(
            f"{name:<12} | "
            f"ACC={acc:.3f} | "
            f"F1={f1:.3f} | "
            f"AUC={auc:.3f} | "
            f"P={precision:.3f} | "
            f"R={recall:.3f} | "
            f"PosRate={pos_rate:.3f}"
        )

        return {
            "acc": acc,
            "f1": f1,
            "auc": auc,
            "precision": precision,
            "recall": recall,
            "pos_rate": pos_rate,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn
        }