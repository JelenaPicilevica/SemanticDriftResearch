import numpy as np


class AdaptiveThresholdModel:

    def __init__(self, sample_size=2000):
        self.threshold = 0.5
        self.sample_size = sample_size

    # ---------- lightweight similarity ----------
    def _sim(self, s1, s2):
        w1 = s1.lower().split()
        w2 = s2.lower().split()

        set1 = set(w1)
        set2 = set(w2)

        inter = len(set1 & set2)
        union = len(set1 | set2)

        if union == 0:
            return 0.0

        jaccard = inter / union
        len_penalty = abs(len(w1) - len(w2)) / (len(w1) + len(w2) + 1e-8)

        return jaccard * (1 - len_penalty)

    # ---------- fit threshold ----------
    def fit(self, df):

        if len(df) > self.sample_size:
            df = df.sample(self.sample_size, random_state=42)

        sims = []
        y = df["target"].values

        for i in range(len(df)):
            s1 = df["sentence1"].iloc[i]
            s2 = df["sentence2"].iloc[i]
            sims.append(self._sim(s1, s2))

        sims = np.array(sims)

        # normalize similarity
        sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)

        # convert → drift probability
        probs = 1 - sims

        # ---------- threshold search (Youden’s J) ----------
        best_t = 0.5
        best_score = -1.0

        for t in np.linspace(0.1, 0.9, 17):

            preds = (probs > t).astype(int)

            tp = ((preds == 1) & (y == 1)).sum()
            fp = ((preds == 1) & (y == 0)).sum()
            tn = ((preds == 0) & (y == 0)).sum()
            fn = ((preds == 0) & (y == 1)).sum()

            tpr = tp / (tp + fn + 1e-8)  # recall
            fpr = fp / (fp + tn + 1e-8)

            score = tpr - fpr  # Youden’s J

            if score > best_score:
                best_score = score
                best_t = t

        self.threshold = best_t
        print(f"[Adaptive] Best threshold (Youden J): {self.threshold:.3f}")

    # ---------- inference ----------
    def predict_proba(self, df):

        sims = []

        for i in range(len(df)):
            s1 = df["sentence1"].iloc[i]
            s2 = df["sentence2"].iloc[i]
            sims.append(self._sim(s1, s2))

        sims = np.array(sims)

        sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)

        probs = 1 - sims

        return probs
