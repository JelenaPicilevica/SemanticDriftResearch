import numpy as np


class FixedThresholdModel:

    def __init__(self, threshold=0.7):
        self.threshold = threshold

    def fit(self, df):
        pass  # no training

    def _sim(self, s1, s2):
        w1 = s1.lower().split()
        w2 = s2.lower().split()

        set1 = set(w1)
        set2 = set(w2)

        inter = len(set1 & set2)
        union = len(set1 | set2)

        if union == 0:
            return 0.0

        # overlap + length penalty → spreads values better
        jaccard = inter / union
        len_penalty = abs(len(w1) - len(w2)) / (len(w1) + len(w2) + 1e-8)

        return jaccard * (1 - len_penalty)

    def predict_proba(self, df):
        sims = []

        for i in range(len(df)):
            s1 = df["sentence1"].iloc[i]
            s2 = df["sentence2"].iloc[i]

            sims.append(self._sim(s1, s2))

        sims = np.array(sims)

        # normalize
        sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)

        # convert similarity → drift probability
        drift_probs = 1 - sims

        return drift_probs