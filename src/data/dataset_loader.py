from datasets import load_dataset


class DatasetLoader:

    def __init__(self):
        self.name = "paws"
        self.config = "labeled_final"

    def _prepare(self, df):
        df = df.copy()

        # ORIGINAL definition (must match your code)
        df["drift"] = (df["label"] == 0).astype(int)

        # alias for new models
        df["target"] = df["drift"]

        return df

    def load(self):
        dataset = load_dataset(self.name, self.config)

        train = self._prepare(dataset["train"].to_pandas())
        val = self._prepare(dataset["validation"].to_pandas())
        test = self._prepare(dataset["test"].to_pandas())

        return train, val, test