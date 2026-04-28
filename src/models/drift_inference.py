import torch
import joblib

from src.models.drift_model import ModelBuilder


class DriftInferenceModel:

    def __init__(self, model_path, pipeline_path):
        self.model_path = model_path
        self.pipeline_path = pipeline_path

        self.model = None
        self.pipeline = None
        self.params = None

    def load(self):

        checkpoint = torch.load(self.model_path, map_location="cpu")

        state_dict = checkpoint["model"]
        self.params = checkpoint["params"]

        # LOAD pipeline
        self.pipeline = joblib.load(self.pipeline_path)

        # get feature dim safely
        # we take one sample to infer shape
        dummy_df = self.pipeline.fb.word_tfidf.get_feature_names_out()  # just to ensure fitted
        input_dim = len(self.pipeline.selector.selected_idx)

        # build model exactly like training
        self.model = ModelBuilder.build(
            input_dim,
            self.params["n_layers"],
            self.params["hidden"],
            self.params["dropout"]
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_proba(self, df):

        X, _ = self.pipeline.transform(df)
        X = torch.tensor(X.toarray(), dtype=torch.float32)

        with torch.no_grad():
            probs = torch.softmax(self.model(X), dim=1)[:, 1].numpy()

        return probs