import os

from src.data.dataset_loader import DatasetLoader
from src.features.pipeline import DriftFeaturePipeline
from src.pipeline.drift_pipeline import DriftPipeline

import warnings

warnings.filterwarnings("ignore", message=".*penalty.*deprecated.*")
warnings.filterwarnings("ignore", message=".*n_jobs.*no effect.*")
warnings.filterwarnings("ignore", message=".*Inconsistent values.*")


def main():

    print("\n🚀 TRAINING NN MODEL\n")

    # =====================
    # DATA
    # =====================
    loader = DatasetLoader()
    train, val, _ = loader.load()

    # =====================
    # FEATURES
    # =====================
    features = DriftFeaturePipeline()
    features.fit(train, val)

    # =====================
    # MODEL
    # =====================
    pipeline = DriftPipeline(features)
    pipeline.fit(train, val)

    # =====================
    # SAVE
    # =====================
    BASE_DIR = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../")
    )

    MODELS_DIR = os.path.join(BASE_DIR, "models")
    os.makedirs(MODELS_DIR, exist_ok=True)

    features.save(os.path.join(MODELS_DIR, "drift_feature_pipeline.pkl"))
    pipeline.save(os.path.join(MODELS_DIR, "drift_model.pt"))

    print("\n✅ NN training complete and saved")


if __name__ == "__main__":
    main()