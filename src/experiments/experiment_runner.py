import os

from src.data.dataset_loader import DatasetLoader
from src.models.fixed_threshold import FixedThresholdModel
from src.models.adaptive_threshold import AdaptiveThresholdModel
from src.models.router import DriftRouter
from src.models.transformer_fallback import TransformerFallback
from src.evaluation.evaluator import Evaluator
from src.evaluation.visualization import Visualizer

from src.features.pipeline import DriftFeaturePipeline
from src.pipeline.drift_pipeline import DriftPipeline


class ExperimentRunner:

    def __init__(self):
        self.models_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../models")
        )

    def run(self):

        print("\nRUNNING EXPERIMENT (FINAL PIPELINE)\n")

        # =====================
        # LOAD DATA
        # =====================
        loader = DatasetLoader()
        train, val, test = loader.load()

        y_true = test["target"].values

        # =====================
        # DATASET DISTRIBUTION
        # =====================
        print("\nDATASET DISTRIBUTION\n")
        Visualizer.plot_dataset_distribution(train)
        Visualizer.plot_dataset_distribution_percent(train)

        # =====================
        # STORAGE
        # =====================
        model_outputs = {}
        thresholds = {}
        results = {}

        # =====================
        # FIXED BASELINES
        # =====================
        print("\n🔸 Fixed Thresholds")

        for t in [0.7, 0.8, 0.9]:
            model = FixedThresholdModel(threshold=t)
            model.fit(train)

            probs = model.predict_proba(test)

            name = f"Fixed-{t}"
            model_outputs[name] = probs
            thresholds[name] = t

            results[name] = Evaluator.evaluate(
                name, y_true, probs, threshold=t
            )

        # =====================
        # ADAPTIVE BASELINE
        # =====================
        print("\n🔸 Adaptive Threshold")

        adaptive = AdaptiveThresholdModel()
        adaptive.fit(train)

        probs = adaptive.predict_proba(test)

        model_outputs["Adaptive"] = probs
        thresholds["Adaptive"] = adaptive.threshold

        results["Adaptive"] = Evaluator.evaluate(
            "Adaptive",
            y_true,
            probs,
            threshold=adaptive.threshold
        )

        # =====================
        # NN (TRAIN + CALIBRATION)
        # =====================
        print("\n🔸 NN (Training + Calibration)")

        features = DriftFeaturePipeline()
        features.fit(train, val)

        nn_pipeline = DriftPipeline(features)
        nn_pipeline.fit(train, val)

        nn_probs = nn_pipeline.predict_proba(test)

        # 🔥 IMPORTANT: fixed threshold like old project
        t_nn = 0.5

        model_outputs["NN"] = nn_probs
        thresholds["NN"] = t_nn

        results["NN"] = Evaluator.evaluate(
            "NN",
            y_true,
            nn_probs,
            threshold=t_nn
        )

        # =====================
        # TRANSFORMER
        # =====================
        print("\n🔸 Transformer")

        transformer = TransformerFallback()
        tr_probs = transformer.predict_proba(test)

        t_tr = 0.5  # keep consistent

        model_outputs["Transformer"] = tr_probs
        thresholds["Transformer"] = t_tr

        results["Transformer"] = Evaluator.evaluate(
            "Transformer",
            y_true,
            tr_probs,
            threshold=t_tr
        )

        # =====================
        # HYBRID
        # =====================
        print("\n🔸 Hybrid")

        router = DriftRouter(transformer)
        hybrid_probs = router.route(nn_probs, test)

        t_h = 0.5

        model_outputs["Hybrid"] = hybrid_probs
        thresholds["Hybrid"] = t_h

        results["Hybrid"] = Evaluator.evaluate(
            "Hybrid",
            y_true,
            hybrid_probs,
            threshold=t_h
        )

        # =====================
        # VISUALIZATION
        # =====================
        print("\n📊 GENERATING VISUALIZATIONS\n")

        Visualizer.plot_confusion_grid(y_true, model_outputs, thresholds)
        Visualizer.plot_roc_curves(y_true, model_outputs)
        Visualizer.plot_metrics_table(results)

        # threshold analysis
        Visualizer.plot_fixed_thresholds_comparison(results)

        Visualizer.plot_adaptive_threshold_curve(
            y_true,
            model_outputs["Adaptive"]
        )

        # distribution insight
        Visualizer.plot_prediction_distribution(nn_probs, y_true)

        print("\n✅ EXPERIMENT COMPLETE\n")
