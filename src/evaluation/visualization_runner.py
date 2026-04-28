from src.evaluation.evaluator import Evaluator


class VisualizationRunner:

    @staticmethod
    def run(y_true, model_outputs):
        """
        model_outputs: dict {name: probs}
        """

        Evaluator.plot_all_confusion(y_true, model_outputs)
        Evaluator.plot_roc_all(y_true, model_outputs)