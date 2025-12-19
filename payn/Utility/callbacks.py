from typing import Optional, Any
import mlflow
from payn.Logging.logging import Logger


class MLflowCatBoostCallback:
    """
    Callback for CatBoost training to log intermediate metrics to MLflow.

    This callback allows for fine-grained monitoring of the training process by
    logging the evaluation metric at the end of every iteration.

    Attributes:
        eval_metric (str): The evaluation metric to track (e.g., "Accuracy", "RMSE").
        logger (Optional[Logger]): Custom logger for error reporting.
        iteration (int): Counter for current training iteration.
    """
    def __init__(self, eval_metric, logger: Optional[Logger] = None):
        """
        Initialize the MLflow callback for CatBoost training.

        Args:
            eval_metric (str): The evaluation metric to track (e.g., "Accuracy").
            logger (Logger, optional): Custom logger for additional logging (optional).
        """
        self.eval_metric = eval_metric
        self.logger = logger
        self.iteration = 0

    def after_iteration(self, info: Any) -> bool:
        """
        Log metrics to MLflow after each training iteration.

        Args:
            info (Any): CatBoost callback info object containing metrics and status.

        Returns:
            bool: True to continue training, False to stop.

        Raises:
            Exception: Propagates any exception that occurs during logging.
        """
        try:
            # Access metrics for the evaluation metric
            # structure of info.metrics: {'validation': {'Accuracy': [0.8, 0.82, ...]}}
            validation_metrics = info.metrics["validation"].get(self.eval_metric, [])
            if validation_metrics:
                current_metric = validation_metrics[-1]
                # Log to MLflow
                mlflow.log_metric(f"intermediate_metric_{self.eval_metric}", current_metric, step=self.iteration)
                self.iteration += 1
                # print(f"Iteration {self.iteration}: Current metric = {current_metric}")

        except Exception as e:
            print(f"Error in MLflowCatBoostCallback after_iteration: {e}")
            if self.logger:
                self.logger.log_message(f"Error in MLflowCatBoostCallback: {e}")
            raise e
        return True

    def __call__(self, info: Any) -> bool:
        """
        Callable interface required by CatBoost.

        Args:
            info (Any): CatBoost callback info object.

        Returns:
            bool: True to continue training.
        """
        return self.after_iteration(info)