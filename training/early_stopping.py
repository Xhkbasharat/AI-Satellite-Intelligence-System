
class EarlyStopping:
    """Stop training when validation loss fails to improve."""

    def __init__(
        self,
        patience=5,
        min_delta=0.0,
        mode="min",
    ):
        if not isinstance(patience, int) or patience < 1:
            raise ValueError("Patience must be a positive integer.")

        if min_delta < 0:
            raise ValueError("min_delta cannot be negative.")

        if mode not in {"min", "max"}:
            raise ValueError("Mode must be either 'min' or 'max'.")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, score):
        """Update stopping state using the latest validation score."""
        if not isinstance(score, (int, float)):
            raise TypeError("Score must be a number.")

        if not float("-inf") < score < float("inf"):
            raise ValueError("Score must be finite.")

        improved = (
            self.best_score is None
            or (
                score < self.best_score - self.min_delta
                if self.mode == "min"
                else score > self.best_score + self.min_delta
            )
        )

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return self.should_stop

    def reset(self):
        """Reset the early-stopping state."""
        self.best_score = None
        self.counter = 0
        self.should_stop = False
