
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class IQRCapping(BaseEstimator, TransformerMixin):

    """
    IQR-based outlier capping transformer.

    Uses the Interquartile Range method to identify
    lower and upper outlier boundaries.

    Negative lower bounds are restricted to zero.
    """

    def __init__(self, factor=1.5):

        self.factor = factor

    def fit(self, X, y=None):

        X_array = np.asarray(X, dtype=float)

        self.n_features_in_ = X_array.shape[1]

        self.q1_ = np.nanpercentile(
            X_array,
            25,
            axis=0
        )

        self.q3_ = np.nanpercentile(
            X_array,
            75,
            axis=0
        )

        self.iqr_ = self.q3_ - self.q1_

        self.lower_bound_ = np.maximum(
            self.q1_ - self.factor * self.iqr_,
            0
        )

        self.upper_bound_ = (
            self.q3_ + self.factor * self.iqr_
        )

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            [
                "lower_bound_",
                "upper_bound_",
                "iqr_"
            ]
        )

        X_array = np.asarray(
            X,
            dtype=float
        )

        if X_array.shape[1] != self.n_features_in_:

            raise ValueError(
                "Jumlah fitur tidak sesuai dengan "
                "fitur saat training."
            )

        return np.clip(
            X_array,
            self.lower_bound_,
            self.upper_bound_
        )

    def get_feature_names_out(self, input_features=None):

        if input_features is not None:
            return np.asarray(input_features, dtype=object)

        return np.asarray([
            f"x{i}" for i in range(self.n_features_in_)
        ], dtype=object)
