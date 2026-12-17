"""CPU-only fitting. The subprocess needs neither torch nor the encoder."""
import io
import sys
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .core import Ranker


def fit(vectors, authors):
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    with threadpool_limits(limits=1):
        start = perf_counter()
        estimator.fit(vectors, authors)
        seconds = perf_counter() - start
    weights, bias = estimator.coef_, estimator.intercept_
    if len(estimator.classes_) == 2:
        # sklearn stores only the positive logit for binary classification.
        weights = np.vstack([np.zeros_like(weights), weights])
        bias = np.r_[0., bias]
    return Ranker(estimator.classes_, weights, bias), seconds


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        model, seconds = fit(data["vectors"], data["authors"])
    output = io.BytesIO()
    np.savez(output, names=model.names, weights=model.weights, bias=model.bias, fit_s=seconds)
    sys.stdout.buffer.write(output.getvalue())
