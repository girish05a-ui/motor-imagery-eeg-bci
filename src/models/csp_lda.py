"""Four-class one-versus-rest CSP with automatic-shrinkage LDA."""
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def features(cov, filters):
    return np.log(np.maximum(np.einsum("fc,ncd,fd->nf", filters, cov, filters), 1e-12))


def covariance(x):
    v = x.astype(np.float64)
    v -= v.mean(axis=2, keepdims=True)
    c = v @ v.transpose(0, 2, 1)
    return c / np.maximum(c.trace(axis1=1, axis2=2)[:, None, None], 1e-12)


def fit_csp(cov, y):
    filters = []
    for k in range(4):
        a, b = cov[y == k].mean(0), cov[y != k].mean(0)
        _, w = eigh(a, a + b + 1e-8*np.eye(a.shape[0]))
        filters.extend(w[:, [0, -1]].T)
    filters = np.asarray(filters)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features(cov, filters), y)
    return dict(filters=filters, coef=lda.coef_, intercept=lda.intercept_, classes=lda.classes_)


def classify(x, state):
    return state["classes"][(features(covariance(x), state["filters"]) @ state["coef"].T + state["intercept"]).argmax(1)]
