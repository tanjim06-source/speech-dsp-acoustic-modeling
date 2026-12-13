import numpy as np
from hmmlearn import hmm
from sklearn.mixture import GaussianMixture


def train_standalone_gmm(
    features: np.ndarray, n_components: int = 4, random_state: int = 42
) -> GaussianMixture:
    """Fits a static GMM on acoustic feature frames (ignores temporal order)."""
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        random_state=random_state,
    )
    gmm.fit(features)
    return gmm


def build_left_to_right_gmmhmm(
    n_states: int = 3,
    n_mix: int = 2,
    n_iter: int = 50,
    random_state: int = 42,
) -> hmm.GMMHMM:
    """Initializes a left-to-right Bakis topology GMM-HMM for sequential phoneme/word modeling."""
    model = hmm.GMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type="diag",
        n_iter=n_iter,
        init_params="mcw",  # Initialize means, covariances, weights automatically; keep custom startprob/transmat
        params="stmcw",
        random_state=random_state,
    )
    # Enforce starting in state 0
    startprob = np.zeros(n_states)
    startprob[0] = 1.0
    model.startprob_ = startprob

    # Enforce left-to-right transitions (stay in state i or advance to i+1)
    transmat = np.zeros((n_states, n_states))
    for i in range(n_states):
        if i < n_states - 1:
            transmat[i, i] = 0.6
            transmat[i, i + 1] = 0.4
        else:
            transmat[i, i] = 1.0
    model.transmat_ = transmat
    return model