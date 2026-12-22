"""The core of split conformal prediction: how wide must the interval be?"""
import math


def conformal_quantile(scores, alpha):
    """Return the width that covers the next score with probability of at least 1 - alpha.

    `scores` are the sizes of past errors. The guarantee holds if the next score is
    exchangeable with them, meaning that every order of the n + 1 scores is equally likely.
    """
    ordered = sorted(scores)
    n = len(ordered)
    k = math.ceil(round((n + 1) * (1 - alpha), 9))  # round() removes floating-point noise
    if k > n:
        return math.inf  # too few past errors to give the guarantee
    return ordered[k - 1]  # k-th smallest score; Python counts from 0
