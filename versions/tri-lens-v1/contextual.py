"""Contextual Residual and its uncentered control, one vector per head."""


def head_mix(current, contributions, layer):
    """Pair every head with its own block, including repeated block indices."""
    return 0.5 * (current.index_select(1, layer) + contributions)


def contextual_residual(current, centered, layer):
    """Decode contributions after subtracting the token-conditioned mean.

    The subtraction is upstream, in the value space of each attention head.
    See collect_olmo.feature and collect_qwen.vectors. Subtracting means
    from vectors *after* RMS normalization would define a different reader.
    """
    return head_mix(current, centered, layer)
