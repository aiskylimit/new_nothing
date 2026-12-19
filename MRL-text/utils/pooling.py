"""Sentence pooling shared by training and evaluation."""


def mean_pooling(hidden, attention_mask=None):
    """Average valid token states in FP32, excluding left or right padding."""
    hidden = hidden.float()
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
