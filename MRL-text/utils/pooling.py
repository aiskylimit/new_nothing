"""Sentence pooling shared by training and evaluation."""


def mean_pooling(hidden, attention_mask=None):
    """Average valid token states in FP32, excluding left or right padding."""
    hidden = hidden.float()
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def last_token_pooling(hidden, attention_mask=None):
    """Extract the last non-padding token state in FP32 (supports left or right padding)."""
    hidden = hidden.float()
    if attention_mask is None:
        return hidden[:, -1]
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return hidden[:, -1]
    import torch

    seq_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[batch_indices, seq_lengths]
