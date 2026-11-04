"""Explicit full-vocabulary metrics, computed in fp64 from measured logits."""

import torch

from weightforge.activations.intervention_schemas import ProbabilityChange, TokenMetrics, TokenRef
from weightforge.core.errors import Invalid


def token_ref(handle, token_id):
    return TokenRef(token_id=token_id, token=handle.tokenizer.decode([token_id])[:256])


def resolve_token(handle, token_id, text, *, required=False):
    if token_id is None and text is None:
        if required:
            raise Invalid("Target token is required")
        return None
    if text is not None:
        encoded = handle.tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) != 1:
            raise Invalid("Metric token text must encode to exactly one token; use an explicit token ID otherwise")
        token_id = encoded[0]
        if token_id == handle.tokenizer.unk_token_id and text != handle.tokenizer.unk_token:
            raise Invalid("Metric text maps to an unknown token; choose an explicit token ID")
    if not 0 <= token_id < handle.config.vocab_size:
        raise Invalid("Metric token ID is outside the model vocabulary")
    return token_id


def selected_logits(logits, position):
    vector = logits[0, position].detach().double().cpu()
    if not torch.isfinite(vector).all():
        raise Invalid("Non-finite model logits cannot be evaluated")
    return vector


def token_metrics(logits, target, contrast):
    logits = logits.double()
    probabilities = logits.softmax(dim=-1)
    return TokenMetrics(
        target_logit=logits[target].item(),
        target_probability=probabilities[target].item(),
        contrast_logit=logits[contrast].item() if contrast is not None else None,
        logit_difference=(logits[target] - logits[contrast]).item() if contrast is not None else None,
    )


def compare_logits(handle, baseline, intervened, top_k):
    log_p = baseline.double().log_softmax(dim=-1)
    log_q = intervened.double().log_softmax(dim=-1)
    p, q = log_p.exp(), log_q.exp()
    kl = (p * (log_p - log_q)).sum().item()
    if kl < -1e-10:
        raise Invalid("Numerically invalid KL divergence")
    changes = []
    for index in (q - p).abs().topk(min(top_k, p.numel())).indices.tolist():
        if q[index].item() == p[index].item():
            continue
        changes.append(
            ProbabilityChange(
                token_id=index,
                token=handle.tokenizer.decode([index])[:256],
                baseline_probability=p[index].item(),
                intervened_probability=q[index].item(),
                probability_delta=(q[index] - p[index]).item(),
            )
        )
    return max(0.0, kl), changes
