"""Batched beam search."""
from __future__ import annotations

import torch
from torch import Tensor

from .model import Transformer, make_source_mask


@torch.inference_mode()
def beam_search(model: Transformer, source: Tensor, pad_id: int, sos_id: int, eos_id: int, beams: int = 5,
                max_length: int = 160, alpha: float = 0.7) -> list[list[int]]:
    """Translate a padded batch (B, S). Returns the token ids of the best hypothesis of each sentence, without <sos>/<eos>.

    A finished beam keeps its score and only emits padding. Hypotheses are compared by log-probability / length**alpha.
    """
    model.eval()
    batch, device = source.size(0), source.device
    source_mask = make_source_mask(source, pad_id)
    cache = model.start_cache(model.encode(source, source_mask).repeat_interleave(beams, dim=0))
    source_mask = source_mask.repeat_interleave(beams, dim=0)

    tokens = torch.full((batch * beams, 1), sos_id, device=device)
    scores = torch.full((batch, beams), float("-inf"), device=device)
    scores[:, 0] = 0.0  # all beams start equal: expand only the first, or every beam would hold the same sentence
    finished = torch.zeros(batch * beams, dtype=torch.bool, device=device)
    lengths = torch.zeros(batch * beams, device=device)
    first_beam = torch.arange(batch, device=device).unsqueeze(1) * beams

    for position in range(max_length - 1):
        # No target mask: only finished beams contain padding, and their predictions are overwritten below.
        log_probs = model.decode_step(tokens[:, -1], position, cache, source_mask).log_softmax(dim=-1)
        log_probs[finished] = float("-inf")
        log_probs[finished, pad_id] = 0.0
        vocab = log_probs.size(-1)
        scores, choice = (scores.view(-1, 1) + log_probs).view(batch, -1).topk(beams, dim=-1)
        parent = (first_beam + choice // vocab).view(-1)
        token = (choice % vocab).view(-1)

        tokens = torch.cat([tokens[parent], token.unsqueeze(1)], dim=1)
        for layer_cache in cache:  # the surviving beams may descend from other beams ("cross" is the same for all of them)
            layer_cache["self"] = tuple(past[parent] for past in layer_cache["self"])
        lengths = lengths[parent] + (~finished[parent]).float()
        finished = finished[parent] | (token == eos_id)
        if finished.all():
            break

    best = (scores / lengths.view(batch, beams).clamp(min=1) ** alpha).argmax(dim=-1)
    rows = tokens[(first_beam.squeeze(1) + best)].tolist()
    return [[t for t in row[1:] if t not in (pad_id, eos_id)] for row in rows]
