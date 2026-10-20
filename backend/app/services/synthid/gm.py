"""HMAC-SM3 tournament extension, separate from the upstream SynthID profile."""

import struct

import torch
from transformers import LogitsProcessor

from app.core.gm import hmac_sm3, sm3

PROFILE = "tournament-hmac-sm3-h4-m30-v1"
DOMAIN = b"CryptoTrio/tournament-hmac-sm3-h4-m30-v1\x00"
LAYERS = 30
CONTEXT = 4


def g_bits(key, context, token):
    if len(context) != CONTEXT or any(type(x) is not int or not 0 <= x < 2**32 for x in [*context, token]):
        raise ValueError("Expected four context IDs and one unsigned token ID")
    digest = hmac_sm3(key, DOMAIN + struct.pack(">5I", *context, token))
    # Distinct PRF output bits supply the 30 pseudorandom binary layer scores.
    return [(digest[i // 8] >> (7 - i % 8)) & 1 for i in range(LAYERS)]


def watermark_key_id(key):
    return sm3(b"CryptoTrio/watermark-key-id/v1\x00" + key)[:24]


def tournament_probabilities(probabilities, g):
    """Exact two-competitor tournament marginal, one layer at a time."""
    result = probabilities
    for layer in range(g.shape[-1]):
        bits = g[:, layer]
        # Roundoff can make the nominally normalized mass slightly exceed one,
        # producing negative probabilities in deep, low-entropy tournaments.
        mass = (result * bits).sum().clamp(0, 1)
        result = result * (1 + bits - mass)
        result = result / result.sum()
    return result


class GMProcessor(LogitsProcessor):
    """Apply temperature/top-k/top-p before optional SM3 tournament sampling.

    Pass neutral temperature/top-k/top-p values to Transformers to prevent a
    second filter after reweighting. Each generate call needs a new processor.
    """

    bit_function = staticmethod(g_bits)
    reweight = staticmethod(tournament_probabilities)

    def __init__(self, key, prompt_length, enabled=True, temperature=0.8, top_k=40, top_p=0.95):
        if len(key) != 32 or prompt_length < 1 or temperature <= 0 or not 1 <= top_k <= 256 or not 0 < top_p <= 1:
            raise ValueError("Invalid tournament sampling parameters")
        self._key = key
        self.prompt_length = prompt_length
        self.enabled = enabled
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.seen = set()
        self.marked_steps = 0
        self.repeated_steps = 0

    def __call__(self, input_ids, scores):
        if scores.shape[0] != 1:
            raise ValueError("The initial GM profile supports batch size 1")
        values, candidates = torch.topk(scores[0].float(), min(self.top_k, scores.shape[-1]))
        probabilities = (values / self.temperature).softmax(-1)
        remove = probabilities.cumsum(-1) - probabilities >= self.top_p
        probabilities = probabilities.masked_fill(remove, 0)
        probabilities = probabilities / probabilities.sum()
        response_length = input_ids.shape[1] - self.prompt_length
        if self.enabled and response_length >= CONTEXT:
            context = tuple(input_ids[0, -CONTEXT:].tolist())
            if context not in self.seen:
                bits = [self.bit_function(self._key, context, token) for token in candidates.tolist()]
                g = torch.tensor(bits, dtype=torch.float32, device=scores.device)
                probabilities = self.reweight(probabilities, g)
                self.marked_steps += 1
            else:
                self.repeated_steps += 1
            self.seen.add(context)
        result = torch.full_like(scores, -float("inf"), dtype=torch.float32)
        result[0, candidates] = probabilities.log()
        return result


class GMDetector:
    """Mean-g evidence from response tokens alone; no calibrated decision yet."""

    bit_function = staticmethod(g_bits)
    layers = LAYERS
    profile = PROFILE

    def __init__(self, key, min_tokens=32):
        if len(key) != 32 or min_tokens < 1:
            raise ValueError("Invalid detector configuration")
        self._key = key
        self.min_tokens = min_tokens

    def score(self, token_ids, eos_token_ids=()):
        tokens, stops = list(token_ids), set(eos_token_ids)
        end = next((i for i, token in enumerate(tokens) if token in stops), len(tokens))
        tokens = tokens[:end]
        seen, totals, count = set(), [0] * self.layers, 0
        for index in range(CONTEXT, len(tokens)):
            context = tuple(tokens[index - CONTEXT:index])
            if context in seen:
                continue
            seen.add(context)
            bits = self.bit_function(self._key, context, tokens[index])
            totals = [a + b for a, b in zip(totals, bits)]
            count += 1
        return {"profile": self.profile, "tokens": len(tokens), "effective_tokens": count,
                "mean_g": sum(totals) / (count * self.layers) if count else None,
                "layer_means": [v / count for v in totals] if count else None,
                "status": "uncalibrated" if count >= self.min_tokens else "insufficient_evidence",
                "calibrated": False, "source_probability": None}
