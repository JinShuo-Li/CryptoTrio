"""Experimental weighted pairwise league profile for generation and detection."""

import struct

import torch

from app.core.gm import hmac_sm3
from app.services.synthid.gm import GMDetector, GMProcessor


PROFILE = "league-hmac-sm3-h4-r5-prototype"
DOMAIN = b"CryptoTrio/league-hmac-sm3-h4-r5-prototype\x00"
ROUNDS = 5
CONTEXT = 4


def league_bits(key, context, token):
    if len(context) != CONTEXT or any(type(x) is not int or not 0 <= x < 2**32 for x in [*context, token]):
        raise ValueError("Expected four context IDs and one unsigned token ID")
    digest = hmac_sm3(key, DOMAIN + struct.pack(">5I", *context, token))
    return [(digest[i // 8] >> (7 - i % 8)) & 1 for i in range(ROUNDS)]


def league_probabilities(probabilities, round_bits):
    """Exact marginal of a two-draw, five-round majority comparator.

    Every support token plays every other support token in weighted expectation.
    Wins count as one point, ties as half a point. This is a two-draw
    marginal, not a multi-candidate round-robin champion selection.
    """
    if probabilities.ndim != 1 or round_bits.shape != (len(probabilities), ROUNDS):
        raise ValueError("Expected one probability vector and five bits per token")
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any() or not torch.isclose(probabilities.sum(), probabilities.new_tensor(1.0), atol=1e-5):
        raise ValueError("Expected a normalized nonnegative probability vector")
    bits = round_bits.to(device=probabilities.device)
    wins = (bits[:, None, :] > bits[None, :, :]).sum(-1)
    losses = (bits[:, None, :] < bits[None, :, :]).sum(-1)
    pair_wins = (wins > losses).to(probabilities.dtype) + .5 * (wins == losses).to(probabilities.dtype)
    result = 2 * probabilities * (pair_wins @ probabilities)
    return result / result.sum()


class LeagueProcessor(GMProcessor):
    bit_function = staticmethod(league_bits)
    reweight = staticmethod(league_probabilities)


class LeagueDetector(GMDetector):
    bit_function = staticmethod(league_bits)
    layers = ROUNDS
    profile = PROFILE
