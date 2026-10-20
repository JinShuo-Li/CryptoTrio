"""Fixed 80:20 probability mixture; experimental and separately calibrated."""

import torch

from app.services.synthid.gm import (
    GMDetector, GMProcessor, LAYERS, g_bits, tournament_probabilities,
)
from app.services.synthid.league import ROUNDS, league_bits, league_probabilities

PROFILE = "hybrid-hmac-sm3-h4-m30-r5-a80-v1"
TOURNAMENT_WEIGHT = 0.8
LEAGUE_WEIGHT = 0.2
SCORE_RULE = "0.8*mean_tournament_bits+0.2*mean_league_bits"


def hybrid_bits(key, context, token):
    # Reuse the two existing, domain-separated PRFs for a controlled ablation.
    return g_bits(key, context, token) + league_bits(key, context, token)


def hybrid_probabilities(probabilities, bits):
    if probabilities.ndim != 1 or bits.shape != (len(probabilities), LAYERS + ROUNDS):
        raise ValueError("Expected one probability vector and 35 bits per token")
    if (not torch.isfinite(probabilities).all() or (probabilities < 0).any()
            or not torch.isclose(probabilities.sum(), probabilities.new_tensor(1.0), atol=1e-5)):
        raise ValueError("Expected a normalized nonnegative probability vector")
    bits = bits.to(device=probabilities.device, dtype=probabilities.dtype)
    if not ((bits == 0) | (bits == 1)).all():
        raise ValueError("Expected binary PRF scores")
    # Both branches start from p. Never feed the tournament result into league.
    tournament = tournament_probabilities(probabilities, bits[:, :LAYERS])
    league = league_probabilities(probabilities, bits[:, LAYERS:])
    result = TOURNAMENT_WEIGHT * tournament + LEAGUE_WEIGHT * league
    return result / result.sum()


class HybridProcessor(GMProcessor):
    bit_function = staticmethod(hybrid_bits)
    reweight = staticmethod(hybrid_probabilities)


class HybridDetector(GMDetector):
    """Fixed weighted evidence, not a likelihood or a source probability.

    A standalone score remains uncalibrated. The batch evaluator fits this
    profile's own threshold using only its calibration plain responses.
    """

    bit_function = staticmethod(hybrid_bits)
    layers = LAYERS + ROUNDS
    profile = PROFILE

    def score(self, token_ids, eos_token_ids=()):
        result = super().score(token_ids, eos_token_ids)
        means = result["layer_means"]
        tournament = sum(means[:LAYERS]) / LAYERS if means else None
        league = sum(means[LAYERS:]) / ROUNDS if means else None
        result["mean_g"] = (TOURNAMENT_WEIGHT * tournament + LEAGUE_WEIGHT * league
                            if means else None)
        result["component_mean_g"] = {"tournament": tournament, "league": league}
        result["score_rule"] = SCORE_RULE
        return result
