"""Mean-g SynthID baseline using the pinned Transformers implementation.

This is a research profile, not a cryptographic provenance or calibrated detector.
"""

import hashlib
import json
from pathlib import Path
import secrets

# Load torch first for Windows environments sharing a conda CUDA runtime.
import torch
from transformers import SynthIDTextWatermarkingConfig

PROFILE = "synthid-hf-mean-cpu-table-v1"


class PortableSynthIDConfig(SynthIDTextWatermarkingConfig):
    """Use one CPU-generated table on both CPU and GPU.

    Upstream creates its random table on the target device. CPU and CUDA RNGs
    differ, so the same seed alone is insufficient for portable detection.
    Tournament reweighting and context hashing remain upstream implementations.
    """

    def construct_processor(self, vocab_size, device):
        processor = super().construct_processor(vocab_size, device)
        generator = torch.Generator(device="cpu").manual_seed(self.sampling_table_seed)
        processor.sampling_table = torch.randint(
            0, 2, (self.sampling_table_size,), generator=generator, device="cpu"
        ).to(device)
        return processor


def new_key_config():
    keys = set()
    while len(keys) < 30:
        keys.add(secrets.randbelow(2**31))
    return {
        "profile": PROFILE,
        "ngram_len": 5,
        "keys": sorted(keys),
        "sampling_table_seed": secrets.randbelow(2**31),
        "sampling_table_size": 2**16,
        "context_history_size": 1024,
        "skip_first_ngram_calls": True,
    }


def validate_config(config):
    if config.get("profile") != PROFILE:
        raise ValueError("Unsupported SynthID research profile")
    keys = config.get("keys", [])
    if len(keys) != 30 or len(set(keys)) != 30 or any(type(k) is not int or not 0 <= k < 2**31 for k in keys):
        raise ValueError("Expected 30 distinct integer layer keys")
    expected = {"ngram_len": 5, "sampling_table_size": 2**16,
                "context_history_size": 1024, "skip_first_ngram_calls": True}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Configuration does not match the versioned profile")
    seed = config.get("sampling_table_seed")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid table seed")


def load_or_create_key(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        config = new_key_config()
        with path.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_config(config)
    return config


def key_id(config):
    return hashlib.new("sm3", json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]


def watermark_config(config):
    validate_config(config)
    return PortableSynthIDConfig(**{k: v for k, v in config.items() if k != "profile"})


class MeanDetector:
    """Score response-only tokens with no LLM, prompt, or generation history."""

    def __init__(self, config, min_tokens=32, device="cpu"):
        if min_tokens < 1:
            raise ValueError("min_tokens must be positive")
        self.config = config
        self.min_tokens = min_tokens
        self.device = torch.device(device)
        self.processor = watermark_config(config).construct_processor(0, self.device)

    @torch.inference_mode()
    def score(self, token_ids, eos_token_ids=()):
        tokens = list(token_ids)
        # Stop before any EOS or padding token; never score chat-control suffixes.
        stops = set(eos_token_ids)
        for i, token in enumerate(tokens):
            if token in stops:
                tokens = tokens[:i]
                break
        n = self.config["ngram_len"]
        result = {"tokens": len(tokens), "effective_tokens": 0, "mean_g": None,
                  "status": "insufficient_evidence", "calibrated": False}
        if len(tokens) < n:
            return result
        ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        mask = self.processor.compute_context_repetition_mask(ids).bool()
        count = int(mask.sum().item())
        values = self.processor.compute_g_values(ids)
        result.update(effective_tokens=count,
                      mean_g=float(values[mask].float().mean().item()) if count else None)
        if count >= self.min_tokens:
            result["status"] = "uncalibrated"
        return result
