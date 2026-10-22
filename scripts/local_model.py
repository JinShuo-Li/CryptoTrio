"""Shared offline model loader for chat and reproducible watermark experiments."""
import json
from pathlib import Path

import research_runtime

ROOT = Path(__file__).resolve().parents[1]

# WSL exposes an integrated XPU through Level Zero, where a single allocation
# above roughly 1 GiB can fail even though the device reports free memory.
# Oversized vocabulary tensors are therefore split into bounded chunks.
XPU_CHUNKS = 3


def _module_tensor(module, name):
    """Return a CPU/backed tensor without materializing an offload placeholder."""
    hook = getattr(module, '_hf_hook', None)
    if hook is not None and getattr(hook, 'offload', False) and name in hook.weights_map:
        return hook.weights_map[name]
    value = getattr(module, name, None)
    return None if value is None else value.detach()


def _chunked_modules():
    """Build chunked IO modules lazily so CPU-only imports stay cheap."""
    import torch
    import torch.nn.functional as functional
    from torch import nn

    class ChunkedEmbedding(nn.Module):
        def __init__(self, weight, chunks, device):
            super().__init__()
            rows = (weight.shape[0] + chunks - 1) // chunks
            self.parts = nn.ParameterList([
                nn.Parameter(part.contiguous().to(device), requires_grad=False)
                for part in weight.split(rows, dim=0)])
            self.rows = rows

        def forward(self, input_ids):
            result = None
            for index, part in enumerate(self.parts):
                start = index * self.rows
                local = (input_ids - start).clamp(0, part.shape[0] - 1)
                values = functional.embedding(local, part)
                inside = ((input_ids >= start) & (input_ids < start + part.shape[0])).unsqueeze(-1)
                values = values * inside
                result = values if result is None else result + values
            return result

    class ChunkedLinear(nn.Module):
        def __init__(self, weight, bias, chunks, device):
            super().__init__()
            rows = (weight.shape[0] + chunks - 1) // chunks
            self.parts = nn.ParameterList([
                nn.Parameter(part.contiguous().to(device), requires_grad=False)
                for part in weight.split(rows, dim=0)])
            self.bias = (nn.Parameter(bias.contiguous().to(device), requires_grad=False)
                         if bias is not None else None)

        def forward(self, inputs):
            output = torch.cat([functional.linear(inputs, part) for part in self.parts], dim=-1)
            return output if self.bias is None else output + self.bias

    return ChunkedEmbedding, ChunkedLinear


def install_chunked_io(model, device='xpu', chunks=XPU_CHUNKS):
    """Split the vocabulary-sized embedding and head into device-sized chunks."""
    import torch
    ChunkedEmbedding, ChunkedLinear = _chunked_modules()
    embedding = model.get_input_embeddings()
    weight = _module_tensor(embedding, 'weight')
    if weight is None or weight.is_meta:
        raise RuntimeError('Input embedding weight is not materialized')
    model.model.embed_tokens = ChunkedEmbedding(weight, chunks, device)
    head = model.get_output_embeddings()
    head_weight = _module_tensor(head, 'weight')
    if head_weight is None or head_weight.is_meta:
        # Tied-embedding checkpoints share the embedding matrix with the head.
        head_weight = weight
    model.lm_head = ChunkedLinear(head_weight, _module_tensor(head, 'bias'), chunks, device)
    del embedding, head, weight, head_weight
    if isinstance(getattr(model, 'hf_device_map', None), dict):
        model.hf_device_map['model.embed_tokens'] = device
        model.hf_device_map['lm_head'] = device
    torch.xpu.empty_cache()


def resolve_device(cpu=False):
    """Return the best available device string without initializing a model."""
    import torch
    if cpu:
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return 'xpu'
    mps = getattr(getattr(torch, 'backends', None), 'mps', None)
    if mps is not None and mps.is_available():
        return 'mps'
    return 'cpu'


def model_dtype(device):
    """Use FP16 on MPS, BF16 on CUDA/XPU, and FP32 on CPU."""
    import torch
    if device == 'mps':
        return torch.float16
    return torch.bfloat16 if device in {'cuda', 'xpu'} else torch.float32


def use_generation_cache(device):
    """Disable the recurrent decode cache on XPU.

    With the reference Gated Delta Net kernels, the cached decode state drifts
    after roughly 30-50 tokens and the text stops following the prompt.
    Recomputing the sequence without a cache is slower but stays coherent.
    Optimized CUDA kernels are unaffected.
    """
    return device != 'xpu'


def device_name(device):
    """Human-readable accelerator name for run metadata."""
    import torch
    if device == 'cuda':
        return torch.cuda.get_device_name(0)
    if device == 'xpu':
        return torch.xpu.get_device_name(0)
    if device == 'mps':
        return 'Apple GPU (MPS)'
    return None


def synchronize(device):
    """Wait for queued accelerator work; a no-op on CPU."""
    import torch
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'xpu':
        torch.xpu.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def reset_peak_memory(device):
    """Reset hardware peak counters where supported; MPS exposes none."""
    import torch
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    elif device == 'xpu':
        torch.xpu.reset_peak_memory_stats()


def memory_allocated_mib(device):
    import torch
    if device == 'cuda':
        return torch.cuda.memory_allocated() / 1024**2
    if device == 'xpu':
        return torch.xpu.memory_allocated() / 1024**2
    if device == 'mps':
        return torch.mps.current_allocated_memory() / 1024**2
    return None


def max_memory_allocated_mib(device):
    """Return a measured peak, or None when the backend has no peak API."""
    import torch
    if device == 'cuda':
        return torch.cuda.max_memory_allocated() / 1024**2
    if device == 'xpu':
        return torch.xpu.max_memory_allocated() / 1024**2
    return None


def configure_generation_stops(model, tokenizer):
    """Make chat end-of-turn tokens stop generation on every backend.

    Some Qwen checkpoints declare only <|endoftext|> in config.json while the
    chat template ends an assistant turn with <|im_end|>. Without this, the
    model continues into a new turn and the decoded text looks degenerate.
    """
    def as_ids(value):
        if isinstance(value, (list, tuple, set)):
            return {item for item in value if isinstance(item, int)}
        return {value} if isinstance(value, int) else set()

    ids = as_ids(getattr(getattr(model, 'generation_config', None), 'eos_token_id', None))
    ids |= as_ids(getattr(tokenizer, 'eos_token_id', None))
    vocabulary = tokenizer.get_vocab()
    if isinstance(vocabulary, dict):
        for token in ('<|im_end|>', '<|endoftext|>'):
            if token in vocabulary and isinstance(vocabulary[token], int):
                ids.add(vocabulary[token])
    if ids and getattr(model, 'generation_config', None) is not None:
        model.generation_config.eos_token_id = sorted(ids)


def load_local_model(lock=None, cpu=False):
    import torch
    lock = lock or json.loads((ROOT / 'models/model-lock.json').read_text(encoding='utf-8'))
    directory = Path(lock['local_path']).resolve()
    if not directory.is_dir() or directory.parent != (ROOT / 'models').resolve():
        raise ValueError('Model must exist inside the project models directory')
    device = resolve_device(cpu=cpu)
    loading = lock.get('loading')
    if loading == 'bnb-nf4-double-bf16' and device not in {'cuda', 'xpu'}:
        raise RuntimeError('This NF4 profile requires CUDA or Intel XPU. '
                           'On Apple Silicon use Qwen3-1.7B or explicitly prepare '
                           'the mps-fp16 profile; no full-size fallback is performed.')
    if loading == 'mps-fp16' and device != 'mps':
        raise RuntimeError('The mps-fp16 profile requires an available Apple MPS device.')
    if loading not in {None, 'bnb-nf4-double-bf16', 'mps-fp16'}:
        raise ValueError('Unsupported model loading profile: ' + str(loading))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    common = dict(local_files_only=True, trust_remote_code=False, attn_implementation='sdpa')
    if loading == 'bnb-nf4-double-bf16':
        from transformers import BitsAndBytesConfig, Qwen3_5ForCausalLM
        # Explicitly include the untied CUDA output head in NF4 conversion.
        # On Intel XPU the output head must stay unquantized so it can be split
        # into bounded chunks; the 9B head is untied, so this does not change
        # the decoder weights.
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                         bnb_4bit_use_double_quant=True,
                                         bnb_4bit_compute_dtype=torch.bfloat16,
                                         llm_int8_enable_fp32_cpu_offload=True,
                                         llm_int8_skip_modules=['lm_head'] if device == 'xpu' else [])
        if device == 'cuda':
            # A small laptop GPU: keep lookup embeddings in RAM and place the
            # quantized decoder, norm and output head on CUDA.
            placement = {'model.embed_tokens': 'cpu', 'model.layers': 0,
                         'model.norm': 0, 'lm_head': 0}
        else:
            # Materialize the vocabulary tensors on CPU first; they exceed the
            # single-allocation limit of the shared XPU. install_chunked_io
            # replaces them with chunked modules on the device afterwards.
            placement = {'model.embed_tokens': 'cpu', 'lm_head': 'cpu',
                         'model.layers': 'xpu:0', 'model.norm': 'xpu:0'}
        model = Qwen3_5ForCausalLM.from_pretrained(
            directory, **common, dtype=torch.bfloat16, quantization_config=quantization,
            device_map=placement).eval()
        if device == 'xpu':
            install_chunked_io(model)
    elif device == 'mps':
        loader = AutoModelForCausalLM
        if loading == 'mps-fp16':
            from transformers import Qwen3_5ForCausalLM
            loader = Qwen3_5ForCausalLM
        # Place weights directly on MPS instead of creating a full CPU model
        # and then a second device copy in unified memory. No bnb dependency.
        model = loader.from_pretrained(
            directory, **common, dtype=model_dtype(device),
            device_map={'': 'mps'}, low_cpu_mem_usage=True).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            directory, **common,
            dtype=model_dtype(device)).to(device).eval()
    configure_generation_stops(model, tokenizer)
    return tokenizer, model, device


def chat_template_options(model_id):
    return {'enable_thinking': False} if model_id.startswith('Qwen/Qwen3') else {}
