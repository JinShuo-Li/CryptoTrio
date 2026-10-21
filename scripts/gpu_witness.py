"""Show locally reproducible evidence that Qwen uses CUDA, Intel XPU or Apple MPS."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import research_runtime
from local_model import (
    chat_template_options, device_name, load_local_model, max_memory_allocated_mib,
    memory_allocated_mib, reset_peak_memory, resolve_device, synchronize,
    use_generation_cache,
)


def total_gpu_mib():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10, check=True)
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    lock = json.loads((ROOT / "models/model-lock.json").read_text(encoding="utf-8"))
    active_model = Path(lock["local_path"])
    parser.add_argument("--model", type=Path, default=active_model)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/gpu-witness.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file to preserve earlier GPU evidence")
    device = resolve_device()
    if device == "cpu":
        raise RuntimeError("No CUDA, Intel XPU or Apple MPS device is available")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    before = total_gpu_mib()
    tokenizer, model, device = load_local_model({**lock, "local_path": str(args.model.resolve())})
    after_load = total_gpu_mib()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "请用中文写一段约150字的校园图书交换活动说明。"}],
        tokenize=False, add_generation_prompt=True,
        **chat_template_options(lock["model_id"]))
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    reset_peak_memory(device)
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=True, temperature=.8,
                                top_k=40, top_p=.95, max_new_tokens=args.max_new_tokens,
                                pad_token_id=tokenizer.pad_token_id,
                                use_cache=use_generation_cache(device))
    synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mib = max_memory_allocated_mib(device)
    result = {"pid": os.getpid(), "model_path": str(args.model.resolve()),
              "device": device, "gpu": device_name(device),
              "model_parameter_device": str(next(model.parameters()).device),
              "input_device": str(inputs.input_ids.device),
              "output_device": str(output.device),
              "nvidia_smi_used_mib_before": before,
              "nvidia_smi_used_mib_after_model_load": after_load,
              "nvidia_smi_used_mib_after_generation": total_gpu_mib(),
              "pytorch_allocated_mib": round(memory_allocated_mib(device), 1),
              "pytorch_peak_allocated_mib_after_reset": round(peak_mib, 1) if peak_mib is not None else None,
              "peak_memory_supported": peak_mib is not None,
              "generated_tokens": int(output.shape[1] - inputs.input_ids.shape[1]),
              "generation_seconds": round(elapsed, 3), "training": False,
              "local_files_only": True}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
