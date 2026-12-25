"""Request-local low-rank updates for standalone and Forge-managed Qwen decoders."""

import math
import re
from copy import copy
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn.functional import linear


class LoRAError(ValueError):
    """Report an invalid adapter selection in the refinement status."""


def discover(options, models_path):
    """Index selectable files by root and relative path, including extra Forge roots."""
    primary = getattr(options, "lora_dir", None) or Path(models_path) / "Lora"
    roots = [primary, *(getattr(options, "lora_dirs", None) or [])]
    files = {}
    for index, root in enumerate(dict.fromkeys(Path(p).resolve() for p in roots)):
        prefix = f"[{index + 1}] {root.name}/" if index else ""
        for path in sorted(root.rglob("*.safetensors")):
            if path.is_file() and path.resolve().is_relative_to(root):
                files[prefix + path.relative_to(root).as_posix()] = path
    return files


class LoRALinear(nn.Module):
    """Keep the original projection, including its quantization and offloading."""

    def __init__(self, base, a, b, scale):
        """Store only the two low-rank matrices alongside the borrowed projection."""
        super().__init__()
        self.base = base
        self.register_buffer("a", a)
        self.register_buffer("b", b)
        self.scale = scale

    def forward(self, x):
        """Add the scaled update in the output dtype of the original projection."""
        result = self.base(x)
        delta = linear(linear(x.to(self.a.dtype), self.a), self.b)
        return result + (delta * self.scale).to(result.dtype)


def _adapt(module, replacements):
    """Copy containers along changed paths without modifying shared module dictionaries."""
    if module in replacements:
        return replacements[module]
    children = {key: _adapt(child, replacements) if child is not None else None
                for key, child in module._modules.items()}
    if all(child is module._modules[key] for key, child in children.items()):
        return module
    view = copy(module)
    view._modules = children
    return view


_KEY = re.compile(r"(.+)\.lora_(A|B|down|up)(?:\.default)?\.weight$")
_TARGET = re.compile(r"(?:.*\.)?(layers\.\d+\.(?:self_attn|linear_attn|mlp)\.\w+)$")


def _load_updates(decoder, path, strength, device, dtype):
    """Validate matching layers and place the adapter on the execution device."""
    if not math.isfinite(strength):
        raise LoRAError("Invalid LoRA strength.")
    pairs = {}
    replacements = {}
    with safe_open(str(path), framework="pt", device="cpu") as source:
        keys = set(source.keys())
        for key in sorted(keys):
            match = _KEY.fullmatch(key)
            if match:
                stem, part = match.groups()
                side = "A" if part in ("A", "down") else "B"
                pair = pairs.setdefault(stem, {})
                if side in pair:
                    raise LoRAError(f"Ambiguous LoRA pair for {stem}")
                pair[side] = key
        modules = dict(decoder.named_modules())
        for stem, pair in pairs.items():
            target = _TARGET.fullmatch(stem)
            base = modules.get(target[1]) if target else None
            if len(pair) != 2 or base is None:
                continue
            if hasattr(base, "in_features") and hasattr(base, "out_features"):
                # Packed weights may not expose a dense weight or its logical shape.
                out_features, in_features = base.out_features, base.in_features
            elif type(base).__name__ == "Linear":
                out_features, in_features = base.weight.shape
            else:
                continue
            if base in replacements:
                raise LoRAError(f"Multiple LoRA updates for {target[1]}")
            a, b = (source.get_tensor(pair[side]) for side in "AB")
            rank = a.shape[0] if a.ndim == 2 else 0
            if (not rank or a.shape[1] != in_features or b.shape != (out_features, rank)
                    or not a.is_floating_point() or not b.is_floating_point()):
                raise LoRAError(f"Incompatible LoRA matrices for {stem}")
            alpha_key = stem + ".alpha"
            alpha = source.get_tensor(alpha_key).item() if alpha_key in keys else rank
            if not math.isfinite(alpha):
                raise LoRAError(f"Invalid LoRA alpha for {stem}")
            replacements[base] = LoRALinear(base, a.to(device, dtype), b.to(device, dtype), strength * alpha / rank)
    if not replacements:
        raise LoRAError(f"No compatible Qwen LoRA projections in {path.name}.")
    return replacements, len(pairs) - len(replacements)


def apply_standalone_lora(model, path, strength, device, dtype):
    """Reuse one adapted decoder and its verified graph per cached standalone model."""
    stat = path.stat()
    key = (path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ino, strength, device, dtype)
    cached = getattr(model, "_pr_adapter_cache", None)
    if cached and cached[0] == key:
        return cached[1]
    # Drop the old graph before allocating replacements or copying the model.
    model._pr_adapter_cache = cached = None
    replacements, skipped = _load_updates(model.model, path, strength, device, dtype)
    view = _adapt(model, replacements)
    view._pr_graph = None
    view._pr_lora = True
    view._pr_graph_failed = None
    view._pr_mtp_failed = False
    result = view, len(replacements), skipped
    # A tuple keeps the view out of PyTorch's registered submodules.
    model._pr_adapter_cache = (key, result)
    return result


def apply_shared_lora(adapter, path, strength):
    """Attach compatible Qwen projections to the request-local Forge adapter."""
    replacements, skipped = _load_updates(adapter.encoder.model, path, strength, adapter.device, adapter._compute_dtype)
    adapter.encoder = _adapt(adapter.encoder, replacements)
    adapter._pr_graph = None
    adapter._pr_lora = True
    return len(replacements), skipped
