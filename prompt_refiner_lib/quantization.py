"""Validated low-memory INT8, FP8, ConvRot, grouped INT4/INT6, NVFP4, and GGUF operations."""

import json
from contextvars import ContextVar

import torch

_HADAMARD_CACHE = {}
# cudaMallocAsync graph allocations have no queryable device pointer during
# capture. Keep Triton's input and output addresses from the warm-up instead.
graph_gemv_buffers = ContextVar("graph_gemv_buffers", default=None)


def _hadamard(group_size: int, device):
    """Normalized 'regular' Hadamard matrix used by ConvRot: Kronecker power of H4, scaled by 1/sqrt(n).
    It is symmetric and orthonormal, so it is its own inverse."""
    key = (group_size, str(device))
    if key not in _HADAMARD_CACHE:
        h4 = torch.tensor(
            [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
            dtype=torch.float32,
        )
        h = torch.ones(1, 1)
        n = 1
        while n < group_size:
            h = torch.kron(h, h4)
            n *= 4
        if n != group_size:
            raise RuntimeError(
                f"Unsupported ConvRot group size {group_size} (expected a power of 4)."
            )
        _HADAMARD_CACHE[key] = (h / (group_size**0.5)).to(device)
    return _HADAMARD_CACHE[key]


def _read_comfy_quant(f, keyset, base):
    """Decode metadata strictly so malformed or unknown formats cannot become raw INT8."""
    name = base + ".comfy_quant"
    if name not in keyset:
        return None
    try:
        info = json.loads(bytes(f.get_tensor(name).tolist()).decode("utf-8"))
        if not isinstance(info, dict) or not isinstance(info.get("format"), str):
            raise ValueError("expected an object with a format string")
        params = info.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        info = {**params, **info}
    except Exception as exc:
        raise ValueError(f"Invalid quantization metadata in {name}: {exc}") from exc
    # Some mixed-precision exporters name the scaling granularity in the format.
    # Scale tensor shapes are still checked independently by _scale.
    aliases = {
        f"{kind}_{granularity}": kind
        for kind in ("float8_e4m3fn", "float8_e5m2")
        for granularity in ("rowwise", "tensorwise")
    }
    info["format"] = aliases.get(info["format"], info["format"])
    allowed = {
        "float8_e4m3fn",
        "float8_e5m2",
        "fp8",
        "int8",
        "int8_tensorwise",
        "asym_w4a8_int8",
        "w6a8_int8",
        "convrot_w4a4",
        "nvfp4",
    }
    if info["format"] not in allowed:
        raise ValueError(
            f"Unsupported quantization format '{info['format']}' in {base}."
        )
    return info


def _expand_block_scale(s, n, k, block_size=128):
    """Expand a fixed 128x128 FP8 scale grid, including partial edge blocks."""
    expected = ((n + block_size - 1) // block_size, (k + block_size - 1) // block_size)
    if tuple(s.shape) != expected:
        raise ValueError(
            f"Invalid block scale shape {tuple(s.shape)} for {(n, k)}; expected {expected}."
        )
    return s.repeat_interleave(block_size, 0)[:n].repeat_interleave(block_size, 1)[
        :, :k
    ]


def _scale(f, keyset, key, w):
    """Validate scalar, row, column, and explicitly block-wise dequantization scales."""
    base = key[: -len(".weight")]
    if base + ".weight_scale_2" in keyset:
        raise ValueError(f"Two-stage weight scaling is not supported: {key}")
    names = [
        base + suffix
        for suffix in (".scale_weight", ".weight_scale", ".weight_scale_inv")
        if base + suffix in keyset
    ]
    if len(names) > 1:
        raise ValueError(f"Ambiguous weight scales for {key}: {names}")
    if not names:
        if w.dtype == torch.int8:
            raise ValueError(f"INT8 weight has no dequantization scale: {key}")
        return None, False
    name = names[0]
    scale = f.get_tensor(name).float()
    if not torch.isfinite(scale).all() or (scale < 0).any():
        raise ValueError(f"Invalid weight scale values in {name}.")
    # HF weight_scale_inv stores the multiplier used to recover weights, despite its name.
    block = name.endswith(".weight_scale_inv") and scale.ndim == 2
    if block:
        expected = tuple((size + 127) // 128 for size in w.shape)
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"Invalid 128x128 block scale shape in {name}: expected {expected}."
            )
    elif scale.numel() == 1:
        scale = scale.reshape(())
    elif w.ndim == 2 and (
        tuple(scale.shape) == (w.shape[0],) or tuple(scale.shape) == (w.shape[0], 1)
    ):
        scale = scale.reshape(-1, 1)
    elif w.ndim == 2 and tuple(scale.shape) == (1, w.shape[1]):
        pass
    else:
        raise ValueError(
            f"Unsupported scale shape {tuple(scale.shape)} for {key} {tuple(w.shape)}."
        )
    return scale, block


def _rotation(info, width):
    """Validate ConvRot instead of silently skipping an incompatible rotation."""
    if not info or not info.get("convrot", False):
        return 0
    group = int(info.get("convrot_groupsize", 256))
    if group < 4 or width % group:
        raise ValueError(
            f"ConvRot group size {group} does not divide input width {width}."
        )
    _hadamard(group, "cpu")
    return group


def _validate_layout(info, weight, key):
    """Reject packed/unknown integer layouts and metadata that contradicts storage."""
    supported = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.int8,
    )
    if weight.dtype not in supported:
        raise ValueError(
            f"Unsupported weight storage {weight.dtype} in {key}; packed layouts require explicit metadata."
        )
    if not info:
        return
    expected = {
        "int8": (torch.int8,),
        "int8_tensorwise": (torch.int8,),
        "float8_e4m3fn": (torch.float8_e4m3fn,),
        "float8_e5m2": (torch.float8_e5m2,),
        "fp8": (torch.float8_e4m3fn, torch.float8_e5m2),
    }
    if info["format"] in expected and weight.dtype not in expected[info["format"]]:
        raise ValueError(
            f"Quantization format {info['format']} contradicts {weight.dtype} storage in {key}."
        )


def _requantize_rows(w, work_device):
    """Dense fp32 [out,in] -> (int8 weight, fp32 per-row scale, 0). Lets any source format live as int8 in VRAM."""
    w = w.to(work_device, torch.float32)
    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = torch.round(w / scale).clamp_(-128, 127).to(torch.int8)
    return q.contiguous(), scale.reshape(-1).contiguous(), 0


def quantize_table(weight, device):
    """Convert vocabulary rows directly on the destination without a full FP32 copy."""
    codes = torch.empty_like(weight, device=device, dtype=torch.int8)
    scales = torch.empty(weight.shape[0], dtype=torch.float32, device=device)
    for start in range(0, len(weight), 4096):
        rows = slice(start, start + 4096)
        q, s, _ = _requantize_rows(weight[rows].to(device, non_blocking=True), device)
        codes[rows].copy_(q)
        scales[rows].copy_(s)
    return codes, scales, 0


def _undo_rotation(rows, rotation):
    """Undo ConvRot in FP32, even when Forge enables TF32 for other matmuls."""
    tf32 = rows.is_cuda and torch.backends.cuda.matmul.allow_tf32
    try:
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        return (rows.reshape(-1, rotation.shape[0]) @ rotation).view_as(rows)
    finally:
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True


def _dequantize(f, keyset, key, dtype, work_device="cpu"):
    """Decode one weight using its exact layout; never reinterpret packed codes as INT8."""
    info = _read_comfy_quant(f, keyset, key[: -len(".weight")])
    if info and info["format"] in ("asym_w4a8_int8", "w6a8_int8"):
        return W4A8Linear.from_checkpoint(f, keyset, key).to(work_device).dense(dtype)
    if info and info["format"] in ("convrot_w4a4", "nvfp4"):
        return PackedLinear.from_checkpoint(f, keyset, key).to(work_device).dense(dtype)
    w = f.get_tensor(key)
    _validate_layout(info, w, key)
    scale, block = _scale(f, keyset, key, w)
    group = _rotation(info, w.shape[1]) if w.ndim == 2 else 0
    if scale is None and not group and w.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return w.to(device=work_device, dtype=dtype, non_blocking=True)
    w = w.to(device=work_device, dtype=torch.float32)
    if scale is not None:
        scale = scale.to(work_device)
        w = w * (_expand_block_scale(scale, *w.shape) if block else scale)
    if group:
        w = _undo_rotation(w, _hadamard(group, w.device))
    return w.to(dtype)


# --------------------------------------------------------------------------------------
# Compressed (int8 / fp8) linear layer that stays small in VRAM
# --------------------------------------------------------------------------------------
# ConvRot stores W_rot = W_g @ H^T (per group of columns). Since H is symmetric and orthonormal,
#   y = x @ W^T = sum_g (x_g @ H) @ W_rot_g^T
# so instead of un-rotating the weights we rotate the (tiny) activations and keep the int8 weights as they are.

_ACT_H_CACHE = {}
_FP8_TRITON = {
    dtype: {"state": None} for dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
}
_FP8_PREFILL_VERIFIED = {}
_TRITON = {"state": None}  # None = not tested yet, True = verified, False = disabled

try:
    import triton
    import triton.language as tl

    _GEMV_CONFIGS = [
        triton.Config(
            {"BLOCK_N": 8, "BLOCK_K": 512}, num_warps=4
        ),  # previous fixed setting
        triton.Config({"BLOCK_N": 4, "BLOCK_K": 512}, num_warps=4),
        triton.Config({"BLOCK_N": 4, "BLOCK_K": 1024}, num_warps=4),
        triton.Config({"BLOCK_N": 8, "BLOCK_K": 256}, num_warps=4),
        triton.Config({"BLOCK_N": 8, "BLOCK_K": 1024}, num_warps=8),
        triton.Config({"BLOCK_N": 16, "BLOCK_K": 256}, num_warps=4),
        triton.Config({"BLOCK_N": 16, "BLOCK_K": 512}, num_warps=8),
        triton.Config({"BLOCK_N": 2, "BLOCK_K": 1024}, num_warps=2),
    ]

    def _autotune():
        """Create a Triton autotuner with persistent caching when supported."""
        try:  # newer Triton can remember the winner between sessions
            return triton.autotune(
                configs=_GEMV_CONFIGS, key=["N", "K"], cache_results=True
            )
        except TypeError:
            return triton.autotune(configs=_GEMV_CONFIGS, key=["N", "K"])

    @triton.jit
    def _gemv_quant_kernel(
        x_ptr, w_ptr, s_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        PAIR: tl.constexpr = False,
    ):
        """Share quantized weight loads across one or two decode vectors."""
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        row_off = offs_n[:, None].to(tl.int64) * K
        acc = tl.zeros(
            [BLOCK_N, BLOCK_K], dtype=tl.float32
        )  # reduce once at the end, not every iteration
        if PAIR:
            second = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            xv = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)
            wv = tl.load(
                w_ptr + row_off + offs_k[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += wv * xv[None, :]
            if PAIR:
                other = tl.load(x_ptr + K + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                second += wv * other[None, :]
        res = tl.sum(acc, axis=1)
        sc = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
        tl.store(y_ptr + offs_n, (res * sc).to(y_ptr.dtype.element_ty), mask=n_mask)
        if PAIR:
            tl.store(y_ptr + N + offs_n, tl.sum(second, axis=1) * sc, mask=n_mask)

    _gemv_quant_autotuned = _autotune()(_gemv_quant_kernel)

    @triton.jit
    def _gptq_unpack(packed, scales, dense, N, BLOCK: tl.constexpr):
        """Expand eight input rows per word and apply their shared scale in one pass."""
        word = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        bits = tl.load(packed + word * N + col, mask=col < N, other=0)
        scale = tl.load(scales + (word // 16) * N + col, mask=col < N, other=0).to(tl.float32)
        row = tl.arange(0, 8)
        values = ((bits[None, :] >> (row[:, None] * 4)) & 15) - 8
        indices = (word * 8 + row[:, None]) * N + col[None, :]
        tl.store(dense + indices, values.to(tl.float32) * scale[None, :], mask=col[None, :] < N)

    @triton.jit
    def _gptq_gemv(x, packed, scales, y, K, N, BLOCK: tl.constexpr):
        """Multiply one vector by symmetric INT4 columns, accumulating groups in FP32."""
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        word = tl.arange(0, 16)
        shift = tl.arange(0, 8) * 4
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for g in range(0, K // 128):
            bits = tl.load(packed + (g * 16 + word[:, None]) * N + col[None, :])
            w = ((bits[:, None, :] >> shift[None, :, None]) & 15) - 8
            vec = tl.load(x + g * 128 + tl.arange(0, 128)).to(tl.float32)
            dot = tl.sum(tl.reshape(w, (128, BLOCK)).to(tl.float32) * vec[:, None], 0)
            acc += dot * tl.load(scales + g * N + col).to(tl.float32)
        tl.store(y + col, acc)

    _HAVE_TRITON = True
except Exception:
    _HAVE_TRITON = False
    _TRITON["state"] = False


def _act_hadamard(group_size, device, dtype):
    """Cache an activation rotation matrix for the requested device and dtype."""
    key = (group_size, str(device), dtype)
    if key not in _ACT_H_CACHE:
        _ACT_H_CACHE[key] = _hadamard(group_size, "cpu").to(device=device, dtype=dtype)
    return _ACT_H_CACHE[key]


class GPTQLinear(torch.nn.Module):
    """Symmetric GPTQ INT4 with contiguous groups of 128 and input-axis packing."""

    def __init__(self, packed, scales):
        """Retain the original packed words and per-group scales."""
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", None)
        self.in_features = packed.shape[0] * 8
        self.out_features = packed.shape[1]
        self.use_triton = _HAVE_TRITON
        self.triton_prefill = _HAVE_TRITON

    @classmethod
    def load(cls, source, key):
        """Validate sequential groups and symmetric direct or minus-one zero points."""
        base = key[:-7]
        indices = source.get_tensor(base + ".g_idx")
        zeros = source.get_tensor(base + ".qzeros")
        scales = source.get_tensor(base + ".scales")
        if not torch.equal(indices, torch.arange(len(indices)) // 128):
            raise ValueError(f"GPTQ activation ordering is unsupported: {base}")
        # 0x88888888 as signed int32, or zero minus one in the original GPTQ format.
        if not ((zeros == -2004318072).all() or (zeros == 0x77777777).all()):
            raise ValueError(f"Expected symmetric GPTQ INT4 zero points: {base}")
        if not torch.isfinite(scales).all():
            raise ValueError(f"Invalid GPTQ scales: {base}")
        return cls(source.get_tensor(base + ".qweight"), scales)

    def dense(self, dtype):
        """Expand a projection in one CUDA pass or bounded portable chunks."""
        weight = self.scales.new_empty((self.in_features, self.out_features), dtype=dtype)
        if self.triton_prefill and weight.is_cuda and dtype in (torch.float16, torch.bfloat16):
            try:
                grid = (self.in_features // 8, triton.cdiv(self.out_features, 256))
                _gptq_unpack[grid](self.packed, self.scales, weight, self.out_features, BLOCK=256)
                return weight.t()
            except torch.OutOfMemoryError:
                raise
            except Exception:
                if torch.cuda.is_current_stream_capturing():
                    raise
                self.triton_prefill = False
        shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int32)
        for start in range(0, len(self.scales), 8):
            words = self.packed[start * 16:(start + 8) * 16]
            values = (words[:, None, :] >> shifts[None, :, None]).bitwise_and_(15).sub_(8)
            groups = values.view(-1, 128, self.out_features).float()
            groups.mul_(self.scales[start:start + 8, None, :])
            weight[start * 128:(start + 8) * 128].copy_(groups.flatten(0, 1))
        return weight.t()

    def forward(self, x):
        """Use a packed single-token CUDA kernel or decode one matrix at a time."""
        if (self.use_triton and x.is_cuda and x.numel() == self.in_features
                and self.out_features % 32 == 0):
            try:
                buffers = graph_gemv_buffers.get()
                shape = (*x.shape[:-1], self.out_features)
                if buffers is None:
                    x, out = x.contiguous(), x.new_empty(shape)
                else:
                    if self not in buffers:
                        buffers[self] = (x.new_empty(x.shape), x.new_empty(shape))
                    staging, out = buffers[self]
                    x = staging.copy_(x)
                _gptq_gemv[(self.out_features // 32,)](
                    x, self.packed, self.scales, out, self.in_features, self.out_features, BLOCK=32
                )
                return out if self.bias is None else out + self.bias
            except Exception:
                if torch.cuda.is_current_stream_capturing():
                    raise
                self.use_triton = False
        return torch.nn.functional.linear(x, self.dense(x.dtype), self.bias)


class Int8Embedding(torch.nn.Module):
    """Decode requested rows and optionally share their storage with the output projection."""

    def __init__(self, weight, scale, group_size, dtype):
        """Store INT8 codes, one multiplier per row and optional ConvRot basis."""
        super().__init__()
        self.projection = QuantLinear(weight, scale.flatten(), group_size, autotune_int8=False)
        self.register_buffer("rotation", _hadamard(group_size, "cpu") if group_size else None)
        self.output_dtype = dtype

    @property
    def weight(self):
        """Expose the single code buffer shared by lookup and tied output projection."""
        return self.projection.weight

    def forward(self, input_ids):
        """Recover the selected embeddings in FP32 before casting to the compute dtype."""
        rows = self.weight[input_ids].float() * self.projection.scale[input_ids].unsqueeze(-1)
        if self.rotation is not None:
            rows = _undo_rotation(rows, self.rotation)
        return rows.to(self.output_dtype)


class QuantLinear(torch.nn.Module):
    """Keep INT8 or FP8 codes and their original scales resident."""

    def __init__(self, weight, scale, group_size, *, autotune_int8=True, scale_layout="row"):
        """Register quantized weights, scale layout, and optional activation rotation."""
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("bias", None, persistent=False)
        self.group_size = int(group_size)
        self.scale_layout = scale_layout
        self.autotune_int8 = autotune_int8
        self.fp8_prefill_used = False
        self._fp8_unavailable = False
        self.w8a8_prefill = False
        self.w8a8_used = False
        self._w8a8_unavailable = False
        self.out_features, self.in_features = weight.shape

    def _triton_gemv(self, x2):
        """Compute a verified Triton projection or return None when unavailable."""
        # Verify each storage dtype separately; INT8 success says nothing about FP8.
        state = (
            _TRITON
            if self.weight.dtype == torch.int8
            else _FP8_TRITON.get(self.weight.dtype)
        )
        if state is None or state["state"] is False or not _HAVE_TRITON:
            return None
        if not x2.is_cuda or x2.dtype not in (torch.bfloat16, torch.float16):
            return None
        try:
            buffers = graph_gemv_buffers.get()
            shape = (x2.shape[0], self.out_features)
            if buffers is None:
                x2 = x2.contiguous()
                y = x2.new_empty(shape)
            else:
                key = (self, x2.shape[0])
                if key not in buffers:
                    buffers[key] = (x2.new_empty(x2.shape), x2.new_empty(shape))
                staging, y = buffers[key]
                x2 = staging.copy_(x2)

            def grid(meta):
                """Launch one program per output-row tile."""
                return (triton.cdiv(self.out_features, meta["BLOCK_N"]),)

            args = (x2, self.weight, self.scale, y, self.out_features, self.in_features)
            if x2.shape[0] == 2:
                _gemv_quant_kernel[grid](*args, BLOCK_N=4, BLOCK_K=256, num_warps=4, PAIR=True)
            elif ((self.weight.dtype == torch.int8 and not self.autotune_int8)
                  or torch.cuda.get_device_capability(x2.device) == (8, 9)):
                # On Ada, a single tile performs close to the tuned configurations
                # without benchmarking every projection shape before the first reply.
                _gemv_quant_kernel[grid](*args, BLOCK_N=8, BLOCK_K=512, num_warps=4)
            else:
                _gemv_quant_autotuned[grid](*args)
            if (
                state["state"] is None
            ):  # one-time self-check against the plain PyTorch path
                ref = self._torch_linear(x2)
                err = (
                    (y.float() - ref.float()).norm() / (ref.float().norm() + 1e-9)
                ).item()
                state["state"] = err < 0.02
                if not state["state"]:
                    print(
                        f"[Prompt Refiner] Triton {self.weight.dtype} kernel gave a different result (rel. error {err:.3g}); using PyTorch path."
                    )
                    return ref
            return y
        except Exception as e:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Triton graph capture failed: {e}") from e
            if x2.shape[0] == 2:
                raise RuntimeError("Triton draft verification unavailable") from e
            state["state"] = False
            print(
                f"[Prompt Refiner] Triton {self.weight.dtype} kernel disabled: {type(e).__name__}: {e}"
            )
            return None

    def _torch_linear(self, x2):
        """Project with PyTorch, bounding temporary weight casts on CUDA."""
        if self.scale_layout != "row":
            return self._non_row_linear(x2)
        linear = torch.nn.functional.linear
        max_cast_bytes = 128 * 1024**2
        row_bytes = self.in_features * x2.element_size()
        if x2.is_cuda and self.out_features * row_bytes > max_cast_bytes:
            # A full BF16 cast of the Qwen3.5 output head needs about 2 GB.
            rows_per_block = max(1, max_cast_bytes // row_bytes)
            y = torch.cat(
                [linear(x2, rows.to(x2.dtype)) for rows in self.weight.split(rows_per_block)],
                dim=-1,
            )
        else:
            y = linear(x2, self.weight.to(x2.dtype))
        return (y.float() * self.scale).to(x2.dtype)

    def _non_row_linear(self, x2):
        """Decode column or block scales per output slice and project in the compute dtype."""
        # Use 128-row boundaries so each slice starts at a stored scale block.
        rows_per_slice = max(128, (128 * 1024**2) // (128 * 4 * self.in_features) * 128)
        outputs = []
        for start in range(0, self.out_features, rows_per_slice):
            end = min(start + rows_per_slice, self.out_features)
            weight = self.weight[start:end].float()
            scale = self.scale
            if self.scale_layout == "block":
                scale = scale[start // 128 : (end + 127) // 128]
                scale = _expand_block_scale(scale, *weight.shape)
            weight.mul_(scale)
            outputs.append(torch.nn.functional.linear(x2, weight.to(x2.dtype)))
        return torch.cat(outputs, dim=-1)

    def _fp8_linear(self, x2):
        """Try native FP8 prefill and verify its output against the compute-dtype path."""
        if (
            self._fp8_unavailable
            or not x2.is_cuda
            or x2.dtype not in (torch.float16, torch.bfloat16)
            or self.weight.dtype not in _FP8_TRITON
            or x2.shape[0] < 16
            or self.in_features % 16
            or self.out_features % 16
            or not hasattr(torch, "_scaled_mm")
        ):
            return None
        if torch.version.cuda and torch.cuda.get_device_capability(x2.device) < (8, 9):
            return None
        key = (x2.device, self.weight.dtype, x2.dtype)
        verified = _FP8_PREFILL_VERIFIED.get(key)
        if verified is False:
            return None

        x = x2.float()
        limit = torch.finfo(torch.float8_e4m3fn).max
        scale = x.abs().amax().clamp_min_(1e-8).div_(limit)
        codes = x.div_(scale).clamp_(-limit, limit).to(torch.float8_e4m3fn).contiguous()
        try:
            y = torch._scaled_mm(
                codes, self.weight.t(), scale_a=scale, scale_b=torch.ones_like(scale),
                out_dtype=torch.float32,
            )
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError, TypeError):
            self._fp8_unavailable = True
            return None
        if not isinstance(y, torch.Tensor):
            self._fp8_unavailable = True
            return None
        y = y.mul_(self.scale).to(x2.dtype)
        if verified is None:
            expected = self._torch_linear(x2).float()
            error = (y.float() - expected).norm() / expected.norm().clamp_min(1e-9)
            verified = _FP8_PREFILL_VERIFIED[key] = error.item() < 0.06
            if not verified:
                return expected.to(x2.dtype)
        self.fp8_prefill_used = True
        return y

    def _w8a8_linear(self, x2):
        """Quantize prompt activations per token and try an INT8 matrix multiply."""
        if (
            self._w8a8_unavailable
            or not x2.is_cuda
            or x2.dtype not in (torch.float16, torch.bfloat16)
            or self.weight.dtype != torch.int8
            or x2.shape[0] <= 16
            or self.in_features % 8
            or self.out_features % 8
            or not hasattr(torch, "_int_mm")
        ):
            return None

        x = x2.float()
        scale = x.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8).div_(127)
        codes = x.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
        try:
            accum = torch._int_mm(codes, self.weight.t())
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError):
            self._w8a8_unavailable = True
            return None
        self.w8a8_used = True
        return accum.float().mul_(scale).mul_(self.scale).to(x2.dtype)

    def forward(self, x):
        """Rotate inputs and select a projection for prompt or single-token work."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        if self.group_size:
            g = self.group_size
            h = _act_hadamard(g, x2.device, x2.dtype)
            x2 = torch.matmul(x2.reshape(-1, self.in_features // g, g), h).reshape(
                -1, self.in_features
            )
        y = None
        if self.scale_layout == "row":
            if x2.shape[0] == 1 or (x2.shape[0] == 2 and getattr(self, "verify_pair", False)):
                y = self._triton_gemv(x2)
            else:
                y = self._fp8_linear(x2)
                if y is None and self.w8a8_prefill:
                    y = self._w8a8_linear(x2)
        if y is None:
            y = self._torch_linear(x2)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*lead, self.out_features)


def _load_quantized(f, keyset, key):
    """Preserve validated packed weights or return storage for a row-scaled linear."""
    info = _read_comfy_quant(f, keyset, key[: -len(".weight")])
    if info and info["format"] in ("asym_w4a8_int8", "w6a8_int8"):
        return W4A8Linear.from_checkpoint(f, keyset, key)
    if info and info["format"] in ("convrot_w4a4", "nvfp4"):
        return PackedLinear.from_checkpoint(f, keyset, key)
    w = f.get_tensor(key)
    _validate_layout(info, w, key)
    if (
        w.dtype not in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2)
        or w.ndim != 2
    ):
        return None
    scale, block = _scale(f, keyset, key, w)
    group = _rotation(info, w.shape[1])
    if block:
        return QuantLinear(w.contiguous(), scale, group, scale_layout="block")
    if (
        scale is not None
        and scale.ndim == 2
        and scale.shape[0] == 1
        and scale.shape[1] > 1
    ):
        return QuantLinear(w.contiguous(), scale, group, scale_layout="column")
    if scale is None:
        scale = torch.ones(w.shape[0], dtype=torch.float32)
    else:
        scale = scale.reshape(-1).expand(w.shape[0]).contiguous()
    return w.contiguous(), scale, group


class W4A8Linear(torch.nn.Module):
    """Keep Neo's packed W4A8/W6A8 codes, group/channel scales and optional codebook resident.

    Comfy-Kitchen selects its native backend. A dense per-layer fallback preserves
    correctness on devices without an eligible INT8 kernel; weights stay packed
    between calls and no second quantization is performed.
    """

    def __init__(
        self, weight, relative, channel, codebook, correction, group_size, rotation
    ):
        """Register packed weights and validate their grouped quantization layout."""
        super().__init__()
        for name, tensor in (
            ("weight", weight),
            ("relative", relative),
            ("channel", channel),
            ("codebook", codebook),
            ("correction", correction),
        ):
            self.register_buffer(name, tensor, persistent=False)
        self.group_size, self.rotation = group_size, rotation
        self.out_features = weight.shape[0]
        self.in_features = relative.shape[1] * group_size
        self.bits = weight.shape[1] * 8 // self.in_features
        self.register_buffer("bias", None, persistent=False)
        self._fallback = False
        self.params(torch.float32)  # validate before loading the rest of a model

    @classmethod
    def from_checkpoint(cls, f, keys, key):
        """Read the canonical W4A8 layout, including optional asymmetric correction."""
        base = key[: -len(".weight")]
        info = _read_comfy_quant(f, keys, base)
        bits = 6 if info["format"] == "w6a8_int8" else 4
        group = int(info.get("group_size", 32 if bits == 6 else 16))
        rotation = int(info.get("convrot_groupsize", 256))

        def read(suffix, required=False):
            """Read a companion weight tensor, raising if required and missing."""
            name = key + suffix
            if name in keys:
                return f.get_tensor(name)
            if required:
                raise ValueError(f"Missing W4A8 tensor: {name}")
            return None

        weight = f.get_tensor(key)
        relative, channel = read("_s_rel", True), read("_s_channel", True)
        if relative.dtype == torch.uint8:
            relative = relative.view(torch.float8_e4m3fn)
        if relative.ndim != 2 or weight.ndim != 2 or weight.dtype != torch.int8:
            raise ValueError(f"Invalid W4A8 tensor layout in {key}.")
        width = relative.shape[1] * group
        if weight.shape != (relative.shape[0], width * bits // 8):
            raise ValueError(
                f"W{bits}A8 packed shape does not match its group scales: {key}"
            )
        if not info.get("convrot", True):
            raise ValueError(f"Unrotated W4A8 is not supported: {key}")
        _rotation({"convrot": True, "convrot_groupsize": rotation}, width)
        if bits == 6 and read("_codebook") is not None:
            raise ValueError(f"Uniform W6A8 cannot contain a 4-bit codebook: {key}")
        return cls(
            weight,
            relative,
            channel,
            read("_codebook"),
            read("_correction"),
            group,
            rotation,
        )

    def params(self, dtype):
        """Reconstruct layout parameters from registered buffers after device transfers."""
        try:
            from comfy_kitchen.tensor import AsymW4A8Int8Layout
        except ImportError as exc:
            raise RuntimeError(
                "W4A8 requires Forge Neo's Comfy-Kitchen with AsymW4A8Int8Layout support."
            ) from exc
        if self.bits == 6:
            import inspect

            if "bits" not in inspect.signature(AsymW4A8Int8Layout.quantize).parameters:
                raise RuntimeError(
                    "W6A8 requires Neo's 6-bit-capable Comfy-Kitchen; update Forge Neo before using this format."
                )
        return AsymW4A8Int8Layout.Params(
            scale=self.relative,
            s_channel=self.channel,
            correction=self.correction,
            codebook=self.codebook,
            group_size=self.group_size,
            convrot_groupsize=self.rotation,
            orig_dtype=dtype,
            orig_shape=(self.out_features, self.in_features),
        )

    def dense(self, dtype):
        """Decode through the upstream layout, including codebook and rotation."""
        from comfy_kitchen.tensor import AsymW4A8Int8Layout

        return AsymW4A8Int8Layout.dequantize(self.weight, self.params(dtype))

    def forward(self, x):
        """Project with Comfy-Kitchen or fall back to per-layer dense decoding."""
        from comfy_kitchen.tensor import QuantizedTensor

        if not self._fallback:
            try:
                weight = QuantizedTensor(
                    self.weight, "AsymW4A8Int8Layout", self.params(x.dtype)
                )
                return torch.nn.functional.linear(x, weight, self.bias)
            except (NotImplementedError, RuntimeError) as exc:
                # Never hide an out-of-memory failure behind another allocation.
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                self._fallback = True
                print(f"[Prompt Refiner] W4A8 dense per-layer fallback: {exc}")
        return torch.nn.functional.linear(x, self.dense(x.dtype), self.bias)


def packed_shape(f, keys, key, info):
    """Recover original matrix dimensions without treating packed bytes as columns."""
    shape = tuple(f.get_slice(key).get_shape())
    if len(shape) != 2:
        raise ValueError(f"Packed linear weight must be a matrix: {key}")
    kind = info["format"]
    if kind in ("asym_w4a8_int8", "w6a8_int8"):
        relative = key + "_s_rel"
        if relative not in keys:
            raise ValueError(f"Missing grouped weight scales: {relative}")
        rows, groups = f.get_slice(relative).get_shape()
        return rows, groups * int(
            info.get("group_size", 32 if kind == "w6a8_int8" else 16)
        )
    original = info.get("orig_shape")
    if original is not None:
        original = tuple(original)
        if len(original) != 2 or any(type(n) is not int or n <= 0 for n in original):
            raise ValueError(f"Invalid original packed shape: {key}")
        return original
    return shape[0], shape[1] * 2


class PackedLinear(torch.nn.Module):
    """Keep INT4 ConvRot or NVFP4 codes resident; use native kernels or per-layer decode."""

    def __init__(
        self, weight, scale, scale2, kind, shape, rotation=0, input_scale=None
    ):
        """Register packed INT4 or NVFP4 buffers and validate layout parameters."""
        super().__init__()
        self.kind, self.rotation = kind, rotation
        self.out_features, self.in_features = shape
        for name, value in (
            ("weight", weight),
            ("scale", scale),
            ("scale2", scale2),
            ("input_scale", input_scale),
        ):
            self.register_buffer(name, value, persistent=False)
        self.register_buffer("bias", None, persistent=False)
        self._fallback = False
        self.params(torch.float32)

    @classmethod
    def from_checkpoint(cls, f, keys, key):
        """Load and validate packed INT4 ConvRot or NVFP4 checkpoint tensors."""
        info = _read_comfy_quant(f, keys, key[: -len(".weight")])
        kind = info["format"]
        shape = packed_shape(f, keys, key, info)
        weight = f.get_tensor(key)
        if weight.ndim != 2 or weight.dtype != (
            torch.int8 if kind == "convrot_w4a4" else torch.uint8
        ):
            raise ValueError(f"Invalid {kind} byte storage: {key}")

        def required(suffix):
            """Read a required companion tensor or report its missing key."""
            name = key + suffix
            if name not in keys:
                raise ValueError(f"Missing {kind} tensor: {name}")
            return f.get_tensor(name)

        scale = required("_scale")
        scale2 = None
        rotation = 0
        if kind == "convrot_w4a4":
            rotation = _rotation(
                {
                    "convrot": True,
                    "convrot_groupsize": info.get("convrot_groupsize", 256),
                },
                shape[1],
            )
            if int(info.get("quant_group_size", 64)) != 64 or weight.shape != (
                shape[0],
                shape[1] // 2,
            ):
                raise ValueError(f"Unsupported INT4 ConvRot packing/group size: {key}")
            if (
                scale.numel() != shape[0]
                or not torch.isfinite(scale.float()).all()
                or (scale.float() < 0).any()
            ):
                raise ValueError(f"Invalid INT4 row scales: {key}")
            scale = scale.float().reshape(-1)
        else:
            scale2 = required("_scale_2").float()
            if scale.dtype == torch.uint8:
                scale = scale.view(torch.float8_e4m3fn)
            rows, cols = weight.shape
            expected_scales = (
                ((rows + 127) // 128) * 128,
                (((cols * 2 // 16) + 3) // 4) * 4,
            )
            if (
                rows % 16
                or cols * 2 % 16
                or tuple(scale.shape) != expected_scales
                or scale.dtype != torch.float8_e4m3fn
            ):
                raise ValueError(
                    f"Invalid NVFP4 padded/swizzled block scales: {key}; expected {expected_scales}"
                )
            if (
                scale2.numel() != 1
                or not torch.isfinite(scale2).all()
                or (scale2 < 0).any()
            ):
                raise ValueError(f"Invalid NVFP4 global scale: {key}")
            if shape[0] > rows or shape[1] > 2 * cols:
                raise ValueError(
                    f"NVFP4 original dimensions exceed packed storage: {key}"
                )
            pre = key[: -len("weight")] + "pre_quant_scale"
            if pre in keys and not torch.all(f.get_tensor(pre) == 1):
                raise ValueError(
                    "Nontrivial NVFP4 pre_quant_scale is not supported; export un-smoothed weights."
                )
        inp = key[: -len("weight")] + "input_scale"
        return cls(
            weight,
            scale,
            scale2,
            kind,
            shape,
            rotation,
            f.get_tensor(inp) if inp in keys else None,
        )

    def params(self, dtype):
        """Build the selected quantization layout parameters from current buffers."""
        from comfy_kitchen.tensor import (
            TensorCoreConvRotW4A4Layout,
            TensorCoreNVFP4Layout,
        )

        if self.kind == "convrot_w4a4":
            return TensorCoreConvRotW4A4Layout.Params(
                scale=self.scale,
                orig_dtype=dtype,
                orig_shape=(self.out_features, self.in_features),
                convrot_groupsize=self.rotation,
                quant_group_size=64,
                linear_dtype="int4",
            )
        return TensorCoreNVFP4Layout.Params(
            scale=self.scale2,
            block_scale=self.scale,
            orig_dtype=dtype,
            orig_shape=(self.out_features, self.in_features),
        )

    def dense(self, dtype):
        """Decode packed weights and trim padding to the original matrix shape."""
        from comfy_kitchen.tensor import (
            TensorCoreConvRotW4A4Layout,
            TensorCoreNVFP4Layout,
        )

        layout = (
            TensorCoreConvRotW4A4Layout
            if self.kind == "convrot_w4a4"
            else TensorCoreNVFP4Layout
        )
        return layout.dequantize(self.weight, self.params(dtype))[
            : self.out_features, : self.in_features
        ]

    def forward(self, x):
        """Use eligible native kernels or decode the active layer for PyTorch."""
        from comfy_kitchen.tensor import QuantizedTensor, TensorCoreNVFP4Layout

        eligible = x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)
        if self.kind == "nvfp4":
            eligible = eligible and torch.cuda.get_device_capability(x.device) >= (
                10,
                0,
            )
        if eligible and not self._fallback:
            try:
                layout = (
                    "TensorCoreConvRotW4A4Layout"
                    if self.kind == "convrot_w4a4"
                    else "TensorCoreNVFP4Layout"
                )
                weight = QuantizedTensor(self.weight, layout, self.params(x.dtype))
                if self.kind == "nvfp4":
                    flat = x.reshape(-1, self.in_features)
                    packed, params = TensorCoreNVFP4Layout.quantize(flat)
                    out = torch.nn.functional.linear(
                        QuantizedTensor(packed, layout, params), weight, self.bias
                    )
                    self._last_path = "Comfy-Kitchen"
                    return out.reshape(*x.shape[:-1], self.out_features)
                result = torch.nn.functional.linear(x, weight, self.bias)
                self._last_path = "Comfy-Kitchen"
                return result
            except (NotImplementedError, RuntimeError) as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                self._fallback = True
                print(f"[Prompt Refiner] {self.kind} per-layer decode fallback: {exc}")
        self._last_path = "per-layer decode"
        return torch.nn.functional.linear(x, self.dense(x.dtype), self.bias)


class GGUFLinear(torch.nn.Module):
    """Decode the active packed GGUF layer, optionally permuting hybrid input activations."""

    def __init__(self, weight, input_permutation=None):
        """Store packed GGUF weights and an optional input permutation."""
        super().__init__()
        self.weight = weight
        self.register_buffer("input_permutation", input_permutation, persistent=False)
        self.out_features, self.in_features = weight.shape
        self.register_buffer("bias", None, persistent=False)
        self.fast = None

    def prepare(self, dtype):
        """Compile and compare a sample against Neo before allowing graph capture."""
        if self.fast is None:
            from .gguf_kernels import layout, project
            from backend.operations_gguf import dequantize_tensor

            w = self.weight
            self.fast = False
            kind = layout(w)
            if not (kind and w.is_cuda and dtype in (torch.float16, torch.bfloat16)):
                return False
            try:
                count = min(self.out_features, 16)
                sample = w.copy_with_data(w.data[:count * (w.data.size(0) // self.out_features)])
                sample.real_shape = torch.Size((count, self.in_features))
                x = torch.linspace(-1, 1, self.in_features, device=w.device, dtype=dtype)
                ref = dequantize_tensor(sample).to(dtype)
                actual = project(sample, x, kind)
                if torch.allclose(actual, ref @ x, rtol=0.02, atol=0.005):
                    self.fast = kind
            except Exception as exc:
                print(f"[Prompt Refiner] GGUF GEMV disabled: {exc}")
        return bool(self.fast)

    def forward(self, x):
        """Project with decoded GGUF weights, limiting temporary storage for large heads."""
        from backend.operations_gguf import dequantize_tensor

        if self.input_permutation is not None:
            x = x.index_select(-1, self.input_permutation)
        if (x.is_cuda and x.device == self.weight.device and x.numel() == self.in_features
                and self.prepare(x.dtype)):
            from .gguf_kernels import project
            out = project(self.weight, x, self.fast)
            return out if self.bias is None else out + self.bias
        # A Qwen3.5 9B vocabulary projection alone expands to ~2 GiB,
        # before the unpacker's temporaries. Slice Neo's baked block rows.
        if (x.is_cuda and self.out_features > 32768 and getattr(self.weight, "baked", False)
                and hasattr(self.weight, "copy_with_data")
                and self.weight.data.ndim == 2
                and self.weight.data.size(0) % self.out_features == 0):
            blocks = self.weight.data.size(0) // self.out_features
            parts = []
            for start, data in enumerate(self.weight.data.split(4096 * blocks)):
                chunk = self.weight.copy_with_data(data)
                chunk.real_shape = torch.Size((data.size(0) // blocks, self.in_features))
                bias = None if self.bias is None else self.bias[start * 4096:(start + 1) * 4096]
                parts.append(torch.nn.functional.linear(
                    x, dequantize_tensor(chunk, input=x).as_subclass(torch.Tensor).to(x.dtype), bias
                ))
            return torch.cat(parts, dim=-1)
        weight = (
            dequantize_tensor(self.weight, input=x)
            .as_subclass(torch.Tensor)
            .to(x.dtype)
        )
        return torch.nn.functional.linear(x, weight, self.bias)


class GGUFEmbedding(torch.nn.Module):
    """Keep only baked rows on device, sharing them with tied output projections."""

    def __init__(self, weight, dtype):
        """Wrap the baked table without allocating a dense copy."""
        super().__init__()
        self.projection = GGUFLinear(weight)
        self.dtype = dtype

    @property
    def weight(self):
        """Expose the table for model device checks."""
        return self.projection.weight

    def forward(self, ids):
        """Gather and decode just the requested tokens."""
        from .gguf_kernels import project
        if ids.device != self.weight.device or ids.dtype not in (torch.long, torch.int32):
            raise ValueError("Packed embedding IDs must be integer indices on the weight device")
        return project(self.weight, ids, self.projection.fast, self.dtype)
