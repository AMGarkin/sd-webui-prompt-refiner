"""Single-token operations on Forge Neo's baked GGUF records."""

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None


if triton is not None:
    @triton.jit
    def _project(X, W, Y, K: tl.constexpr, KIND: tl.constexpr, TILE: tl.constexpr,
                 LOOKUP: tl.constexpr, N: tl.constexpr):
        """Decode one output row in registers and optionally reduce against X."""
        i = tl.program_id(0)
        row = i
        if LOOKUP:
            row = tl.load(X + i)
            row = tl.where((row >= 0) & (row < N), row, 0)
        acc = tl.full((TILE,), 0, tl.float32)
        for start in range(0, K, TILE):
            j = start + tl.arange(0, TILE)
            pos = row * K + j
            group = j // 32 % 8
            lane = j % 32
            if KIND == 8:
                ptr = W + pos // 32 * 34
                scale = tl.load(ptr.to(tl.pointer_type(tl.float16)))
                val = scale * tl.load(ptr + 2 + lane).to(tl.int8).to(tl.float16)
            elif KIND == 4:
                ptr = W + pos // 256 * 160
                scales = ptr.to(tl.pointer_type(tl.float16))
                scale = tl.load(scales + group)
                offset = tl.load(scales + 8 + group)
                bits = tl.load(ptr + 32 + j % 256 // 2)
                val = scale * ((bits >> (j % 2 * 4)) & 15).to(tl.float16) - offset
            elif KIND == 5:
                ptr = W + pos // 256 * 176
                scales = ptr.to(tl.pointer_type(tl.float16))
                lo = tl.load(ptr + 4 + group % 4)
                mn = tl.load(ptr + 8 + group % 4)
                hi = tl.load(ptr + 12 + group % 4)
                scale = tl.load(scales) * tl.where(group < 4, lo & 63,
                    (hi & 15) | ((lo >> 2) & 48)).to(tl.float16)
                offset = tl.load(scales + 1) * tl.where(group < 4, mn & 63,
                    (hi >> 4) | ((mn >> 2) & 48)).to(tl.float16)
                low = tl.load(ptr + 48 + group // 2 * 32 + lane)
                high = tl.load(ptr + 16 + lane)
                q = ((low >> (group % 2 * 4)) & 15) | (((high >> group) & 1) << 4)
                val = scale * q.to(tl.float16) - offset
            else:
                ptr = W + pos // 256 * 210
                half = group // 4
                low = tl.load(ptr + half * 64 + group % 2 * 32 + lane)
                high = tl.load(ptr + 128 + half * 32 + lane)
                q = ((low >> (group % 4 // 2 * 4)) & 15) | (((high >> (group % 4 * 2)) & 3) << 4)
                scale = tl.load((ptr + 208).to(tl.pointer_type(tl.float16)))
                factor = tl.load(ptr + 192 + j % 256 // 16).to(tl.int8)
                val = (scale * factor.to(tl.float16)) * (q.to(tl.float16) - 32.)
            if LOOKUP:
                tl.store(Y + i * K + j, val)
            else:
                acc += tl.load(X + j).to(tl.float32) * val.to(X.dtype.element_ty).to(tl.float32)
        if not LOOKUP:
            tl.store(Y + i, tl.sum(acc, 0))


def layout(weight):
    """Validate the block stride, scale type and row alignment before pointer arithmetic."""
    spec = {"Q4_K": (4, 256, 160), "Q5_K": (5, 256, 176),
            "Q6_K": (6, 256, 210), "Q8_0": (8, 32, 34)}
    name = getattr(getattr(weight, "tensor_type", None), "name", None)
    if (triton is None or name not in spec or not getattr(weight, "baked", False)
            or weight.computation_dtype != torch.float16 or len(weight.shape) != 2):
        return None
    kind, block, stride = spec[name]
    n, k = weight.shape
    data = weight.data
    if (not n or not k or k % 256 or n * k >= 2**31 or data.dtype not in (torch.int8, torch.uint8)
            or data.shape != (n * k // block, stride) or not data.is_contiguous()):
        return None
    return kind


def project(weight, x, kind, dtype=None):
    """Launch a fused GEMV or gather packed embedding rows without a dense table."""
    n, k = weight.shape
    lookup = dtype is not None
    rows = x.numel() if lookup else n
    from .quantization import graph_gemv_buffers
    shape = (*x.shape, k) if lookup else (*x.shape[:-1], n)
    buffers = graph_gemv_buffers.get()
    if buffers is None:
        out = torch.empty(shape, device=x.device, dtype=dtype or x.dtype)
    else:
        # cudaMallocAsync capture allocations fail Triton's pointer validation.
        key = (id(weight), lookup, x.shape)
        if key not in buffers:
            buffers[key] = (x.new_empty(x.shape), x.new_empty(shape, dtype=dtype or x.dtype))
        staging, out = buffers[key]
        x = staging.copy_(x)
    tile = 1024 if k % 1024 == 0 else 256
    with torch.cuda.device(x.device):
        _project[(rows,)](x.contiguous(), weight.data.view(torch.uint8), out, k, kind,
                          tile, lookup, n if lookup else 0, num_warps=4, enable_fp_fusion=False)
    return out
