"""Optional single-token Qwen3.5 draft head for paired verification."""

import torch
from torch import nn

from .checkpoints import open_checkpoint
from .quantization import QuantLinear, _load_quantized
from .qwen35 import DecoderLayer, RMSNorm


class DraftHead(nn.Module):
    """Project the previous target hidden state and the newly sampled embedding."""

    def __init__(self, config):
        """Create the one-layer draft architecture with checkpoint-compatible names."""
        super().__init__()
        width = config.hidden_size
        self.pre_fc_norm_embedding = RMSNorm(width, config.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(width, config.rms_norm_eps)
        self.fc = nn.Linear(2 * width, width, bias=False)
        self.layers = nn.ModuleList([DecoderLayer(config, -1)])
        self.norm = RMSNorm(width, config.rms_norm_eps)

    def forward(self, embedding, hidden, position, cache):
        """Predict the next hidden vector using the draft layer's own attention history."""
        x = self.fc(torch.cat((self.pre_fc_norm_embedding(embedding),
                               self.pre_fc_norm_hidden(hidden)), dim=-1))
        return self.norm(self.layers[0](x, position, cache))

    @classmethod
    def load(cls, model, device):
        """Read only the optional MTP weights, preserving INT8 ConvRot projections."""
        with torch.device("meta"):
            head = cls(model.config)
        embedding = model.model.embed_tokens
        dtype = getattr(embedding, "output_dtype", embedding.weight.dtype)
        with open_checkpoint(model._pr_mtp_path) as f:
            keys = set(f.keys())
            for name, expected in head.state_dict().items():
                key = "mtp." + name
                if key not in keys or tuple(f.get_slice(key).get_shape()) != expected.shape:
                    raise ValueError(f"Missing or incompatible draft tensor {key}")
                path, _, attr = name.rpartition(".")
                layer = head.get_submodule(path)
                if isinstance(layer, nn.Linear) and f.get_slice(key).get_dtype() == "I8":
                    quant = _load_quantized(f, keys, key)
                    if not isinstance(quant, tuple):
                        raise ValueError(f"Unsupported draft quantization for {key}")
                    parent, _, child = path.rpartition(".")
                    setattr(head.get_submodule(parent), child, QuantLinear(*quant, autotune_int8=False))
                else:
                    tensor = f.get_tensor(key)
                    if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        raise ValueError(f"Unsupported draft dtype for {key}")
                    setattr(layer, attr, nn.Parameter(tensor.to(dtype), requires_grad=False))
        return head.eval().to(device)
