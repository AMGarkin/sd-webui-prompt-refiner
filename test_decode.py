"""Run with Forge's Python using python -m unittest test_decode."""

import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from prompt_refiner_lib.decode import _draft_projection, _prepare, generate
from prompt_refiner_lib.mtp import DraftHead
from prompt_refiner_lib.checkpoints import is_supported, open_checkpoint
from prompt_refiner_lib.quantization import GPTQLinear, Int8Embedding, QuantLinear, _hadamard, quantize_table
from prompt_refiner_lib.qwen35 import Qwen35Config, Qwen35ForCausalLM
from prompt_refiner_lib.sampling import DecodePenalties, sampling_kwargs
from prompt_refiner_lib.models import build_model


class QwenFamilyTests(unittest.TestCase):
    """Cover the shared decoder, tied tables and packing across standard attention models."""

    def test_penalties(self):
        """Match Transformers on repeated prompt and output IDs, including negative scores."""
        from transformers import RepetitionPenaltyLogitsProcessor
        history = torch.tensor([[1, 2, 1]])
        options = sampling_kwargs(0.7, 0.8, 20, 0, 1.2, 1.5, 3)
        penalties = DecodePenalties(history, 8, options)
        scores = torch.arange(-4, 4).view(1, -1).float()
        for value in (5, 5, 1, 3, 0):
            expected = RepetitionPenaltyLogitsProcessor(1.2)(history, scores)
            expected = options["logits_processor"][0](history, expected)
            torch.testing.assert_close(penalties.apply(scores), expected)
            token = torch.tensor([[value]])
            penalties.record(token)
            history = torch.cat((history, token), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_standard_attention(self):
        """Compare cached Qwen2 and Qwen3 logits against eager decoding across prompt resets."""
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
        for config_cls, cls in ((Qwen2Config, Qwen2ForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            config = config_cls(vocab_size=512, hidden_size=128, intermediate_size=256,
                                num_hidden_layers=2, num_attention_heads=4, head_dim=32,
                                num_key_value_heads=2, use_sliding_window=False)
            model = cls(config).eval().cuda()
            for length in (30, 7):
                ids = torch.arange(length, device="cuda").view(1, -1)
                graph, logits = _prepare(model, ids, 32)
                ref = model(ids)
                for _ in range(6):
                    token = logits.argmax(-1, keepdim=True)
                    logits = graph.run(token)
                    ref = model(token, past_key_values=ref.past_key_values)
                    torch.testing.assert_close(logits, ref.logits[:, -1], atol=0.0002, rtol=0.001)

    @torch.inference_mode()
    def test_packed_families(self):
        """Load tiny GPTQ checkpoints including biased Qwen2 projections and tied Qwen3 heads."""
        from safetensors.torch import save_file
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
        for family in ("Qwen3", "Qwen3-VL", "Qwen2.5-VL"):
            biased = family == "Qwen2.5-VL"
            config_cls, cls = ((Qwen2Config, Qwen2ForCausalLM) if biased
                               else (Qwen3Config, Qwen3ForCausalLM))
            config = config_cls(vocab_size=512, hidden_size=128, intermediate_size=256,
                                num_hidden_layers=1, num_attention_heads=4, head_dim=32,
                                num_key_value_heads=2, tie_word_embeddings=not biased)
            tensors = dict(cls(config).half().state_dict())
            if not biased:
                del tensors["lm_head.weight"]
            base = "model.layers.0.self_attn.q_proj"
            del tensors[base + ".weight"]
            tensors[base + ".qweight"] = torch.zeros(16, 128, dtype=torch.int32)
            tensors[base + ".qzeros"] = torch.full((1, 16), 0x77777777, dtype=torch.int32)
            tensors[base + ".scales"] = torch.full((1, 128), 0.125)
            tensors[base + ".g_idx"] = torch.zeros(128, dtype=torch.int32)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.safetensors"
                save_file(tensors, str(path))
                path.with_suffix(".config.json").write_text(json.dumps({
                    "tie_word_embeddings": not biased, "head_dim": 32}))
                model, _ = build_model(path, torch.float32, "Auto", "cpu", True, False,
                                       "Auto", family, None)
                layer = model.get_submodule(base)
                self.assertIsInstance(layer, GPTQLinear)
                expected = torch.full((1, 128), -128.)
                if biased:
                    expected += tensors[base + ".bias"].float()
                else:
                    self.assertIs(model.lm_head, model.model.embed_tokens.projection)
                torch.testing.assert_close(layer(torch.ones(1, 128)), expected)
                self.assertTrue(torch.isfinite(model(torch.tensor([[3, 1]])).logits).all())
                del layer, model


def small_model(device):
    """Build four representative hybrid layers without a downloaded checkpoint."""
    torch.manual_seed(42)
    config = Qwen35Config(hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
                          num_attention_heads=4, head_dim=128, num_key_value_heads=2,
                          linear_num_key_heads=2, linear_num_value_heads=4,
                          vocab_size=1024, pad_token_id=0, eos_token_id=1)
    return Qwen35ForCausalLM(config).eval().to(device)


class Stream:
    """Collect streamed token IDs after the prompt."""

    def __init__(self):
        """Start an empty stream."""
        self.events = []
        self.finished = False

    def put(self, value):
        """Keep prompt and token events separate."""
        self.events.append(value.flatten().tolist())

    def end(self):
        """Record completion."""
        self.finished = True


class GPTQTests(unittest.TestCase):
    """Validate packed checkpoint discovery, numerical accuracy and rejected layouts."""

    def setUp(self):
        """Create known INT4 values packed in input order with two groups."""
        self.base = "model.language_model.layers.0.linear_attn.in_proj_qkv"
        codes = torch.randint(0, 16, (256, 64), dtype=torch.int32)
        scales = torch.rand(2, 64).half()
        shifts = torch.arange(8).view(1, 8, 1) * 4
        self.packed = (codes.view(-1, 8, 64) << shifts).sum(1).int()
        self.scales = scales
        self.reference = ((codes.float() - 8) * scales.repeat_interleave(128, 0)).t()

    def test_checkpoint(self):
        """Detect hybrid GPTQ headers and check symmetric zero points before inference."""
        from safetensors.torch import save_file
        tensors = {"model.language_model.embed_tokens.weight": torch.ones(8, 256)}
        for base in (self.base, "model.language_model.layers.3.self_attn.q_proj"):
            tensors[base + ".qweight"] = self.packed.clone()
            tensors[base + ".scales"] = self.scales.clone()
            tensors[base + ".qzeros"] = torch.full((2, 8), -2004318072, dtype=torch.int32)
            tensors[base + ".g_idx"] = torch.arange(256, dtype=torch.int32) // 128
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(tensors, str(path))
            self.assertTrue(is_supported(path))
            key = self.base + ".weight"
            with open_checkpoint(path) as source:
                self.assertEqual(source.get_slice(key).get_shape(), (64, 256))
                layer = GPTQLinear.load(source, key)
                torch.testing.assert_close(layer.dense(torch.float32), self.reference)
            tensors[self.base + ".qzeros"][0, 0] = 0
            bad = path.with_name("bad.safetensors")
            save_file(tensors, str(bad))
            with open_checkpoint(bad) as source, self.assertRaisesRegex(ValueError, "symmetric"):
                GPTQLinear.load(source, key)
            del tensors[self.base + ".g_idx"]
            missing = path.with_name("missing.safetensors")
            save_file(tensors, str(missing))
            self.assertFalse(is_supported(missing))

    def test_tables(self):
        """Verify row-wise conversion across a chunk boundary, including zero rows."""
        for dtype in (torch.float16, torch.bfloat16):
            w = torch.randn(4099, 16, dtype=dtype)
            w[4096].zero_()
            codes, scales, group = quantize_table(w, "cpu")
            self.assertEqual(group, 0)
            self.assertEqual(codes.dtype, torch.int8)
            error = (codes.float() * scales[:, None] - w.float()).abs()
            self.assertTrue((error <= scales[:, None] * 0.501).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gptq_kernel(self):
        """Compare the packed GPU kernel with an independently unpacked projection."""
        layer = GPTQLinear(self.packed, self.scales).cuda()
        if not layer.use_triton:
            self.skipTest("Triton required")
        x = torch.randn(1, 1, 256)
        torch.testing.assert_close(layer(x.cuda()).cpu(), x @ self.reference.t(),
                                   atol=0.0001, rtol=0.0001)
        self.assertTrue(layer.use_triton)


class DecodeTests(unittest.TestCase):
    """Check graph state, streamed generation and fallback."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_graph_int8(self):
        """Check Triton graph replay with both native and cudaMallocAsync allocators."""
        from prompt_refiner_lib.quantization import _HAVE_TRITON, _TRITON, graph_gemv_buffers
        if not _HAVE_TRITON:
            self.skipTest("Triton required")
        model = small_model("cuda").half()
        codes = torch.randint(-64, 64, (1024, 512), device="cuda", dtype=torch.int8)
        model.lm_head = QuantLinear(codes, torch.full((1024,), 0.001, device="cuda"),
                                    0, autotune_int8=False)
        ids = torch.arange(20, device="cuda").view(1, -1)
        graph, _ = _prepare(model, ids, 32)
        self.assertIsNone(graph_gemv_buffers.get())
        self.assertTrue(_TRITON["state"])
        ref = model(ids)
        for token in ids[:, :3].split(1, dim=1):
            ref = model(token, past_key_values=ref.past_key_values)
            torch.testing.assert_close(graph.run(token), ref.logits[:, -1].float(),
                                       atol=0.025, rtol=0.01)

    def test_embeddings(self):
        """Check repeated IDs, multiple batches, scalar and row scales with and without ConvRot."""
        codes = torch.randint(-128, 128, (17, 64), dtype=torch.int8)
        ids = torch.tensor([[16, 0, 3], [3, 5, 16]])
        for scale in (torch.tensor(0.125).expand(17), torch.linspace(0, 1, 17)):
            for group in (0, 16):
                table = Int8Embedding(codes, scale, group, torch.bfloat16)
                dense = codes.float() * scale[:, None]
                if group:
                    dense = (dense.view(17, -1, group) @ _hadamard(group, "cpu")).reshape_as(codes)
                self.assertTrue(torch.equal(table(ids), dense.bfloat16()[ids]))
                self.assertEqual(table.weight.dtype, torch.int8)
                self.assertIs(table.weight, table.projection.weight)
                features = torch.randn(2, 64)
                torch.testing.assert_close(table.projection(features), features @ dense.t(),
                                           atol=0.0005, rtol=0.0001)

    def test_draft_projection(self):
        """Keep all target rows and share the draft prefix without allocating a second head."""
        codes = torch.zeros(65540, 4, dtype=torch.int8)
        codes[-1].fill_(1)
        head = QuantLinear(codes, torch.ones(len(codes)), 0)
        draft = _draft_projection(head)
        self.assertEqual(draft.weight.data_ptr(), head.weight.data_ptr())
        self.assertEqual(draft.scale.data_ptr(), head.scale.data_ptr())
        self.assertEqual(draft.out_features, 65536)
        self.assertEqual(head(torch.ones(1, 4)).argmax().item(), 65539)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_embedding_precision(self):
        """Check FP32 rotation accuracy and restore Forge's TF32 setting."""
        codes = torch.randint(-128, 128, (32, 512), dtype=torch.int8)
        scale = torch.rand(32)
        table = Int8Embedding(codes, scale, 256, torch.float32).cuda()
        ids = torch.tensor([[7, 31, 0, 7]], device="cuda")
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            dense = (codes.cuda().float() * scale.cuda()[:, None]).view(-1, 256)
            expected = (dense @ table.rotation).reshape_as(codes)[ids]
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.testing.assert_close(table(ids), expected)
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def test_cpu(self):
        """Route CPU generation through Transformers."""
        model = small_model("cpu")
        with patch.object(model, "generate") as original:
            mode = generate(model, {"input_ids": torch.tensor([[2]])},
                            {"max_new_tokens": 10}, lambda: False)
            self.assertEqual(mode, "Transformers")
            original.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_graph(self):
        """Compare every step to eager logits across reuse, growth and a shorter prompt."""
        model = small_model("cuda")
        previous = None
        for length in (14, 6, 250):
            ids = torch.randint(0, 1024, (1, length), device="cuda")
            graph, logits = _prepare(model, ids, 32)
            if length == 6:
                self.assertIs(previous, graph)
            if length == 250:
                self.assertIsNot(previous, graph)
            previous = graph
            ref = model(ids)
            for _ in range(10):
                token = logits.argmax(-1, keepdim=True)
                logits = graph.run(token)
                ref = model(token, past_key_values=ref.past_key_values)
                torch.testing.assert_close(logits, ref.logits[:, -1], atol=0.0005, rtol=0.001)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_unfused(self):
        """Check static PyTorch state updates without the optional native extension."""
        model = small_model("cuda")
        ids = torch.arange(20, device="cuda").view(1, -1)
        with patch.dict("sys.modules", {"comfy_kitchen": None}):
            graph, _ = _prepare(model, ids, 32)
        self.assertIsNone(graph.cache.fused)
        ref = model(ids)
        for token in ids[:, :4].split(1, dim=1):
            ref = model(token, past_key_values=ref.past_key_values)
            torch.testing.assert_close(graph.run(token), ref.logits[:, -1], atol=0.0005, rtol=0.001)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_pair(self):
        """Force both acceptance and rejection and check the next prefix after each."""
        model = small_model("cuda")
        ids = torch.arange(20, device="cuda").view(1, -1)
        if not _prepare(model, ids, 32)[0].cache.fused:
            self.skipTest("Fused DeltaNet required")
        with patch.object(DraftHead, "load", return_value=DraftHead(model.config).cuda()):
            graph, logits = _prepare(model, ids, 32, True)
        ref = model(ids)
        accepted = False
        for take in (True, False, False, True, True, False):
            token = logits.argmax(-1, keepdim=True)
            logits = graph.run(token, ref.past_key_values.length, accepted)
            ref = model(token, past_key_values=ref.past_key_values)
            torch.testing.assert_close(logits, ref.logits[:, -1], atol=0.0005, rtol=0.001)
            if take:
                ref = model(graph.guess, past_key_values=ref.past_key_values)
                logits = graph.logits[1:]
                torch.testing.assert_close(logits, ref.logits[:, -1], atol=0.0005, rtol=0.001)
            accepted = take
            graph.cache.hidden.copy_(graph.states[:, int(take):int(take) + 1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_stream(self):
        """Check seeded sampling, cancellation, EOS, explicit and automatic fallback."""
        model = small_model("cuda")
        enc = {"input_ids": torch.arange(20, device="cuda").view(1, -1)}
        opts = dict(max_new_tokens=8, eos_token_id=None,
                    **sampling_kwargs(0.7, 0.8, 20, 0.05, 1.1, 1.5, 20))

        def run(limit):
            """Generate with a deterministic seed and return streamed output."""
            torch.manual_seed(41)
            stream = Stream()
            mode = generate(model, enc, dict(opts, streamer=stream), lambda: len(stream.events) > limit)
            self.assertTrue(mode.startswith("CUDA graph"))
            self.assertTrue(stream.finished)
            return stream.events[1:]

        result = run(8)
        self.assertEqual(len(result), 8)
        self.assertEqual(run(3), result[:3])
        opts["eos_token_id"] = result[0]
        self.assertEqual(run(8), result[:1])
        opts["eos_token_id"] = None
        opts.update(stop_strings=["\nIdea:"], tokenizer=object())
        with patch("transformers.StopStringCriteria") as criterion:
            criterion.return_value.side_effect = lambda ids, scores: torch.tensor([ids.shape[1] == 22])
            self.assertEqual(run(8), result[:2])
        del opts["stop_strings"], opts["tokenizer"]
        with patch.object(model, "generate") as original:
            generate(model, enc, opts, lambda: False, "Transformers")
            with patch("prompt_refiner_lib.decode._prepare", side_effect=RuntimeError("test")):
                generate(model, enc, opts, lambda: False)
            self.assertEqual(original.call_count, 2)
