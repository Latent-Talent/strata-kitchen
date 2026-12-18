"""Exercise the loader adapter without importing CUDA, Torch or ComfyUI."""
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


class Clip:
    def __init__(self, no_init):
        assert no_init


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.preview = []
        self.mm = Mock()
        self.mtp = Mock(side_effect=self.run_tokens)
        self.greedy = Mock(side_effect=self.run_tokens)
        sd = NS(CLIP=Clip)
        modules = {
            "torch": NS(no_grad=lambda: (lambda fn: fn), cuda=NS(device=lambda d: nullcontext())),
            "comfy": NS(sd=sd, model_management=self.mm),
            "comfy.sd": sd, "comfy.model_management": self.mm,
            "comfy.text_encoders.token_stream": NS(
                report_generated_tokens=lambda ids: self.preview.append(ids[:])),
            "fake.tokenizer": NS(build_tokenizer=Mock(), encode_chat=Mock(return_value=("chat",[1,2]))),
            "fake.comfy.autonomous_benchmark": NS(generate_window=self.mtp),
            "fake.comfy.graph_greedy": NS(generate_graph_greedy=self.greedy),
        }
        scope = patch.dict(sys.modules, modules)
        scope.start()
        self.addCleanup(scope.stop)
        path = Path(__file__).resolve().parents[1] / "strata_kitchen/comfy/clip_loader.py"
        spec = spec_from_file_location("fake.comfy.clip_loader", path)
        self.api = module_from_spec(spec)
        spec.loader.exec_module(self.api)
        model = NS(compute_device="cuda", max_context=8192, raw_bytes=100)
        self.owner = Mock(model=model, patches={})
        self.owner.loaded_size.return_value = 100
        self.owner.clone.return_value = self.owner
        self.clip = self.api.StrataClip(self.owner, Mock(), {99})
        self.tokens = self.clip.tokenize("hi", images=[], videos=[], audios=[])

    @staticmethod
    def run_tokens(*args, on_tokens, **kwargs):
        on_tokens((3,))
        on_tokens((4, 5))
        return {"generated_ids":[3,4,5], "decode_tokens_per_second":100}

    def test_preview_and_clone(self):
        state = NS(metadata={})
        self.assertEqual(self.clip.generate(self.tokens, state=state), [3,4,5])
        self.assertEqual(self.preview, [[3], [3,4,5]])
        self.assertEqual(self.mtp.call_args.kwargs["depth"], 4)
        clone = self.clip.clone()
        self.assertIs(self.clip.lock, clone.lock)
        self.assertEqual(clone.generate(self.tokens, mtp=False), [3,4,5])
        self.greedy.assert_called_once()
        with self.assertRaises(ValueError):
            self.clip.generate(self.tokens, state=state)

    def test_invalid_inputs_before_admission(self):
        for kw in (dict(do_sample=True), dict(max_length=8191), dict(mtp="tree2s1")):
            with self.assertRaises(ValueError):
                self.clip.generate(self.tokens, **kw)
        with self.assertRaises(ValueError):
            self.clip.tokenize("x", images=[object()])
        self.mm.load_models_gpu.assert_not_called()

    def test_raw_and_interruption(self):
        self.clip.tokenizer.encode.return_value = [8,9]
        self.assertEqual(self.clip.tokenize("raw", skip_template=True)["qwen4"][0][0], (8,1.0))
        self.mm.throw_exception_if_processing_interrupted.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.clip.generate(self.tokens)
        self.mtp.assert_not_called()

    def test_refault_and_residency_guard(self):
        raw = Mock(device="cuda")
        raw.numel.return_value = 10
        bank = Mock()
        bank.weight.numel.return_value = 10
        self.owner.model.blocks = []
        self.owner.model.head = NS(bank=bank)
        ops = NS(CastBiasWeightContext=Mock(return_value=nullcontext((raw, None))))
        sys.modules["comfy.ops"] = sys.modules["comfy"].ops = ops
        self.api.torch.uint8 = object()
        self.api.torch.cuda.synchronize = Mock()
        self.owner.loaded_size.side_effect = [0, 100, 0, 0]
        self.clip.load_model()
        ops.CastBiasWeightContext.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "full native"):
            self.clip.load_model()
