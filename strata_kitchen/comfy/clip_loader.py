"""Opt-in SM89 GGUF text generation for ComfyUI's Generate Text node."""
import logging
from threading import Lock
from time import perf_counter

import torch
import comfy.model_management as mm
import comfy.sd

from ..tokenizer import build_tokenizer, encode_chat

log = logging.getLogger(__name__)


def admit(patcher):
    model = patcher.model
    device = model.compute_device
    mm.load_models_gpu([patcher], memory_required=2 * 1024**3)
    if patcher.loaded_size() < model.raw_bytes:
        import comfy.ops as ops
        # Re-fault file-backed banks after native eviction before graph capture.
        for slab in [*model.blocks, model.head]:
            mm.throw_exception_if_processing_interrupted()
            with ops.CastBiasWeightContext(slab.bank, input=None, dtype=torch.uint8,
                    device=device, bias_dtype=torch.uint8, offloadable=True) as (raw, bias):
                if bias is not None or raw.device != device or raw.numel() != slab.bank.weight.numel():
                    raise RuntimeError("Invalid Qwen4 native slab lease")
            torch.cuda.synchronize(device)
    if patcher.loaded_size() < model.raw_bytes:
        raise RuntimeError("Strata Qwen4 needs full native weight residency for CUDA graphs")


class StrataClip(comfy.sd.CLIP):
    def __init__(self, patcher, tokenizer, stops, lock=None):
        super().__init__(no_init=True)
        self.patcher = patcher
        self.cond_stage_model = patcher.model
        self.tokenizer = tokenizer
        self.stops = frozenset(stops)
        self.lock = lock or Lock()
        self.tokenizer_options = {}
        self.tokenizer_metadata = {}
        self.layer_idx = None
        self.use_clip_schedule = False
        self.apply_hooks_to_conds = None

    def clone(self, disable_dynamic=False):
        if disable_dynamic:
            raise ValueError("Strata Qwen4 requires a dynamic patcher")
        return StrataClip(self.patcher.clone(), self.tokenizer, self.stops, self.lock)

    def add_patches(self, *args, **kwargs):
        raise NotImplementedError("Packed Strata Qwen4 weights cannot accept patches")

    def encode_from_tokens(self, *args, **kwargs):
        raise NotImplementedError("Strata Qwen4 currently supports text generation only")

    encode_from_tokens_scheduled = encode_from_tokens

    def tokenize(self, text, return_word_ids=False, **kwargs):
        for key in ("image", "images", "audio", "audios", "video", "videos"):
            media = kwargs.get(key)
            if media is not None and not (isinstance(media, (tuple, list, dict)) and not media):
                raise ValueError("Strata Qwen4 currently accepts text only")
        if kwargs.get("skip_template"):
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            _, ids = encode_chat(self.tokenizer, text, thinking=bool(kwargs.get("thinking")),
                                 system_prompt=kwargs.get("system_prompt"))
        return {"qwen4": [[(i, 1.0, j) if return_word_ids else (i, 1.0)
                            for j, i in enumerate(ids)]]}

    def decode(self, token_ids, skip_special_tokens=True):
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def load_model(self, tokens=None):
        admit(self.patcher)
        return self.patcher

    @torch.no_grad()
    def generate(self, tokens, do_sample=False, max_length=256, temperature=1., top_k=50,
                 top_p=.95, min_p=0., repetition_penalty=1., seed=None, presence_penalty=0.,
                 mtp=True, state=None):
        if do_sample or repetition_penalty != 1 or presence_penalty != 0:
            raise ValueError("Use Generate Text with sampling off and default penalties for Strata Qwen4")
        if mtp not in (True, False, "auto", "off", "4"):
            raise ValueError("Strata supports MTP auto, 4 or off")
        if state is not None and state.metadata:
            raise ValueError("Strata only supports single turns. Supply the full conversation in the prompt.")
        ids = [item[0] for item in tokens["qwen4"][0]]
        model = self.cond_stage_model
        if len(ids) < 2 or max_length < 1 or len(ids) + max_length > model.max_context:
            raise ValueError(f"Need at least two input tokens and prompt + output <= {model.max_context}")
        from .autonomous_benchmark import generate_window
        from .graph_greedy import generate_graph_greedy
        try:
            from comfy.text_encoders.token_stream import report_generated_tokens
        except ImportError:
            report_generated_tokens = None
        seen = []

        def emit(chunk):
            seen.extend(chunk)
            if report_generated_tokens:
                report_generated_tokens(seen)

        check = mm.throw_exception_if_processing_interrupted
        with self.lock, torch.cuda.device(model.compute_device):
            check()
            if self.patcher.patches:
                raise ValueError("Patched Strata weights are unsupported")
            self.load_model()
            args = (model, ids, self.stops, max_length, check)
            if mtp in (False, "off"):
                result = generate_graph_greedy(*args, on_tokens=emit)
            else:
                result = generate_window(*args, depth=4, commit="prefix", on_tokens=emit)
            if result["generated_ids"] != seen:
                raise RuntimeError("Strata preview and generation diverged")
            if state is not None:
                state.metadata["strata_single_turn"] = True
            log.info("Strata Qwen4 prompt=%d generated=%d decode=%.2f tok/s",
                     len(ids), len(seen), result["decode_tokens_per_second"] or 0.)
            return seen


@torch.no_grad()
def load_clip(path):
    import comfy.memory_management as memory
    import comfy.model_patcher as mp
    from ..checkpoint import Checkpoint
    from ..ops import load_extension
    from .checkpoint_sequence import host_available
    from .integration import configure_native
    from .qualification import _library
    from .qwen4_model import Qwen4TextModel

    device = torch.device(mm.get_torch_device())
    if (device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9)
            or not memory.aimdo_enabled or mp.CoreModelPatcher is not mp.ModelPatcherDynamic):
        raise RuntimeError("Strata Qwen4 requires SM89 CUDA and dynamic AIMDO")
    check = mm.throw_exception_if_processing_interrupted
    check()
    with torch.cuda.device(device):
        load_extension(_library()[0])
        checkpoint = Checkpoint(path)
        tokenizer, stops, _ = build_tokenizer(checkpoint)
        start = perf_counter()
        log.info("Strata Qwen4 assembling packed weights")
        model = Qwen4TextModel(checkpoint, device, check, host_available, tile_experts=True)
        model.enable_sparse_qsa(8192)
        configure_native(model)
        patcher = mp.CoreModelPatcher(model, device, torch.device("cpu"), fast_disk=True)
        if not patcher.is_dynamic():
            raise RuntimeError("Expected dynamic Qwen4 model owner")
        admit(patcher)
        model.own_tables(checkpoint, check, host_available)
        log.info("Strata Qwen4 ready in %.2fs", perf_counter() - start)
        return StrataClip(patcher, tokenizer, stops)
