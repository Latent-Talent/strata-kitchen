"""Only an explicit diagnostic node is registered in Phase 2."""
import json
import logging

log = logging.getLogger(__name__)


class StrataKitchenMemoryProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "backend": (["strata", "native"],),
            "cycles": ("INT", {"default": 3, "min": 1, "max": 10}),
            "tokens": ("INT", {"default": 32, "min": 1, "max": 64}),
            "require_dynamic": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_json",)
    FUNCTION = "execute"
    CATEGORY = "Strata Kitchen/Diagnostics"
    OUTPUT_NODE = True
    DESCRIPTION = "Exercise native weight casting and reclamation on a small synthetic FP32 bank. No real model is accelerated."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def execute(self, backend, cycles, tokens, require_dynamic):
        from .probe import run_probe
        report = json.dumps(run_probe(backend=backend, cycles=cycles, tokens=tokens,
                                      require_dynamic=require_dynamic), indent=2)
        log.warning("[Strata Kitchen memory probe]\n%s", report)
        return {"ui": {"text": [report]}, "result": (report,)}


NODE_CLASS_MAPPINGS = {"StrataKitchenMemoryProbe": StrataKitchenMemoryProbe}
NODE_DISPLAY_NAME_MAPPINGS = {"StrataKitchenMemoryProbe": "Strata Kitchen — Native Memory Probe"}
