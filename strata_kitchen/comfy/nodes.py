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


class StrataKitchenQualification:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "cycles": ("INT", {"default": 3, "min": 1, "max": 10}),
            "iterations": ("INT", {"default": 200, "min": 10, "max": 2000}),
            "repeats": ("INT", {"default": 5, "min": 1, "max": 10}),
            "allocator_mode": (["both_standalone", "active_only"],),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report_path", "status")
    FUNCTION = "execute"
    CATEGORY = "Strata Kitchen/Diagnostics"
    OUTPUT_NODE = True
    DESCRIPTION = ("Run all standalone tests, microbenchmarks and live native memory tests. "
                   "Saves one JSON report. Use an idle workflow; native admission can evict idle models.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def execute(self, cycles, iterations, repeats, allocator_mode):
        import folder_paths
        from comfy.utils import ProgressBar
        from .qualification import run_report
        progress = ProgressBar(11 if allocator_mode == "both_standalone" else 8)
        path, report = run_report(folder_paths.get_output_directory(), cycles=cycles,
                                  iterations=iterations, repeats=repeats,
                                  allocator_mode=allocator_mode,
                                  progress=progress.update_absolute)
        status = report["status"]
        summary = f"{status.upper()} — {len(report['stages'])} stages. Upload: {path}"
        return {"ui": {"text": [summary]}, "result": (str(path), status)}


NODE_CLASS_MAPPINGS = {
    "StrataKitchenMemoryProbe": StrataKitchenMemoryProbe,
    "StrataKitchenQualification": StrataKitchenQualification,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "StrataKitchenMemoryProbe": "Strata Kitchen — Native Memory Probe",
    "StrataKitchenQualification": "Strata Kitchen — Test & Benchmark",
}
