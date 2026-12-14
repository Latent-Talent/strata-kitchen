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
            "profile": (["q81_phase5", "routed_phase4", "packed_phase3", "baseline", "full"], {"default": "q81_phase5"}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report_path", "status")
    FUNCTION = "execute"
    CATEGORY = "Strata Kitchen/Diagnostics"
    OUTPUT_NODE = True
    DESCRIPTION = ("Run Q8_1 grouped expert qualification or earlier regression profiles. "
                   "Saves one JSON report. Use an idle workflow; native admission can evict idle models.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def execute(self, cycles, iterations, repeats, allocator_mode, profile="q81_phase5"):
        import folder_paths
        from comfy.utils import ProgressBar
        from .qualification import run_report, stage_count
        progress = ProgressBar(stage_count(profile, allocator_mode))
        path, report = run_report(folder_paths.get_output_directory(), cycles=cycles,
                                  iterations=iterations, repeats=repeats,
                                  allocator_mode=allocator_mode, profile=profile,
                                  progress=progress.update_absolute)
        status = report["status"]
        summary = f"{status.upper()} — {len(report['stages'])} stages. Upload: {path}"
        return {"ui": {"text": [summary]}, "result": (str(path), status)}


class StrataKitchenCheckpointBenchmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "model_path":("STRING",{"default":"~/ComfyUI/models/LLM/Qwen4-Unbound/IQ4_XS/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf"}),
            "layers":("STRING",{"default":"auto"}),
            "iterations":("INT",{"default":50,"min":1,"max":200}),
            "repeats":("INT",{"default":3,"min":1,"max":5}),
            "include_fused":("BOOLEAN",{"default":False}),
            "profile":(["model","components","sequence","isolated"],{"default":"model"}),
            "bank_limit":("INT",{"default":0,"min":0,"max":256}),
        }}
    RETURN_TYPES=("STRING","STRING")
    RETURN_NAMES=("report_path","status")
    FUNCTION="execute"
    CATEGORY="Strata Kitchen/Diagnostics"
    OUTPUT_NODE=True
    DESCRIPTION="Connected short-context Qwen4 text model, actual GGUF PLE, packed dense/MTP components; sequence tests all expert-bank residency; isolated retains earlier single-bank test. Artificial inputs; not full LLM generation. Use idle ComfyUI."
    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return float("nan")
    def execute(self,model_path,layers,iterations,repeats,include_fused,profile="model",bank_limit=0):
        import folder_paths
        if profile=="model":
            from comfy.utils import ProgressBar
            from .model_benchmark import run_model,STAGES
            progress=ProgressBar(len(STAGES))
            path,report=run_model(folder_paths.get_output_directory(),model_path,iterations,repeats,include_fused,progress.update_absolute)
        elif profile=="components":
            from comfy.utils import ProgressBar
            from .component_benchmark import run_components,STAGES
            progress=ProgressBar(len(STAGES))
            path,report=run_components(folder_paths.get_output_directory(),model_path,iterations,repeats,include_fused,progress.update_absolute)
        elif profile=="sequence":
            from comfy.utils import ProgressBar
            from .checkpoint_sequence import run_sequence,STAGES
            progress=ProgressBar(len(STAGES))
            path,report=run_sequence(folder_paths.get_output_directory(),model_path,iterations,repeats,include_fused,bank_limit,progress.update_absolute)
        elif profile=="isolated":
            from .checkpoint_benchmark import run_checkpoint
            path,report=run_checkpoint(folder_paths.get_output_directory(),model_path,layers,iterations,repeats,include_fused)
        else:raise ValueError("Unknown checkpoint benchmark profile")
        return {"ui":{"text":[f"{report['status'].upper()} — upload {path}"]},"result":(str(path),report["status"])}


NODE_CLASS_MAPPINGS = {
    "StrataKitchenCheckpointBenchmark": StrataKitchenCheckpointBenchmark,
    "StrataKitchenMemoryProbe": StrataKitchenMemoryProbe,
    "StrataKitchenQualification": StrataKitchenQualification,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "StrataKitchenCheckpointBenchmark": "Strata Kitchen — Checkpoint Benchmark",
    "StrataKitchenMemoryProbe": "Strata Kitchen — Native Memory Probe",
    "StrataKitchenQualification": "Strata Kitchen — Test & Benchmark",
}
