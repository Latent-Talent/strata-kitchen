"""Explicit Strata Kitchen nodes. No global loader hooks."""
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
            "repeats":("INT",{"default":2,"min":1,"max":5}),
            "include_fused":("BOOLEAN",{"default":True}),
            "profile":(["native_integration","native_integration_fp32","native_integration_q81","long_context","streamline","stride","parity","optimization","comprehensive","quick","exhaustive","prompts","model","components","sequence","isolated"],{"default":"native_integration"}),
            "bank_limit":("INT",{"default":0,"min":0,"max":256}),
        },"optional":{
            "prompt":("STRING",{"default":"Explain why the sky is blue in three short sentences.","multiline":True}),
            "max_new_tokens":("INT",{"default":512,"min":1,"max":1024}),
            "run_suite":("BOOLEAN",{"default":True}),
            "temperature":("FLOAT",{"default":0.0,"min":0.0,"max":2.0,"step":0.1}),
        }}
    RETURN_TYPES=("STRING","STRING")
    RETURN_NAMES=("report_path","status")
    FUNCTION="execute"
    CATEGORY="Strata Kitchen/Diagnostics"
    OUTPUT_NODE=True
    DESCRIPTION="Load once, qualify packed execution, GDN windows, chunked prefill, MTP K1/2/4/8 and prefix commit. Parity default compares old and optimized runtime. Bounded context; use idle ComfyUI."
    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return float("nan")
    def execute(self,model_path,layers,iterations,repeats,include_fused,profile="native_integration",bank_limit=0,prompt="Explain why the sky is blue in three short sentences.",max_new_tokens=512,run_suite=True,temperature=0.0):
        import folder_paths
        if profile in ("native_integration","native_integration_fp32","native_integration_q81","long_context","streamline","stride","parity","optimization","quick","comprehensive","exhaustive","prompts"):
            from comfy.utils import ProgressBar
            from .model_benchmark import run_model,PROMPT_STAGES,AUTONOMOUS_STAGES
            progress=ProgressBar(len(PROMPT_STAGES if profile=="prompts" else AUTONOMOUS_STAGES))
            options={"prompt":prompt,"max_new":max_new_tokens,"run_suite":run_suite,"temperature":temperature}
            if profile!="prompts":options["profile"]=profile
            path,report=run_model(folder_paths.get_output_directory(),model_path,iterations,repeats,include_fused,progress.update_absolute,prompt_options=options)
        elif profile=="model":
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
        messages=[f"{report['status'].upper()} — upload {path}"]
        for item in report.get("prompt_benchmarks",[]):
            for run in item["runs"]:
                if run["repeat"]!=0:continue
                rate=run["decode_tokens_per_second"]
                rate_text=f"{rate:.2f} t/s" if rate is not None else "no decode rate"
                messages.append(f"{item['prompt']}\n[{run['mode']} / {run['kind']} / {rate_text}]\n{run['response']}")
        return {"ui":{"text":messages},"result":(str(path),report["status"])}


class StrataKitchenQwen4Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model_path":("STRING",{"default":"~/ComfyUI/models/LLM/Qwen4-Unbound/IQ4_XS/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf"}),}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "Strata Kitchen"
    DESCRIPTION = "Qwen4 GGUF text only. Connect to Generate Text with sampling off. MTP auto selects K4."

    @classmethod
    def IS_CHANGED(cls, model_path):
        from ..checkpoint import split_paths
        return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in split_paths(model_path))

    def load(self, model_path):
        from .clip_loader import load_clip
        return (load_clip(model_path),)


NODE_CLASS_MAPPINGS = {
    "StrataKitchenQwen4Loader": StrataKitchenQwen4Loader,
    "StrataKitchenCheckpointBenchmark": StrataKitchenCheckpointBenchmark,
    "StrataKitchenMemoryProbe": StrataKitchenMemoryProbe,
    "StrataKitchenQualification": StrataKitchenQualification,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "StrataKitchenQwen4Loader": "Strata Kitchen — Load Qwen4 CLIP (GGUF)",
    "StrataKitchenCheckpointBenchmark": "Strata Kitchen — Checkpoint Benchmark",
    "StrataKitchenMemoryProbe": "Strata Kitchen — Native Memory Probe",
    "StrataKitchenQualification": "Strata Kitchen — Test & Benchmark",
}
