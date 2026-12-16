"""Report fastest qualified prompt runs without mixing context lengths."""
import math
import logging

log=logging.getLogger(__name__)

def best_results(report):
    output=[]
    for item in report.get("prompt_benchmarks",[]):
        if not isinstance(item,dict):continue
        runs=item.get("runs",[])
        for group in ("greedy","mtp"):
            eligible=[]
            for run in runs:
                kind=str(run.get("kind","")).lower()
                if group=="greedy" and ("greedy" not in kind or ("graph" in kind and run.get("same_as_greedy") is not True)):continue
                if group=="mtp" and ("mtp" not in kind or run.get("same_as_greedy") is not True):continue
                rate=run.get("decode_tokens_per_second")
                if isinstance(rate,(float,int)) and math.isfinite(rate) and rate>0:
                    eligible.append(run)
            if not eligible:continue
            best=max(eligible,key=lambda r:r["decode_tokens_per_second"])
            tried=best.get("draft_tried",0)
            output.append({"prompt_tokens":item.get("prompt_tokens",len(item.get("prompt_ids",[]))),
                "generated_tokens":len(best.get("generated_ids",[])),"kind":best.get("kind"),
                "mode":best.get("mode"),"decode_tps":best["decode_tokens_per_second"],
                "prefill_tps":best.get("prefill_tokens_per_second"),
                "best_prefill_tps":max((r["prefill_tokens_per_second"] for r in eligible if isinstance(r.get("prefill_tokens_per_second"),(int,float)) and math.isfinite(r["prefill_tokens_per_second"])),default=None),
                "acceptance":best.get("draft_accepted",0)/tried if tried else None,
                "exact":best.get("same_as_greedy")})
    return output

def log_best(report):
    rows=best_results(report)
    report["best_prompt_results"]=rows
    if not rows:return
    log.warning("Strata BEST RESULTS (fastest decode per prompt; MTP requires exact greedy match)")
    for r in rows:
        pre=r["prefill_tps"]
        prefill=f"{pre:.2f}" if isinstance(pre,(float,int)) else "n/a"
        peak=r["best_prefill_tps"]
        best_prefill=f"{peak:.2f}" if isinstance(peak,(float,int)) else "n/a"
        acc=f'{100*r["acceptance"]:.1f}%' if r["acceptance"] is not None else "n/a"
        log.warning("  ctx=%s gen=%s %s | decode %.2f t/s | prefill %s t/s (best %s) | accept %s | exact %s | %s",
                    r["prompt_tokens"],r["generated_tokens"],r["kind"],r["decode_tps"],prefill,best_prefill,acc,
                    "yes" if r["exact"] is True else "reference",r["mode"])
