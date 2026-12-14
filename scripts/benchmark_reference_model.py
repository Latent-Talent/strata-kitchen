"""Optional full-model reference run using a user-installed Qwen4-capable llama-bench.

Stop ComfyUI first. No installs, subprocess server, or automatic model changes.
Outputs one JSON, optionally containing a prior checkpoint report.
"""
import argparse,json,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
import tempfile,os
import hashlib

def run(a):
    binary=Path(a.binary).expanduser().resolve(strict=True)
    model=Path(a.model).expanduser().resolve(strict=True)
    if not binary.is_file() or not model.is_file():raise ValueError("Expected executable and GGUF file")
    def call(args,timeout):
        proc=subprocess.run([str(binary),*args],capture_output=True,text=True,timeout=timeout)
        return {"returncode":proc.returncode,"stdout":proc.stdout,"stderr":proc.stderr}
    help=call(["--help"],30)
    version=call(["--version"],30)
    if help["returncode"]!=0 or any(flag not in help["stdout"]+help["stderr"] for flag in ("--override-tensor","--n-prompt","--n-gen","--output")):
        raise RuntimeError("Expected compatible llama-bench build with tensor override support")
    args=["-m",str(model),"-p","512,2048","-n","128","-ngl",str(a.gpu_layers),"-ot","per_layer_token_embd=CPU","-t",str(a.threads),"-r",str(a.repeats),"-o","json"]
    start=time.perf_counter()
    result=call(args,a.timeout)
    report={"schema":"strata-reference-model-v1","scope":"external full-model llama-bench reference, not Strata Kitchen; MTP not measured",
            "model":model.name,"model_bytes":model.stat().st_size,"binary":binary.name,
            "version":version,"args":args,"elapsed_seconds":time.perf_counter()-start,"result":result,"status":"failed"}
    if result["returncode"]==0:
        try:
            rows=json.loads(result["stdout"])
            if not isinstance(rows,list) or not rows:raise ValueError("No benchmark rows")
            report.update(status="passed",benchmarks=rows)
        except ValueError as exc:report["error"]=str(exc)
    if a.checkpoint_report:report["checkpoint_report"]=json.loads(Path(a.checkpoint_report).expanduser().read_text())
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",required=True);p.add_argument("--model",required=True)
    p.add_argument("--gpu-layers",type=int,default=99);p.add_argument("--threads",type=int,default=16)
    p.add_argument("--repeats",type=int,default=3);p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--checkpoint-report");p.add_argument("--output",required=True)
    a=p.parse_args()
    try:report=run(a)
    except Exception as exc:report={"schema":"strata-reference-model-v1","status":"failed","error":str(exc)}
    report["finished_utc"]=datetime.now(timezone.utc).isoformat()
    out=Path(a.output).expanduser();out.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=out.parent,prefix=".reference-")
    try:
        with os.fdopen(fd,"w") as f:json.dump(report,f,indent=2,allow_nan=False)
        os.replace(tmp,out)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    print(f"{report['status']}: {out}")
    raise SystemExit(0 if report["status"]=="passed" else 1)
