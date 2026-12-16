from strata_kitchen.comfy.console_results import best_results

def test_best_ignores_nonexact_and_keeps_context():
    def run(kind,rate,exact=None):
        return dict(kind=kind,decode_tokens_per_second=rate,same_as_greedy=exact,generated_ids=[1,2])
    report={"prompt_benchmarks":[{"prompt_tokens":32,"runs":[run("greedy",20),run("mtp",50,True),run("mtp",100,False)]},{"prompt_tokens":4096,"runs":[run("mtp",30,True)]}]}
    rows=best_results(report)
    assert [(r["prompt_tokens"],r["decode_tps"]) for r in rows]==[(32,20),(32,50),(4096,30)]
