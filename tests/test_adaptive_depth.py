from strata_kitchen.comfy.autonomous_benchmark import adaptive_depth

def test_adaptive_depth():
    assert adaptive_depth([])==2
    assert adaptive_depth([{"kept":1,"proposals":[2,3]}])==1
    assert adaptive_depth([{"kept":3,"proposals":[2,3]}]*2)==4
    assert adaptive_depth([{"kept":9,"proposals":list(range(8))}]*2)==8
