import numpy as np
import pytest
from strata_kitchen.ple import PLEHash

def test_hash_history_and_eos():
    h=PLEHash(3,1,9,(1,3,5),(0,100),(97,89),200)
    # token 2: preceding token 1, then missing/EOS.
    assert h.indices([1,2])[1].tolist()==[(2^3)%97,100+(2^3^45)%89]
    t=[1,2,9,3,4,5]
    all=h.indices(t)
    assert np.array_equal(all,np.concatenate((h.indices(t[:3]),h.indices(t[3:],t[:3]))))
    assert all[3].tolist()==[(3^27)%97,100+(3^27^45)%89]

def test_uint64_and_bounds():
    h=PLEHash(2,1,0,(2**64-1,3),(0,),(101,),101)
    assert h.indices([2])[0,0]==(2*(2**64-1)%(2**64))%101
    with pytest.raises(ValueError):PLEHash(2,1,0,(1,2),(100,),(2,),101)
