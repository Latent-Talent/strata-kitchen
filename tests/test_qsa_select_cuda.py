import pytest
import torch
from strata_kitchen.comfy.qsa import select_native,select_tokens

@pytest.mark.cuda
@pytest.mark.parametrize("first,budget",[(1,16),(15,16),(2047,2048),(4093,2048)])
@pytest.mark.parametrize("ties",[False,True])
def test_strata_radix_selection(cuda_extension,first,budget,ties):
    d=cuda_extension
    n=8;g=(first+n-1)//4
    q=torch.randn(n,4,128,device=d)
    p=torch.randn(g,128,device=d)
    if ties:p.zero_()
    a,av=select_native(q,p,first,budget)
    b,bv=select_tokens(q,p,list(range(first,first+n)),budget)
    for i in range(n):
        assert torch.equal(a[i][av[i]],b[i][bv[i]])
