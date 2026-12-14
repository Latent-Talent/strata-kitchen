import pytest
import torch

from strata_kitchen import gdn_step_out
from test_gdn import inputs, reference

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("heads", [(2, 4), (16, 32), (16, 48)])
@pytest.mark.parametrize("pairing", ["grouped", "tiled"])
@pytest.mark.parametrize("layout", ["strata", "head_major"])
def test_gdn_cuda_repeated(cuda_extension, heads, pairing, layout):
    initial, q, k, v, gate, beta, out = inputs(*heads, device=cuda_extension)
    state = initial if layout == "strata" else initial.transpose(0, 1).contiguous()
    ref_state = initial.clone()
    for _ in range(5):
        expected, result = reference(ref_state, q, k, v, gate, beta, pairing)
        ref_state = expected.float()
        gdn_step_out(state, q, k, v, gate, beta, out, pairing=pairing,
                     layout=layout, backend="strata")
        actual = state if layout == "strata" else state.transpose(0, 1)
        torch.testing.assert_close(actual, ref_state, atol=5e-6, rtol=5e-6)
        torch.testing.assert_close(out, result.float(), atol=5e-6, rtol=5e-6)


def test_direct_mutation_validation(cuda_extension):
    state, q, k, v, gate, beta, out = inputs(device=cuda_extension)
    original = state.clone()
    op = torch.ops.strata_kitchen.gdn_step_out
    with pytest.raises(RuntimeError, match="overlaps"):
        op(state, q, k, v, gate, beta, state[0], True, False)
    with pytest.raises(RuntimeError, match="FP32"):
        op(state, q.half(), k, v, gate, beta, out, True, False)
    with pytest.raises(RuntimeError, match="geometry"):
        op(state, q, k, v, gate, beta, out, True, True)
    torch.testing.assert_close(state, original, atol=0, rtol=0)


def test_gdn_stream(cuda_extension):
    state, q, k, v, gate, beta, out = inputs(device=cuda_extension)
    initial = state.clone()
    stream = torch.cuda.Stream(device=cuda_extension)
    stream.wait_stream(torch.cuda.current_stream(cuda_extension))
    with torch.cuda.stream(stream):
        v.mul_(2)
        gdn_step_out(state, q, k, v, gate, beta, out, pairing="grouped", backend="strata")
        observed = out.clone()
    torch.cuda.current_stream(cuda_extension).wait_stream(stream)
    expected, result = reference(initial, q, k, v, gate, beta, "grouped")
    torch.testing.assert_close(state, expected.float(), atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(observed, result.float(), atol=5e-6, rtol=5e-6)


def test_gdn_no_live_tensor_growth(cuda_extension):
    args = inputs(device=cuda_extension)
    def call():
        gdn_step_out(*args, pairing="grouped", backend="strata")
    call()
    torch.cuda.synchronize(cuda_extension)
    before = torch.cuda.memory_allocated(cuda_extension)
    for _ in range(200):
        call()
    torch.cuda.synchronize(cuda_extension)
    assert torch.cuda.memory_allocated(cuda_extension) == before


def test_gdn_graph_replay_updates_state(cuda_extension):
    state, q, k, v, gate, beta, out = inputs(device=cuda_extension)
    initial = state.clone()
    stream = torch.cuda.Stream(device=cuda_extension)
    stream.wait_stream(torch.cuda.current_stream(cuda_extension))
    with torch.cuda.stream(stream):
        for _ in range(3):
            gdn_step_out(state, q, k, v, gate, beta, out, pairing="grouped", backend="strata")
    torch.cuda.current_stream(cuda_extension).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            torch.ops.strata_kitchen.gdn_step_out(state, q, k, v, gate, beta, out, True, False)
        state.copy_(initial)
        ref_state = initial.clone()
        for factor in (1., 0.5, -2.):
            v.mul_(factor)
            expected, result = reference(ref_state, q, k, v, gate, beta, "grouped")
            ref_state = expected.float()
            graph.replay()
            torch.testing.assert_close(state, ref_state, atol=5e-6, rtol=5e-6)
            torch.testing.assert_close(out, result.float(), atol=5e-6, rtol=5e-6)
    finally:
        torch.cuda.synchronize(cuda_extension)
        graph.reset()
