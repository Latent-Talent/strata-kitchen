"""Native weight leases for the FP32 reduction bridge. No ComfyUI import at discovery."""


def leased_moe_combine(bank, routing, out, *, ops=None, backend="native", reducer=None):
    """Use one native cast lease; return only caller-owned output.

    Synthetic FP32 bank shape [tokens * experts, hidden]. Never caches the
    cast tensor, its data pointer, or any view. The caller must already have
    admitted the model and selected the native execution device/stream.
    """
    if ops is None:
        import comfy.ops as ops
    if reducer is None:
        from ..ops import moe_combine_out as reducer
    if routing.ndim != 2 or out.ndim != 2 or routing.shape[0] != out.shape[0]:
        raise ValueError("Expected routing [T,K] and output [T,H]")
    t, k = routing.shape
    h = out.shape[1]
    if not callable(getattr(ops, "CastBiasWeightContext", None)):
        raise RuntimeError("Compatible native CastBiasWeightContext is required")
    with ops.CastBiasWeightContext(bank, input=None, dtype=out.dtype,
                                   device=out.device, bias_dtype=out.dtype,
                                   offloadable=True) as (weight, bias):
        if bias is not None or weight is None or weight.shape != (t * k, h):
            raise ValueError("Unsupported synthetic bank geometry or bias")
        # view, not reshape: never silently materialize a second weight bank.
        parts = weight.view(t, k, h)
        reducer(parts, routing, out, backend=backend)
        del parts, weight
    return out
