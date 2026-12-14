# Sequential checkpoint benchmark

Based on actual report checkpoint-20261214T071202Z-59f0833d.json:
40 IQ4_XS base expert banks of 427,819,008 bytes each, 1 appended Q4_0
MTP block, Q8_0 dense weights and 11,520,258,048-byte IQ4_NL PLE table.
Earlier isolated layer probes (0/20/39) passed, each 416 MiB native
resident and fully reclaimed. The driver-free counter was identical
before/after that run. AIMDO residency is not Torch allocated memory.

The existing Checkpoint Benchmark node adds profile=sequence (default),
bank_limit=0 (all compatible base banks), and keeps isolated as the old
profile. Sequence ignores layers (applies only to isolated). One
checkpoint-sequence JSON is atomically updated after every stage and
individual bank/sweep. Seven stages:

1. Inventory and preflight: idle native dynamic AIMDO, SM89, conservative
   32 MiB alignment budget per bank, 3 GiB driver headroom and 8 GiB
   host headroom. No unrelated loaded models permitted.
2. Auxiliary rows: independent GGML Q8_0/Q4_0/IQ4_NL row decoder against
   gguf-py. Sample actual embedding, output, attention, MTP expert and
   MTP projection weights, 1/16/128/512 physical rows; selected dense
   row GEMV parity. PLE sampled physical-row CPU lookup and transfer
   only decoded selected rows to GPU. No token-to-hash mapping yet.
3. Pack every selected base expert bank once without requantizing,
   validate sampled rows via gguf oracle, one native model owner.
4. Cold admission: acquire each layer bank individually, sample native
   bytes, run one-token grouped FP32 expert computation, release lease,
   log each resident size. Verify aggregate native loaded bytes >= raw
   bank bytes before claiming simultaneous residency. Compare three
   sampled layers against independent CPU FP64 dot reference.
5. Warm repeated module sweeps: independent artificial hidden states
   and actual router weights per layer; 1/4/16/64 tokens, FP32 and
   full-group DP4A, optional fused8/fused16. One warm sweep and up to
   five timed sweeps per repetition, cap reported. Exact intermediate
   Q8_1 byte and staged FP64 parity for sampled layers per variant;
   report activation delta separately. All layer outputs finite.
6. Two full native evictions/reacquisitions, same cold inputs, parity
   of all outputs against first cold sweep, verify aggregate residency.
7. Cleanup: unload only the owned patcher and check pending casts.

Pinned Strata source references remain in PHASE_4.md and Q8_PHASE.md.
Q4_0, Q8_0 and IQ4_NL row layouts are the standard ggml contracts, also
used by Strata's GGUF reader. This round is Python-only; no CUDA
rebuild required if existing extension works. No persistent unmanaged
GPU allocations, no global monkeypatch, no full-model loading or
generation. The sequence tests routed expert residency (15.94 GiB raw,
estimated 16.25 GiB rounded for this checkpoint), not attention, shared
expert, KV state, full PLE hash/projection, or MTP execution. Native
residency beyond the measured checkpoints and production pressure
remain unverified. Use a fresh idle ComfyUI. bank_limit can reduce
residency if preflight fails. Always release weights on completion.
