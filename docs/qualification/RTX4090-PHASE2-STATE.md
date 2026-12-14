# Phase 2 headless writable state qualification

Maintainer-provided reports (native-state.json, cudaMallocAsync-state.json, summary.json), December 13, 2026 Pacific time. Source branch at d8441ddaad8adf487a4a135f1385b19ef366f78b at time of review; the reports do not independently record a source revision. These are user-run results, not CI artifacts.

Environment: RTX 4090, PyTorch 2.15.0+cu132, CUDA 13.2, installed ComfyUI, AIMDO enabled, ModelPatcherDynamic. Summary status passed; both state stages returned 0. Only state suites are present in the supplied summary.

| Allocator | Cycles | Output parity | Snapshot parity | Managed bytes before unload | Managed bytes after unload | Driver free increase per unload | Live Torch bytes |
|---|---:|---|---|---:|---:|---:|---:|
| native | 3 | All passed | All passed | 33554432 | 0 | 33554432 | 25600 |
| cudaMallocAsync | 3 | All passed | All passed | 33554432 | 0 | 33554432 | 24704 |

All six cycles show the same native and driver reclamation delta. Live Torch allocated bytes were constant within each allocator's three cycles. Pending cast tracking was available. Post-unload driver free bytes decreased by 2097152 between cycles 1 and 2 for both allocators, then remained unchanged in cycle 3; cause unknown. No progressive live Torch growth was observed, but this short run does not prove long-run leak freedom. Logical state is 1 MiB; measured managed residency is 32 MiB; exact overhead/granularity is not identified in reports.

The tested path establishes synthetic, single-token GDN mutation of native writable state, explicit synchronization/CPU snapshot, native release and reload. It does not qualify asynchronous production prefetch, native graph compiler replay, speculative rollback, multi-layer state, packed weight leasing, or model pressure. Weight and lease suite results are not supplied; do not mark them passed. Continue with headless weights and leases tests before custom node installation.
