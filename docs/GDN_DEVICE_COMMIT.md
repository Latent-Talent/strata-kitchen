# Snapshot-free GDN verification
Reference: Strata 68d642db54d4e41054f74ff09d9d173dbcaa446d,
q4_gdn.hpp (gdn_verify and gdn_commit_dev) and q4_spec.cu (accept_kernel).
The existing SM89 recurrence now has a read-only verification mode and
a commit-only mode which consumes the accepted count directly on the GPU.
Only K/V/gate/beta for the window are saved, not per-token recurrent states.
Device prefix acceptance is computed before readback; recurrent commits
are enqueued on the same stream. Conv, PLE, QSA and host positions still
use host bookkeeping. The exclusive throwaway MTP tail shares the KV pool
without full-prefix copies; regular snapshots preserve copy-on-write.
Default native_integration enables these changes. No extra policy sweep.
Rebuild required. No full-model graph capture yet; AIMDO leases remain
scoped and no borrowed weights are stored in request state.
