# Streamline runtime profile
Compared with the qualified fused-HC runtime, this batch reuses expert scratch
across layers of one request (one width per state, no native weight references),
reduces argmax readback to a single transfer, avoids needless single-row
concatenation and per-round device fences in reuse mode, and adds a top-k-before-
softmax routing candidate. Router rounding and ties can differ: qualify against
the previous runtime, never select solely on throughput. New cost-based MTP depth
uses recent measured draft/verify times and observed accepted-prefix survival.
The new default streamline profile compares the previous HC policy against
scratch reuse and scratch reuse + routing; then runs K2/4/8 and cost-based MTP.
No new CUDA translation units or rebuild required if the existing HC library
is loaded. Full-model graph capture and device-side state commit remain deferred.
Tests added; actual GPU timing and qualification still required.
