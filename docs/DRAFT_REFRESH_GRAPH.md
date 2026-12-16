# Captured draft refresh
The accepted-prefix/anchor refresh and speculative chain now run as two
consecutive graph launches on the same stream, without an intermediate
host readback. Refresh graph shapes are keyed by accepted width 1..5.
A shared fixed-capacity index pool replaces per-round prefix copies.
The packed token table and native weight leases are shared by all graphs.
Only the refreshed true prefix is published; speculative tail remains
uncommitted. The existing target graph follows CPU PLE lookup.
The existing regression suite reports refresh rounds and captures.
No new CUDA extension code. Exact token parity and graph memory must
be verified on SM89. No full GPU conditional loop yet.
