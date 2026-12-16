# Device draft chain
K4 long-context draft refresh still runs eagerly, but all three subsequent
draft tokens are generated in one captured graph, using a packed Q8_0
GPU embedding table (515.3 MiB for this model) and the same native MTP
and head weight leases. Only one token-vector readback, no per-token
CPU embedding lookup or argmax synchronization. The target graph is
unchanged except for device-relative cache positions. Draft attention
uses a cache origin of one; RoPE positions are absolute. The real
draft KV length is unchanged and the disposable branch writes only
to the uncommitted tail. All graphs and pins are scoped to generation.
Default long-context K4 uses this path; short context remains eager.
Extra VRAM is a deliberate tradeoff; existing 512 MiB guard is retained.
Report includes draft_graph_rounds and draft_graph_captures.
This is an adaptation, not a verbatim upstream C++ engine port.
Hardware validation required; no extra benchmark matrix.
