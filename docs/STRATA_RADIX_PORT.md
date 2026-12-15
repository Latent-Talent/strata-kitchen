# Upstream QSA selector port
The warp scorer and radix top-k selector in csrc/qsa_select.cu are adapted
from Niko1221/Strata at 68d642db54d4e41054f74ff09d9d173dbcaa446d, with its MIT license retained.
Changes are limited to the Torch allocator/stream wrapper, contiguous row
positions, int64 IDs and validity mask, and explicit always-kept tail.
The native integration path now avoids Torch score materialization per
head, stable full sort, second sort, masking, and tail concatenation.
The current local QSA pooling and split-K attention remain; this does not
port full-model graph execution or the upstream tensor-core scorer.
No new benchmark profile. GPU compile and equivalence remain unverified.
