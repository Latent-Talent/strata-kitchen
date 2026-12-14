"""Qwen4exp text-only PLE n-gram indices and bounded CPU row access.

Reference llama.cpp src/models/qwen4exp.cpp set_input (uint64 mixing,
EOS reset and head-local vocabulary). Strata q4lite uses separate PLE
storage and a hot-row seed; no GPU cache or new allocator here.
"""
from dataclasses import dataclass
import numpy as np
from .checkpoint import metadata

MASK=(1<<64)-1

@dataclass(frozen=True)
class PLEHash:
    ngram: int
    heads_per_ngram: int
    eos: int
    multipliers: tuple
    offsets: tuple
    vocab_sizes: tuple
    rows: int

    def __post_init__(self):
        n=(self.ngram-1)*self.heads_per_ngram
        if not 2<=self.ngram<=32 or not 1<=n<=128 or self.eos<0 or len(self.multipliers)!=self.ngram or len(self.offsets)!=n or len(self.vocab_sizes)!=n:
            raise ValueError("Invalid PLE hash metadata")
        if any(o<0 or v<1 or o+v>min(self.rows,2**31-1) for o,v in zip(self.offsets,self.vocab_sizes)):
            raise ValueError("PLE head range outside physical table")

    @property
    def heads(self):return len(self.offsets)

    @classmethod
    def from_checkpoint(cls,ckpt,rows):
        reader=ckpt.readers[0]
        prefix=ckpt.architecture+".ple."
        def get(key):
            v=metadata(reader,prefix+key)
            if v is None:raise ValueError("Missing PLE metadata "+prefix+key)
            return v
        return cls(int(get("ngram_size")),int(get("heads_per_ngram")),int(get("eos_token_id")),
                   tuple(map(int,get("layer_multipliers"))),tuple(map(int,get("head_offsets"))),
                   tuple(map(int,get("head_vocab_sizes"))),rows)

    def indices(self,tokens,history=()):
        """One unpadded text sequence. History is oldest first; no KV ownership."""
        history=[int(t) for t in history][-self.ngram+1:]
        tokens=[int(t) for t in tokens]
        if not tokens or any(t<0 for t in tokens+history):
            raise ValueError("Expected nonnegative text tokens")
        result=np.empty((len(tokens),self.heads),dtype=np.int64)
        for i,token in enumerate(tokens):
            mixed=(token*self.multipliers[0])&MASK
            cut=False
            for j in range(1,self.ngram):
                prev=history[-j] if len(history)>=j else self.eos
                cut=cut or prev==self.eos
                prev=self.eos if cut else prev
                mixed^=(prev*self.multipliers[j])&MASK
                base=(j-1)*self.heads_per_ngram
                for h in range(base,base+self.heads_per_ngram):
                    result[i,h]=self.offsets[h]+mixed%self.vocab_sizes[h]
            history.append(token)
            history=history[-self.ngram+1:]
        return result
