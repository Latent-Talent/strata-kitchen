"""Request-owned append-only KV storage with copy-on-fork isolation.

Fixed-capacity FP16 pools follow the q4lite AttnState layout concept, using
token-major Torch storage so ComfyUI retains allocator ownership. Forks
copy only the live prefix on their first write, never mutate a shared pool.
"""
from dataclasses import dataclass
import torch

@dataclass
class KVCache:
    k: torch.Tensor
    v: torch.Tensor
    length: int
    shared: bool=False
    borrowed_tail: bool=False

    @classmethod
    def create(cls,k,v,capacity):
        if k.shape!=v.shape or len(k)>capacity:
            raise ValueError("Invalid KV capacity")
        a=torch.empty((capacity,*k.shape[1:]),device=k.device,dtype=torch.float16)
        b=torch.empty_like(a)
        a[:len(k)].copy_(k);b[:len(v)].copy_(v)
        return cls(a,b,len(k))

    def fork(self):
        self.shared=True
        return KVCache(self.k,self.v,self.length,True)

    def fork_tail(self):
        """Exclusive temporary branch: parent stays idle, branch writes only past its live prefix.

        Caller must discard branch before appending to parent. No rollback on branch.
        """
        if self.shared or self.borrowed_tail:return self.fork()
        return KVCache(self.k,self.v,self.length,False,True)

    def append(self,k,v):
        end=self.length+len(k)
        if end>len(self.k) or k.shape!=v.shape or k.shape[1:]!=self.k.shape[1:]:
            raise ValueError("Invalid KV append")
        if self.shared:
            a=torch.empty_like(self.k);b=torch.empty_like(self.v)
            a[:self.length].copy_(self.k[:self.length])
            b[:self.length].copy_(self.v[:self.length])
            self.k,self.v,self.shared=a,b,False
        self.k[self.length:end].copy_(k)
        self.v[self.length:end].copy_(v)
        self.length=end
        return self.views()

    def views(self):
        return self.k[:self.length],self.v[:self.length]

    def trim(self,n):
        if self.borrowed_tail:raise ValueError("Cannot trim a borrowed tail")
        if not 0<=n<=self.length:raise ValueError("Invalid KV trim")
        self.length=n
        return self.views()
