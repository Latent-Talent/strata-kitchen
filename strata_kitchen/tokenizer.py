"""Build text tokenizer from checkpoint GGUF, no remote code or model download.

Reference llama.cpp llama-vocab.cpp c164d1c4271c7584e47cc215e129c91d7429fa2e:
qwen4 uses QWEN35 pretokenization and ignore_merges=true.
"""
from .checkpoint import metadata

QWEN2=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN35=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

def build_tokenizer(ckpt):
    try:
        from tokenizers import Tokenizer,Regex,AddedToken
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import Sequence,Split,ByteLevel
        from tokenizers.decoders import ByteLevel as ByteDecoder
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise RuntimeError("Install tokenizers and transformers in the ComfyUI venv") from exc
    reader=ckpt.readers[0]
    def get(key,default=None):return metadata(reader,"tokenizer."+key,default)
    vocab=get("ggml.tokens")
    merges=get("ggml.merges")
    types=get("ggml.token_type")
    pre=get("ggml.pre")
    model=get("ggml.model")
    template=get("chat_template")
    if model!="gpt2" or pre not in ("qwen4","qwen35","qwen2"):
        raise ValueError(f"Unsupported GGUF tokenizer {model}/{pre}")
    if not isinstance(vocab,(list,tuple)) or not vocab or len(set(vocab))!=len(vocab):
        raise ValueError("GGUF vocabulary is missing or has duplicate pieces")
    if not isinstance(merges,(list,tuple)) or not merges:raise ValueError("Missing GGUF BPE merges")
    if not isinstance(types,(list,tuple)) or len(types)!=len(vocab):raise ValueError("Missing GGUF token types")
    if not isinstance(template,str) or not template.strip():raise ValueError("Checkpoint has no embedded chat template")
    pairs=[]
    for row in merges:
        pair=tuple(row.split(" "))
        if len(pair)!=2:raise ValueError("Malformed GGUF BPE merge")
        pairs.append(pair)
    bpe=BPE(vocab={s:i for i,s in enumerate(vocab)},merges=pairs,ignore_merges=pre=="qwen4")
    tk=Tokenizer(bpe)
    tk.pre_tokenizer=Sequence([Split(Regex(QWEN2 if pre=="qwen2" else QWEN35),behavior="isolated"),
                               ByteLevel(add_prefix_space=False,use_regex=False)])
    tk.decoder=ByteDecoder()
    special_ids={i for i,t in enumerate(types) if int(t) in (3,4)}
    kwargs={}
    for name in ("bos","eos","padding","unknown"):
        i=get("ggml."+name+"_token_id")
        if i is not None and 0<=int(i)<len(vocab):
            i=int(i);special_ids.add(i)
            kwargs[{"padding":"pad","unknown":"unk"}.get(name,name)+"_token"]=vocab[i]
    # Keep control tokens at original checkpoint IDs.
    tk.add_special_tokens([AddedToken(vocab[i],special=True,normalized=False) for i in sorted(special_ids)])
    fast=PreTrainedTokenizerFast(tokenizer_object=tk,chat_template=template,**kwargs)
    if len(fast)!=len(vocab) or any(fast.convert_tokens_to_ids(s)!=i for i,s in enumerate(vocab)):
        raise RuntimeError("Tokenizer changed checkpoint token IDs")
    expected=[vocab.index(s) for s in ("The","Ġcapital","Ġof","ĠFrance","Ġis")]
    if fast.encode("The capital of France is",add_special_tokens=False)!=expected:
        raise RuntimeError("Tokenizer failed known checkpoint prompt encoding")
    stops=set()
    for key in ("eos","eot","eom"):
        i=get("ggml."+key+"_token_id")
        if i is not None and 0<=int(i)<len(vocab):stops.add(int(i))
    # Some GGUF exporters only set EOS; these existing special end markers
    # are the explicit terminators used by Qwen chat templates.
    for s in ("<|im_end|>","<|endoftext|>"):
        if s in vocab and vocab.index(s) in special_ids:stops.add(vocab.index(s))
    if not stops:raise ValueError("No checkpoint end tokens")
    return fast,stops,{"pre":pre,"model":model,"vocab_size":len(vocab),"merges":len(pairs),
                        "special_tokens":len(special_ids),"stop_ids":sorted(stops),
                        "chat_template":template,"known_prompt_parity":True}

def encode_chat(tokenizer,prompt,*,thinking=False,system_prompt=""):
    messages=[]
    if system_prompt:
        messages.append({"role":"system","content":system_prompt})
    messages.append({"role":"user","content":prompt})
    rendered=tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=thinking, reasoning_effort="high" if thinking else "off")
    ids=tokenizer.encode(rendered,add_special_tokens=False)
    if not ids:raise ValueError("Empty rendered prompt")
    return rendered,ids
