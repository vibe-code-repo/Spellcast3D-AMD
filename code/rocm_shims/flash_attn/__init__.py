# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""flash_attn stand-in on torch SDPA (ROCm). Layout as flash_attn's: [B, N, H, C], varlen [T, H, C]."""
import torch
import torch.nn.functional as F

__version__ = "0.0-sdpa-shim"


def _sdpa(q, k, v, mask=None):
    # [B, N, H, C] -> [B, H, N, C]. contiguous() is required: the aotriton kernels (flash and
    # efficient) of torch 2.8+rocm6.4 computed wrong results on gfx1100 with transposed views
    # (errors above 100 on real activations; ~1e-3 with a contiguous copy). Kept for torch 2.11.
    q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return o.transpose(1, 2)


def flash_attn_func(q, k, v, *args, **kwargs):
    return _sdpa(q, k, v)


def flash_attn_qkvpacked_func(qkv, *args, **kwargs):
    q, k, v = qkv.unbind(dim=2)
    return _sdpa(q, k, v)


def flash_attn_kvpacked_func(q, kv, *args, **kwargs):
    k, v = kv.unbind(dim=2)
    return _sdpa(q, k, v)


def _varlen(q, k, v, cu_q, cu_k):
    lq = (cu_q[1:] - cu_q[:-1]).tolist()
    lk = (cu_k[1:] - cu_k[:-1]).tolist()
    B = len(lq)
    if B == 1:
        return _sdpa(q[None], k[None], v[None])[0]
    if len(set(lq)) == 1 and len(set(lk)) == 1:
        o = _sdpa(q.view(B, lq[0], *q.shape[1:]), k.view(B, lk[0], *k.shape[1:]), v.view(B, lk[0], *v.shape[1:]))
        return o.reshape(-1, *o.shape[2:])
    # different lengths: pad to the longest, mask the keys
    mq, mk = max(lq), max(lk)
    dev = q.device
    lq_t = torch.tensor(lq, device=dev)
    lk_t = torch.tensor(lk, device=dev)
    bq = torch.repeat_interleave(torch.arange(B, device=dev), lq_t)
    pq = torch.arange(q.shape[0], device=dev) - cu_q[:-1].long().repeat_interleave(lq_t)
    bk = torch.repeat_interleave(torch.arange(B, device=dev), lk_t)
    pk = torch.arange(k.shape[0], device=dev) - cu_k[:-1].long().repeat_interleave(lk_t)
    Q = q.new_zeros(B, mq, *q.shape[1:]); Q[bq, pq] = q
    Kp = k.new_zeros(B, mk, *k.shape[1:]); Kp[bk, pk] = k
    Vp = v.new_zeros(B, mk, *v.shape[1:]); Vp[bk, pk] = v
    mask = (torch.arange(mk, device=dev)[None, :] < lk_t[:, None])[:, None, None, :]
    o = _sdpa(Q, Kp, Vp, mask)
    return o[bq, pq]


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, *args, **kwargs):
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, *args, **kwargs):
    q, k, v = qkv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens, cu_seqlens)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, *args, **kwargs):
    k, v = kv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)
