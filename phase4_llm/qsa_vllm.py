"""
QSA inside vLLM (v1 FlashAttention backend)
===========================================
G1/G1b ran QSA in HF transformers, so the comparison against vLLM paid for
HF's slower non-attention path. This module puts the same QSA block
selection (phase4_llm.qsa_attention.qsa_select) into vLLM's own attention
call, for a fresh long prompt prefill:

  * selection: unchanged QSA (sink + local window + top-k key blocks by
    mean-pooled q.k), block 128, so quality matches the measured HF arm.
  * kernel 'fa4': vLLM's bundled FlashAttention-4 CuTe kernel with
    block-sparse tensors (same layout as torch flex BlockMask), SM90/SM100.
  * kernel 'flex': torch flex_attention (the HF path), as a fallback.

Only a single-request prefill with no cached prefix and >= min_len tokens
takes the QSA path. Everything else (decode, chunked prefill against a KV
cache, short prompts, batches) runs vLLM's normal kernel untouched. The KV
cache write is a separate call in vLLM >= 0.3x (forward_includes_kv_cache_update
is False), so decode after a QSA prefill sees the full, exact KV cache.

Usage (engine in-process so the patch is live in the worker):
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    from phase4_llm import qsa_vllm
    qsa_vllm.install(topk=64, min_len=65536, kernel='fa4')
    llm = LLM(..., attention_config={'backend': 'FLASH_ATTN'},
              max_num_batched_tokens=<longest prompt>, enable_prefix_caching=False)
"""

import torch

import torch.nn.functional as F

from phase4_llm import qsa_attention as Q

CFG = {'enabled': True, 'topk': 64, 'block': 128, 'local': 2, 'sink': 1,
       'min_len': 65536, 'kernel': 'fa4',
       'score': 'mean',   # 'mean': mean(q_blk).mean(k_blk) (G1c/G2);  'maxk': max over keys of mean(q_blk).k
       'tail': 512}       # last `tail` query tokens attend densely (the question / instruction)
STATS = {'qsa_calls': 0, 'dense_calls': 0, 'kernel_used': None, 'fallback_error': None}


# ----------------------------------------------------------------------
# block-sparse tensors (flex BlockMask / FA4 BlockSparseTensorsTorch layout)
# ----------------------------------------------------------------------
def sparse_tensors(sel: torch.Tensor):
    """sel (B, H, nq, nk) bool, square blocks -> (mask_cnt, mask_idx, full_cnt,
    full_idx). The diagonal block needs the causal mask ('mask' blocks); every
    other selected block is fully visible ('full' blocks). Indices are packed
    left in ascending order, int32."""
    nb = sel.shape[-1]
    diag = torch.eye(nb, dtype=torch.bool, device=sel.device)

    def pack(m):
        num = m.sum(-1).to(torch.int32)
        idx = (~m).to(torch.int8).argsort(dim=-1, stable=True).to(torch.int32)
        return num.contiguous(), idx.contiguous()

    mc, mi = pack(sel & diag)
    fc, fi = pack(sel & ~diag)
    return mc, mi, fc, fi


def dense_from_sparse(mc, mi, fc, fi, nk):
    """Inverse of sparse_tensors (for tests): -> bool (B, H, nq, nk)."""
    out = torch.zeros(*mc.shape, nk, dtype=torch.bool, device=mc.device)
    ar = torch.arange(mi.shape[-1], device=mc.device)
    for cnt, idx in ((mc, mi), (fc, fi)):
        valid = ar < cnt[..., None].long()
        hit = torch.zeros(out.shape, dtype=torch.int32, device=out.device)
        hit.scatter_add_(-1, torch.where(valid, idx.long(), 0), valid.to(torch.int32))
        out |= hit > 0
    return out



# ----------------------------------------------------------------------
# block selection v2 (G2 fix): max-key scoring + dense question tail
# ----------------------------------------------------------------------
def select_blocks(q, k, block=128, topk=64, local=2, sink=1, score='mean', tail=0, head_chunk=8):
    """q (N, H, D), k (N, Hkv, D) -> bool (1, H, nb, nb) selected key blocks (causal).

    score='mean' is the original QSA estimate (mean q-block . mean k-block), which
    dilutes a single important key token (a needle) 128x. score='maxk' scores a key
    block by the max over its keys of mean(q-block).k, so one strong key is enough.
    tail > 0 makes the last ceil(tail/block) query blocks dense (all causal blocks):
    the question at the end of a long prompt reads the whole context exactly."""
    if score == 'mean':
        sel = Q.qsa_select(q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2),
                           block, topk, local, sink)
    else:
        N, H, D = q.shape
        Hkv = k.shape[1]
        g = H // Hkv
        nb = (N + block - 1) // block
        pad = nb * block - N
        qp = F.pad(q, (0, 0, 0, 0, 0, pad)).view(nb, block, H, D).float().mean(1)   # (nb, H, D)
        qp = qp.to(k.dtype).permute(1, 0, 2)                                        # (H, nb, D)
        kt = F.pad(k, (0, 0, 0, 0, 0, pad)).permute(1, 2, 0)                        # (Hkv, D, nb*block)
        sc = torch.empty(H, nb, nb, device=q.device, dtype=torch.float32)
        valid = torch.arange(nb * block, device=q.device) < N
        for h0 in range(0, H, head_chunk):
            h1 = min(H, h0 + head_chunk)
            kh = kt[torch.arange(h0, h1, device=q.device) // g]                     # (hc, D, L)
            s = torch.bmm(qp[h0:h1], kh)                                            # (hc, nb, L)
            s = s.masked_fill(~valid, float('-inf'))
            sc[h0:h1] = s.view(h1 - h0, nb, nb, block).amax(-1).float()
        i = torch.arange(nb, device=q.device)
        causal = i[None, :] <= i[:, None]
        forced = causal & ((i[:, None] - i[None, :] < local) | (i[None, :] < sink))
        sc = sc.masked_fill(~causal | forced, float('-inf'))
        rank = sc.argsort(-1, descending=True).argsort(-1)
        sel = ((rank < topk) & torch.isfinite(sc)) | forced
        sel = sel.unsqueeze(0)
    if tail:
        nb = sel.shape[-1]
        t = min(nb, (tail + block - 1) // block)
        i = torch.arange(nb, device=sel.device)
        causal = i[None, :] <= i[:, None]
        rows = (i >= nb - t)[:, None] & causal
        sel = sel | rows
    return sel

# ----------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------
_causal_mm = None


def _get_causal_mask_mod():
    global _causal_mm
    if _causal_mm is None:
        import cutlass.cute as cute

        @cute.jit
        def causal_mask_mod(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            return kv_idx <= q_idx

        _causal_mm = causal_mask_mod
    return _causal_mm


def qsa_fa4(q, k, v, scale, out=None, topk=64, block=128, local=2, sink=1, score='mean', tail=0,
            sinks=None):
    """q (N, H, D), k/v (N, Hkv, D) -> writes/returns (N, H, D).
    FA4 CuTe block-sparse forward (vLLM-bundled). sinks (H,): learned attention-sink
    logits (gpt-oss), passed to FA4 as learnable_sink."""
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
    from vllm.vllm_flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    sel = select_blocks(q, k, block, topk, local, sink, score, tail)
    mc, mi, fc, fi = sparse_tensors(sel)
    bst = BlockSparseTensorsTorch(mask_block_cnt=mc, mask_block_idx=mi,
                                  full_block_cnt=fc, full_block_idx=fi,
                                  block_size=(block, block))
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o4 = out.unsqueeze(0) if out is not None else None
    res = _flash_attn_fwd(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                          softmax_scale=scale, causal=False,
                          mask_mod=_get_causal_mask_mod(),
                          block_sparse_tensors=bst, tile_mn=(block, block), out=o4,
                          learnable_sink=sinks)
    o = res[0] if isinstance(res, (tuple, list)) else res
    o = o[0]
    if out is not None and o.data_ptr() != out.data_ptr():
        out.copy_(o)
        return out
    return o


def qsa_flex(q, k, v, scale, out=None, topk=64, block=128, local=2, sink=1, score='mean', tail=0,
             sinks=None):
    """Same contract as qsa_fa4, through torch flex_attention (dense masked reference on CPU).
    Attention sinks: o_sink = o * sigmoid(lse - sink), from flex's (natural-log) LSE."""
    sel = select_blocks(q, k, block, topk, local, sink, score, tail)
    qb, kb, vb = (x.unsqueeze(0).transpose(1, 2) for x in (q, k, v))
    if q.is_cuda:
        bm = Q.qsa_block_mask(sel, q.shape[0], block)
        gq = k.shape[1] != q.shape[1]
        if sinks is None:
            o = Q._get_flex()(qb, kb, vb, block_mask=bm, scale=scale, enable_gqa=gq)
        else:
            o, lse = Q._get_flex()(qb, kb, vb, block_mask=bm, scale=scale, enable_gqa=gq, return_lse=True)
            w = torch.sigmoid(lse.float() - sinks.float().view(1, -1, 1))
            o = (o.float() * w.unsqueeze(-1)).to(q.dtype)
    else:
        o = Q.qsa_reference(qb, kb, vb, sel, block, scale, sinks=sinks)
    o = o[0].transpose(0, 1)
    if out is not None:
        out.copy_(o)
        return out
    return o


KERNELS = {'fa4': qsa_fa4, 'flex': qsa_flex}


def run_qsa(q, k, v, scale, out=None, kernel=None, sinks=None):
    kernel = kernel or CFG['kernel']
    kw = dict(topk=CFG['topk'], block=CFG['block'], local=CFG['local'], sink=CFG['sink'],
              score=CFG['score'], tail=CFG['tail'], sinks=sinks)
    return KERNELS[kernel](q, k, v, scale, out=out, **kw)


# ----------------------------------------------------------------------
# vLLM patch
# ----------------------------------------------------------------------
_orig_forward = None


def _eligible(impl, attn_metadata, query) -> int:
    """Return N if this call is a fresh single-request prefill >= min_len."""
    if not CFG['enabled'] or attn_metadata is None:
        return 0
    if getattr(impl, 'dcp_world_size', 1) > 1 or getattr(impl, 'sliding_window', None) not in (None, (-1, -1)):
        return 0
    if getattr(impl, 'alibi_slopes', None) is not None or getattr(impl, 'logits_soft_cap', None):
        return 0
    kvd = str(getattr(impl, 'kv_cache_dtype', 'auto'))
    if kvd not in ('auto', 'bfloat16', 'float16'):
        return 0
    if getattr(attn_metadata, 'causal', True) is not True:
        return 0
    if attn_metadata.query_start_loc.shape[0] != 2:            # exactly one request
        return 0
    N = int(attn_metadata.num_actual_tokens)
    if N < CFG['min_len'] or attn_metadata.max_query_len != N or attn_metadata.max_seq_len != N:
        return 0
    if query.dtype not in (torch.bfloat16, torch.float16):
        return 0
    return N


def _patched_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                     *args, **kwargs):
    N = _eligible(self, attn_metadata, query)
    if N:
        from vllm.v1.attention.backend import AttentionType
        if self.attn_type == AttentionType.DECODER:
            out = output[:N].view(N, self.num_heads, self.head_size)
            kern = CFG['kernel']
            sinks = getattr(self, 'sinks', None)      # gpt-oss learned attention sinks
            if sinks is not None:
                STATS['sinks'] = True
            try:
                run_qsa(query[:N], key[:N], value[:N], self.scale, out=out, kernel=kern, sinks=sinks)
            except Exception as e:                              # noqa: BLE001
                if kern == 'flex':
                    raise
                STATS['fallback_error'] = f"{type(e).__name__}: {e}"[:500]
                CFG['kernel'] = kern = 'flex'
                run_qsa(query[:N], key[:N], value[:N], self.scale, out=out, kernel=kern, sinks=sinks)
            STATS['qsa_calls'] += 1
            STATS['kernel_used'] = kern
            return output
    STATS['dense_calls'] += 1
    return _orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                         *args, **kwargs)


def apply_arm(spec: str):
    """'dense' or 'KERNEL[:SCORE[:TAIL[:TOPK]]]', e.g. 'fa4', 'fa4:maxk:512', 'fa4:mean:512:64'."""
    if spec == 'dense':
        CFG['enabled'] = False
        return CFG
    parts = spec.split(':')
    CFG.update(enabled=True, kernel=parts[0])
    CFG['score'] = parts[1] if len(parts) > 1 else 'mean'
    CFG['tail'] = int(parts[2]) if len(parts) > 2 else 0
    if len(parts) > 3:
        CFG['topk'] = int(parts[3])
    return CFG


def install(**cfg):
    """Patch vLLM's FlashAttentionImpl.forward. Idempotent."""
    global _orig_forward
    CFG.update(cfg)
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
    if getattr(FlashAttentionBackend, 'forward_includes_kv_cache_update', True):
        raise RuntimeError("this vLLM writes the KV cache inside forward(); the QSA "
                           "patch would skip the cache write")
    if not getattr(FlashAttentionImpl, '_qsa_patched', False):
        _orig_forward = FlashAttentionImpl.forward
        FlashAttentionImpl.forward = _patched_forward
        FlashAttentionImpl._qsa_patched = True
    return CFG
