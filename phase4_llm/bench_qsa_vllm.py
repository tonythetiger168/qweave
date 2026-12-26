"""
QSA inside vLLM: kernel check + end-to-end prefill on Qwen3-4B (G1c)
===================================================================
G1b measured QSA in HF transformers: 64K top-64 was 1.48x HF and only 1.28x
vLLM dense. This bench runs the same QSA selection inside vLLM
(phase4_llm/qsa_vllm.py), so both arms share vLLM's non-attention path.

  python phase4_llm/bench_qsa_vllm.py --stage kernel --out DIR   # correctness + attention-op timing
  python phase4_llm/bench_qsa_vllm.py --stage e2e    --out DIR   # vLLM TTFT: dense vs QSA (fa4 / flex)
  python phase4_llm/bench_qsa_vllm.py --stage report --out DIR

Each vLLM arm uses ONE engine (in-process, VLLM_ENABLE_V1_MULTIPROCESSING=0)
with max_num_batched_tokens >= the longest prompt, so the whole prompt is one
prefill step; the QSA patch is switched on/off between arms. The dense arm in
that same engine is the fair baseline; G1b's default-config vLLM number is
shown for reference.
"""

import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

from phase4_llm import bench_g1_prefill as G1     # noqa: E402

G1B_VLLM_DEFAULT = {32768: 940.51, 65536: 2926.25, 130048: 10040.42}   # results/g1b_7u7ha3nfeqlq7i
G1B_HF_QSA64 = {32768: 1109.72, 65536: 2294.14, 130048: 4747.98}
G1B_PPL64 = {32768: 0.26, 65536: 0.69, 130048: 1.89}                   # window PPL %, HF QSA top-64


def _dump(out, name, obj):
    with open(os.path.join(out, name), 'w') as f:
        json.dump(obj, f, indent=2)


def _bench(fn, warm=3, it=10):
    import torch
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return round(1e3 * (time.perf_counter() - t) / it, 3)


# ----------------------------------------------------------------------
def stage_kernel(a):
    import torch
    from phase4_llm import qsa_attention as Q, qsa_vllm as QV
    rep = {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'check': {}, 'rows': []}
    H, Hkv, D = a.shape            # default Qwen3-4B (32, 8, 128); gpt-oss-20b is 64 8 64
    blk = 128
    dev, dt = 'cuda', torch.bfloat16
    # --- correctness vs dense masked reference (same selection) ---
    torch.manual_seed(0)
    N = 4096 + 77                                   # ragged last block on purpose
    q = torch.randn(N, H, D, device=dev, dtype=dt)
    k = torch.randn(N, Hkv, D, device=dev, dtype=dt)
    v = torch.randn(N, Hkv, D, device=dev, dtype=dt)
    sel = Q.qsa_select(q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2), blk, 4, 2, 1)
    ref = Q.qsa_reference(q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2),
                          v.unsqueeze(0).transpose(1, 2), sel, blk, D ** -0.5)[0].transpose(0, 1).float()
    for name in ('fa4', 'flex'):
        try:
            o = QV.KERNELS[name](q, k, v, D ** -0.5, topk=4, block=blk, local=2, sink=1)
            err = float((o.float() - ref).abs().max())
            rep['check'][name] = {'max_abs_err': round(err, 5), 'ok': err < 2e-2}
        except Exception as e:                                       # noqa: BLE001
            rep['check'][name] = {'error': f"{type(e).__name__}: {e}"[:800], 'ok': False}
        print(name, rep['check'][name], flush=True)
    if a.sinks:                     # gpt-oss learned attention sinks (per-head logit, no value)
        snk = torch.randn(H, device=dev, dtype=torch.float32) * 2
        ref_s = Q.qsa_reference(q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2),
                                v.unsqueeze(0).transpose(1, 2), sel, blk, D ** -0.5,
                                sinks=snk)[0].transpose(0, 1).float()
        for name in ('fa4', 'flex'):
            try:
                o = QV.KERNELS[name](q, k, v, D ** -0.5, topk=4, block=blk, local=2, sink=1, sinks=snk)
                err = float((o.float() - ref_s).abs().max())
                rep['check'][name + '_sinks'] = {'max_abs_err': round(err, 5), 'ok': err < 2e-2}
            except Exception as e:                                   # noqa: BLE001
                rep['check'][name + '_sinks'] = {'error': f"{type(e).__name__}: {e}"[:800], 'ok': False}
            print(name + '_sinks', rep['check'][name + '_sinks'], flush=True)
            # the arm runs with sinks, so a kernel only counts as OK if its sinks check passed
            rep['check'][name]['ok'] = rep['check'][name].get('ok', False) and rep['check'][name + '_sinks']['ok']
    _dump(a.out, 'kernel.json', rep)
    # --- timing at Qwen3-4B head shapes ---
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    for N in a.lens:
        q = torch.randn(N, H, D, device=dev, dtype=dt)
        k = torch.randn(N, Hkv, D, device=dev, dtype=dt)
        v = torch.randn(N, Hkv, D, device=dev, dtype=dt)
        cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
        row = {'N': N}

        def dense(ver):
            return lambda: flash_attn_varlen_func(q, k, v, max_seqlen_q=N, cu_seqlens_q=cu,
                                                  max_seqlen_k=N, cu_seqlens_k=cu,
                                                  softmax_scale=D ** -0.5, causal=True,
                                                  fa_version=ver)
        for ver in (3, 2):                     # vLLM uses FA3 on Hopper
            try:
                row['dense_vllm_fa_ms'] = _bench(dense(ver)); row['dense_fa_version'] = ver
                break
            except Exception as e:                                   # noqa: BLE001
                row[f'dense_fa{ver}_error'] = str(e)[:200]
        try:
            from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
            row['dense_fa4_ms'] = _bench(lambda: _flash_attn_fwd(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), softmax_scale=D ** -0.5, causal=True))
        except Exception as e:                                       # noqa: BLE001
            row['dense_fa4_error'] = str(e)[:200]
        for kk in a.topks:
            row[f'select_top{kk}_ms'] = _bench(lambda: Q.qsa_select(
                q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2), blk, kk, 2, 1))
            for name in ('fa4', 'flex'):
                if not rep['check'].get(name, {}).get('ok'):
                    continue
                fn = QV.KERNELS[name]
                row[f'{name}_top{kk}_ms'] = _bench(
                    lambda: fn(q, k, v, D ** -0.5, topk=kk, block=blk, local=2, sink=1))
                row[f'{name}_top{kk}_x'] = round(row['dense_vllm_fa_ms'] / row[f'{name}_top{kk}_ms'], 3)
        print(row, flush=True)
        rep['rows'].append(row)
        _dump(a.out, 'kernel.json', rep)
        q = k = v = None
        torch.cuda.empty_cache()
    return rep


# ----------------------------------------------------------------------
def stage_e2e(a):
    import torch
    from vllm import LLM, SamplingParams
    import vllm
    from transformers import AutoTokenizer
    from phase4_llm import qsa_vllm as QV
    kern = json.load(open(os.path.join(a.out, 'kernel.json'))) if os.path.exists(
        os.path.join(a.out, 'kernel.json')) else {'check': {}}
    arms = [x for x in a.arms if x == 'dense' or kern['check'].get(x.split(':')[0], {}).get('ok', True)]
    QV.install(enabled=False, topk=a.topk, min_len=a.min_len)
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = G1._text_ids(tok, max(a.lens)).tolist()
    kw = {}
    if a.yarn:
        G1.YARN = a.yarn
        o = G1._yarn_overrides()
        kw['hf_overrides'] = {'rope_scaling': o['rope_scaling'],
                              'rope_parameters': dict(o['rope_scaling'], rope_theta=1e6),
                              'max_position_embeddings': o['max_position_embeddings']}
    mx = max(a.lens) + 256
    base = dict(model=a.model, dtype='bfloat16', max_model_len=mx, max_num_batched_tokens=mx,
                enable_prefix_caching=False, gpu_memory_utilization=0.85, seed=0, **kw)
    try:
        llm = LLM(attention_config={'backend': 'FLASH_ATTN'}, **base)
    except Exception as e:                                           # noqa: BLE001
        print('attention_config rejected, using default backend:', e, flush=True)
        llm = LLM(**base)
    sp1 = SamplingParams(max_tokens=1, temperature=0.0, logprobs=5)
    spg = SamplingParams(max_tokens=a.gen_tokens, temperature=0.0) if a.gen_tokens else None
    rep = {'vllm': vllm.__version__, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
           'model': a.model, 'topk': a.topk, 'min_len': a.min_len, 'rows': [], 'gen': []}
    for arm in arms:
        QV.apply_arm(arm)
        for N in a.lens:
            p = {'prompt_token_ids': ids[:N]}
            c0 = QV.STATS['qsa_calls']

            def gen():
                return llm.generate([p], sp1, use_tqdm=False)

            r = G1._time(gen, warm=1, it=a.iters)
            out = gen()[0].outputs[0]
            lp = out.logprobs[0] if out.logprobs else {}
            top = sorted(lp.items(), key=lambda kv: -kv[1].logprob)[:5]
            r.update(arm=arm, N=N, first_token=out.token_ids[0],
                     top5=[[int(t), round(float(l.logprob), 4)] for t, l in top],
                     qsa_layer_calls=QV.STATS['qsa_calls'] - c0,
                     kernel_used=QV.STATS['kernel_used'] if arm != 'dense' else None,
                     fallback_error=QV.STATS['fallback_error'])
            print(r, flush=True)
            rep['rows'].append(r)
            _dump(a.out, 'e2e.json', rep)
        if a.gen_tokens:
            N = a.gen_len
            o = llm.generate([{'prompt_token_ids': ids[:N]}], spg, use_tqdm=False)[0].outputs[0]
            rep['gen'].append({'arm': arm, 'N': N, 'tokens': list(o.token_ids)})
            _dump(a.out, 'e2e.json', rep)
    return rep


# ----------------------------------------------------------------------
def stage_report(a):
    ld = lambda n: json.load(open(os.path.join(a.out, n))) if os.path.exists(os.path.join(a.out, n)) else None
    kn, e2 = ld('kernel.json'), ld('e2e.json')
    L = [f"# G1c: QSA inside vLLM, {a.model}", ""]
    if kn:
        L += ["## Kernel check (N=4173, top-4, vs dense masked reference)", ""]
        for name, c in kn['check'].items():
            L.append(f"- {name}: " + (f"max abs err {c['max_abs_err']}, {'OK' if c['ok'] else 'FAIL'}"
                                      if 'max_abs_err' in c else f"ERROR {c.get('error')}"))
        L += ["", "## Attention op only (4B head shapes, ms; dense = vLLM FlashAttention causal)", ""]
        keys = [k for k in (kn['rows'][0].keys() if kn['rows'] else []) if k != 'N']
        L.append("| N | " + " | ".join(keys) + " |")
        L.append("|---" * (len(keys) + 1) + "|")
        for r in kn['rows']:
            L.append(f"| {r['N']} | " + " | ".join(str(r.get(k, '-')) for k in keys) + " |")
        L.append("")
    verdict = {}
    if e2:
        L += [f"## End-to-end prefill in vLLM {e2['vllm']}, batch 1, QSA top-{e2['topk']} (median ms)", "",
              "| N | vLLM dense (1 step) | " + " | ".join(f"vLLM+QSA {x}" for x in
                                                       sorted({r['arm'] for r in e2['rows']} - {'dense'}))
              + " | G1b vLLM default | G1b HF+QSA64 | first token = dense | top-5 overlap | QSA layer calls |",
              "|---" * 8 + "|"]
        arms = sorted({r['arm'] for r in e2['rows']} - {'dense'})
        for N in sorted({r['N'] for r in e2['rows']}):
            d = next((r for r in e2['rows'] if r['arm'] == 'dense' and r['N'] == N), None)
            cells, same, ovl, calls = [], [], [], []
            for arm in arms:
                r = next((r for r in e2['rows'] if r['arm'] == arm and r['N'] == N), None)
                if not r:
                    cells.append('-'); continue
                x = f" ({d['median_ms'] / r['median_ms']:.2f}x)" if d else ''
                cells.append(f"{r['median_ms']}{x}")
                if d:
                    same.append('yes' if r['first_token'] == d['first_token'] else 'NO')
                    ovl.append(f"{len({t for t, _ in r['top5']} & {t for t, _ in d['top5']})}/5")
                calls.append(str(r['qsa_layer_calls']))
                b = d['median_ms'] / r['median_ms'] if d else None
                if b and (N not in verdict or b > verdict[N][1]):
                    verdict[N] = (arm, round(b, 3), round(G1B_VLLM_DEFAULT.get(N, 0) / r['median_ms'], 3)
                                  if N in G1B_VLLM_DEFAULT else None)
            L.append(f"| {N} | {d['median_ms'] if d else '-'} | " + " | ".join(cells) +
                     f" | {G1B_VLLM_DEFAULT.get(N, '-')} | {G1B_HF_QSA64.get(N, '-')} | "
                     f"{','.join(same) or '-'} | {','.join(ovl) or '-'} | {','.join(calls) or '-'} |")
        L.append("")
        for g in e2.get('gen', []):
            if g['arm'] != 'dense':
                d = next((x for x in e2['gen'] if x['arm'] == 'dense'), None)
                if d:
                    m = sum(1 for x, y in zip(g['tokens'], d['tokens']) if x == y)
                    L.append(f"- Greedy {len(g['tokens'])} tokens after a {g['N']}-token prompt, {g['arm']}: "
                             f"{m}/{len(d['tokens'])} tokens equal to dense (first divergence ends the match "
                             f"being meaningful).")
        L.append("")
        L.append("Window PPL for QSA top-64 (HF, same selection, G1b): " +
                 ", ".join(f"{N // 1024}K +{p} %" for N, p in G1B_PPL64.items()))
    gate = {'rule': '>= 1.2x vs vLLM dense end-to-end at 64K with the G1b top-64 (+0.69 % PPL)',
            'best': {str(k): v for k, v in verdict.items()}}
    b64 = verdict.get(65536)
    gate['pass'] = bool(b64 and b64[1] >= 1.2)
    L += ["", f"**G1c gate ({gate['rule']}): {'PASS' if gate['pass'] else 'FAIL'}**"]
    _dump(a.out, 'g1c_gate.json', gate)
    open(os.path.join(a.out, 'G1C_RESULTS.md'), 'w').write("\n".join(L) + "\n")
    print("\n".join(L))
    return gate


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['kernel', 'e2e', 'report'])
    ap.add_argument('--model', default='Qwen/Qwen3-4B')
    ap.add_argument('--out', default='/workspace/g1c')
    ap.add_argument('--lens', type=int, nargs='+', default=[32768, 65536, 130048])
    ap.add_argument('--topks', type=int, nargs='+', default=[32, 64])
    ap.add_argument('--topk', type=int, default=64)
    ap.add_argument('--min-len', type=int, default=32768)
    ap.add_argument('--arms', nargs='+', default=['dense', 'fa4', 'flex'])
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--yarn', type=float, default=4.0)
    ap.add_argument('--gen-tokens', type=int, default=32)
    ap.add_argument('--gen-len', type=int, default=65536)
    ap.add_argument('--shape', type=int, nargs=3, default=[32, 8, 128], metavar=('H', 'HKV', 'D'),
                    help='attention head shape for the kernel stage (gpt-oss-20b: 64 8 64)')
    ap.add_argument('--sinks', type=int, default=0, help='kernel stage: also check learned attention sinks')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    globals()['stage_' + a.stage](a)
