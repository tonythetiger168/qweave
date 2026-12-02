"""
G1 -- does QSA's kernel speedup survive end to end on Qwen3-4B?
================================================================
The QL3 gate (1.49x at 16K) timed the attention op alone, on Qwen3-0.6B head
shapes. A release claim needs the whole prefill. Each stage runs in its own
process (vLLM and HF must not share the GPU):

  python phase4_llm/bench_g1_prefill.py --stage kernel --out DIR
  python phase4_llm/bench_g1_prefill.py --stage hf     --out DIR   # TTFT, HF SDPA vs HF QSA
  python phase4_llm/bench_g1_prefill.py --stage vllm   --out DIR   # TTFT, vLLM dense
  python phase4_llm/bench_g1_prefill.py --stage ppl    --out DIR   # 16K / 32K window PPL
  python phase4_llm/bench_g1_prefill.py --stage report --out DIR   # gate + markdown

TTFT here = one batch-1 forward over the whole prompt that returns the first
token's logits (HF: logits_to_keep=1; vLLM: max_tokens=1, prefix cache off,
default chunked prefill, i.e. what a vLLM user gets).

G1 gate: end-to-end HF prefill >= 1.2x faster with QSA at 16K or 32K, at a
top-k whose window PPL is within +1 % of dense. vLLM dense is reported next to
it so the card can say honestly where QSA stands against the usual server.
"""

import argparse, glob, json, math, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

LENS = [8192, 16384, 32768]


def _dump(out, name, obj):
    with open(os.path.join(out, name), 'w') as f:
        json.dump(obj, f, indent=2)


def _text_ids(tok, need):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                    split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    assert ids.numel() >= need, (ids.numel(), need)
    return ids


def _time(fn, warm=2, it=5):
    import torch
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(it):
        torch.cuda.synchronize(); t = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return {'median_ms': round(1e3 * statistics.median(ts), 2),
            'min_ms': round(1e3 * min(ts), 2), 'runs_ms': [round(1e3 * x, 2) for x in ts]}


def stage_kernel(a):
    """Attention op only, at Qwen3-4B head shapes (32 q heads, 8 kv heads, d=128)."""
    from phase4_llm.bench_ql3 import kernel_bench
    rep = {}
    for k in a.topks:
        rep[f'top{k}'] = kernel_bench('cuda', LENS, H=32, Hkv=8, D=128, topk=k)
    return rep


YARN = 0.0          # set from --yarn: YaRN factor over Qwen3's native 32K (4 -> 128K)


def _yarn_overrides():
    if not YARN:
        return {}
    y = {"rope_type": "yarn", "factor": YARN, "original_max_position_embeddings": 32768}
    return {"rope_scaling": y, "max_position_embeddings": int(32768 * YARN)}


def _load(model_id, impl):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_id)
    if YARN:
        o = _yarn_overrides()
        rp = dict(getattr(cfg, 'rope_parameters', None) or {})
        if rp or hasattr(cfg, 'rope_parameters'):           # transformers >= 5
            rp.update(o['rope_scaling'])
            rp.setdefault('rope_theta', getattr(cfg, 'rope_theta', 1e6))
            cfg.rope_parameters = rp
        cfg.rope_scaling = dict(rp or o['rope_scaling'])
        cfg.max_position_embeddings = o['max_position_embeddings']
    return AutoModelForCausalLM.from_pretrained(
        model_id, config=cfg, dtype=torch.bfloat16, attn_implementation=impl).to('cuda').eval()


def stage_hf(a):
    import torch
    from transformers import AutoTokenizer
    from phase4_llm import qsa_attention as Q
    Q.register_hf()
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = _text_ids(tok, max(LENS))
    rep = {'gpu': torch.cuda.get_device_name(), 'model': a.model,
           'torch': torch.__version__, 'rows': []}
    arms = [('sdpa', 'sdpa', None)] + [(f'qsa_top{k}', 'qsa', k) for k in a.topks]
    for name, impl, k in arms:
        m = _load(a.model, impl)
        if k is not None:
            Q.QSA_CFG.update(topk=k, per_layer_topk=None, min_len=a.min_len)
        for N in LENS:
            x = ids[:N].unsqueeze(0).cuda()

            def fwd():
                with torch.no_grad():
                    return m(x, use_cache=True, logits_to_keep=1).logits

            torch.cuda.reset_peak_memory_stats()
            r = _time(fwd)
            r.update(arm=name, N=N, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            # same first token as dense?  (cheap sanity check on top of PPL)
            r['first_token'] = int(fwd()[0, -1].argmax())
            print(r, flush=True)
            rep['rows'].append(r)
            _dump(a.out, 'hf_ttft.json', rep)
        del m
        torch.cuda.empty_cache()
    return rep


def stage_vllm(a):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    import vllm, torch
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = _text_ids(tok, max(LENS)).tolist()
    kw = {}
    if YARN:
        o = _yarn_overrides()
        kw['hf_overrides'] = {'rope_scaling': o['rope_scaling'], 'rope_parameters': dict(o['rope_scaling'], rope_theta=1e6),
                              'max_position_embeddings': o['max_position_embeddings']}
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=max(LENS) + 256, **kw,
              enable_prefix_caching=False, gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    rep = {'vllm': vllm.__version__, 'model': a.model, 'rows': []}
    for N in LENS:
        p = {'prompt_token_ids': ids[:N]}

        def gen():
            return llm.generate([p], sp, use_tqdm=False)

        r = _time(gen)
        r.update(arm='vllm_dense', N=N, first_token=gen()[0].outputs[0].token_ids[0])
        print(r, flush=True)
        rep['rows'].append(r)
        _dump(a.out, 'vllm_ttft.json', rep)
    return rep


def stage_ppl(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from phase4_llm import qsa_attention as Q
    Q.register_hf()
    tok = AutoTokenizer.from_pretrained(a.model)
    plan = [(N, max(1, a.ppl_tokens // N)) for N in LENS if N >= a.min_len]
    ids = _text_ids(tok, max(w * n for w, n in plan))
    rep = {'model': a.model, 'rows': []}
    arms = [('dense', 'sdpa', None)] + [(f'qsa_top{k}', 'qsa', k) for k in a.topks]
    for name, impl, k in arms:
        m = _load(a.model, impl)
        if k is not None:
            Q.QSA_CFG.update(topk=k, per_layer_topk=None, min_len=a.min_len)
        head = m.get_output_embeddings()
        for win, nwin in plan:
            tot, n, t0 = 0.0, 0, time.time()
            with torch.no_grad():
                for w in range(nwin):
                    x = ids[w * win:(w + 1) * win].unsqueeze(0).cuda()
                    h = m.model(x).last_hidden_state[0]
                    for s in range(0, win - 1, 4096):    # chunked LM head: no 32K x vocab logits
                        e = min(s + 4096, win - 1)
                        lg = head(h[s:e]).float()
                        tot += F.cross_entropy(lg, x[0, s + 1:e + 1], reduction='sum').item()
                    n += win - 1
            r = {'arm': name, 'win': win, 'windows': nwin, 'ppl': round(math.exp(tot / n), 4),
                 'wall_s': round(time.time() - t0, 1)}
            print(r, flush=True)
            rep['rows'].append(r)
            _dump(a.out, 'ppl.json', rep)
        del m
        torch.cuda.empty_cache()
    return rep


def stage_report(a):
    ld = lambda f: json.load(open(os.path.join(a.out, f))) if os.path.exists(os.path.join(a.out, f)) else None
    hf, vl, pp, kn = ld('hf_ttft.json'), ld('vllm_ttft.json'), ld('ppl.json'), ld('kernel.json')
    lines = [f"# G1: QSA end-to-end prefill on {a.model}", ""]
    gate = {'rule': '>=1.2x HF end-to-end prefill at 16K or 32K, window PPL <= +1 % (same top-k)',
            'pass': False, 'passing': []}
    ppl_rel = {}
    if pp:
        dense = {r['win']: r['ppl'] for r in pp['rows'] if r['arm'] == 'dense'}
        lines += ["## Window PPL (WikiText-103 test)", "", "| arm | window | PPL | vs dense |", "|---|---|---|---|"]
        for r in pp['rows']:
            rel = 100 * (r['ppl'] - dense[r['win']]) / dense[r['win']] if r['win'] in dense else float('nan')
            ppl_rel[(r['arm'], r['win'])] = rel
            lines.append(f"| {r['arm']} | {r['win']} | {r['ppl']} | {rel:+.2f} % |")
        lines.append("")
    if kn:
        lines += ["## Attention op only (4B head shapes)", "", "| top-k | N | dense ms | QSA ms | speedup |",
                  "|---|---|---|---|---|"]
        for k, rows in kn.items():
            for r in rows:
                lines.append(f"| {k} | {r['N']} | {r['dense_ms']} | {r['qsa_ms']} | {r['speedup']}x |")
        lines.append("")
    if hf:
        t = {(r['arm'], r['N']): r for r in hf['rows']}
        v = {r['N']: r for r in (vl or {'rows': []})['rows']}
        arms = sorted({r['arm'] for r in hf['rows']} - {'sdpa'})
        lines += ["## End-to-end prefill, batch 1 (median ms)", "",
                  "| N | HF SDPA | " + " | ".join(f"HF {x}" for x in arms) + " | vLLM dense | best QSA vs HF SDPA | best QSA vs vLLM |",
                  "|---" * (5 + len(arms)) + "|"]
        for N in LENS:
            if ('sdpa', N) not in t:
                continue
            d = t[('sdpa', N)]['median_ms']
            cells, best = [], None
            for x in arms:
                q = t.get((x, N))
                if not q:
                    cells.append('-'); continue
                sp = d / q['median_ms']
                cells.append(f"{q['median_ms']} ({sp:.2f}x)")
                win = N
                rel = ppl_rel.get((x.replace('qsa_', 'qsa_'), win))
                ok_q = rel is not None and rel <= 1.0
                if N >= a.min_len and sp >= 1.2 and ok_q:
                    gate['passing'].append({'arm': x, 'N': N, 'speedup': round(sp, 3), 'ppl_rel_pct': round(rel, 3)})
                if ok_q and (best is None or q['median_ms'] < best[1]):
                    best = (x, q['median_ms'])
            vm = v.get(N, {}).get('median_ms')
            bs = f"{d / best[1]:.2f}x ({best[0]})" if best else 'no arm within +1 % PPL'
            bv = f"{vm / best[1]:.2f}x" if (best and vm) else '-'
            lines.append(f"| {N} | {d} | " + " | ".join(cells) + f" | {vm if vm else '-'} | {bs} | {bv} |")
        lines.append("")
    gate['pass'] = bool(gate['passing'])
    lines += [f"**G1 gate ({gate['rule']}): {'PASS' if gate['pass'] else 'FAIL'}**", ""]
    _dump(a.out, 'g1_gate.json', gate)
    open(os.path.join(a.out, 'G1_RESULTS.md'), 'w').write("\n".join(lines))
    print("\n".join(lines))
    return gate


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['kernel', 'hf', 'vllm', 'ppl', 'report'])
    ap.add_argument('--model', default='Qwen/Qwen3-4B')
    ap.add_argument('--out', default='/workspace/g1')
    ap.add_argument('--topks', type=int, nargs='+', default=[8, 16])
    ap.add_argument('--min-len', type=int, default=16384)
    ap.add_argument('--lens', type=int, nargs='+', default=[8192, 16384, 32768])
    ap.add_argument('--ppl-tokens', type=int, default=131072)
    ap.add_argument('--yarn', type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    LENS[:] = a.lens
    YARN = a.yarn
    if a.stage == 'kernel':
        _dump(a.out, 'kernel.json', stage_kernel(a))
    else:
        globals()['stage_' + a.stage](a)
