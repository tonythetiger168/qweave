"""
G2: long-context accuracy, vLLM dense vs vLLM + QSA (Qwen3-4B, YaRN 4)
=====================================================================
G1c showed QSA inside vLLM prefills 2.0x faster at 64K for +0.69 % window
PPL, but greedy text diverged from dense after 2 tokens. G2 checks whether
answers that depend on the long context stay right.

Tasks (same prompts for both arms, greedy, chat template, thinking off):
  * RULER-style synthetic tasks on a WikiText haystack, at ~32K / 64K / 128K:
      niah_single     one "special magic number" needle, random depth
      niah_multikey   4 needles with different keys, ask for one
      niah_multivalue 4 values for the same key, ask for all
      vt              variable tracking: 1 chain of 4 hops + 4 distractor chains
  * LongBench v2 (zai-org/LongBench-v2) multiple choice items whose prompt is
    33K-127K tokens (real documents; 4B accuracy is near chance, so this is
    mainly an answer-agreement check).

One engine, max_num_seqs=1, so every prompt is a single-request prefill and
takes the QSA path when >= min_len (counted per arm).

  python phase4_llm/bench_g2_longctx.py --stage run    --out DIR
  python phase4_llm/bench_g2_longctx.py --stage report --out DIR
"""

import argparse, json, os, random, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

from phase4_llm import bench_g1_prefill as G1     # noqa: E402

WORDS = ("apple river stone violet harbor maple copper falcon lantern meadow orbit pepper "
         "quartz saddle timber velvet walnut zephyr amber bishop cactus dolphin ember fjord "
         "glacier hazel iris jasper kettle lilac marble nectar onyx pebble quill raven").split()


# ----------------------------------------------------------------------
# RULER-style generators: return (needles: list[str], question, answers: list[str])
# ----------------------------------------------------------------------
def _num(rng):
    return str(rng.randint(1_000_000, 9_999_999))


def t_niah_single(rng):
    key = rng.choice(WORDS) + '-' + rng.choice(WORDS)
    v = _num(rng)
    return ([f"The special magic number for {key} is: {v}."],
            f"What is the special magic number for {key} mentioned in the provided text?", [v])


def t_niah_multikey(rng):
    keys = rng.sample(WORDS, 8)
    keys = [keys[2 * i] + '-' + keys[2 * i + 1] for i in range(4)]
    vals = [_num(rng) for _ in keys]
    i = rng.randrange(4)
    return ([f"The special magic number for {k} is: {v}." for k, v in zip(keys, vals)],
            f"What is the special magic number for {keys[i]} mentioned in the provided text?", [vals[i]])


def t_niah_multivalue(rng):
    key = rng.choice(WORDS) + '-' + rng.choice(WORDS)
    vals = [_num(rng) for _ in range(4)]
    return ([f"One of the special magic numbers for {key} is: {v}." for v in vals],
            f"What are all the special magic numbers for {key} mentioned in the provided text? "
            f"List every one.", vals)


def t_vt(rng):
    names = rng.sample([a + b for a in "ABCDEFGHJKLMNPQRSTUVWXYZ" for b in "ABCDEFGHJKLMNPQRSTUVWXYZ"], 25)
    chains, start = [], _num(rng)[:5]
    vals = [start] + [str(rng.randint(10000, 99999)) for _ in range(4)]
    needles = []
    for c in range(5):
        vs = names[c * 5:(c + 1) * 5]
        needles.append(f"VAR {vs[0]} = {vals[c]}")
        for j in range(1, 5):
            needles.append(f"VAR {vs[j]} = VAR {vs[j - 1]}")
        chains.append(vs)
    return (needles, f"Find all variables that are assigned the value {start} in the text above "
                     f"(directly or through other variables). List their names.", chains[0])


TASKS = {'niah_single': t_niah_single, 'niah_multikey': t_niah_multikey,
         'niah_multivalue': t_niah_multivalue, 'vt': t_vt}


def score(task, text, answers):
    if task == 'longbench':
        m = re.findall(r"\(?\b([ABCD])\b\)?", text.split('</think>')[-1])
        return float(bool(m) and m[0] == answers[0])
    # gpt-oss writes numbers with thousands separators ("6,088,743", "9\u202f002\u202f896")
    text = re.sub(r'(?<=\d)[,\u202f\u2009\u00a0\u2007 ](?=\d{3}\b)', '', text)
    found = sum(1 for a in answers if re.search(r'\b' + re.escape(a) + r'\b', text))
    return found / len(answers)


def chat_prompt(tok, content):
    """Chat-formatted prompt, thinking off. Qwen3: enable_thinking=False. gpt-oss (harmony
    format): low reasoning effort and the assistant turn opened directly on the final
    channel, so the short answer comes first instead of a long analysis channel."""
    msgs = [{'role': 'user', 'content': content}]
    if 'gpt-oss' in getattr(tok, 'name_or_path', '').lower():
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                    reasoning_effort='low')
        return p + '<|channel|>final<|message|>'
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def build_ruler(tok, hay_ids, task, target, rng):
    needles, q, ans = TASKS[task](rng)
    head = ("Below is a long text with some special statements hidden in it. Memorize them; "
            "you will be asked about them afterwards.\n\n")
    tail = f"\n\nQuestion: {q}\nAnswer briefly."

    def wrap(body):
        return chat_prompt(tok, head + body + tail)

    over = len(tok(wrap(" ".join(needles)), add_special_tokens=False).input_ids)
    budget = target - over - 16
    st = rng.randrange(0, len(hay_ids) - budget - 1)
    hay = tok.decode(hay_ids[st:st + budget])
    paras = hay.split("\n")
    order = list(needles)
    if task == 'vt':                      # keep each chain's hops in order, interleave chains
        pos = sorted(rng.sample(range(1, len(paras)), len(order)))
        chains = [order[i * 5:(i + 1) * 5] for i in range(5)]
        rng.shuffle(chains)
        flat = [x for grp in zip(*chains) for x in grp]
        order = flat
    else:
        pos = sorted(rng.sample(range(1, len(paras)), len(order)))
        rng.shuffle(order)
    for p, n in sorted(zip(pos, order), reverse=True):
        paras.insert(p, n)
    prompt = wrap("\n".join(paras))
    return prompt, ans


def build_longbench(tok, lo, hi, limit, rng):
    from datasets import load_dataset
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    items = []
    for x in ds:
        if x['length'] == 'long':
            continue
        q = (f"Please read the following text and answer the question.\n\n<text>\n{x['context']}\n</text>\n\n"
             f"What is the correct answer to this question: {x['question']}\n"
             f"Choices:\n(A) {x['choice_A']}\n(B) {x['choice_B']}\n(C) {x['choice_C']}\n(D) {x['choice_D']}\n\n"
             f"Answer with only the letter of the correct choice, e.g. (A).")
        p = chat_prompt(tok, q)
        n = len(tok(p, add_special_tokens=False).input_ids)
        if lo <= n <= hi:
            items.append({'task': 'longbench', 'len': n, 'prompt': p, 'answers': [x['answer']],
                          'id': x['_id'], 'domain': x['domain']})
    rng.shuffle(items)
    return sorted(items[:limit], key=lambda r: r['len'])


# ----------------------------------------------------------------------
def stage_run(a):
    import torch
    from vllm import LLM, SamplingParams
    import vllm
    from transformers import AutoTokenizer
    from phase4_llm import qsa_vllm as QV
    QV.install(enabled=False, topk=a.topk, min_len=a.min_len)
    tok = AutoTokenizer.from_pretrained(a.model)
    hay_ids = G1._text_ids(tok, max(a.lens)).tolist()
    rng = random.Random(a.seed)
    items = []
    for L in a.lens:
        n = a.n_per_len.get(L, a.n)
        for task in a.tasks:
            for i in range(n):
                p, ans = build_ruler(tok, hay_ids, task, L, rng)
                items.append({'task': task, 'target': L, 'prompt': p, 'answers': ans, 'i': i})
    if a.longbench:
        try:
            for it in build_longbench(tok, a.min_len + 256, max(a.lens), a.longbench, rng):
                it['target'] = 'lb'
                items.append(it)
        except Exception as e:                                       # noqa: BLE001
            print('LongBench v2 skipped:', e, flush=True)
    for it in items:
        it['len'] = len(tok(it['prompt'], add_special_tokens=False).input_ids)
    print(f"{len(items)} prompts; max len {max(it['len'] for it in items)}", flush=True)

    kw = {}
    if a.yarn:
        G1.YARN = a.yarn
        o = G1._yarn_overrides()
        kw['hf_overrides'] = {'rope_scaling': o['rope_scaling'],
                              'rope_parameters': dict(o['rope_scaling'], rope_theta=1e6),
                              'max_position_embeddings': o['max_position_embeddings']}
    mx = max(a.lens) + 2048
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=mx, max_num_batched_tokens=mx,
              max_num_seqs=1, enable_prefix_caching=False, gpu_memory_utilization=0.85, seed=0,
              attention_config={'backend': 'FLASH_ATTN'}, **kw)
    sp = SamplingParams(max_tokens=a.max_tokens, temperature=0.0)
    rep = {'vllm': vllm.__version__, 'gpu': torch.cuda.get_device_name(), 'model': a.model,
           'topk': a.topk, 'min_len': a.min_len, 'arms': {}, 'items': [
               {k: v for k, v in it.items() if k != 'prompt'} for it in items]}
    for arm in a.arms:
        QV.apply_arm(arm)
        c0, t0 = QV.STATS['qsa_calls'], time.time()
        res = []
        for c in range(0, len(items), 20):
            chunk = items[c:c + 20]
            outs = llm.generate([{'prompt': it['prompt']} for it in chunk], sp, use_tqdm=False)
            for it, o in zip(chunk, outs):
                txt = o.outputs[0].text
                res.append({'text': txt[:400], 'score': score(it['task'], txt, it['answers'])})
            rep['arms'][arm] = {'results': res, 'partial': True}
            json.dump(rep, open(os.path.join(a.out, 'g2.json'), 'w'), indent=1)
            print(f"{arm}: {len(res)}/{len(items)} done, {time.time() - t0:.0f} s, "
                  f"mean score {sum(r['score'] for r in res) / len(res):.3f}, "
                  f"qsa calls {QV.STATS['qsa_calls'] - c0}", flush=True)
        rep['arms'][arm] = {'results': res, 'qsa_layer_calls': QV.STATS['qsa_calls'] - c0,
                            'wall_s': round(time.time() - t0, 1),
                            'kernel_used': QV.STATS['kernel_used'] if arm != 'dense' else None,
                            'fallback_error': QV.STATS['fallback_error']}
        print(arm, rep['arms'][arm]['wall_s'], 's, qsa calls', rep['arms'][arm]['qsa_layer_calls'], flush=True)
        json.dump(rep, open(os.path.join(a.out, 'g2.json'), 'w'), indent=1)
    return rep


def stage_report(a):
    rep = json.load(open(os.path.join(a.out, 'g2.json')))
    items, arms = rep['items'], rep['arms']
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault((it['target'], it['task']), []).append(i)
    L = [f"# G2: long-context accuracy, {rep['model']}, vLLM {rep['vllm']}, QSA top-{rep['topk']} "
         f"(min_len {rep['min_len']})", "",
         "Score = fraction of required answers found (RULER-style), or MC accuracy (LongBench v2). "
         "Same prompts, greedy, for both arms.", "",
         "| length | task | n | " + " | ".join(arms) + " | " +
         " | ".join(f"{x} - dense" for x in arms if x != 'dense') + " |",
         "|---" * (3 + 2 * len(arms) - 1) + "|"]
    gate_rows = {}
    qa = [x for x in arms if x != 'dense']
    for (tgt, task), idx in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        s = {arm: sum(arms[arm]['results'][i]['score'] for i in idx) / len(idx) for arm in arms}
        ds = {x: s[x] - s['dense'] for x in qa} if 'dense' in s else {}
        L.append(f"| {tgt} | {task} | {len(idx)} | " + " | ".join(f"{100 * s[x]:.1f}" for x in arms) +
                 " | " + " | ".join(f"{100 * ds[x]:+.1f}" for x in qa) + " |")
        for x in qa:
            gate_rows.setdefault(x, {}).setdefault(tgt, []).append(ds.get(x, 0.0))
    L.append("")
    for arm, v in arms.items():
        L.append(f"- {arm}: wall {v['wall_s']} s for {len(items)} prompts, QSA layer calls {v['qsa_layer_calls']}"
                 + (f", kernel {v['kernel_used']}" if v['kernel_used'] else '')
                 + (f", fallback error: {v['fallback_error']}" if v.get('fallback_error') else ''))
    mean = {x: {str(t): round(100 * sum(v) / len(v), 2) for t, v in rows.items()} for x, rows in gate_rows.items()}
    passing = [x for x, m in mean.items()
               if all(d >= -2.0 for t, d in m.items() if t in ('32768', '65536', '33000', '65000'))]
    gate = {'rule': 'RULER-style mean score drop (QSA - dense) <= 2 pt at 32K and 64K',
            'mean_delta_pt': mean, 'passing_arms': passing, 'pass': bool(passing)}
    L += ["", "Mean QSA - dense per length (pt): " + json.dumps(mean), "",
          f"**G2 gate ({gate['rule']}): {'PASS ' + str(passing) if gate['pass'] else 'FAIL'}**"]
    json.dump(gate, open(os.path.join(a.out, 'g2_gate.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'G2_RESULTS.md'), 'w').write("\n".join(L) + "\n")
    print("\n".join(L))
    return gate


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['run', 'report'])
    ap.add_argument('--model', default='Qwen/Qwen3-4B')
    ap.add_argument('--out', default='/workspace/g2')
    ap.add_argument('--lens', type=int, nargs='+', default=[33000, 65000, 128000])
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--n128', type=int, default=15)
    ap.add_argument('--tasks', nargs='+', default=list(TASKS))
    ap.add_argument('--longbench', type=int, default=60)
    ap.add_argument('--arms', nargs='+', default=['dense', 'fa4'])
    ap.add_argument('--topk', type=int, default=64)
    ap.add_argument('--min-len', type=int, default=32768)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--yarn', type=float, default=4.0, help='Qwen3 YaRN factor; 0 = model config as is (gpt-oss)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.n_per_len = {L: a.n128 for L in a.lens if L > 100000}
    os.makedirs(a.out, exist_ok=True)
    globals()['stage_' + a.stage](a)
