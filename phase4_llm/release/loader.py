"""
Load a DiracLM model folder (or hub id)
=======================================
    from phase4_llm.release.loader import load_diraclm
    model, tok = load_diraclm("DiracLM/DiracLM-4B")

A DiracLM folder is a normal transformers checkpoint plus
`diraclm_config.json`. If that file enables QSA, the "qsa" attention
implementation is registered and used: prompts of at least `min_len`
tokens get block-sparse prefill, shorter prompts and every decode step run
dense SDPA. Without qweave installed the checkpoint still loads as the
plain base architecture (dense attention), so no trust_remote_code is
needed.
"""

import json
import os
from typing import Dict, Optional, Tuple

CONFIG_NAME = "diraclm_config.json"


def read_diraclm_config(path: str) -> Dict:
    local = os.path.join(path, CONFIG_NAME)
    if os.path.exists(local):
        with open(local) as f:
            return json.load(f)
    if os.path.isdir(path):
        return {}
    try:                                     # hub id
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(path, CONFIG_NAME)) as f:
            return json.load(f)
    except Exception:                        # noqa: BLE001 - plain checkpoint
        return {}


def load_diraclm(path: str, device: Optional[str] = None, dtype=None,
                 qsa: Optional[bool] = None) -> Tuple[object, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = read_diraclm_config(path)
    q = cfg.get("components", {}).get("qsa")
    use_qsa = bool(q) if qsa is None else qsa
    attn = "sdpa"
    if use_qsa and q:
        from phase4_llm import qsa_attention as Q
        Q.register_hf()
        Q.QSA_CFG.update({k: q[k] for k in ("topk", "block", "local", "sink", "min_len") if k in q})
        attn = "qsa"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # a runtime-only release (no new weights) names its base checkpoint in
    # diraclm_config.json["weights_from"]; the weights are loaded from there
    src = cfg.get("weights_from") or path
    tok = AutoTokenizer.from_pretrained(src)
    kw = {}
    if cfg.get("rope_scaling"):              # e.g. YaRN for prompts past the native window
        from transformers import AutoConfig
        mc = AutoConfig.from_pretrained(src)
        rs = dict(cfg["rope_scaling"])
        rp = dict(getattr(mc, "rope_parameters", None) or {})
        if rp or hasattr(mc, "rope_parameters"):      # transformers >= 5
            rp.update(rs)
            rp.setdefault("rope_theta", getattr(mc, "rope_theta", 1e6))
            mc.rope_parameters = rp
        mc.rope_scaling = dict(rp or rs)
        mc.max_position_embeddings = int(rs["original_max_position_embeddings"] * rs["factor"])
        kw["config"] = mc
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=dtype or torch.bfloat16, attn_implementation=attn, **kw).to(device).eval()
    return model, tok
