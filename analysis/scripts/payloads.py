"""Recover the LLM's answer for every coarse payload by hashing the payload grid (read-only)."""
import hashlib
import itertools
import json
import sys

ROOT, OUT = sys.argv[1], sys.argv[2]
ETYPES = ["major_contract", "production_halt", "price_hike", "capacity_expansion", "guidance_cut"]
RELS = ["supplies_to", "buys_from", "same_industry", "co_holder"]
res = {}
for model in ("qwen-plus", "qwen-turbo", "qwen-max", "qwen-long"):
    tab = json.load(open(f"{ROOT}/data_frozen_reasoner/{model}.json", encoding="utf8"))
    found = {}
    for e, r, h, b in itertools.product(ETYPES, RELS, (1, 2, 3), ("high", "mid", "low")):
        p = f"event={e}; relation={r}; hop={h}; link_strength={b}"
        k = hashlib.sha1(p.encode("utf-8")).hexdigest()
        if k in tab:
            found[p] = {"direction": tab[k]["direction"], "confidence": tab[k]["confidence"]}
    res[model] = {"n_table": len(tab), "n_coarse_found": len(found), "payloads": found}
    print(model, "table", len(tab), "coarse payloads found", len(found))
json.dump(res, open(OUT, "w"), indent=1)
plus = res["qwen-plus"]["payloads"]
print()
for p, v in sorted(plus.items(), key=lambda kv: (-kv[1]["confidence"], kv[0])):
    print(f"{v['confidence']:.2f} {v['direction']:+d}  {p}")
