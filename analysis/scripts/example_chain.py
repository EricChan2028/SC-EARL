"""Real k-hop neighbourhood of the overview's example event (read-only; mirrors scearl/kg.py activate()).
Outputs every activated target with hop, first relation, potential, strength bucket, the recorded LLM
answer for its coarse payload, the graph direction and the realised 3-day forward return."""
import csv
import json
import sys
from collections import defaultdict

ROOT, OUT = sys.argv[1], sys.argv[2]
D = ROOT + "/data_cleangraph30_pretest"
POL = {"supplies_to": 1.0, "buys_from": -1.0, "same_industry": 0.6, "co_holder": 0.4}
GAMMA, HOPS = 0.6, 3

edges = list(csv.DictReader(open(D + "/supply_chain.csv", encoding="utf8")))
adj = defaultdict(list)
for e in edges:
    adj[e["src"]].append((e["dst"], POL[e["relation"]] * float(e["weight"]), e["relation"]))

ev = [e for e in csv.DictReader(open(D + "/events.csv", encoding="utf8"))
      if e["date"] == "2023-12-01" and e["etype"] == "production_halt"]
rows = list(csv.reader(open(D + "/prices.csv", encoding="utf8")))
tick, dates = rows[0][1:], [r[0] for r in rows[1:]]
P = [[float(x) for x in r[1:]] for r in rows[1:]]
resp = json.load(open(ROOT + "/outputs/reported/aaai_pt_llmfamily/per_payload_responses.json",
                      encoding="utf8"))["qwen-plus"]


def bucket(x):
    x = abs(x)
    return "high" if x >= 0.03 else ("mid" if x >= 0.01 else "low")


out = {}
for e in ev:
    src, sig, mag = e["ticker"], int(e["sign"]), float(e["magnitude"])
    shock = sig * mag
    res, frontier, visited, first_rel, parent = {}, {src: shock}, {src}, {}, {}
    for hop in range(1, HOPS + 1):
        nxt = defaultdict(float)
        for node, val in frontier.items():
            for dst, sw, rel in adj.get(node, []):
                if dst in visited:
                    continue
                nxt[dst] += val * sw * GAMMA ** hop
                first_rel.setdefault(dst, rel)
                parent.setdefault(dst, node)
        if not nxt:
            break
        for dst, val in nxt.items():
            visited.add(dst)
            res[dst] = {"hop": hop, "relation": first_rel[dst], "parent": parent[dst], "phi": val}
        frontier = dict(nxt)
    t = dates.index(e["date"])
    tgt = []
    for v, d in sorted(res.items(), key=lambda kv: (kv[1]["hop"], -abs(kv[1]["phi"]))):
        key = f"event={e['etype']}; relation={d['relation']}; hop={d['hop']}; link_strength={bucket(d['phi'])}"
        a = resp.get(key)
        j = tick.index(v)
        path = [P[t + k][j] / P[t][j] - 1.0 for k in range(0, 4)]
        g = 1 if d["phi"] > 0 else -1
        tgt.append({"target": v, **d, "bucket": bucket(d["phi"]), "payload": key,
                    "kappa": a and a["confidence"], "d": a and a["direction"],
                    "rationale": a and a["rationale"], "g": g, "cum_ret_t_to_t3": path})
    out[src] = {"date": e["date"], "sign": sig, "magnitude": mag, "targets": tgt}
    print(f"source {src} sign {sig} mag {mag}: {len(tgt)} targets")
    for x in tgt:
        print(f"  hop{x['hop']} {x['target']} via {x['relation']:13s} from {x['parent']} phi={x['phi']:+.5f} "
              f"{x['bucket']:4s} kappa={x['kappa']} d={x['d']} g={x['g']:+d} "
              f"r3={x['cum_ret_t_to_t3'][-1]:+.4f}")
json.dump(out, open(OUT, "w", encoding="utf8"), indent=1, ensure_ascii=False)
