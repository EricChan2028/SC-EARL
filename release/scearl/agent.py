"""LLM propagation-reasoning agent.

The agent is NOT a price predictor. Given an event and a candidate target node
together with the supply-chain path that connects them, it returns a structured
*propagation hypothesis*:

    {direction in {-1,0,+1}, confidence in [0,1], rationale}

This injects industry/common-sense causal knowledge that a pure GNN cannot learn
from price history alone. Two providers:

  * ``qwen``  -- calls a DashScope OpenAI-compatible endpoint. API key is read
                 from env ``DASHSCOPE_API_KEY``. Calls are cached on disk, and
                 only fire on (sparse) events, so cost/throughput is bounded.
  * ``frozen`` -- reads a rationale-free table of previously recorded
                  direction/confidence outputs and raises on every cache miss.
                  This is the deterministic, offline paper-reproduction mode.
  * ``mock``  -- a deterministic, calibrated surrogate that maps graph+event
                 features to a confidence. Lets the full pipeline run offline and
                 serves as a strong "no-LLM" ablation baseline.

Paper cross-reference: ``paper_aaai/main.tex``, Eq. (3), label ``eq:hyp``
(the structured direction/confidence propagation hypothesis); the signed
confidence enters the decision state in Eq. (4), label ``eq:state``.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .utils import load_json, save_json


@dataclass
class PropagationHypothesis:
    """Structured output of Eq. (3) (``paper_aaai/main.tex``, ``eq:hyp``)."""

    direction: int          # -1 / 0 / +1
    confidence: float       # [0, 1]
    rationale: str = ""

    def signed_conf(self) -> float:
        return self.direction * self.confidence


SYSTEM_PROMPT = (
    "You are a sell-side equity analyst specializing in supply-chain spillovers in "
    "the Chinese A-share market. A corporate EVENT occurs at a SOURCE firm and may "
    "propagate to a TARGET firm linked through a supply-chain RELATION. Reason from "
    "the economic semantics of the event and the relation direction:\n"
    " - supplies_to: SOURCE is a supplier of TARGET. A positive demand/contract "
    "event at the supplier often signals downstream strength (move TARGET up); a "
    "supplier production_halt or price_hike RAISES the buyer's cost/risk (move "
    "TARGET down).\n"
    " - buys_from: SOURCE is a customer of TARGET. A guidance_cut or production_halt "
    "at the customer reduces orders to the supplier (move TARGET down); a major "
    "contract / capacity_expansion at the customer lifts the supplier (up).\n"
    " - same_industry: peers; shocks often co-move, but competitive substitution "
    "can invert the sign.\n"
    "Event types: major_contract (大单/中标, positive), production_halt (停产/事故, "
    "negative), price_hike (涨价, raises supplier revenue but buyer cost), "
    "capacity_expansion (扩产, demand-driven positive but may pressure margins), "
    "guidance_cut (业绩预减, negative).\n"
    "Decide whether the TARGET stock moves UP (+1), DOWN (-1), or is UNAFFECTED (0) "
    "over the next few trading days, with a calibrated confidence in [0,1] that is "
    "LOW for far hops or weak links. Respond as compact JSON only: "
    "{\"direction\": int, \"confidence\": float, \"rationale\": str}."
)


class PropagationAgent:
    def __init__(self, cfg: dict):
        self.cfg = cfg["agent"]
        self.provider = self.cfg.get("provider", "mock")
        self.cache_path = self.cfg.get("cache_path", "outputs/cache/llm_cache.json")
        self._cache = load_json(self.cache_path, default={}) or {}
        if self.provider == "frozen":
            model = self.cfg.get("model", "qwen-plus")
            frozen_path = self.cfg.get(
                "frozen_path",
                os.path.join("data_frozen_reasoner", f"{model}.json"),
            )
            frozen = load_json(frozen_path, default={}) or {}
            if not frozen:
                raise RuntimeError(
                    f"frozen provider table not found or empty: {frozen_path}"
                )
            # A private experiment cache may contain deliberate overrides; keep
            # those while using the released table as the complete base.
            frozen.update(self._cache)
            self._cache = frozen
        self._client = None
        if self.provider == "qwen":
            self._init_qwen()

    def _init_qwen(self):
        from openai import OpenAI

        key = os.environ.get("DASHSCOPE_API_KEY", "")
        if not key:
            raise RuntimeError(
                "provider=qwen but DASHSCOPE_API_KEY not set. "
                "Export it or use agent.provider=mock."
            )
        self._client = OpenAI(api_key=key, base_url=self.cfg["api_base"])

    # ----------------------------------------------------------------- #
    def _key(self, payload: str) -> str:
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def reason(
        self,
        etype: str,
        source: str,
        target: str,
        hop: int,
        relation_path: str,
        graph_potential: float,
        relation: str = "supplies_to",
        company_name: str = "",
        industry: str = "",
        announcement_title: str = "",
        announcement_summary: str = "",
        announcement_text: str = "",
        match_strategy: str = "",
    ) -> PropagationHypothesis:
        """Return the Eq. (3) (``eq:hyp``) direction/confidence hypothesis.

        The caller stores ``direction * confidence`` as the LLM component of
        the Eq. (4) state vector (``paper_aaai/main.tex``, ``eq:state``).
        """
        # The Qwen payload deliberately exposes only the relation type, hop, and
        # the strength MAGNITUDE -- NOT the graph's directional guess -- so the LLM
        # contributes INDEPENDENT event-semantics reasoning rather than echoing the
        # graph polarity (which is already a separate feature for the RL policy).
        # Bucket link strength so the cache key is coarse -> the number of UNIQUE
        # Qwen calls is bounded by (event x relation x hop x strength_bucket),
        # i.e. a few hundred at most, regardless of how many decisions reuse them.
        mag = abs(graph_potential)
        bucket = "high" if mag >= 0.03 else ("mid" if mag >= 0.01 else "low")
        prompt_mode = self.cfg.get("prompt_mode", "coarse")
        if prompt_mode == "text" and (announcement_title or announcement_summary or announcement_text):
            text = announcement_text or announcement_summary or announcement_title
            text = str(text).replace("\n", " ")[:700]
            payload = (
                f"event={etype}; relation={relation}; hop={hop}; link_strength={bucket}; "
                f"source_company={company_name}; source_industry={industry}; "
                f"announcement_title={announcement_title[:180]}; "
                f"announcement_summary={announcement_summary[:240]}; "
                f"announcement_text={text}; match_strategy={match_strategy}"
            )
        else:
            payload = (
                f"event={etype}; relation={relation}; hop={hop}; link_strength={bucket}"
            )
        cached = self._cache.get(self._key(payload))
        if cached is not None:
            return PropagationHypothesis(**cached)

        if self.provider == "mock":
            hyp = self._mock(etype, hop, graph_potential)
        elif self.provider == "qwen":
            hyp = self._qwen(payload)
        elif self.provider == "frozen":
            raise RuntimeError(
                "frozen reasoner output missing for payload hash "
                f"{self._key(payload)}; no network fallback is permitted"
            )
        else:
            raise ValueError(
                f"unknown agent.provider={self.provider!r}; "
                "expected 'mock', 'frozen', or 'qwen'"
            )

        self._cache[self._key(payload)] = hyp.__dict__
        # Persist periodically during long text-prompt experiments so progress is
        # not lost if a run is interrupted.
        if self.provider == "qwen" and len(self._cache) % 25 == 0:
            self.flush()
        return hyp

    # ----------------------------------------------------------------- #
    # Synthetic-only prior: event types whose downstream polarity is inverted vs
    # the static graph. Used ONLY as a fallback when the mock has not been
    # calibrated on data (i.e. the synthetic benchmark). On real data the agent
    # is calibrated via :meth:`calibrate`, which estimates the per-event-type
    # event->return polarity empirically -- a legitimate weak prior, exactly the
    # kind of judgement a real LLM supplies from domain knowledge.
    _INVERTED = {"production_halt", "guidance_cut", "price_hike"}
    _etype_polarity: dict = {}     # etype -> +1/-1 learned event->return sign
    _calibrated: bool = False

    def calibrate(self, stream) -> None:
        """Estimate per-event-type directional polarity from a TRAIN decision
        stream so the mock agent reflects the real event->forward-return sign
        instead of a hardcoded synthetic assumption. Only the training split is
        used, so there is no test leakage."""
        agg: dict = {}
        for it in stream:
            et = it["etype"]
            gp = it.get("graph_potential_obs", it["graph_potential"])
            gdir = 1.0 if gp > 0 else (-1.0 if gp < 0 else 0.0)
            # sign of (forward return relative to the graph-implied direction)
            agg.setdefault(et, []).append(np.sign(it["fwd"]) * gdir)
        pol = {}
        for et, vals in agg.items():
            mean = float(np.mean(vals)) if vals else 0.0
            pol[et] = 1.0 if mean >= 0 else -1.0   # keep or flip graph direction
        self._etype_polarity = pol
        self._calibrated = True

    def _mock(self, etype: str, hop: int, graph_potential: float) -> PropagationHypothesis:
        """Surrogate for the LLM propagation reasoner.

        If calibrated on data, the direction is the graph direction multiplied by
        the empirically estimated event->return polarity for this event type;
        otherwise it falls back to the synthetic inverted-polarity prior. This
        keeps the mock a genuinely informative (never adversarial) signal that the
        RL policy can fuse with the graph.
        """
        rng = np.random.default_rng(abs(hash((etype, hop, round(graph_potential, 3)))) % (2**32))
        graph_dir = 1 if graph_potential > 0 else (-1 if graph_potential < 0 else 0)
        base = min(1.0, abs(graph_potential) * 6.0)
        hop_decay = 0.85 ** hop
        if self._calibrated:
            pol = self._etype_polarity.get(etype, 1.0)
            direction = int(np.sign(graph_dir * pol)) if graph_dir != 0 else 0
            base = min(1.0, base + 0.20)
            extra_noise = 0.6 * self.cfg.get("mock_noise", 0.1)
        elif etype in self._INVERTED:
            direction = -graph_dir
            base = min(1.0, base + 0.30)
            extra_noise = 0.4 * self.cfg.get("mock_noise", 0.1)
        else:
            direction = graph_dir
            extra_noise = 2.0 * self.cfg.get("mock_noise", 0.1)
            if rng.random() < 0.45:
                direction = -direction
        noise = float(rng.normal(0.0, extra_noise))
        conf = float(np.clip(base * hop_decay + noise, 0.0, 1.0))
        return PropagationHypothesis(direction, conf, rationale=f"mock:{etype}@hop{hop}")

    def _qwen(self, payload: str) -> PropagationHypothesis:  # pragma: no cover (network)
        import json

        resp = self._client.chat.completions.create(
            model=self.cfg["model"],
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": payload},
            ],
            temperature=self.cfg.get("temperature", 0.0),
            max_tokens=self.cfg.get("max_tokens", 256),
        )
        text = resp.choices[0].message.content.strip()
        try:
            start, end = text.find("{"), text.rfind("}") + 1
            obj = json.loads(text[start:end])
            return PropagationHypothesis(
                direction=int(obj.get("direction", 0)),
                confidence=float(obj.get("confidence", 0.0)),
                rationale=str(obj.get("rationale", ""))[:200],
            )
        except Exception:
            return PropagationHypothesis(0, 0.0, rationale="parse_error")

    def flush(self):
        save_json(self._cache, self.cache_path)
