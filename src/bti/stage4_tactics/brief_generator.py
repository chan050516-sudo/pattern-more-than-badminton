"""Stage 4b Constrained Vertex AI Tactical Brief Generator (Offline Compiler, Read-Only Consumer).

Neuro-Symbolic Architecture:
  1. Deterministic Compressor (`build_prompt_payload`): condenses Stage 4a `tactical_summary.json`,
     `tactical_patterns.json`, and `match_tactical_ir.json` into a `< 12 KB` payload with a
     multi-tagged citation whitelist (`"R{r}·S{s}"`), balanced `rally_outcomes` samples (including
     `TERMINAL_LOSS_UNATTRIBUTED`), and high-support transition examples (`sample_ref`).
  2. Unified `google-genai` SDK (`genai.Client(vertexai=True, project=..., location=...)`) with
     strict Pydantic v2 `response_schema=LLMTacticalBriefResponse` (zero `dict[str, ...]`),
     explicit HTTP timeout, and `HttpRetryOptions(attempts=1)`.
  3. Deterministic Verifier (`verifier.py`): validates every citation against whitelist, IR,
     player-profile actor ownership, and finding topical alignment; allows AT MOST 1 corrective
     retry and fails fast without loops on transport/API errors.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Protocol

from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument
from bti.stage4_tactics.engine import filter_clean_events
from bti.stage4_tactics.verifier import (
    LLMTacticalBriefResponse,
    TacticalBriefDocument,
    assert_schema_has_no_additional_properties,
    compute_expected_reliability_tier,
    verify_and_compile_brief,
)

MAX_PAYLOAD_BYTES = 12_000

SYSTEM_INSTRUCTION = """You are an auditable badminton tactical analyst compiling a structured match brief strictly from pre-computed Stage 4a metrics and deterministic pattern detections.

OBEY THESE SEVEN IRONCLAD RULES WITHOUT EXCEPTION:
1. WHITELIST & ON-TOPIC CITATIONS ONLY: Every item in `evidence_refs` MUST be copied verbatim from `whitelist_refs` (exact `"R<id>·S<idx>"` format) AND MUST match the exact topic and player it supports:
   - In `key_findings`, cite refs whose pattern code, transition `sample_ref`, or `rally_outcomes.sample_refs` type matches the finding's claim (e.g., if discussing `TERMINAL_LOSS_UNATTRIBUTED`, cite a `TERMINAL_LOSS_UNATTRIBUTED` ref; if discussing a `top_transitions` pair like `net->net`, cite that transition's `sample_ref`).
   - NEVER back a non-`RELIABILITY_BOUNDARY` finding exclusively with `low_support` (`n < 10`) pattern refs.
   - In `player_profiles.P1` / `player_profiles.P2`, ONLY cite strokes belonging to that exact player (`actor == P1` for P1, `actor == P2` for P2). NEVER cite P1's defensive scramble or attack ref inside P2's profile (or vice versa).
2. LOW-SUPPORT RED LINE (`n < 10`): Any action, transition, pattern, or outcome category with `support_n < 10` (or `low_support: true`) MUST NOT be stated as a definitive tactical conclusion; list it in `suppressed_or_low_support_topics` (or attach an explicit `caveat` disclosing exact `n`).
3. COVERAGE & OOD HONESTY: When `audit_envelope.expected_reliability_tier == "OOD_DEGRADED"` (`clean_coverage < 0.60` or `abstain_rate > 0.20`), you MUST set `audit_disclosure.reliability_tier = "OOD_DEGRADED"` and explicitly state that conclusions apply only to the audited clean subset.
4. ZERO FABRICATED PSYCHOLOGY/PHYSIOLOGY: NEVER invent fatigue, stamina drop, nervousness, mental pressure, momentum collapse, injury, or umpire bias. Stick strictly to observed kinematic, spatial, action, and scoreboard metrics present in the JSON.
5. NO SCOREBOARD -> NO WIN/LOSS CLAIMS: If `scoring_attribution` is `"SCOREBOARD_UNAVAILABLE"`, NEVER mention win rates, point conversion, clutch performance, or winning/losing rallies.
6. OUTCOME SEMANTICS GUARD: NEVER rewrite, paraphrase, or interpret `TERMINAL_LOSS_UNATTRIBUTED` as an "unforced error" (or "non-forced error"). Always describe it objectively as an unattributed terminal loss with insufficient detected pressure evidence, and whenever citing `rally_outcomes`, explicitly disclose its `classified_coverage` and sample size `n`.
7. OWN-EXECUTION VS OPPONENT-PINNING DISTINCTION: `own_backhand_stroke_rate` measures a player's OWN backhand stroke execution share — NEVER conflate it with `BACKHAND_SIDE_PINNING` (which measures pinning the OPPONENT onto their backhand wing).

Use IDs `KF-01`, `KF-02`, ... in order. Keep `executive_summary` concise (<= 120 words) and objective. Provide 4 to 6 distinct findings in `key_findings`."""


class BriefProvider(Protocol):
    model_name: str

    def generate_json(self, system_instruction: str, user_prompt: str) -> str: ...


def _resolve_project_root() -> Path:
    # src/bti/stage4_tactics/brief_generator.py -> repo root is 3 parents up
    return Path(__file__).resolve().parents[3]


def load_vertex_env(*, project_root: Path | None = None, location_override: str | None = None) -> tuple[str, str]:
    """Load `.env` via python-dotenv and return `(project, location)` for Vertex AI `google-genai`."""
    from dotenv import load_dotenv

    root = project_root or _resolve_project_root()
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if not project:
        raise RuntimeError(
            "Missing required environment variable GOOGLE_CLOUD_PROJECT. "
            "Set it in `.env` (at project root) or your shell environment before running live Vertex AI generation."
        )

    creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if creds:
        creds_path = Path(creds)
        if not creds_path.is_absolute():
            abs_creds = (root / creds_path).resolve()
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(abs_creds)

    location = (location_override or os.environ.get("GOOGLE_CLOUD_LOCATION") or "asia-southeast1").strip()
    return project, location


_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})


def _extract_stream_chunk_parts(chunk: Any) -> tuple[str, int]:
    """Return `(non_thought_text, thought_char_count)` from a streaming GenerateContentResponse chunk."""
    out_parts: list[str] = []
    thought_chars = 0
    candidates = getattr(chunk, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            txt = getattr(part, "text", None) or ""
            if not txt:
                continue
            if getattr(part, "thought", False):
                thought_chars += len(txt)
            else:
                out_parts.append(txt)
    if not out_parts and thought_chars == 0:
        fallback_txt = getattr(chunk, "text", None) or ""
        if fallback_txt:
            out_parts.append(fallback_txt)
    return "".join(out_parts), thought_chars


def _is_retryable_vertex_error(exc: Exception) -> bool:
    """Retry only transient timeouts/network/5xx errors; fail fast on 400/401/403/404."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code in _RETRYABLE_HTTP_CODES
    name = type(exc).__name__.lower()
    if any(k in name for k in ("timeout", "connection", "protocol", "network", "transport", "unavailable")):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


class VertexAIGenAIProvider:
    """Unified `google-genai` SDK streaming provider targeting Vertex AI with TTFT timeout & retries."""

    def __init__(
        self,
        *,
        model_name: str = "gemini-3.8-flash",
        location_override: str | None = None,
        project_root: Path | None = None,
        temperature: float = 0.2,
        timeout_sec: int = 120,
        ttft_timeout_sec: int = 15,
        max_tries: int = 3,
        thinking_level: str = "MEDIUM",
    ) -> None:
        from google import genai
        from google.genai import types

        assert_schema_has_no_additional_properties(LLMTacticalBriefResponse)
        project, location = load_vertex_env(project_root=project_root, location_override=location_override)
        self.model_name = model_name
        self.project = project
        self.location = location
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self.ttft_timeout_sec = ttft_timeout_sec
        self.max_tries = max(1, int(max_tries))
        self.thinking_level = thinking_level.upper()
        self._types = types
        # Server RPC deadline = total timeout_sec (120s) so Vertex AI never sends 504 at 15s;
        # client-side TTFT watchdog timer enforces ttft_timeout_sec (15s) until first chunk arrives.
        self._client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
            http_options=types.HttpOptions(
                timeout=int(timeout_sec * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        print(
            f"[Stage4b] Initialized Vertex AI streaming client (project={project}, location={location}, "
            f"model={model_name}, thinking={self.thinking_level}+thoughts, "
            f"ttft_timeout={ttft_timeout_sec}s, total_timeout={timeout_sec}s, max_tries={self.max_tries})",
            file=sys.stderr,
            flush=True,
        )

    def generate_json(self, system_instruction: str, user_prompt: str) -> str:
        cfg = self._types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=LLMTacticalBriefResponse,
            temperature=self.temperature,
            thinking_config=self._types.ThinkingConfig(
                thinking_level=self.thinking_level,
                include_thoughts=True,
            ),
        )
        prompt_bytes = len(user_prompt.encode("utf-8"))
        last_exc: Exception | None = None

        for attempt in range(1, self.max_tries + 1):
            t0 = time.perf_counter()
            ttft: float | None = None
            first_json_t: float | None = None
            thought_chars = 0
            json_parts: list[str] = []
            print(
                f"[Stage4b] Stream attempt {attempt}/{self.max_tries} -> {self.model_name}@{self.location} "
                f"(thinking={self.thinking_level}, prompt_bytes={prompt_bytes})...",
                file=sys.stderr,
                flush=True,
            )
            ttft_timed_out = threading.Event()
            stream_ref: list[Any] = []

            def _on_ttft_timeout() -> None:
                if ttft is None:
                    ttft_timed_out.set()
                    if stream_ref and hasattr(stream_ref[0], "close"):
                        try:
                            stream_ref[0].close()
                        except Exception:
                            pass

            watchdog = threading.Timer(float(self.ttft_timeout_sec), _on_ttft_timeout)
            watchdog.daemon = True
            watchdog.start()
            try:
                stream = self._client.models.generate_content_stream(
                    model=self.model_name,
                    contents=user_prompt,
                    config=cfg,
                )
                stream_ref.append(stream)
                for chunk in stream:
                    now = time.perf_counter() - t0
                    if ttft is None:
                        ttft = now
                        watchdog.cancel()
                        print(f"[Stage4b] First chunk received (TTFT={ttft:.1f}s)...", file=sys.stderr, flush=True)
                    if now > self.timeout_sec:
                        raise TimeoutError(f"Total stream duration exceeded {self.timeout_sec}s")
                    txt_part, th_len = _extract_stream_chunk_parts(chunk)
                    thought_chars += th_len
                    if txt_part:
                        if first_json_t is None:
                            first_json_t = now
                            print(
                                f"[Stage4b] JSON output started at {first_json_t:.1f}s "
                                f"(thought_chars={thought_chars})...",
                                file=sys.stderr,
                                flush=True,
                            )
                        json_parts.append(txt_part)

                watchdog.cancel()
                if ttft_timed_out.is_set():
                    raise TimeoutError(f"No first chunk received within TTFT timeout ({self.ttft_timeout_sec}s)")

                elapsed = time.perf_counter() - t0
                text = "".join(json_parts).strip()
                print(
                    f"[Stage4b] Stream complete in {elapsed:.1f}s "
                    f"(TTFT={ttft or 0.0:.1f}s, thought_chars={thought_chars}, json_chars={len(text)}).",
                    file=sys.stderr,
                    flush=True,
                )
                if not text:
                    raise RuntimeError(f"Vertex AI returned empty JSON stream for model={self.model_name}")
                return text
            except Exception as exc:
                watchdog.cancel()
                if ttft_timed_out.is_set():
                    exc = TimeoutError(f"No first chunk received within TTFT timeout ({self.ttft_timeout_sec}s)")
                last_exc = exc
                elapsed = time.perf_counter() - t0
                retryable = _is_retryable_vertex_error(exc)
                print(
                    f"[Stage4b] Stream attempt {attempt}/{self.max_tries} failed after {elapsed:.1f}s: "
                    f"{type(exc).__name__}: {exc} (retryable={retryable})",
                    file=sys.stderr,
                    flush=True,
                )
                if not retryable or attempt >= self.max_tries:
                    raise
                backoff = min(6.0, 2.0 * attempt)
                print(f"[Stage4b] Retrying in {backoff:.0f}s...", file=sys.stderr, flush=True)
                time.sleep(backoff)

        assert last_exc is not None
        raise last_exc


def _find_clean_transition_examples(ir_doc: TacticalIRDocument) -> dict[tuple[str, str, str], StrokeEvent]:
    """Find one clean consecutive opposite-hitter example stroke per `(player_id, in_action, out_action)`."""
    clean_events, _ = filter_clean_events(ir_doc)
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in clean_events:
        by_rally[ev.rally_id].append(ev)

    examples: dict[tuple[str, str, str], StrokeEvent] = {}
    for rid in sorted(by_rally):
        evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        for prev_ev, cur_ev in zip(evs, evs[1:]):
            if cur_ev.stroke_index != prev_ev.stroke_index + 1:
                continue
            p_prev = prev_ev.observed.hitter_player_id
            p_cur = cur_ev.observed.hitter_player_id
            if p_cur not in ("P1", "P2") or p_prev == p_cur:
                continue
            key = (p_cur, prev_ev.inferred.canonical_action, cur_ev.inferred.canonical_action)
            if key not in examples:
                examples[key] = cur_ev
    return examples


def _parse_ref_pair(raw_ref: str | None) -> tuple[int, int] | None:
    if not raw_ref or not raw_ref.startswith("R") or "·S" not in raw_ref:
        return None
    parts = raw_ref[1:].split("·S", 1)
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    return int(parts[0]), int(parts[1])


def build_prompt_payload(
    summary: dict[str, Any],
    patterns_doc: dict[str, Any],
    ir_doc: TacticalIRDocument,
    *,
    max_refs_per_code: int = 5,
    max_payload_bytes: int = MAX_PAYLOAD_BYTES,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compress Stage 4a outputs into a `< 12 KB` payload + multi-tagged whitelist ref map."""
    ev_index: dict[tuple[int, int], StrokeEvent] = {
        (ev.rally_id, ev.stroke_index): ev for ev in ir_doc.events
    }
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    transition_examples = _find_clean_transition_examples(ir_doc)

    fa = summary["filter_audit"]
    total_ev = max(1, int(fa["total_events"]))
    clean_cov = float(fa["clean_coverage"])
    abstain_rate = round(int(fa["flagged_abstained_events"]) / total_ev, 4)
    anc_unc_rate = round(
        sum(1 for e in ir_doc.events if e.observed.anchor_uncertainty_flag) / total_ev, 4
    )
    expected_tier = compute_expected_reliability_tier(clean_cov, abstain_rate)

    sb_audit = ir_doc.pipeline_metadata.scoreboard_audit or {}
    sa_raw = summary.get("scoring_attribution")

    # 1. Compact match context & audit envelope
    match_context = {
        "match_id": ir_doc.pipeline_metadata.match_id,
        "players": {
            pid: {"name": p.name, "handedness": p.handedness}
            for pid, p in ir_doc.pipeline_metadata.players.items()
        },
        "total_events": len(ir_doc.events),
        "total_rallies": len(by_rally),
        "games_detected": sb_audit.get("games_detected"),
    }
    audit_envelope = {
        "clean_events": int(fa["clean_events"]),
        "total_events": int(fa["total_events"]),
        "clean_coverage": round(clean_cov, 4),
        "abstain_rate": abstain_rate,
        "expected_reliability_tier": expected_tier,
        "pattern_suppressed_count": int(patterns_doc.get("summary", {}).get("suppressed_events", 0)),
        "anchor_uncertainty_rate": anc_unc_rate,
        "scored_rally_coverage": sa_raw["scored_rally_coverage"] if sa_raw else None,
    }

    # 2. Compact action distribution (disambiguated own-execution rate field names)
    act_dist_compact: dict[str, Any] = {}
    for scope in ("P1", "P2"):
        d = summary.get("action_distribution_by_player", {}).get(scope)
        if not d:
            continue
        act_dist_compact[scope] = {
            "n": d["n_events"],
            "counts": {k: v for k, v in d["counts"].items() if v > 0},
            "ratios": {k: round(v, 3) for k, v in d["ratios"].items() if d["counts"].get(k, 0) > 0},
            "own_backhand_stroke_rate": d.get("backhand_true_rate"),
            "own_aroundhead_stroke_rate": d.get("aroundhead_true_rate"),
        }

    # 3. Top transitions with explicit support_n, low_support, and real clean sample_ref
    act_trans_base = [
        {
            "scope": r["player_scope"],
            "in": r["incoming_action"],
            "out": r["return_action"],
            "p": round(float(r["probability"]), 3),
            "n_pair": int(r["pair_count"]),
            "support_n": int(r["condition_support"]),
            "low_support": int(r["condition_support"]) < 10,
        }
        for r in summary.get("transition_matrix_action", [])
        if r["player_scope"] in ("P1", "P2") and int(r["pair_count"]) >= 3 and float(r["probability"]) >= 0.25
    ]
    act_trans_base.sort(key=lambda x: (-x["support_n"], -x["p"]))
    act_trans_base = act_trans_base[:10]

    depth_trans = [
        {
            "scope": r["player_scope"],
            "in": f"{r['incoming_action']}@{r['receiving_zone']}",
            "out": f"{r['return_action']}->{r['interception_zone']}",
            "p": round(float(r["probability"]), 3),
            "n_pair": int(r["pair_count"]),
            "support_n": int(r["condition_support"]),
            "low_support": int(r["condition_support"]) < 10,
        }
        for r in summary.get("top_tactical_tendencies", [])[:8]
    ]

    # 4. Pattern catalog summary grouped by code
    pats_by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in patterns_doc.get("patterns", []):
        if p.get("code") == "PATTERN_SUPPRESSED":
            continue
        pats_by_code[str(p["code"])].append(p)

    # 5. Compact scoring_attribution (including v3 rally_outcomes)
    scoring_compact_base: Any = "SCOREBOARD_UNAVAILABLE"
    if sa_raw is not None:
        end_wr: dict[str, Any] = {}
        for pid in ("P1", "P2"):
            d_p = sa_raw.get("ending_window_win_rate_by_player_action", {}).get(pid, {})
            end_wr[pid] = {
                act: {
                    "w": v["wins"],
                    "n": v["support_n"],
                    "wr": round(float(v["win_rate"]), 3),
                    "low_support": v["support_n"] < 10,
                }
                for act, v in d_p.items()
                if v["support_n"] >= 3 and v["win_rate"] is not None
            }
        pat_wr = {
            code: {
                "w": v["ALL"]["wins"],
                "n": v["ALL"]["support_n"],
                "wr": round(float(v["ALL"]["win_rate"]), 3),
                "low_support": v["ALL"]["support_n"] < 10,
            }
            for code, v in sa_raw.get("pattern_win_rate", {}).items()
            if v["ALL"]["support_n"] >= 2 and v["ALL"]["win_rate"] is not None
        }
        cvr = sa_raw.get("clutch_vs_regular", {})
        clutch_compact = {
            bk: {
                "n_rallies": cvr[bk]["support_rallies_n"],
                "p1_wins": cvr[bk]["p1_wins"],
                "p2_wins": cvr[bk]["p2_wins"],
                "low_support": cvr[bk]["support_rallies_n"] < 10,
            }
            for bk in ("clutch_ge18", "regular_lt18")
            if bk in cvr
        }
        ro = sa_raw.get("rally_outcomes")
        outcomes_compact = None
        if ro is not None:
            outcomes_compact = {
                "classified_rallies": ro["classified_rallies"],
                "total_rallies": ro["total_rallies"],
                "classified_coverage": ro["classified_coverage"],
                "abstain_rate": ro["abstain_rate"],
                "outcome_distribution": ro["outcome_distribution"],
                "outcome_by_player": ro["outcome_by_player"],
                "primary_attribution_distribution": ro["primary_attribution_distribution"],
                "semantics_note": ro["semantics_note"],
                "sample_refs": [],
            }
        scoring_compact_base = {
            "valid_scored_clean_rallies": sa_raw["valid_scored_clean_rallies"],
            "scored_rally_coverage": sa_raw["scored_rally_coverage"],
            "ending_window_win_rate": end_wr,
            "pattern_win_rate": pat_wr,
            "clutch_vs_regular": clutch_compact,
            "rally_outcomes": outcomes_compact,
        }

    def _register_multitag(
        wl: dict[str, dict[str, Any]],
        rid: int,
        s_idx: int,
        code: str,
        actor: str,
        summary_txt: str,
        *,
        high_support: bool,
    ) -> dict[str, Any] | None:
        """Register or merge a whitelist ref WITHOUT overwriting existing co-occurring codes."""
        ev = ev_index.get((rid, s_idx))
        if ev is None:
            return None
        ref_str = f"R{rid}·S{s_idx}"
        existing = wl.get(ref_str)
        if existing is None:
            existing = {
                "ref": ref_str,
                "rally_id": rid,
                "stroke_index": s_idx,
                "frame": ev.timing.hit_frame,
                "timestamp_sec": round(float(ev.timing.timestamp_sec), 2),
                "hitter": ev.observed.hitter_player_id,
                "action": ev.inferred.canonical_action,
                "code": code,
                "codes": [code],
                "actors_by_code": {code: [actor]},
                "has_high_support": bool(high_support),
                "summary": summary_txt[:90],
            }
            wl[ref_str] = existing
        else:
            if code not in existing["codes"]:
                existing["codes"].append(code)
            act_list = existing["actors_by_code"].setdefault(code, [])
            if actor not in act_list:
                act_list.append(actor)
            if high_support:
                existing["has_high_support"] = True
        return existing

    # Build payload & dynamically tighten per-code sample refs if needed to stay strictly < 12 KB
    payload: dict[str, Any] = {}
    wl_final: dict[str, dict[str, Any]] = {}
    for cap in (max_refs_per_code, 3, 2, 1):
        wl_final = {}

        # A. Pattern catalog samples (spread across distinct rallies & both P1/P2)
        pattern_catalog: dict[str, Any] = {}
        for code, plist in sorted(pats_by_code.items(), key=lambda kv: -len(kv[1])):
            by_pid = Counter(p.get("player_id", "UNKNOWN") for p in plist)
            is_high = len(plist) >= 10
            samples: list[dict[str, Any]] = []
            used_rallies: set[int] = set()
            # Ensure both P1 and P2 get represented when both exist in this pattern
            p1_list = [p for p in plist if p.get("player_id") == "P1"]
            p2_list = [p for p in plist if p.get("player_id") == "P2"]
            other_list = [p for p in plist if p.get("player_id") not in ("P1", "P2")]
            interleaved: list[dict[str, Any]] = []
            max_len = max(len(p1_list), len(p2_list), len(other_list), 0)
            for idx in range(max_len):
                if idx < len(p1_list):
                    interleaved.append(p1_list[idx])
                if idx < len(p2_list):
                    interleaved.append(p2_list[idx])
                if idx < len(other_list):
                    interleaved.append(other_list[idx])

            for p in interleaved:
                if len(samples) >= cap:
                    break
                rid = int(p["rally_id"])
                if rid in used_rallies and len(plist) > cap:
                    continue
                s_idxs = p.get("stroke_indices", [])
                if not s_idxs:
                    continue
                s_idx = int(s_idxs[-1])
                actor = str(p.get("player_id") or "UNKNOWN")
                ent = _register_multitag(
                    wl_final,
                    rid,
                    s_idx,
                    code,
                    actor,
                    str(p.get("commentary", "")),
                    high_support=is_high,
                )
                if ent is not None:
                    used_rallies.add(rid)
                    samples.append(
                        {
                            "ref": ent["ref"],
                            "actor": actor,
                            "t": ent["timestamp_sec"],
                        }
                    )
            pattern_catalog[code] = {
                "total": len(plist),
                "P1": int(by_pid.get("P1", 0)),
                "P2": int(by_pid.get("P2", 0)),
                "low_support": not is_high,
                "refs": samples,
            }

        # B. High-support action transition sample_refs (prevents borrowing unrelated low-support refs!)
        act_trans_out: list[dict[str, Any]] = []
        for tr in act_trans_base:
            item = dict(tr)
            if not item["low_support"]:
                ex_ev = transition_examples.get((item["scope"], item["in"], item["out"]))
                if ex_ev is not None:
                    tr_code = f"TRANSITION:{item['scope']}:{item['in']}->{item['out']}"
                    ent = _register_multitag(
                        wl_final,
                        ex_ev.rally_id,
                        ex_ev.stroke_index,
                        tr_code,
                        item["scope"],
                        f"{item['scope']} {item['in']}->{item['out']}",
                        high_support=True,
                    )
                    if ent is not None:
                        item["sample_ref"] = ent["ref"]
            act_trans_out.append(item)

        # C. Balanced rally_outcomes sample_refs INCLUDING TERMINAL_LOSS_UNATTRIBUTED!
        scoring_out = scoring_compact_base
        if isinstance(scoring_compact_base, dict) and scoring_compact_base.get("rally_outcomes") is not None:
            scoring_out = dict(scoring_compact_base)
            ro_out = dict(scoring_compact_base["rally_outcomes"])
            ro_rallies = sa_raw["rally_outcomes"]["rallies"]
            per_type_cap = 2 if cap >= 2 else 1
            o_samples: list[dict[str, Any]] = []
            for target_ot in (
                "TERMINAL_LOSS_UNATTRIBUTED",
                "PRESSURED_LOSS",
                "TERMINAL_WINNER",
                "SERVICE_FAULT",
            ):
                taken = 0
                for rec in ro_rallies:
                    if taken >= per_type_cap:
                        break
                    if rec["outcome_type"] != target_ot:
                        continue
                    # For TERMINAL_LOSS_UNATTRIBUTED / SERVICE_FAULT use loser_stroke_ref;
                    # for PRESSURED_LOSS prefer decisive_setup_ref then loser_stroke_ref;
                    # for TERMINAL_WINNER use decisive_setup_ref.
                    if target_ot in ("TERMINAL_LOSS_UNATTRIBUTED", "SERVICE_FAULT"):
                        raw_ref = rec.get("loser_stroke_ref") or rec.get("decisive_setup_ref")
                    else:
                        raw_ref = rec.get("decisive_setup_ref") or rec.get("loser_stroke_ref")
                    parsed_pair = _parse_ref_pair(raw_ref)
                    if parsed_pair is None:
                        continue
                    rid, s_idx = parsed_pair
                    ev = ev_index.get((rid, s_idx))
                    if ev is None:
                        continue
                    ot_dist = ro_out["outcome_distribution"].get(target_ot, {})
                    ot_high = (not bool(ot_dist.get("low_support", True))) or (
                        int(ro_out["classified_rallies"]) >= 10
                    )
                    ent = _register_multitag(
                        wl_final,
                        rid,
                        s_idx,
                        target_ot,
                        ev.observed.hitter_player_id,
                        f"{target_ot} (winner={rec['rally_winner']}, attr={rec.get('primary_attribution')})",
                        high_support=ot_high,
                    )
                    if ent is not None:
                        taken += 1
                        o_samples.append(
                            {
                                "ref": ent["ref"],
                                "type": target_ot,
                                "actor": ev.observed.hitter_player_id,
                                "winner": rec["rally_winner"],
                                "attr": rec.get("primary_attribution"),
                            }
                        )
            ro_out["sample_refs"] = o_samples
            scoring_out["rally_outcomes"] = ro_out

        payload = {
            "match_context": match_context,
            "audit_envelope": audit_envelope,
            "action_distribution": act_dist_compact,
            "top_transitions": {"action": act_trans_out, "depth_conditional": depth_trans},
            "pattern_catalog_summary": pattern_catalog,
            "scoring_attribution": scoring_out,
            "whitelist_refs": sorted(wl_final.keys()),
        }
        encoded_size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if encoded_size < max_payload_bytes or cap == 1:
            return payload, wl_final

    return payload, wl_final


def generate_verified_tactical_brief(
    summary: dict[str, Any],
    patterns_doc: dict[str, Any],
    ir_doc: TacticalIRDocument,
    *,
    provider: BriefProvider | None = None,
    model_name: str = "gemini-3.8-flash",
    location_override: str | None = None,
    timeout_sec: int = 120,
    ttft_timeout_sec: int = 15,
    max_tries: int = 3,
    thinking_level: str = "MEDIUM",
    dry_run: bool = False,
) -> tuple[TacticalBriefDocument | None, dict[str, Any]]:
    """Build `<12 KB` prompt payload, call provider (at most 1 corrective retry), and deterministically verify.

    Circuit-breaker discipline:
      - `dry_run=True`: NEVER instantiates Vertex AI client or makes any network request.
      - Verification retry cap is strictly `1`.
      - Any provider/API exception propagates immediately with zero automatic retry loops.
    """
    payload, whitelist_map = build_prompt_payload(summary, patterns_doc, ir_doc)
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    payload_bytes = len(payload_json.encode("utf-8"))

    meta_info = {
        "match_id": ir_doc.pipeline_metadata.match_id,
        "payload_bytes": payload_bytes,
        "whitelist_ref_count": len(whitelist_map),
        "expected_reliability_tier": payload["audit_envelope"]["expected_reliability_tier"],
        "dry_run": dry_run,
    }
    if dry_run:
        meta_info["payload"] = payload
        return None, meta_info

    print(
        f"[Stage4b] Match={meta_info['match_id']} payload={payload_bytes}B "
        f"whitelist={len(whitelist_map)} tier={meta_info['expected_reliability_tier']}",
        file=sys.stderr,
        flush=True,
    )
    active_provider = provider or VertexAIGenAIProvider(
        model_name=model_name,
        location_override=location_override,
        timeout_sec=timeout_sec,
        ttft_timeout_sec=ttft_timeout_sec,
        max_tries=max_tries,
        thinking_level=thinking_level,
    )

    user_prompt = (
        "Analyze the following verified Stage 4a badminton match telemetry JSON and produce "
        "a concise, strictly grounded tactical brief.\n\n"
        f"INPUT_TELEMETRY_JSON:\n{payload_json}"
    )

    clean_cov = float(payload["audit_envelope"]["clean_coverage"])
    abstain_rate = float(payload["audit_envelope"]["abstain_rate"])

    # Attempt 0
    raw_0 = active_provider.generate_json(SYSTEM_INSTRUCTION, user_prompt)
    print("[Stage4b] Running deterministic verifier on attempt 0...", file=sys.stderr, flush=True)
    ver_0 = verify_and_compile_brief(
        raw_0,
        ir_doc=ir_doc,
        whitelist_refs=whitelist_map,
        clean_coverage=clean_cov,
        abstain_rate=abstain_rate,
        model_name=active_provider.model_name,
        retry_count=0,
        finalize_on_error=False,
    )
    if ver_0.ok and ver_0.document is not None:
        print("[Stage4b] Verification PASSED on attempt 0.", file=sys.stderr, flush=True)
        return ver_0.document, {**meta_info, "retry_count": 0, "all_citations_verified": True}

    # Strictly AT MOST 1 corrective retry with explicit deterministic error feedback
    print(
        f"[Stage4b] Attempt 0 had {len(ver_0.retryable_errors)} verifier issue(s); "
        "executing single capped corrective retry...",
        file=sys.stderr,
        flush=True,
    )
    err_bullets = "\n".join(f"- {e}" for e in ver_0.retryable_errors[:10])
    retry_prompt = (
        f"{user_prompt}\n\n"
        "PREVIOUS OUTPUT FAILED DETERMINISTIC VERIFICATION WITH THESE ERRORS:\n"
        f"{err_bullets}\n\n"
        "Fix EVERY error above. Only cite on-topic refs from `whitelist_refs`, ensure player_profiles "
        "cite strokes belonging to that exact player, obey `expected_reliability_tier`, "
        "and never use the phrase 'unforced error'."
    )
    raw_1 = active_provider.generate_json(SYSTEM_INSTRUCTION, retry_prompt)
    print("[Stage4b] Running deterministic verifier on attempt 1 (final)...", file=sys.stderr, flush=True)
    ver_1 = verify_and_compile_brief(
        raw_1,
        ir_doc=ir_doc,
        whitelist_refs=whitelist_map,
        clean_coverage=clean_cov,
        abstain_rate=abstain_rate,
        model_name=active_provider.model_name,
        retry_count=1,
        finalize_on_error=True,
    )
    if ver_1.document is None:
        raise RuntimeError(f"Stage 4b brief failed schema validation after 1 retry: {ver_1.retryable_errors}")

    print(
        f"[Stage4b] Finalized after retry 1: all_citations_verified={ver_1.document.verification_meta.all_citations_verified}, "
        f"stripped={ver_1.invalid_refs_stripped}",
        file=sys.stderr,
        flush=True,
    )
    return ver_1.document, {
        **meta_info,
        "retry_count": 1,
        "all_citations_verified": ver_1.document.verification_meta.all_citations_verified,
        "invalid_refs_stripped": ver_1.invalid_refs_stripped,
    }
