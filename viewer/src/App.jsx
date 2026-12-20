import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

// 12-body-keypoint skeleton edges (indices 0..11 map to COCO 5..16)
const SKELETON_EDGES = [
  [0, 1], [0, 2], [2, 4], [1, 3], [3, 5],
  [0, 6], [1, 7], [6, 7], [6, 8], [8, 10], [7, 9], [9, 11],
];

const SHUTTLE_STATE = {
  1: { name: "OBSERVED", color: "#166534" },
  2: { name: "INTERPOLATED", color: "#D97706" },
  0: { name: "UNKNOWN", color: "#DC2626" },
};

function binarySearchMs(arr, targetMs) {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < targetMs) lo = mid + 1;
    else hi = mid - 1;
  }
  if (lo <= 0) return 0;
  if (lo >= arr.length) return arr.length - 1;
  return Math.abs(arr[lo] - targetMs) < Math.abs(arr[lo - 1] - targetMs) ? lo : lo - 1;
}

function findActiveEventIndex(events, currentSec) {
  if (!events.length) return -1;
  let lo = 0;
  let hi = events.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (events[mid].timing.timestamp_sec <= currentSec + 0.05) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m.toString().padStart(2, "0")}:${r.toString().padStart(2, "0")}`;
}

function formatClockTenths(sec) {
  const safe = Math.max(0, sec);
  const m = Math.floor(safe / 60);
  const r = (safe - m * 60).toFixed(1).padStart(4, "0");
  return `${m.toString().padStart(2, "0")}:${r}`;
}

function getStrokeAuditInfo(ev) {
  if (!ev) {
    return { status: "clean", chipLabel: "CLEAN", bannerText: "AUDIT STATUS: CLEAN VERIFIED" };
  }
  const flags = Array.from(new Set(ev.audit?.rule_conflict_flags || []));
  const isAbstain =
    ev.inferred.inference_status !== "ACCEPTED" || ev.inferred.canonical_action === "UNKNOWN";

  if (isAbstain) {
    const parts = flags.length ? [...flags, "INFERENCE_ABSTAIN"] : ["INFERENCE_ABSTAIN"];
    return {
      status: "abstain",
      chipLabel: "ABSTAIN",
      bannerText: `AUDIT FLAGS: ${Array.from(new Set(parts)).join(" · ")}`,
    };
  }
  if (ev.audit?.requires_human_review || flags.length > 0) {
    const parts = flags.length ? flags : ["HUMAN_REVIEW_REQUIRED"];
    return {
      status: "audit",
      chipLabel: "AUDIT",
      bannerText: `AUDIT FLAGS: ${parts.join(" · ")}`,
    };
  }
  return {
    status: "clean",
    chipLabel: "CLEAN",
    bannerText:
      ev.rally_status !== "COMPLETE"
        ? "AUDIT STATUS: CLEAN STROKE (RALLY CUT AT END)"
        : "AUDIT STATUS: CLEAN VERIFIED",
  };
}

function getStrokeStatus(ev) {
  return getStrokeAuditInfo(ev).status;
}

function formatHeightShort(h) {
  if (h === "above_shoulder") return "HIGH";
  if (h === "mid_body") return "MID";
  if (h === "below_hip") return "LOW";
  return "UNKNOWN";
}

function formatDirShort(d) {
  if (d === "cross_court") return "CROSS";
  if (d === "straight") return "STRAIGHT";
  if (d === "center") return "CENTER";
  return "UNKNOWN";
}

const PATTERN_SHORT_LABEL = {
  PATTERN_SUPPRESSED: "PATTERN_SUPPRESSED",
  OPPONENT_MOMENTUM_REVERSAL: "MOMENTUM_REVERSAL",
  NET_DOMINANCE_FORCED_LIFT: "NET_FORCED_LIFT",
  BACKHAND_SIDE_PINNING: "BACKHAND_PINNING",
  CLEAR_DROP_SMASH_SETUP: "CLEAR_DROP_SMASH",
  RELIABILITY_POSE_ONLY: "ROUTE_POSE_ONLY",
  RALLY_LOAD_SUMMARY: "RALLY_LOAD",
  HIGH_CLEAR_RESET: "HIGH_CLEAR_RESET",
  DEFENSIVE_SCRAMBLE: "DEFENSIVE_SCRAMBLE",
  OFFENSIVE_PRESSURE: "OFFENSIVE_PRESSURE",
  AROUNDHEAD_ATTACK: "AROUNDHEAD_ATTACK",
  BACKHAND_EXECUTION: "BACKHAND_SHOT",
  SMASH_AND_FOLLOW: "SMASH_AND_FOLLOW",
  TEMPO_ACCELERATION: "TEMPO_ACCEL",
  FRONT_BACK_STRETCH: "FRONT_BACK_STRETCH",
  CROSS_COURT_PULL: "CROSS_COURT_PULL",
};

function formatPatternCode(code) {
  return PATTERN_SHORT_LABEL[code] || code;
}

function formatStrokeSpan(indices) {
  if (!indices || !indices.length) return "S?";
  if (indices.length === 1) return `S${indices[0]}`;
  return `S${indices[0]}–${indices[indices.length - 1]}`;
}

const EMPTY_LIVE_STATE = {
  inMainCam: false,
  fps: 30,
  frameIdx: null,
  shuttleState: 0,
  shuttleConf: 0,
  topPid: "P1",
  botPid: "P2",
  topAnchor: null,
  botAnchor: null,
  topUnc: false,
  botUnc: false,
  topTrail: [],
  botTrail: [],
};

export default function App() {
  // Multi-match index & active match state
  const [matchesIndex, setMatchesIndex] = useState([]);
  const [selectedMatchId, setSelectedMatchId] = useState("");
  const [manifest, setManifest] = useState(null);
  const [irDoc, setIrDoc] = useState(null);
  const [patternsDoc, setPatternsDoc] = useState(null);
  const [briefDoc, setBriefDoc] = useState(null);
  const [loadingMatch, setLoadingMatch] = useState(false);
  const [loadErr, setLoadErr] = useState(null);

  // Video source + strict anti-bleed manual blob tracking
  const [videoSrc, setVideoSrc] = useState("");
  const [videoMissing, setVideoMissing] = useState(false);
  const manualBlobUrlRef = useRef(null);

  // Viewer controls
  const [viewMode, setViewMode] = useState("commentary"); // "commentary" | "audit"
  const [skipDeadBall, setSkipDeadBall] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [duration, setDuration] = useState(1);
  const [currentSec, setCurrentSec] = useState(0);
  const [liveState, setLiveState] = useState(EMPTY_LIVE_STATE);

  // Lower right ledger tabs & filters
  const [ledgerTab, setLedgerTab] = useState("commentary"); // "commentary" | "strokes" | "report"
  const [scopeMode, setScopeMode] = useState("rally"); // "rally" | "all" | "flagged"
  const [expandedPatternId, setExpandedPatternId] = useState(null);
  const [shardReadyTick, setShardReadyTick] = useState(0);

  const stageRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const shardCacheRef = useRef(new Map());
  const loadingShardRef = useRef(new Set());
  const activeBundleKeyRef = useRef("");

  // 1. Load multi-match catalog from /bundles/index.json
  useEffect(() => {
    let cancelled = false;
    async function loadCatalog() {
      try {
        const res = await fetch("/bundles/index.json");
        if (!res.ok) throw new Error("Failed to load /bundles/index.json");
        const data = await res.json();
        if (cancelled) return;
        const list = data.matches || [];
        setMatchesIndex(list);
        if (list.length > 0) {
          setSelectedMatchId(list[0].id);
        }
      } catch (err) {
        if (!cancelled) setLoadErr(err.message);
      }
    }
    loadCatalog();
    return () => {
      cancelled = true;
    };
  }, []);

  // 2. Load selected match bundle with strict anti-bleed cleanup
  useEffect(() => {
    if (!selectedMatchId) return;
    let cancelled = false;
    activeBundleKeyRef.current = selectedMatchId;

    // Anti-bleed: immediately revoke manual blob URL, reset video, clear canvas & shard caches
    if (manualBlobUrlRef.current) {
      URL.revokeObjectURL(manualBlobUrlRef.current);
      manualBlobUrlRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.removeAttribute("src");
      videoRef.current.load();
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext("2d");
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    shardCacheRef.current.clear();
    loadingShardRef.current.clear();
    setVideoSrc("");
    setVideoMissing(false);
    setCurrentSec(0);
    setDuration(1);
    setLiveState(EMPTY_LIVE_STATE);
    setBriefDoc(null);
    setExpandedPatternId(null);
    setLoadingMatch(true);
    setLoadErr(null);

    async function loadBundle() {
      try {
        const base = `/bundles/${encodeURIComponent(selectedMatchId)}`;
        const [mRes, irRes, patRes, briefJson] = await Promise.all([
          fetch(`${base}/viewer_manifest.json`),
          fetch(`${base}/match_tactical_ir.json`),
          fetch(`${base}/tactical_patterns.json`),
          fetch(`${base}/tactical_brief.json`)
            .then((r) => (r.ok ? r.json() : null))
            .catch(() => null),
        ]);
        if (!mRes.ok || !irRes.ok || !patRes.ok) {
          throw new Error(`Bundle assets missing for ${selectedMatchId}`);
        }
        const [mJson, irJson, patJson] = await Promise.all([mRes.json(), irRes.json(), patRes.json()]);
        if (cancelled || activeBundleKeyRef.current !== selectedMatchId) return;

        setManifest(mJson);
        setIrDoc(irJson);
        setPatternsDoc(patJson);
        setBriefDoc(briefJson);

        // Estimate duration fallback from last shard/event until video metadata loads
        const lastShardEnd = mJson.shards?.length ? mJson.shards[mJson.shards.length - 1].end_sec : 1;
        setDuration(Math.max(1, lastShardEnd));

        // Probe local MP4 existence via HEAD so we never mount a broken/stale video
        if (mJson.video_filename) {
          const vUrl = `/video/${encodeURIComponent(mJson.video_filename)}`;
          const headRes = await fetch(vUrl, { method: "HEAD" }).catch(() => null);
          if (cancelled || activeBundleKeyRef.current !== selectedMatchId) return;
          if (headRes && headRes.ok) {
            setVideoSrc(vUrl);
            setVideoMissing(false);
          } else {
            setVideoSrc("");
            setVideoMissing(true);
          }
        } else {
          setVideoSrc("");
          setVideoMissing(true);
        }
      } catch (err) {
        if (!cancelled) setLoadErr(err.message);
      } finally {
        if (!cancelled) setLoadingMatch(false);
      }
    }

    loadBundle();
    return () => {
      cancelled = true;
    };
  }, [selectedMatchId]);

  const events = useMemo(() => irDoc?.events || [], [irDoc]);
  const rallies = useMemo(() => manifest?.rallies || [], [manifest]);
  const patterns = useMemo(() => patternsDoc?.patterns || [], [patternsDoc]);

  // Match active rally directly from rallies [start_sec..end_sec] first so clicking R2
  // (which seeks to first_hit_sec - 0.8s) ALWAYS lands on R2 instead of R1's last stroke!
  const activeRallyObj = useMemo(() => {
    if (!rallies.length) return null;
    const exact = rallies.find((r) => currentSec >= r.start_sec - 0.08 && currentSec <= r.end_sec + 0.08);
    if (exact) return exact;
    let last = rallies[0];
    for (const r of rallies) {
      if (r.start_sec <= currentSec + 0.08) last = r;
      else break;
    }
    return last;
  }, [rallies, currentSec]);

  const activeRallyId = activeRallyObj?.rally_id ?? null;

  const activeEvent = useMemo(() => {
    if (!events.length) return null;
    if (activeRallyId != null) {
      const rEvs = events.filter((e) => e.rally_id === activeRallyId);
      if (rEvs.length > 0) {
        let pick = rEvs[0];
        for (const ev of rEvs) {
          if (ev.timing.timestamp_sec <= currentSec + 0.05) pick = ev;
          else break;
        }
        return pick;
      }
    }
    const idx = findActiveEventIndex(events, currentSec);
    return idx >= 0 ? events[idx] : events[0];
  }, [events, activeRallyId, currentSec]);

  // Flagged stroke indices for PREV FLAG / NEXT FLAG quick navigation
  const flaggedEvents = useMemo(
    () => events.filter((ev) => getStrokeStatus(ev) !== "clean"),
    [events]
  );

  // Audit footer counts
  const auditSummary = useMemo(() => {
    let csh = 0;
    let abstain = 0;
    let ancUnc = 0;
    for (const ev of events) {
      if (ev.audit.rule_conflict_flags.includes("CONSECUTIVE_SAME_HITTER")) csh += 1;
      if (ev.inferred.inference_status !== "ACCEPTED") abstain += 1;
      if (ev.observed.anchor_uncertainty_flag) ancUnc += 1;
    }
    return { csh, abstain, ancUnc };
  }, [events]);

  // Live cumulative rally running distance up to currentSec
  const rallyDistance = useMemo(() => {
    const out = { P1: 0, P2: 0 };
    if (!activeRallyId) return out;
    for (const ev of events) {
      if (ev.rally_id !== activeRallyId) continue;
      if (ev.timing.timestamp_sec > currentSec + 0.05) break;
      const opp = ev.observed.hitter_player_id === "P1" ? "P2" : ev.observed.hitter_player_id === "P2" ? "P1" : null;
      const d = ev.analytics.opponent_displacement_m;
      if (opp && typeof d === "number" && !ev.observed.anchor_uncertainty_flag) {
        out[opp] += d;
      }
    }
    return out;
  }, [events, activeRallyId, currentSec]);

  const filteredPatterns = useMemo(() => {
    if (scopeMode === "flagged") {
      return patterns.filter((p) => p.severity === "suppressed" || p.code === "RELIABILITY_POSE_ONLY");
    }
    if (scopeMode === "all") return patterns;
    if (!activeRallyId) return patterns;
    return patterns.filter((p) => p.rally_id === activeRallyId);
  }, [patterns, scopeMode, activeRallyId]);

  const filteredStrokes = useMemo(() => {
    if (scopeMode === "flagged") {
      return events.filter((ev) => getStrokeStatus(ev) !== "clean");
    }
    if (scopeMode === "all") return events;
    if (!activeRallyId) return events;
    return events.filter((ev) => ev.rally_id === activeRallyId);
  }, [events, scopeMode, activeRallyId]);

  // Keep canvas strictly aligned to the rendered object-contain video rectangle
  const syncCanvasRect = useCallback(() => {
    const stage = stageRef.current;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!stage || !canvas) return;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    const vw = video?.videoWidth || manifest?.video_size?.[0] || 1280;
    const vh = video?.videoHeight || manifest?.video_size?.[1] || 720;
    if (sw <= 0 || sh <= 0 || vw <= 0 || vh <= 0) return;

    const scale = Math.min(sw / vw, sh / vh);
    const rw = vw * scale;
    const rh = vh * scale;
    const left = (sw - rw) / 2;
    const top = (sh - rh) / 2;

    canvas.style.left = `${left}px`;
    canvas.style.top = `${top}px`;
    canvas.style.width = `${rw}px`;
    canvas.style.height = `${rh}px`;
  }, [manifest]);

  useEffect(() => {
    syncCanvasRect();
    const ro = new ResizeObserver(() => syncCanvasRect());
    if (stageRef.current) ro.observe(stageRef.current);
    return () => ro.disconnect();
  }, [syncCanvasRect]);

  const ensureShardLoaded = useCallback((matchKey, shardMeta) => {
    if (!shardMeta || !matchKey) return null;
    const cacheKey = `${matchKey}:${shardMeta.shard}`;
    const cached = shardCacheRef.current.get(cacheKey);
    if (cached) return cached;
    if (!loadingShardRef.current.has(cacheKey)) {
      loadingShardRef.current.add(cacheKey);
      fetch(`/bundles/${encodeURIComponent(matchKey)}/${shardMeta.shard}`)
        .then((r) => r.json())
        .then((data) => {
          if (activeBundleKeyRef.current === matchKey) {
            shardCacheRef.current.set(cacheKey, data);
            setShardReadyTick((t) => t + 1);
          }
        })
        .catch(() => { })
        .finally(() => loadingShardRef.current.delete(cacheKey));
    }
    return null;
  }, []);

  // Synchronized Canvas renderer (strictly hides overlays on NON-MAIN CAM frames!)
  const renderOverlayAtTime = useCallback(
    (mediaSec) => {
      const canvas = canvasRef.current;
      if (!canvas || !manifest) return;
      const ctx = canvas.getContext("2d");
      const [vw, vh] = manifest.video_size || [1280, 720];
      if (canvas.width !== vw || canvas.height !== vh) {
        canvas.width = vw;
        canvas.height = vh;
      }
      ctx.clearRect(0, 0, vw, vh);

      // Strict Section 5 Gate: check whether mediaSec falls inside a Stage-0 LIVE_MAIN_CAM segment
      const shardMeta = (manifest.shards || []).find(
        (s) => mediaSec >= s.start_sec - 0.04 && mediaSec <= s.end_sec + 0.04
      );
      if (!shardMeta) {
        setLiveState((prev) =>
          prev.inMainCam ? { ...EMPTY_LIVE_STATE, inMainCam: false } : prev
        );
        return;
      }

      // Estimate match FPS from shard span
      const estFps =
        shardMeta.end_sec > shardMeta.start_sec && shardMeta.n_frames > 1
          ? Math.round((shardMeta.n_frames - 1) / (shardMeta.end_sec - shardMeta.start_sec))
          : 30;

      // 1. Draw singles court reference lines ONLY inside LIVE_MAIN_CAM
      ctx.save();
      ctx.strokeStyle = viewMode === "audit" ? "rgba(255, 255, 255, 0.72)" : "rgba(255, 255, 255, 0.32)";
      ctx.lineWidth = viewMode === "audit" ? 1.8 : 1.2;
      for (const [p0, p1] of manifest.court_lines_px || []) {
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.stroke();
      }
      ctx.restore();

      const shard = ensureShardLoaded(selectedMatchId, shardMeta);
      if (!shard || !shard.t_ms?.length) {
        setLiveState((prev) => ({ ...prev, inMainCam: true, fps: estFps }));
        return;
      }

      const li = binarySearchMs(shard.t_ms, Math.round(mediaSec * 1000));
      const frameIdx = shard.frames[li];

      // 2. Audit View: draw skeletons + identity tags
      if (viewMode === "audit") {
        const drawSkeleton = (flat, color, label, unc) => {
          if (!flat) return;
          ctx.save();
          ctx.strokeStyle = unc ? "#D97706" : color;
          ctx.fillStyle = unc ? "#D97706" : color;
          ctx.lineWidth = 2;
          for (const [a, b] of SKELETON_EDGES) {
            const ax = flat[a * 2], ay = flat[a * 2 + 1];
            const bx = flat[b * 2], by = flat[b * 2 + 1];
            if (ax >= 0 && bx >= 0) {
              ctx.beginPath();
              ctx.moveTo(ax, ay);
              ctx.lineTo(bx, by);
              ctx.stroke();
            }
          }
          let minY = 9999, anchorX = -1;
          for (let k = 0; k < 12; k++) {
            const kx = flat[k * 2], ky = flat[k * 2 + 1];
            if (kx >= 0) {
              ctx.fillRect(kx - 2.5, ky - 2.5, 5, 5);
              if (ky < minY) {
                minY = ky;
                anchorX = kx;
              }
            }
          }
          if (anchorX >= 0) {
            const tag = unc ? `${label} [UNC]` : label;
            ctx.font = "700 12px JetBrains Mono, monospace";
            const tw = ctx.measureText(tag).width + 10;
            ctx.fillStyle = unc ? "#D97706" : "#18181B";
            ctx.fillRect(Math.max(4, anchorX - tw / 2), Math.max(4, minY - 24), tw, 18);
            ctx.fillStyle = unc ? "#18181B" : "#FFFFFF";
            ctx.fillText(tag, Math.max(9, anchorX - tw / 2 + 5), Math.max(17, minY - 11));
          }
          ctx.restore();
        };
        drawSkeleton(shard.tk[li], "#FFFFFF", shard.top_player_id, shard.tu[li] === 1);
        drawSkeleton(shard.bk[li], "#22C55E", shard.bottom_player_id, shard.bu[li] === 1);
      }

      // 3. Broadcast-grade tapered three-state shuttle ribbon (18-frame Hawk-Eye comet trail)
      ctx.save();
      const trailWindow = 18;
      const startI = Math.max(0, li - trailWindow);
      const pts = [];
      for (let k = startI; k <= li; k++) {
        const [st, sx, sy] = shard.sh[k];
        if (sx >= 0 && sy >= 0 && st > 0) {
          pts.push({ k, st, x: sx, y: sy });
        }
      }

      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let idx = 1; idx < pts.length; idx++) {
        const p0 = pts[idx - 1];
        const p1 = pts[idx];
        if (p1.k - p0.k > 3) continue; // never connect across long UNKNOWN blackouts
        const ageFrac = (p1.k - startI) / Math.max(1, li - startI); // 0 (oldest) -> 1 (newest)
        const alpha = 0.14 + 0.84 * ageFrac * ageFrac;
        const baseW = 1.2 + 3.4 * ageFrac;

        if (p1.st === 1) {
          // Outer vivid broadcast green ribbon
          ctx.setLineDash([]);
          ctx.strokeStyle = `rgba(34, 197, 94, ${alpha.toFixed(3)})`;
          ctx.lineWidth = baseW + 1.6;
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();

          // Crisp bright-white/mint high-speed core
          ctx.strokeStyle = `rgba(220, 252, 231, ${(alpha * 0.92).toFixed(3)})`;
          ctx.lineWidth = Math.max(1.0, baseW * 0.45);
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();
        } else {
          // INTERPOLATED: crisp amber dashed telemetry arc
          ctx.setLineDash([6, 4]);
          ctx.strokeStyle = `rgba(245, 158, 11, ${alpha.toFixed(3)})`;
          ctx.lineWidth = baseW;
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();
        }
      }

      // Subtle velocity spacing dots along the newest 8 observed frames
      ctx.setLineDash([]);
      for (let idx = Math.max(0, pts.length - 8); idx < pts.length - 1; idx++) {
        const p = pts[idx];
        const ageFrac = (p.k - startI) / Math.max(1, li - startI);
        ctx.fillStyle =
          p.st === 1
            ? `rgba(255, 255, 255, ${(0.25 + 0.55 * ageFrac).toFixed(3)})`
            : `rgba(245, 158, 11, ${(0.25 + 0.55 * ageFrac).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.8 + ageFrac * 0.9, 0, Math.PI * 2);
        ctx.fill();
      }

      // Precision tactical corner-bracket reticle + impact shockwave ring on hit frames
      const [curSt, curX, curY, curConf] = shard.sh[li];
      if (curX >= 0 && curY >= 0 && curSt > 0) {
        const reticleColor = curSt === 1 ? "#22C55E" : "#F59E0B";
        const r = 11;
        const b = 5;

        // Check if within ±3 frames of a detected stroke hit -> draw crisp impact pulse ring
        const nearHit = events.find((e) => Math.abs(e.timing.hit_frame - frameIdx) <= 3);
        if (nearHit) {
          const df = Math.abs(nearHit.timing.hit_frame - frameIdx);
          const pulseR = 16 + df * 6;
          ctx.strokeStyle = `rgba(255, 255, 255, ${(0.88 - df * 0.22).toFixed(2)})`;
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(curX, curY, pulseR, 0, Math.PI * 2);
          ctx.stroke();
        }

        // 4 sharp L-shaped corner brackets
        ctx.strokeStyle = reticleColor;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([]);
        ctx.beginPath();
        // Top-left
        ctx.moveTo(curX - r, curY - r + b);
        ctx.lineTo(curX - r, curY - r);
        ctx.lineTo(curX - r + b, curY - r);
        // Top-right
        ctx.moveTo(curX + r - b, curY - r);
        ctx.lineTo(curX + r, curY - r);
        ctx.lineTo(curX + r, curY - r + b);
        // Bottom-right
        ctx.moveTo(curX + r, curY + r - b);
        ctx.lineTo(curX + r, curY + r);
        ctx.lineTo(curX + r - b, curY + r);
        // Bottom-left
        ctx.moveTo(curX - r + b, curY + r);
        ctx.lineTo(curX - r, curY + r);
        ctx.lineTo(curX - r, curY + r - b);
        ctx.stroke();

        // Center bright target dot
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath();
        ctx.arc(curX, curY, 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#18181B";
        ctx.lineWidth = 1;
        ctx.stroke();

        // Compact telemetry micro-tag beside reticle in Audit View
        if (viewMode === "audit") {
          const tag = `${curSt === 1 ? "OBS" : "INT"} ${curConf}%`;
          ctx.font = "700 10px JetBrains Mono, monospace";
          const tw = ctx.measureText(tag).width + 8;
          ctx.fillStyle = "#18181B";
          ctx.fillRect(curX + r + 5, curY - 8, tw, 15);
          ctx.fillStyle = reticleColor;
          ctx.fillText(tag, curX + r + 9, curY + 3);
        }
      }
      ctx.restore();

      // 4. 3-second movement footprint trails for 2D Singles Radar
      const trailStart = Math.max(0, li - 90);
      const topTrail = [];
      const botTrail = [];
      for (let k = trailStart; k <= li; k += 3) {
        if (shard.ta[k]) topTrail.push([shard.ta[k][0] / 100, shard.ta[k][1] / 100]);
        if (shard.ba[k]) botTrail.push([shard.ba[k][0] / 100, shard.ba[k][1] / 100]);
      }

      setLiveState({
        inMainCam: true,
        fps: estFps,
        frameIdx,
        shuttleState: curSt,
        shuttleConf: curConf / 100,
        topPid: shard.top_player_id,
        botPid: shard.bottom_player_id,
        topAnchor: shard.ta[li] ? [shard.ta[li][0] / 100, shard.ta[li][1] / 100] : null,
        botAnchor: shard.ba[li] ? [shard.ba[li][0] / 100, shard.ba[li][1] / 100] : null,
        topUnc: shard.tu[li] === 1,
        botUnc: shard.bu[li] === 1,
        topTrail,
        botTrail,
      });
    },
    [manifest, viewMode, selectedMatchId, ensureShardLoaded, events]
  );

  useEffect(() => {
    if (shardReadyTick > 0) {
      const t = videoRef.current ? videoRef.current.currentTime : currentSec;
      renderOverlayAtTime(t);
    }
  }, [shardReadyTick, renderOverlayAtTime]); // eslint-disable-line react-hooks/exhaustive-deps

  // Native requestVideoFrameCallback sync loop (depends on videoSrc so it ALWAYS attaches once video mounts!)
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !manifest || !videoSrc) return;
    let rafId = null;
    let rvfcId = null;
    let active = true;

    const handleTick = (mediaTime) => {
      if (!active) return;
      setCurrentSec(mediaTime);
      renderOverlayAtTime(mediaTime);

      if (skipDeadBall && !video.paused && rallies.length > 0) {
        const inside = rallies.some((r) => mediaTime >= r.start_sec - 0.1 && mediaTime <= r.end_sec + 0.1);
        if (!inside) {
          const nextR = rallies.find((r) => r.start_sec > mediaTime + 0.05);
          if (nextR) video.currentTime = nextR.start_sec;
        }
      }
    };

    if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
      const step = (_now, metadata) => {
        handleTick(metadata.mediaTime);
        if (active) rvfcId = video.requestVideoFrameCallback(step);
      };
      rvfcId = video.requestVideoFrameCallback(step);
    } else {
      const step = () => {
        handleTick(video.currentTime);
        if (active) rafId = requestAnimationFrame(step);
      };
      rafId = requestAnimationFrame(step);
    }
    return () => {
      active = false;
      if (rvfcId !== null && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(rvfcId);
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [manifest, videoSrc, renderOverlayAtTime, skipDeadBall, rallies]);

  // Keyboard single-frame stepping (ArrowLeft / ArrowRight) & Space play/pause
  useEffect(() => {
    const onKey = (e) => {
      const video = videoRef.current;
      if (!video || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      const stepSec = 1 / Math.max(15, liveState.fps || 30);
      if (e.code === "Space") {
        e.preventDefault();
        if (video.paused) video.play().catch(() => { });
        else video.pause();
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        video.pause();
        const nextT = Math.min(video.duration || duration, video.currentTime + stepSec);
        video.currentTime = nextT;
        setCurrentSec(nextT);
        renderOverlayAtTime(nextT);
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        video.pause();
        const prevT = Math.max(0, video.currentTime - stepSec);
        video.currentTime = prevT;
        setCurrentSec(prevT);
        renderOverlayAtTime(prevT);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [renderOverlayAtTime, duration, liveState.fps]);

  const jumpToSec = useCallback(
    (sec) => {
      const clamped = Math.max(0, Math.min(duration, sec));
      setCurrentSec(clamped);
      if (videoRef.current && videoSrc) {
        videoRef.current.currentTime = clamped;
      }
      renderOverlayAtTime(clamped);
    },
    [duration, videoSrc, renderOverlayAtTime]
  );

  // Fast lookup map for verified REPORT citation seek buttons ("R22·S6" -> timestamp_sec)
  const citationMap = useMemo(() => {
    const map = new Map();
    for (const ev of events) {
      map.set(`R${ev.rally_id}·S${ev.stroke_index}`, {
        timestamp_sec: ev.timing.timestamp_sec,
        frame: ev.timing.hit_frame,
      });
    }
    for (const c of briefDoc?.resolved_citations || []) {
      map.set(c.ref, { timestamp_sec: c.timestamp_sec, frame: c.frame });
    }
    return map;
  }, [events, briefDoc]);

  const jumpToCitation = useCallback(
    (refStr) => {
      const target = citationMap.get(refStr);
      if (!target) return;
      if (videoRef.current && !videoRef.current.paused) {
        videoRef.current.pause();
      }
      jumpToSec(target.timestamp_sec);
    },
    [citationMap, jumpToSec]
  );

  const jumpFlagged = (dir) => {
    if (!flaggedEvents.length) return;
    if (dir > 0) {
      const nxt = flaggedEvents.find((e) => e.timing.timestamp_sec > currentSec + 0.15) || flaggedEvents[0];
      jumpToSec(nxt.timing.timestamp_sec);
    } else {
      const prevs = flaggedEvents.filter((e) => e.timing.timestamp_sec < currentSec - 0.15);
      const prv = prevs.length ? prevs[prevs.length - 1] : flaggedEvents[flaggedEvents.length - 1];
      jumpToSec(prv.timing.timestamp_sec);
    }
  };

  const handleSpeed = (rate) => {
    setPlaybackRate(rate);
    if (videoRef.current) videoRef.current.playbackRate = rate;
  };

  const handleManualMp4 = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (manualBlobUrlRef.current) {
      URL.revokeObjectURL(manualBlobUrlRef.current);
    }
    const url = URL.createObjectURL(file);
    manualBlobUrlRef.current = url;
    setVideoSrc(url);
    setVideoMissing(false);
    e.target.value = "";
  };

  const top3Probs = activeEvent?.inferred?.action_probs
    ? Object.entries(activeEvent.inferred.action_probs)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
    : [];

  const activeAudit = useMemo(() => getStrokeAuditInfo(activeEvent), [activeEvent]);
  const activeStatus = activeAudit.status;
  const flagText = activeAudit.bannerText;

  // Shot arrow coordinates on 2D radar (hitter -> opponent)
  const radarShotArrow = useMemo(() => {
    if (!activeEvent) return null;
    const h = activeEvent.observed.hitter_court_anchor_m;
    const o = activeEvent.observed.opponent_court_anchor_m;
    if (Array.isArray(h) && Array.isArray(o)) return { from: h, to: o };
    return null;
  }, [activeEvent]);

  return (
    <div className="app-shell">
      {/* ==================== TOP BAR (44px, STRICTLY ALIGNED TO 2-COL WORKSPACE GRID) ==================== */}
      <header className="top-bar">
        <div className="top-cell-left">
          <div className="top-brand-group">
            <span className="brand-mark">Pattern More Than Badminton</span>
            <select
              className="match-select"
              aria-label="Match Selector"
              value={selectedMatchId}
              onChange={(e) => setSelectedMatchId(e.target.value)}
              disabled={loadingMatch || !matchesIndex.length}
            >
              {matchesIndex.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
          <div className="seg-group">
            <button
              className={`seg-btn ${viewMode === "commentary" ? "active" : ""}`}
              onClick={() => {
                setViewMode("commentary");
                if (scopeMode === "flagged") setScopeMode("rally");
              }}
            >
              COMMENTARY VIEW
            </button>
            <button
              className={`seg-btn ${viewMode === "audit" ? "active" : ""}`}
              onClick={() => setViewMode("audit")}
            >
              AUDIT VIEW
            </button>
          </div>
        </div>

        <div className="top-cell-right">
          <label className="skip-toggle">
            <input
              type="checkbox"
              checked={skipDeadBall}
              onChange={(e) => setSkipDeadBall(e.target.checked)}
            />
            SKIP DEAD-BALL
          </label>
          <div className="seg-group">
            {[0.25, 0.5, 1.0].map((r) => (
              <button
                key={r}
                className={`seg-btn mono-btn ${playbackRate === r ? "active" : ""}`}
                onClick={() => handleSpeed(r)}
              >
                {r === 1 ? "1x" : `${r}x`}
              </button>
            ))}
          </div>
          <label className="action-btn">
            LOAD MP4
            <input type="file" accept="video/mp4,video/*" onChange={handleManualMp4} hidden />
          </label>
        </div>
      </header>

      {/* ==================== MAIN 2-COLUMN WORKSPACE ==================== */}
      <main className="workspace">
        {/* LEFT COLUMN: Video Stage + 128px Synchronized Timeline */}
        <section className="left-col">
          <div className="video-stage" ref={stageRef}>
            {videoSrc && (
              <video
                ref={videoRef}
                className="stage-video"
                src={videoSrc}
                controls
                onLoadedMetadata={(e) => {
                  setDuration(e.currentTarget.duration || duration);
                  e.currentTarget.playbackRate = playbackRate;
                  syncCanvasRect();
                  renderOverlayAtTime(e.currentTarget.currentTime);
                }}
                onSeeked={(e) => {
                  setCurrentSec(e.currentTarget.currentTime);
                  renderOverlayAtTime(e.currentTarget.currentTime);
                }}
                onTimeUpdate={(e) => {
                  const t = e.currentTarget.currentTime;
                  setCurrentSec(t);
                  renderOverlayAtTime(t);
                }}
              />
            )}
            <canvas ref={canvasRef} className="stage-canvas" />

            {/* Top-left camera state HUD (kept strictly at top so native video controls are never obscured) */}
            <div className={`hud-top-left ${liveState.inMainCam ? "" : "paused-overlay"}`}>
              {liveState.inMainCam
                ? `LIVE_MAIN_CAM · ${liveState.fps} FPS`
                : "NON-MAIN CAM · OVERLAY PAUSED"}
            </div>

            {/* Top-right compact frame telemetry HUD */}
            <div className="hud-top-right">
              {liveState.inMainCam
                ? `f=${liveState.frameIdx ?? "-"} · ${formatClockTenths(currentSec)} · ${SHUTTLE_STATE[liveState.shuttleState].name
                } · ${activeRallyId ? `R${activeRallyId}` : "-"}`
                : `${formatClockTenths(currentSec)} · ${activeRallyId ? `R${activeRallyId}` : "-"}`}
            </div>

            {(videoMissing || loadErr) && (
              <div className="missing-video-prompt">
                <div className="title">
                  {loadErr ? `ERROR: ${loadErr}` : "LOCAL MP4 NOT MOUNTED FOR THIS MATCH"}
                </div>
                {!loadErr && (
                  <>
                    <div className="sub">
                      Expected: data/raw/{manifest?.video_filename || "<match>.mp4"}
                    </div>
                    <label className="action-btn">
                      SELECT LOCAL MP4
                      <input type="file" accept="video/mp4,video/*" onChange={handleManualMp4} hidden />
                    </label>
                  </>
                )}
              </div>
            )}
          </div>

          {/* BOTTOM TIMELINE DOCK (128px FIXED) */}
          <div className="timeline-dock">
            <div className="timeline-row-top">
              <span className="timeline-meta mono">
                RALLY TIMELINE · {rallies.length} RALLIES · {events.length} STROKES ·{" "}
                {(manifest?.tracks_total_mb ?? 0).toFixed(2)} MB
              </span>
              <div className="timeline-controls">
                <span className="time-readout mono">
                  {formatClock(currentSec)} / {formatClock(duration)}
                </span>
                <button className="action-btn compact" onClick={() => jumpFlagged(-1)}>
                  PREV FLAG
                </button>
                <button className="action-btn compact" onClick={() => jumpFlagged(+1)}>
                  NEXT FLAG
                </button>
              </div>
            </div>

            {/* High-density barcode stroke tick track */}
            <div
              className="barcode-wrap"
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
                jumpToSec(frac * duration);
              }}
            >
              {events.map((ev) => {
                const leftPct = Math.min(99.8, Math.max(0.1, (ev.timing.timestamp_sec / Math.max(1, duration)) * 100));
                const st = getStrokeStatus(ev);
                return (
                  <span
                    key={`${ev.rally_id}-${ev.stroke_index}-${ev.timing.hit_frame}`}
                    className={`barcode-tick ${st}`}
                    style={{ left: `${leftPct}%` }}
                  />
                );
              })}
              {(() => {
                const playPct = Math.min(100, Math.max(0, (currentSec / Math.max(1, duration)) * 100));
                const capTransform =
                  playPct < 4 ? "translateX(0)" : playPct > 96 ? "translateX(-100%)" : "translateX(-50%)";
                return (
                  <div className="barcode-playhead" style={{ left: `${playPct}%` }}>
                    <span className="playhead-cap" style={{ transform: capTransform }}>
                      {formatClock(currentSec)}
                    </span>
                  </div>
                );
              })()}
            </div>

            {/* Single-line horizontally scrollable R1..RN quickbar */}
            <div className="rally-strip">
              {rallies.map((r) => {
                const extraCls =
                  r.n_abstain > 0 ? "has-abstain" : r.n_review > 0 ? "has-flag" : "";
                return (
                  <button
                    key={r.rally_id}
                    className={`rally-chip ${extraCls} ${r.rally_id === activeRallyId ? "active" : ""}`}
                    onClick={() => jumpToSec(r.start_sec)}
                    title={`Rally #${r.rally_id} (${r.n_strokes} strokes · ${r.rally_status} · review=${r.n_review}, abstain=${r.n_abstain})`}
                  >
                    R{r.rally_id}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: Upper 248px Split + Lower Scrollable Ledger */}
        <aside className="right-col">
          {/* UPPER SPLIT (248px FIXED) */}
          <div className="right-upper">
            {/* Left Sub-Cell: CURRENT STROKE */}
            <div className="stroke-cell">
              <div>
                <div className="eyebrow">CURRENT STROKE</div>
                {activeEvent ? (
                  <>
                    <div className="stroke-head-row">
                      <div className="stroke-title-group">
                        <span className="stroke-action-name">
                          {activeEvent.inferred.canonical_action === "UNKNOWN"
                            ? "ABSTAIN"
                            : activeEvent.inferred.canonical_action.replace("_", "/").toUpperCase()}
                        </span>
                        <span className="stroke-conf mono">
                          {activeEvent.inferred.action_confidence != null
                            ? `${(activeEvent.inferred.action_confidence * 100).toFixed(0)}%`
                            : "N/A"}
                        </span>
                      </div>
                      <span className={`route-badge ${activeEvent.inferred.modality_route}`}>
                        {activeEvent.inferred.modality_route}
                      </span>
                    </div>
                    <div className="stroke-sub mono">
                      {activeEvent.observed.hitter_player_id} · Stroke #{activeEvent.stroke_index} ·{" "}
                      {activeEvent.inferred.raw_18_class_top1}
                    </div>

                    {/* 2x3 Hairline Kinematics Grid */}
                    <div className="metrics-grid">
                      <div className="metric-item">
                        <span className="metric-k">Height</span>
                        <span className="metric-v mono">
                          {formatHeightShort(activeEvent.observed.contact_height_rel)}
                        </span>
                      </div>
                      <div className="metric-item">
                        <span className="metric-k">Launch</span>
                        <span className="metric-v mono">
                          {typeof activeEvent.observed.shuttle_2d_launch_angle_deg === "number"
                            ? `${activeEvent.observed.shuttle_2d_launch_angle_deg.toFixed(1)}°`
                            : "UNKNOWN"}
                        </span>
                      </div>
                      <div className="metric-item">
                        <span className="metric-k">Dir</span>
                        <span className="metric-v mono">
                          {formatDirShort(activeEvent.analytics.shot_direction)}
                        </span>
                      </div>
                      <div className="metric-item">
                        <span className="metric-k">Zone</span>
                        <span className="metric-v mono">
                          {activeEvent.observed.estimated_interception_zone.replace("_", "-").toUpperCase()}
                        </span>
                      </div>
                      <div className="metric-item">
                        <span className="metric-k">Backhand</span>
                        <span className="metric-v mono">
                          {String(activeEvent.inferred.execution.is_backhand)}
                        </span>
                      </div>
                      <div className="metric-item">
                        <span className="metric-k">Aroundhead</span>
                        <span className="metric-v mono">
                          {String(activeEvent.inferred.execution.is_aroundhead)}
                        </span>
                      </div>
                    </div>

                    {/* Top-3 Probability Bars */}
                    <div className="probs-stack">
                      {top3Probs.map(([cls, prob], idx) => (
                        <div key={cls} className="prob-line">
                          <span className="prob-lbl">{cls}</span>
                          <div className="prob-track">
                            <div
                              className={`prob-fill ${idx === 0 ? "top1" : ""}`}
                              style={{ width: `${(prob * 100).toFixed(1)}%` }}
                            />
                          </div>
                          <span className="prob-pct mono">{(prob * 100).toFixed(0)}%</span>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="empty-state">No stroke selected.</div>
                )}
              </div>

              <div
                className={`audit-strip ${activeStatus === "abstain" ? "error" : activeStatus === "audit" ? "warn" : "clean"
                  }`}
                title={flagText}
              >
                {flagText}
              </div>
            </div>

            {/* Right Sub-Cell: 2D SINGLES RADAR */}
            <div className="radar-cell">
              <div className="radar-top">
                <span>2D RADAR</span>
                <span className="mono" style={{ color: "#52525B" }}>
                  5.18×13.4M
                </span>
              </div>
              <div className="radar-dist mono">
                <span>P1 {rallyDistance.P1.toFixed(1)}m</span>
                <span>P2 {rallyDistance.P2.toFixed(1)}m</span>
              </div>
              <SwissCourtRadar
                liveState={liveState}
                activeEvent={activeEvent}
                shotArrow={radarShotArrow}
              />
            </div>
          </div>

          {/* LOWER LEDGER REGION (FLEX-1 INTERNAL SCROLL) */}
          <div className="right-lower">
            <div className="ledger-bar">
              <div className="seg-group">
                <button
                  className={`seg-btn ${ledgerTab === "commentary" ? "active" : ""}`}
                  onClick={() => setLedgerTab("commentary")}
                >
                  COMMENTARY
                </button>
                <button
                  className={`seg-btn ${ledgerTab === "strokes" ? "active" : ""}`}
                  onClick={() => setLedgerTab("strokes")}
                >
                  STROKES
                </button>
                <button
                  className={`seg-btn ${ledgerTab === "report" ? "active" : ""}`}
                  onClick={() => setLedgerTab("report")}
                >
                  REPORT
                </button>
              </div>

              {ledgerTab === "report" ? (
                <div className="report-bar-meta mono">
                  {briefDoc
                    ? `${briefDoc.verification_meta.all_citations_verified ? "VERIFIED" : "STRIPPED"} · ${
                        briefDoc.resolved_citations.length
                      } REFS`
                    : "UNCOMPILED"}
                </div>
              ) : (
                <div className="seg-group">
                  <button
                    className={`seg-btn ${scopeMode === "rally" ? "active" : ""}`}
                    onClick={() => setScopeMode("rally")}
                  >
                    RALLY #{activeRallyId ?? "-"}
                  </button>
                  <button
                    className={`seg-btn ${scopeMode === "all" ? "active" : ""}`}
                    onClick={() => setScopeMode("all")}
                  >
                    ALL ({ledgerTab === "commentary" ? patterns.length : events.length})
                  </button>
                  {viewMode === "audit" && (
                    <button
                      className={`seg-btn ${scopeMode === "flagged" ? "active" : ""}`}
                      onClick={() => setScopeMode("flagged")}
                    >
                      FLAGGED
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="ledger-scroll">
              {ledgerTab === "report" ? (
                <ReportPanel briefDoc={briefDoc} onJumpCitation={jumpToCitation} />
              ) : ledgerTab === "commentary" ? (
                filteredPatterns.length > 0 ? (
                  filteredPatterns.map((p) => {
                    const isLive = currentSec >= p.start_sec - 0.25 && currentSec <= p.end_sec + 1.0;
                    const isOpen = expandedPatternId === p.pattern_id;
                    return (
                      <div
                        key={p.pattern_id}
                        className={`ledger-row ${isLive ? "live" : ""}`}
                        onClick={() => {
                          setExpandedPatternId(isOpen ? null : p.pattern_id);
                          jumpToSec(Math.max(0, p.start_sec));
                        }}
                      >
                        <div className="ledger-row-main">
                          <span className={`pat-tag ${p.severity}`} title={p.code}>
                            {formatPatternCode(p.code)}
                          </span>
                          <span className="pat-jump">
                            [R{p.rally_id}·{formatStrokeSpan(p.stroke_indices)}]
                          </span>
                          <span className="pat-text">{p.commentary}</span>
                        </div>
                        {isOpen && (
                          <pre className="evidence-box">{JSON.stringify(p.evidence, null, 2)}</pre>
                        )}
                      </div>
                    );
                  })
                ) : (
                  <div className="empty-state">No commentary entries for current filter.</div>
                )
              ) : (
                <table className="strokes-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>TIME</th>
                      <th>PLY</th>
                      <th>SHOT</th>
                      <th>CONF</th>
                      <th>STATUS</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredStrokes.map((ev) => {
                      const st = getStrokeStatus(ev);
                      const isCur =
                        activeEvent &&
                        activeEvent.rally_id === ev.rally_id &&
                        activeEvent.stroke_index === ev.stroke_index;
                      return (
                        <tr
                          key={`${ev.rally_id}-${ev.stroke_index}-${ev.timing.hit_frame}`}
                          className={isCur ? "active-row" : ""}
                          onClick={() => jumpToSec(ev.timing.timestamp_sec)}
                        >
                          <td className="mono">
                            R{ev.rally_id}·{ev.stroke_index}
                          </td>
                          <td className="mono">{formatClockTenths(ev.timing.timestamp_sec)}</td>
                          <td className="mono">{ev.observed.hitter_player_id}</td>
                          <td className="mono">
                            {ev.inferred.canonical_action === "UNKNOWN"
                              ? "ABSTAIN"
                              : ev.inferred.canonical_action.toUpperCase()}
                          </td>
                          <td className="mono">
                            {ev.inferred.action_confidence != null
                              ? `${(ev.inferred.action_confidence * 100).toFixed(0)}%`
                              : "-"}
                          </td>
                          <td>
                            <span className={`status-chip ${st}`}>
                              {st === "clean" ? "CLEAN" : st === "audit" ? "AUDIT" : "ABSTAIN"}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>

            <div className="ledger-footer">
              <span>
                AUDIT SUMMARY · {auditSummary.csh} CSH · {auditSummary.abstain} ABSTAIN ·{" "}
                {auditSummary.ancUnc} ANC_UNC
              </span>
              <span>VERIFIED IR v{irDoc?.pipeline_metadata?.schema_version || "3.1.1"}</span>
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}

function ReportPanel({ briefDoc, onJumpCitation }) {
  if (!briefDoc) {
    return (
      <div className="report-empty mono">
        NO TACTICAL BRIEF COMPILED — RUN bti generate-brief
      </div>
    );
  }

  const ad = briefDoc.audit_disclosure;
  const vm = briefDoc.verification_meta;
  const tierCls =
    ad.reliability_tier === "OOD_DEGRADED"
      ? "ood"
      : ad.reliability_tier === "HIGH"
        ? "high"
        : "moderate";

  return (
    <div className="report-panel">
      {/* 1. Solid Swiss Audit Disclosure Strip */}
      <div className="report-audit-bar">
        <div className="report-audit-badges">
          <span className="report-kv mono">
            CLEAN COVERAGE <strong>{(ad.clean_coverage * 100).toFixed(1)}%</strong>
          </span>
          <span className="report-kv mono">
            ABSTAIN <strong>{(ad.abstain_rate * 100).toFixed(1)}%</strong>
          </span>
          <span className={`report-tier-badge ${tierCls}`}>{ad.reliability_tier}</span>
          <span className={`report-ver-badge ${vm.all_citations_verified ? "ok" : "warn"}`}>
            {vm.all_citations_verified
              ? "VERIFIED CITATIONS"
              : `STRIPPED (${vm.invalid_refs_stripped.length})`}
          </span>
        </div>
        <div className="report-disclosure-text">{ad.disclosure_text}</div>
      </div>

      {/* 2. Executive Summary */}
      <div className="report-section">
        <div className="eyebrow">EXECUTIVE SUMMARY</div>
        <p className="report-summary-text">{briefDoc.executive_summary}</p>
      </div>

      {/* 3. Key Findings */}
      <div className="report-section">
        <div className="eyebrow">KEY TACTICAL FINDINGS ({briefDoc.key_findings.length})</div>
        <div className="report-findings">
          {briefDoc.key_findings.map((f) => (
            <div key={f.id} className="finding-card">
              <div className="finding-head">
                <span className="finding-cat">{f.category}</span>
                <span className="finding-id mono">{f.id}</span>
                <span className="finding-title">{f.title}</span>
              </div>
              <p className="finding-claim">{f.claim}</p>
              {f.metric_basis?.length > 0 && (
                <div className="finding-metrics">
                  {f.metric_basis.map((m, idx) => (
                    <span key={idx} className="metric-pill mono">
                      {m}
                    </span>
                  ))}
                </div>
              )}
              {f.caveat && <div className="finding-caveat">CAVEAT: {f.caveat}</div>}
              {f.evidence_refs?.length > 0 && (
                <div className="citation-row">
                  <span className="citation-lbl mono">EVIDENCE:</span>
                  {f.evidence_refs.map((ref) => (
                    <button
                      key={ref}
                      type="button"
                      className="citation-btn mono"
                      onClick={() => onJumpCitation(ref)}
                      title={`Jump & pause video at ${ref}`}
                    >
                      [{ref}]
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* 4. Player Profiles */}
      <div className="report-section">
        <div className="eyebrow">PLAYER PROFILES</div>
        <div className="profiles-grid">
          {["P1", "P2"].map((pid) => {
            const prof = briefDoc.player_profiles?.[pid];
            if (!prof) return null;
            return (
              <div key={pid} className="profile-box">
                <div className="profile-head">
                  <span className="profile-pid mono">{prof.player_id}</span>
                  <span className="profile-name">{prof.player_name}</span>
                </div>
                <div className="profile-sub">DOMINANT PATTERNS</div>
                <ul className="profile-list">
                  {prof.dominant_patterns.map((d, idx) => (
                    <li key={idx}>{d}</li>
                  ))}
                </ul>
                <div className="profile-sub">VULNERABILITIES</div>
                <ul className="profile-list">
                  {prof.vulnerabilities.map((v, idx) => (
                    <li key={idx}>{v}</li>
                  ))}
                </ul>
                {prof.evidence_refs?.length > 0 && (
                  <div className="citation-row">
                    {prof.evidence_refs.map((ref) => (
                      <button
                        key={ref}
                        type="button"
                        className="citation-btn mono"
                        onClick={() => onJumpCitation(ref)}
                      >
                        [{ref}]
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* 5. Suppressed / Low-Support Topics */}
      {briefDoc.suppressed_or_low_support_topics?.length > 0 && (
        <div className="report-section">
          <div className="eyebrow">SUPPRESSED / LOW-SUPPORT TOPICS</div>
          <ul className="suppressed-list mono">
            {briefDoc.suppressed_or_low_support_topics.map((t, idx) => (
              <li key={idx}>{t}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="report-meta-stamp mono">
        {briefDoc.schema_version} · {vm.model_name} · retries={vm.retry_count} · {vm.generated_at}
      </div>
    </div>
  );
}

function SwissCourtRadar({ liveState, activeEvent, shotArrow }) {
  const W = 112;
  const H = 186;
  const padX = 14;
  const padY = 10;
  const cw = W - padX * 2;
  const ch = H - padY * 2;
  const mapX = (xm) => padX + (Math.min(5.6, Math.max(-0.4, xm)) / 5.18) * cw;
  const mapY = (ym) => padY + (Math.min(13.9, Math.max(-0.5, ym)) / 13.4) * ch;

  // Fallback to activeEvent anchors when paused outside a loaded track shard
  let topAnc = liveState.topAnchor;
  let botAnc = liveState.botAnchor;
  let topPid = liveState.topPid;
  let botPid = liveState.botPid;
  let topUnc = liveState.topUnc;
  let botUnc = liveState.botUnc;

  if (!topAnc && !botAnc && activeEvent) {
    const hSide = activeEvent.observed.hitter_candidate;
    const hAnc = Array.isArray(activeEvent.observed.hitter_court_anchor_m)
      ? activeEvent.observed.hitter_court_anchor_m
      : null;
    const oAnc = Array.isArray(activeEvent.observed.opponent_court_anchor_m)
      ? activeEvent.observed.opponent_court_anchor_m
      : null;
    const hPid = activeEvent.observed.hitter_player_id;
    const oPid = hPid === "P1" ? "P2" : hPid === "P2" ? "P1" : "P2";
    if (hSide === "player_top") {
      topAnc = hAnc;
      botAnc = oAnc;
      topPid = hPid;
      botPid = oPid;
    } else {
      botAnc = hAnc;
      topAnc = oAnc;
      botPid = hPid;
      topPid = oPid;
    }
    topUnc = Boolean(activeEvent.observed.anchor_uncertainty_flag);
    botUnc = Boolean(activeEvent.observed.anchor_uncertainty_flag);
  }

  const renderTrail = (pts) => {
    if (!pts || pts.length < 2) return null;
    const d = pts
      .map(([x, y], i) => `${i === 0 ? "M" : "L"}${mapX(x).toFixed(1)},${mapY(y).toFixed(1)}`)
      .join(" ");
    return <path d={d} fill="none" stroke="#A1A1AA" strokeWidth="1.2" strokeDasharray="2 2" />;
  };

  const renderMarker = (anc, unc, pid, labelAbove) => {
    if (!anc) return null;
    const cx = mapX(anc[0]);
    const cy = mapY(anc[1]);
    const isP1 = pid === "P1";
    return (
      <g>
        {unc && (
          <circle
            cx={cx}
            cy={cy}
            r={9}
            fill="none"
            stroke="#D97706"
            strokeWidth="1.6"
            strokeDasharray="3 2"
          />
        )}
        <circle
          cx={cx}
          cy={cy}
          r={4.2}
          fill={isP1 ? "#18181B" : "#FFFFFF"}
          stroke="#18181B"
          strokeWidth="1.8"
        />
        <text
          x={cx}
          y={labelAbove ? cy - 8 : cy + 14}
          textAnchor="middle"
          fill="#18181B"
          fontSize="9"
          fontWeight="700"
          fontFamily="JetBrains Mono, monospace"
        >
          {pid}
        </text>
      </g>
    );
  };

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="radar-svg">
      <defs>
        <marker
          id="shot-arrow"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="5"
          markerHeight="5"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#166534" />
        </marker>
      </defs>

      {/* Pure white singles court with crisp 1px #18181B lines */}
      <rect x={padX} y={padY} width={cw} height={ch} fill="#FFFFFF" stroke="#18181B" strokeWidth="1.2" />
      <line x1={padX} y1={mapY(6.7)} x2={padX + cw} y2={mapY(6.7)} stroke="#18181B" strokeWidth="1.5" />
      <line x1={padX} y1={mapY(4.72)} x2={padX + cw} y2={mapY(4.72)} stroke="#71717A" strokeWidth="0.9" />
      <line x1={padX} y1={mapY(8.68)} x2={padX + cw} y2={mapY(8.68)} stroke="#71717A" strokeWidth="0.9" />
      <line x1={padX} y1={mapY(0.76)} x2={padX + cw} y2={mapY(0.76)} stroke="#A1A1AA" strokeWidth="0.7" />
      <line x1={padX} y1={mapY(12.64)} x2={padX + cw} y2={mapY(12.64)} stroke="#A1A1AA" strokeWidth="0.7" />
      <line x1={mapX(2.59)} y1={padY} x2={mapX(2.59)} y2={mapY(4.72)} stroke="#71717A" strokeWidth="0.9" />
      <line x1={mapX(2.59)} y1={mapY(8.68)} x2={mapX(2.59)} y2={padY + ch} stroke="#71717A" strokeWidth="0.9" />

      {renderTrail(liveState.topTrail)}
      {renderTrail(liveState.botTrail)}

      {shotArrow && (
        <line
          x1={mapX(shotArrow.from[0])}
          y1={mapY(shotArrow.from[1])}
          x2={mapX(shotArrow.to[0])}
          y2={mapY(shotArrow.to[1])}
          stroke="#166534"
          strokeWidth="1.4"
          markerEnd="url(#shot-arrow)"
        />
      )}

      {renderMarker(topAnc, topUnc, topPid, true)}
      {renderMarker(botAnc, botUnc, botPid, false)}
    </svg>
  );
}
