import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

// 12-body-keypoint skeleton edges (indices 0..11 correspond to COCO 5..16)
const SKELETON_EDGES = [
  [0, 1], [0, 2], [2, 4], [1, 3], [3, 5],
  [0, 6], [1, 7], [6, 7], [6, 8], [8, 10], [7, 9], [9, 11],
];

const STATE_STYLE = {
  1: { name: "OBSERVED", color: "#22c55e" },
  2: { name: "INTERPOLATED", color: "#f59e0b" },
  0: { name: "UNKNOWN", color: "#ef4444" },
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

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, "0")}`;
}

export default function App() {
  const [manifest, setManifest] = useState(null);
  const [irDoc, setIrDoc] = useState(null);
  const [patternsDoc, setPatternsDoc] = useState(null);
  const [loadErr, setLoadErr] = useState(null);
  const [videoSrc, setVideoSrc] = useState("");

  // Viewer interactive controls
  const [viewMode, setViewMode] = useState("commentary"); // "commentary" | "audit"
  const [skipDeadBall, setSkipDeadBall] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [duration, setDuration] = useState(1);
  const [currentSec, setCurrentSec] = useState(0);
  const [liveState, setLiveState] = useState({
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
  });
  const [selectedPattern, setSelectedPattern] = useState(null);
  const [feedScope, setFeedScope] = useState("rally"); // "rally" | "all"

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const shardCacheRef = useRef(new Map());
  const loadingShardRef = useRef(new Set());

  // Load default compiled Match #28 bundle served by vite.config.js middleware
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const [mRes, irRes, patRes] = await Promise.all([
          fetch("/bundle/viewer_manifest.json"),
          fetch("/bundle/match_tactical_ir.json"),
          fetch("/bundle/tactical_patterns.json"),
        ]);
        if (!mRes.ok || !irRes.ok || !patRes.ok) {
          throw new Error("Viewer bundle not found at /bundle/. Run `bti export-viewer` first.");
        }
        const [mJson, irJson, patJson] = await Promise.all([mRes.json(), irRes.json(), patRes.json()]);
        if (cancelled) return;
        setManifest(mJson);
        setIrDoc(irJson);
        setPatternsDoc(patJson);
        if (mJson.video_filename) {
          setVideoSrc(`/video/${encodeURIComponent(mJson.video_filename)}`);
        }
      } catch (err) {
        if (!cancelled) setLoadErr(err.message);
      }
    }
    boot();
    return () => {
      cancelled = true;
    };
  }, []);

  const events = useMemo(() => irDoc?.events || [], [irDoc]);
  const rallies = useMemo(() => manifest?.rallies || [], [manifest]);
  const patterns = useMemo(() => patternsDoc?.patterns || [], [patternsDoc]);

  const activeEventIdx = useMemo(() => findActiveEventIndex(events, currentSec), [events, currentSec]);
  const activeEvent = activeEventIdx >= 0 ? events[activeEventIdx] : null;
  const activeRallyId = activeEvent?.rally_id ?? (rallies[0]?.rally_id || null);

  // Live cumulative rally running distance up to currentSec
  const rallyDistance = useMemo(() => {
    const out = { P1: 0, P2: 0, strokes: 0 };
    if (!activeRallyId) return out;
    for (const ev of events) {
      if (ev.rally_id !== activeRallyId) continue;
      if (ev.timing.timestamp_sec > currentSec + 0.05) break;
      out.strokes += 1;
      const opp = ev.observed.hitter_player_id === "P1" ? "P2" : ev.observed.hitter_player_id === "P2" ? "P1" : null;
      const d = ev.analytics.opponent_displacement_m;
      if (opp && typeof d === "number" && !ev.observed.anchor_uncertainty_flag) {
        out[opp] += d;
      }
    }
    return out;
  }, [events, activeRallyId, currentSec]);

  const visiblePatterns = useMemo(() => {
    if (feedScope === "all") return patterns;
    if (!activeRallyId) return patterns.slice(0, 20);
    return patterns.filter((p) => p.rally_id === activeRallyId);
  }, [patterns, feedScope, activeRallyId]);

  const ensureShardLoaded = useCallback((shardMeta) => {
    if (!shardMeta) return null;
    const cached = shardCacheRef.current.get(shardMeta.shard);
    if (cached) return cached;
    if (!loadingShardRef.current.has(shardMeta.shard)) {
      loadingShardRef.current.add(shardMeta.shard);
      fetch(`/bundle/${shardMeta.shard}`)
        .then((r) => r.json())
        .then((data) => {
          shardCacheRef.current.set(shardMeta.shard, data);
        })
        .catch(() => {})
        .finally(() => loadingShardRef.current.delete(shardMeta.shard));
    }
    return null;
  }, []);

  // Draw synchronized Canvas overlay for exact mediaTime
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

      // 1. Singles court reference lines (subtle cyan)
      ctx.save();
      ctx.strokeStyle = viewMode === "audit" ? "rgba(56, 189, 248, 0.72)" : "rgba(56, 189, 248, 0.35)";
      ctx.lineWidth = viewMode === "audit" ? 2 : 1.5;
      for (const [p0, p1] of manifest.court_lines_px || []) {
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.stroke();
      }
      ctx.restore();

      // 2. Locate active lazy-loaded shard
      const shardMeta = (manifest.shards || []).find(
        (s) => mediaSec >= s.start_sec - 0.15 && mediaSec <= s.end_sec + 0.15
      );
      if (!shardMeta) return;
      const shard = ensureShardLoaded(shardMeta);
      if (!shard || !shard.t_ms?.length) return;

      const li = binarySearchMs(shard.t_ms, Math.round(mediaSec * 1000));
      const frameIdx = shard.frames[li];

      // 3. Draw skeletons in Audit View only (Commentary View stays ultra-clean)
      if (viewMode === "audit") {
        const drawSkeleton = (flat, color, label, unc) => {
          if (!flat) return;
          ctx.save();
          ctx.strokeStyle = unc ? "#f59e0b" : color;
          ctx.fillStyle = unc ? "#f59e0b" : color;
          ctx.lineWidth = 2.2;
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
              ctx.beginPath();
              ctx.arc(kx, ky, 3, 0, Math.PI * 2);
              ctx.fill();
              if (ky < minY) {
                minY = ky;
                anchorX = kx;
              }
            }
          }
          if (anchorX >= 0) {
            ctx.font = "bold 14px ui-monospace, monospace";
            ctx.fillText(unc ? `${label} [UNC]` : label, Math.max(8, anchorX - 24), Math.max(20, minY - 14));
          }
          ctx.restore();
        };
        drawSkeleton(shard.tk[li], "#60a5fa", shard.top_player_id, shard.tu[li] === 1);
        drawSkeleton(shard.bk[li], "#4ade80", shard.bottom_player_id, shard.bu[li] === 1);
      }

      // 4. Three-state shuttle 12-frame trail
      ctx.save();
      const startI = Math.max(0, li - 12);
      let prevPt = null;
      for (let k = startI; k <= li; k++) {
        const [st, sx, sy] = shard.sh[k];
        if (sx >= 0 && sy >= 0 && st > 0) {
          if (prevPt && k - prevPt.k <= 2) {
            ctx.beginPath();
            ctx.strokeStyle = STATE_STYLE[st].color;
            ctx.lineWidth = st === 1 ? 3 : 2.2;
            ctx.setLineDash(st === 2 ? [6, 4] : []);
            ctx.moveTo(prevPt.x, prevPt.y);
            ctx.lineTo(sx, sy);
            ctx.stroke();
          }
          prevPt = { k, x: sx, y: sy };
        }
      }
      const [curSt, curX, curY, curConf] = shard.sh[li];
      if (curX >= 0 && curY >= 0) {
        ctx.setLineDash(curSt === 2 ? [4, 3] : []);
        ctx.strokeStyle = STATE_STYLE[curSt].color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(curX, curY, 8, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();

      // 5. Extract 3-second (90-frame) movement footprint trail for 2D radar
      const trailStart = Math.max(0, li - 90);
      const topTrail = [];
      const botTrail = [];
      for (let k = trailStart; k <= li; k += 3) {
        if (shard.ta[k]) topTrail.push([shard.ta[k][0] / 100, shard.ta[k][1] / 100]);
        if (shard.ba[k]) botTrail.push([shard.ba[k][0] / 100, shard.ba[k][1] / 100]);
      }

      setLiveState({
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
    [manifest, viewMode, ensureShardLoaded]
  );

  // Sync loop using native requestVideoFrameCallback (fallback to rAF)
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !manifest) return;
    let rafId = null;
    let rvfcId = null;
    let active = true;

    const handleTick = (mediaTime) => {
      if (!active) return;
      setCurrentSec(mediaTime);
      renderOverlayAtTime(mediaTime);

      // "Skip Dead-Ball & Replays" mode
      if (skipDeadBall && !video.paused && rallies.length > 0) {
        const inside = rallies.some((r) => mediaTime >= r.start_sec - 0.1 && mediaTime <= r.end_sec + 0.1);
        if (!inside) {
          const nextR = rallies.find((r) => r.start_sec > mediaTime + 0.05);
          if (nextR) {
            video.currentTime = nextR.start_sec;
          }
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
  }, [manifest, renderOverlayAtTime, skipDeadBall, rallies]);

  // Keyboard single-frame stepping (ArrowLeft / ArrowRight) & Space play/pause
  useEffect(() => {
    const onKey = (e) => {
      const video = videoRef.current;
      if (!video || e.target.tagName === "INPUT") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (video.paused) video.play();
        else video.pause();
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        video.pause();
        video.currentTime = Math.min(video.duration || 9999, video.currentTime + 1 / 30);
        renderOverlayAtTime(video.currentTime);
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        video.pause();
        video.currentTime = Math.max(0, video.currentTime - 1 / 30);
        renderOverlayAtTime(video.currentTime);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [renderOverlayAtTime]);

  const jumpToSec = useCallback(
    (sec) => {
      const video = videoRef.current;
      if (!video) return;
      video.currentTime = Math.max(0, sec);
      setCurrentSec(sec);
      renderOverlayAtTime(sec);
    },
    [renderOverlayAtTime]
  );

  const handleSpeed = (rate) => {
    setPlaybackRate(rate);
    if (videoRef.current) videoRef.current.playbackRate = rate;
  };

  const handleLocalVideoFile = (e) => {
    const f = e.target.files?.[0];
    if (f) setVideoSrc(URL.createObjectURL(f));
  };

  if (loadErr) {
    return (
      <div className="error-screen">
        <h2>BTI Tactical Viewer</h2>
        <p>{loadErr}</p>
      </div>
    );
  }

  const top3Probs = activeEvent?.inferred?.action_probs
    ? Object.entries(activeEvent.inferred.action_probs)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
    : [];

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <span className="brand-dot" />
          <h1>Pattern &gt; Badminton</h1>
          <span className="match-pill">{manifest?.match_id || "Loading..."}</span>
        </div>
        <div className="toolbar">
          <div className="segmented">
            <button
              className={viewMode === "commentary" ? "active" : ""}
              onClick={() => setViewMode("commentary")}
            >
              Commentary View
            </button>
            <button
              className={viewMode === "audit" ? "active" : ""}
              onClick={() => setViewMode("audit")}
            >
              Audit View
            </button>
          </div>
          <label className="toggle-pill">
            <input
              type="checkbox"
              checked={skipDeadBall}
              onChange={(e) => setSkipDeadBall(e.target.checked)}
            />
            Skip Dead-Ball &amp; Replays
          </label>
          <div className="segmented">
            {[0.25, 0.5, 1.0].map((r) => (
              <button key={r} className={playbackRate === r ? "active" : ""} onClick={() => handleSpeed(r)}>
                {r}x
              </button>
            ))}
          </div>
          <label className="file-btn">
            Load MP4
            <input type="file" accept="video/mp4,video/*" onChange={handleLocalVideoFile} hidden />
          </label>
        </div>
      </header>

      <main className="workspace">
        {/* LEFT COLUMN: Video + Transparent Canvas + Rally Timeline Scrubber */}
        <section className="stage-col">
          <div className="video-wrap">
            <video
              ref={videoRef}
              src={videoSrc}
              controls
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 1)}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onSeeked={(e) => renderOverlayAtTime(e.currentTarget.currentTime)}
            />
            <canvas ref={canvasRef} className="overlay-canvas" />
            <div className="hud-chip">
              <span>f={liveState.frameIdx ?? "-"}</span>
              <span style={{ color: STATE_STYLE[liveState.shuttleState].color }}>
                Shuttle: {STATE_STYLE[liveState.shuttleState].name} ({(liveState.shuttleConf * 100).toFixed(0)}%)
              </span>
              {activeRallyId && <span>Rally #{activeRallyId}</span>}
              <span>{isPlaying ? "LIVE SYNC" : "PAUSED (←/→ step)"}</span>
            </div>
          </div>

          {/* Rally Timeline Scrubber */}
          <div className="scrubber-card">
            <div className="scrubber-head">
              <span>
                Rally Timeline ({rallies.length} rallies | {events.length} strokes | {manifest?.tracks_total_mb ?? 0} MB sharded tracks)
              </span>
              <span className="mono">
                {formatTime(currentSec)} / {formatTime(duration)}
              </span>
            </div>
            <div
              className="scrubber-track"
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
                jumpToSec(frac * duration);
              }}
            >
              {rallies.map((r) => {
                const left = `${(r.start_sec / duration) * 100}%`;
                const width = `${Math.max(0.4, ((r.end_sec - r.start_sec) / duration) * 100)}%`;
                const cls =
                  r.rally_status !== "COMPLETE" || r.n_abstain > 0
                    ? "rally-block warn"
                    : r.n_review > 0
                    ? "rally-block review"
                    : "rally-block clean";
                return (
                  <div
                    key={r.rally_id}
                    className={`${cls} ${r.rally_id === activeRallyId ? "current" : ""}`}
                    style={{ left, width }}
                    title={`Rally #${r.rally_id} (${r.n_strokes} strokes, review=${r.n_review}, abstain=${r.n_abstain})`}
                  />
                );
              })}
              <div className="playhead" style={{ left: `${(currentSec / duration) * 100}%` }} />
            </div>
            <div className="rally-quickbar">
              {rallies.slice(0, 18).map((r) => (
                <button
                  key={r.rally_id}
                  className={`rally-btn ${r.rally_id === activeRallyId ? "active" : ""}`}
                  onClick={() => jumpToSec(r.start_sec)}
                >
                  R{r.rally_id}
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: 3-Panel Analyst Dashboard */}
        <aside className="side-col">
          {/* Panel 1: Current Stroke State & Action Probs */}
          <div className="panel">
            <div className="panel-head">
              <h3>Current Stroke</h3>
              {activeEvent && (
                <span className={`route-pill ${activeEvent.inferred.modality_route}`}>
                  {activeEvent.inferred.modality_route.toUpperCase()}
                </span>
              )}
            </div>
            {activeEvent ? (
              <div className="stroke-body">
                <div className="stroke-headline">
                  <div>
                    <span className="action-title">
                      {activeEvent.inferred.canonical_action === "UNKNOWN"
                        ? "ABSTAINED"
                        : activeEvent.inferred.canonical_action.replace("_", " / ").toUpperCase()}
                    </span>
                    <span className="sub-label">
                      {activeEvent.observed.hitter_player_id} · Stroke #{activeEvent.stroke_index} ·{" "}
                      {activeEvent.inferred.raw_18_class_top1}
                    </span>
                  </div>
                  <span className="conf-big">
                    {activeEvent.inferred.action_confidence != null
                      ? `${(activeEvent.inferred.action_confidence * 100).toFixed(0)}%`
                      : "N/A"}
                  </span>
                </div>

                <div className="meta-grid">
                  <span>Height: {activeEvent.observed.contact_height_rel}</span>
                  <span>Launch: {activeEvent.observed.shuttle_2d_launch_angle_deg}°</span>
                  <span>Dir: {activeEvent.analytics.shot_direction}</span>
                  <span>Zone: {activeEvent.observed.estimated_interception_zone}</span>
                  <span>Backhand: {String(activeEvent.inferred.execution.is_backhand)}</span>
                  <span>Aroundhead: {String(activeEvent.inferred.execution.is_aroundhead)}</span>
                </div>

                {top3Probs.length > 0 && (
                  <div className="probs-list">
                    {top3Probs.map(([cls, p]) => (
                      <div key={cls} className="prob-row">
                        <span className="prob-name">{cls}</span>
                        <div className="prob-bar-bg">
                          <div className="prob-bar-fill" style={{ width: `${(p * 100).toFixed(1)}%` }} />
                        </div>
                        <span className="prob-val">{(p * 100).toFixed(0)}%</span>
                      </div>
                    ))}
                  </div>
                )}

                {activeEvent.audit.rule_conflict_flags.length > 0 && (
                  <div className="conflict-banner">
                    AUDIT FLAGS: {activeEvent.audit.rule_conflict_flags.join(", ")}
                  </div>
                )}
              </div>
            ) : (
              <p className="muted">Play or select a rally to inspect live stroke semantics.</p>
            )}
          </div>

          {/* Panel 2: 2D Singles Court Radar (5.18m x 13.40m) */}
          <div className="panel">
            <div className="panel-head">
              <h3>2D Singles Radar (5.18m × 13.4m)</h3>
              <span className="mono muted">
                P1 {rallyDistance.P1.toFixed(1)}m | P2 {rallyDistance.P2.toFixed(1)}m
              </span>
            </div>
            <div className="dist-bar">
              <div
                className="dist-p1"
                style={{
                  width: `${(rallyDistance.P1 / Math.max(0.1, rallyDistance.P1 + rallyDistance.P2)) * 100}%`,
                }}
              />
            </div>
            <CourtRadar liveState={liveState} />
          </div>

          {/* Panel 3: Deterministic Commentary Feed + Clickable Audit Drawer */}
          <div className="panel feed-panel">
            <div className="panel-head">
              <h3>Live Commentary Feed</h3>
              <div className="segmented small">
                <button className={feedScope === "rally" ? "active" : ""} onClick={() => setFeedScope("rally")}>
                  Rally #{activeRallyId ?? "-"}
                </button>
                <button className={feedScope === "all" ? "active" : ""} onClick={() => setFeedScope("all")}>
                  All ({patterns.length})
                </button>
              </div>
            </div>
            <div className="feed-list">
              {visiblePatterns.map((p) => {
                const isLive = currentSec >= p.start_sec - 0.25 && currentSec <= p.end_sec + 1.2;
                const isSelected = selectedPattern?.pattern_id === p.pattern_id;
                return (
                  <div
                    key={p.pattern_id}
                    className={`pat-card ${p.severity} ${isLive ? "live" : ""} ${isSelected ? "selected" : ""}`}
                    onClick={() => {
                      setSelectedPattern(isSelected ? null : p);
                      jumpToSec(Math.max(0, p.start_sec - 0.4));
                    }}
                  >
                    <div className="pat-top">
                      <span className="pat-badge">{p.code}</span>
                      <span className="mono muted">
                        R{p.rally_id} · S{p.stroke_indices.join("-")} · {formatTime(p.start_sec)}
                      </span>
                    </div>
                    <div className="pat-title">{p.title}</div>
                    <div className="pat-desc">{p.commentary}</div>
                    {isSelected && (
                      <pre className="audit-drawer">{JSON.stringify(p.evidence, null, 2)}</pre>
                    )}
                  </div>
                );
              })}
              {visiblePatterns.length === 0 && (
                <p className="muted">No tactical patterns emitted for this rally yet.</p>
              )}
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}

function CourtRadar({ liveState }) {
  const W = 180;
  const H = 260;
  const pad = 16;
  const cw = W - pad * 2;
  const ch = H - pad * 2;
  const mapX = (xm) => pad + (Math.min(5.5, Math.max(-0.3, xm)) / 5.18) * cw;
  const mapY = (ym) => pad + (Math.min(13.8, Math.max(-0.4, ym)) / 13.4) * ch;

  const renderTrail = (pts, color) => {
    if (!pts || pts.length < 2) return null;
    const d = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${mapX(x).toFixed(1)},${mapY(y).toFixed(1)}`).join(" ");
    return <path d={d} fill="none" stroke={color} strokeWidth="2" strokeOpacity="0.45" strokeLinecap="round" />;
  };

  const renderPlayer = (anc, unc, pid, color) => {
    if (!anc) return null;
    const cx = mapX(anc[0]);
    const cy = mapY(anc[1]);
    return (
      <g>
        {unc && (
          <circle cx={cx} cy={cy} r={14} fill="none" stroke="#f59e0b" strokeWidth="1.8" strokeDasharray="3 3" />
        )}
        <circle cx={cx} cy={cy} r={7} fill={unc ? "#f59e0b" : color} stroke="#0f172a" strokeWidth="2" />
        <text x={cx + 10} y={cy + 4} fill="#e2e8f0" fontSize="10" fontFamily="ui-monospace, monospace">
          {pid}
        </text>
      </g>
    );
  };

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="radar-svg">
      <rect x={pad} y={pad} width={cw} height={ch} fill="#064e3b" stroke="#cbd5e1" strokeWidth="1.5" rx="2" />
      {/* Net & service lines */}
      <line x1={pad} y1={mapY(6.7)} x2={pad + cw} y2={mapY(6.7)} stroke="#f8fafc" strokeWidth="2" strokeDasharray="4 2" />
      <line x1={pad} y1={mapY(4.72)} x2={pad + cw} y2={mapY(4.72)} stroke="#94a3b8" strokeWidth="1" />
      <line x1={pad} y1={mapY(8.68)} x2={pad + cw} y2={mapY(8.68)} stroke="#94a3b8" strokeWidth="1" />
      <line x1={mapX(2.59)} y1={pad} x2={mapX(2.59)} y2={mapY(4.72)} stroke="#94a3b8" strokeWidth="1" />
      <line x1={mapX(2.59)} y1={mapY(8.68)} x2={mapX(2.59)} y2={pad + ch} stroke="#94a3b8" strokeWidth="1" />
      {renderTrail(liveState.topTrail, "#60a5fa")}
      {renderTrail(liveState.botTrail, "#4ade80")}
      {renderPlayer(liveState.topAnchor, liveState.topUnc, liveState.topPid, "#60a5fa")}
      {renderPlayer(liveState.botAnchor, liveState.botUnc, liveState.botPid, "#4ade80")}
    </svg>
  );
}
