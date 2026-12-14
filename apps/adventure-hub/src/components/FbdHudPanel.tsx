import React from "react";
import {
  FORCE_STYLE_META,
  clamp,
  type EnergySnapshot,
  type ForceEntry
} from "@adventure-lab/physics";

export interface FbdHudPanelProps {
  forces: readonly ForceEntry[];
  energy: Readonly<EnergySnapshot>;
  massKg: number;
  selectedForceId: string | null;
  onSelectForce: (forceId: string | null) => void;
  frozen: boolean;
  onToggleFreeze: () => void;
  replayCount: number;
  replayDuration: number;
  replayNormalized: number;
  simTime: number;
  onScrubReplay: (normalizedU: number) => void;
  vectorsVisible: boolean;
  onToggleVectors: () => void;
  liveMetrics?: readonly { label: string; value: string }[];
}

function splitSymbol(symbol: string): { base: string; sub: string } {
  const parts = symbol.split("_");
  return {
    base: parts[0] ?? symbol,
    sub: parts[1] ?? ""
  };
}

function formatJoules(j: number): string {
  const abs = Math.abs(j);
  if (abs >= 10000) return `${(j / 1000).toFixed(1)} kJ`;
  if (abs >= 1000) return `${(j / 1000).toFixed(2)} kJ`;
  return `${j.toFixed(0)} J`;
}

export const FbdHudPanel: React.FC<FbdHudPanelProps> = ({
  forces,
  energy,
  massKg,
  selectedForceId,
  onSelectForce,
  frozen,
  onToggleFreeze,
  replayCount,
  replayDuration,
  replayNormalized,
  simTime,
  onScrubReplay,
  vectorsVisible,
  onToggleVectors,
  liveMetrics = []
}) => {
  // Compute 2D SVG projection vectors for FBD diagram
  const svgSize = 188;
  const cx = svgSize / 2;
  const cy = svgSize / 2;
  const maxRadius = 66;
  const refWeight = Math.max(1, massKg * 9.81);

  const projectedVectors = forces
    .filter((f) => f.magnitudeN > 0.5)
    .map((entry) => {
      // Side-profile 2D projection: forward (-z) points right (+x on SVG), +y points up (-y on SVG)
      const horiz = -entry.fz + entry.fx * 0.45;
      const vert = entry.fy;
      const planarMag = Math.hypot(horiz, vert);
      const nx = planarMag > 1e-6 ? horiz / planarMag : 0;
      const ny = planarMag > 1e-6 ? vert / planarMag : 0;
      const len = clamp(
        22 + 34 * Math.sqrt(entry.magnitudeN / refWeight),
        20,
        maxRadius
      );
      const x2 = cx + nx * len;
      const y2 = cy - ny * len;

      // Label placement nudged slightly past the tip
      const lx = clamp(cx + nx * (len + 14), 16, svgSize - 16);
      const ly = clamp(cy - ny * (len + 14), 14, svgSize - 10);

      const meta = FORCE_STYLE_META[entry.kind];
      return {
        entry,
        meta,
        x2,
        y2,
        lx,
        ly
      };
    });

  // Mechanical Energy stacked bar math
  const kineticJ = Math.max(0, energy.kineticTransJ + energy.kineticRotJ);
  const potentialJ = Math.max(0, energy.potentialGravJ);
  const nonConsLossJ = Math.abs(energy.workFrictionJ) + Math.abs(energy.workDragJ);
  const barTotal = Math.max(1, kineticJ + potentialJ + nonConsLossJ);

  const kPct = (kineticJ / barTotal) * 100;
  const uPct = (potentialJ / barTotal) * 100;
  const wPct = (nonConsLossJ / barTotal) * 100;

  const canScrub = replayCount > 1 && replayDuration > 0.01;
  const scrubbedTime = canScrub ? replayNormalized * replayDuration : simTime;

  const stepScrub = (deltaFrames: number) => {
    if (!canScrub) return;
    const stepU = deltaFrames / Math.max(1, replayCount - 1);
    onScrubReplay(clamp(replayNormalized + stepU, 0, 1));
  };

  return (
    <aside className="hud-panel fbd-panel" aria-label="Free-Body Diagram and Telemetry">
      <div className="panel-header">
        <div>
          <span className="panel-eyebrow">LIVE STEM TELEMETRY</span>
          <h2 className="panel-title">Free-Body Diagram</h2>
        </div>
        <button
          type="button"
          className={`mini-chip-btn ${vectorsVisible ? "active" : ""}`}
          onClick={onToggleVectors}
          title="Toggle 3D Force Vectors (Shortcut: V)"
        >
          {vectorsVisible ? "3D ON [V]" : "3D OFF [V]"}
        </button>
      </div>

      {/* 2D SVG Free-Body Diagram */}
      <div className="fbd-svg-card">
        <svg
          viewBox={`0 0 ${svgSize} ${svgSize}`}
          className="fbd-svg"
          role="img"
          aria-label="2D Free-Body Diagram"
        >
          <defs>
            {(Object.keys(FORCE_STYLE_META) as Array<keyof typeof FORCE_STYLE_META>).map(
              (kind) => (
                <marker
                  key={kind}
                  id={`arrow-${kind}`}
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto-start-reverse"
                >
                  <path
                    d="M 0 1 L 10 5 L 0 9 z"
                    fill={FORCE_STYLE_META[kind].color}
                  />
                </marker>
              )
            )}
          </defs>

          {/* Subtle coordinate crosshairs */}
          <line
            x1={14}
            y1={cy}
            x2={svgSize - 14}
            y2={cy}
            stroke="rgba(148,163,184,0.22)"
            strokeDasharray="3 3"
          />
          <line
            x1={cx}
            y1={14}
            x2={cx}
            y2={svgSize - 14}
            stroke="rgba(148,163,184,0.22)"
            strokeDasharray="3 3"
          />
          <circle
            cx={cx}
            cy={cy}
            r={44}
            fill="none"
            stroke="rgba(148,163,184,0.12)"
          />

          <text
            x={svgSize - 14}
            y={cy - 5}
            textAnchor="end"
            fill="rgba(148,163,184,0.55)"
            fontSize="9"
            fontWeight="600"
          >
            +fwd
          </text>
          <text
            x={cx + 5}
            y={18}
            fill="rgba(148,163,184,0.55)"
            fontSize="9"
            fontWeight="600"
          >
            +y
          </text>

          {/* Projected Force Arrows */}
          {projectedVectors.map(({ entry, meta, x2, y2, lx, ly }) => {
            const isSelected = selectedForceId === entry.id;
            const sym = splitSymbol(meta.symbol);
            return (
              <g
                key={entry.id}
                className="fbd-svg-vector"
                onClick={() =>
                  onSelectForce(isSelected ? null : entry.id)
                }
                style={{ cursor: "pointer" }}
              >
                {isSelected && (
                  <line
                    x1={cx}
                    y1={cy}
                    x2={x2}
                    y2={y2}
                    stroke={meta.color}
                    strokeWidth={7}
                    strokeOpacity={0.28}
                    strokeLinecap="round"
                  />
                )}
                <line
                  x1={cx}
                  y1={cy}
                  x2={x2}
                  y2={y2}
                  stroke={meta.color}
                  strokeWidth={isSelected ? 3.5 : 2.6}
                  strokeDasharray={meta.dashed ? "5 3" : undefined}
                  strokeLinecap="round"
                  markerEnd={`url(#arrow-${entry.kind})`}
                />
                <text
                  x={lx}
                  y={ly + 3}
                  textAnchor="middle"
                  fill={meta.color}
                  fontSize={isSelected ? "12" : "10.5"}
                  fontWeight="800"
                  className="fbd-svg-label"
                >
                  {sym.base}
                  {sym.sub && (
                    <tspan baselineShift="sub" fontSize="8">
                      {sym.sub}
                    </tspan>
                  )}
                </text>
              </g>
            );
          })}

          {/* Center-of-mass rider dot */}
          <circle
            cx={cx}
            cy={cy}
            r={6.5}
            fill="#f8fafc"
            stroke="#0ea5e9"
            strokeWidth={2.5}
          />
        </svg>

        {/* Compact kinematic readout beside/under SVG */}
        <div className="fbd-mini-stats">
          <div className="mini-stat">
            <span className="mini-stat-label">Speed</span>
            <span className="mini-stat-val">{energy.speedMs.toFixed(2)} m/s</span>
          </div>
          <div className="mini-stat">
            <span className="mini-stat-label">Height</span>
            <span className="mini-stat-val">{energy.heightM.toFixed(2)} m</span>
          </div>
          <div className="mini-stat">
            <span className="mini-stat-label">Mass</span>
            <span className="mini-stat-val">{massKg.toFixed(0)} kg</span>
          </div>
        </div>
      </div>

      {/* Sport-specific live metrics pills */}
      {liveMetrics.length > 0 && (
        <div className="live-metrics-grid">
          {liveMetrics.map((m) => (
            <div key={m.label} className="live-metric-pill">
              <span className="live-metric-label">{m.label}</span>
              <span className="live-metric-value">{m.value}</span>
            </div>
          ))}
        </div>
      )}

      {/* Clickable Force Vector List */}
      <div className="section-block">
        <div className="section-title-row">
          <span className="section-label">Active Forces (Click to Inspect)</span>
          <span className="section-count">{forces.length} active</span>
        </div>

        <div className="force-list">
          {forces.length === 0 ? (
            <div className="empty-hint">No active forces in this frame.</div>
          ) : (
            forces.map((entry) => {
              const meta = FORCE_STYLE_META[entry.kind];
              const isSelected = selectedForceId === entry.id;
              const sym = splitSymbol(meta.symbol);
              return (
                <button
                  key={entry.id}
                  type="button"
                  className={`force-row ${isSelected ? "selected" : ""}`}
                  onClick={() =>
                    onSelectForce(isSelected ? null : entry.id)
                  }
                >
                  <div className="force-row-main">
                    <span
                      className="force-swatch"
                      style={{ backgroundColor: meta.color }}
                    />
                    <span className="force-symbol" style={{ color: meta.color }}>
                      {sym.base}
                      {sym.sub && <sub>{sym.sub}</sub>}
                    </span>
                    <span className="force-name">{entry.label}</span>
                    <span className="force-mag">
                      {entry.magnitudeN.toFixed(1)} N
                    </span>
                    <span className="force-g">{entry.gForce.toFixed(2)} G</span>
                  </div>

                  {isSelected && (
                    <div className="force-formula-drawer">
                      {entry.formula && (
                        <div className="formula-line">
                          <span className="formula-tag">Law</span>
                          <code>{entry.formula}</code>
                        </div>
                      )}
                      {entry.substituted && (
                        <div className="formula-line">
                          <span className="formula-tag">Live</span>
                          <code className="formula-sub">{entry.substituted}</code>
                        </div>
                      )}
                      <p className="force-desc">{meta.description}</p>
                    </div>
                  )}
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Live Mechanical Energy Bar */}
      <div className="section-block">
        <div className="section-title-row">
          <span className="section-label">Mechanical Energy</span>
          <span className="energy-total-badge">
            E<sub>mech</sub> = {formatJoules(energy.mechanicalTotalJ)}
          </span>
        </div>

        <div className="energy-bar-track" aria-label="Mechanical energy breakdown">
          <div
            className="energy-seg energy-k"
            style={{ width: `${clamp(kPct, 0, 100)}%` }}
            title={`Kinetic Energy: ${formatJoules(kineticJ)}`}
          />
          <div
            className="energy-seg energy-u"
            style={{ width: `${clamp(uPct, 0, 100)}%` }}
            title={`Gravitational Potential: ${formatJoules(potentialJ)}`}
          />
          <div
            className="energy-seg energy-w"
            style={{ width: `${clamp(wPct, 0, 100)}%` }}
            title={`Friction / Drag Loss: ${formatJoules(nonConsLossJ)}`}
          />
        </div>

        <div className="energy-legend">
          <div className="energy-item">
            <span className="legend-dot dot-k" />
            <span>K</span>
            <strong>{formatJoules(kineticJ)}</strong>
          </div>
          <div className="energy-item">
            <span className="legend-dot dot-u" />
            <span>
              U<sub>g</sub>
            </span>
            <strong>{formatJoules(potentialJ)}</strong>
          </div>
          <div className="energy-item">
            <span className="legend-dot dot-w" />
            <span>
              |W<sub>nc</sub>|
            </span>
            <strong>{formatJoules(nonConsLossJ)}</strong>
          </div>
        </div>
      </div>

      {/* Freeze-Frame & Replay Scrubber */}
      <div className="section-block replay-block">
        <div className="section-title-row">
          <span className="section-label">Freeze-Frame &amp; 30 Hz Replay</span>
          <span className="replay-clock">
            {scrubbedTime.toFixed(2)}s / {replayDuration.toFixed(2)}s
          </span>
        </div>

        <div className="replay-controls-row">
          <button
            type="button"
            className={`freeze-btn ${frozen ? "is-frozen" : ""}`}
            onClick={onToggleFreeze}
            title="Freeze-Frame Pause (Shortcut: T)"
          >
            {frozen ? "▶ Resume [T]" : "⏸ Freeze [T]"}
          </button>
          <button
            type="button"
            className="step-btn"
            disabled={!canScrub}
            onClick={() => stepScrub(-1)}
            title="Step Back 1 Replay Frame"
          >
            ◀
          </button>
          <button
            type="button"
            className="step-btn"
            disabled={!canScrub}
            onClick={() => stepScrub(1)}
            title="Step Forward 1 Replay Frame"
          >
            ▶
          </button>
        </div>

        <input
          type="range"
          className="replay-slider"
          min={0}
          max={1}
          step={0.002}
          disabled={!canScrub}
          value={canScrub ? replayNormalized : 0}
          onChange={(e) => onScrubReplay(parseFloat(e.target.value))}
          aria-label="Replay timeline scrubber"
        />

        <p className="orbit-tip">
          {frozen
            ? "Paused! Drag the 3D scene to orbit around frozen force vectors."
            : canScrub
              ? "Drag scrubber to inspect any instant mid-air or mid-carve."
              : "Hit SEND IT to record a 30 Hz physics replay timeline."}
        </p>
      </div>
    </aside>
  );
};

export default FbdHudPanel;
