import React, { useEffect, useState } from "react";
import {
  PLANET_PRESETS,
  computeOllieHeight,
  solvePlanetOllie,
  type ChallengeEvaluation,
  type ChallengeId,
  type ChallengeSpec,
  type PlanetId
} from "@adventure-lab/physics";

export interface LabRunOutcome {
  challengeId: ChallengeId;
  evaluation: ChallengeEvaluation;
  headline: string;
  detail: string;
  metricLabel: string;
  metricValue: string;
}

export interface SolveThenSendPanelProps {
  challenge: ChallengeSpec;
  userValue: number;
  onChangeValue: (value: number) => void;
  planetId: PlanetId;
  onChangePlanet: (planetId: PlanetId) => void;
  status: "ready" | "running" | "finished";
  outcome: LabRunOutcome | null;
  onSendIt: () => void;
  onReset: () => void;
  onNextChallenge: () => void;
}

const SPORT_META = {
  skate: { icon: "🛹", label: "SKATE", className: "sport-skate" },
  snow: { icon: "🏔️", label: "SNOW", className: "sport-snow" },
  surf: { icon: "🌊", label: "SURF", className: "sport-surf" }
} as const;

const OLLIE_PLANETS: readonly PlanetId[] = ["moon", "mars", "earth", "jupiter"];

function getGivenChips(
  challenge: ChallengeSpec,
  planetId: PlanetId
): { label: string; value: string }[] {
  const p = challenge.params;
  const planet = PLANET_PRESETS[planetId];
  switch (challenge.id) {
    case "skate-10-stair-gap":
      return [
        { label: "Drop Δy", value: `${p.dropM.toFixed(2)} m` },
        { label: "Gap Δz", value: `${p.gapM.toFixed(2)} m` },
        { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` },
        { label: "Bonus Ollie", value: `0.45 m → ${p.bonusOllieSpeedMs.toFixed(2)} m/s` }
      ];
    case "skate-planet-ollie":
      return [
        { label: "Mass m", value: `${p.massKg.toFixed(0)} kg` },
        { label: "Rail Height h", value: `${p.targetHeightM.toFixed(2)} m` },
        { label: "Planet g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
    case "snow-park-sweet-spot":
      return [
        { label: "Kicker Angle α", value: `${p.angleDeg.toFixed(0)}°` },
        { label: "Tabletop R", value: `${p.targetRangeM.toFixed(1)} m` },
        { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
    case "snow-energy-drop":
      return [
        { label: "Ramp Slope θ", value: `${p.slopeDeg.toFixed(0)}°` },
        { label: "Target Speed v", value: `${p.targetSpeedMs.toFixed(1)} m/s` },
        { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
    case "surf-hollow-barrel":
      return [
        { label: "Reef Slope tan β", value: `${p.beachSlope.toFixed(2)}` },
        { label: "Swell H₀", value: `${p.swellHeightM.toFixed(1)} m` },
        { label: "Target ξ", value: `${p.targetXi.toFixed(2)} (Plunging)` }
      ];
    case "surf-buoyancy-catch":
      return [
        { label: "Surfer Mass m", value: `${p.massKg.toFixed(0)} kg` },
        { label: "Seawater ρ", value: `${p.seawaterDensityKgM3.toFixed(0)} kg/m³` },
        { label: "Support Target", value: `${(p.targetSupportRatio * 100).toFixed(0)}% F_g` }
      ];
  }
}

export const SolveThenSendPanel: React.FC<SolveThenSendPanelProps> = ({
  challenge,
  userValue,
  onChangeValue,
  planetId,
  onChangePlanet,
  status,
  outcome,
  onSendIt,
  onReset,
  onNextChallenge
}) => {
  const [showFormula, setShowFormula] = useState(true);
  const [hintLevel, setHintLevel] = useState(0);
  const [showSolution, setShowSolution] = useState(false);

  // Reset progressive hint & solution reveal when switching challenges
  useEffect(() => {
    setHintLevel(0);
    setShowSolution(false);
  }, [challenge.id]);

  const sportMeta = SPORT_META[challenge.sport];
  const givenChips = getGivenChips(challenge, planetId);

  const isPlanetOllie = challenge.id === "skate-planet-ollie";
  const planetOllieInfo = isPlanetOllie
    ? solvePlanetOllie(
        planetId,
        challenge.params.massKg ?? 60,
        challenge.params.targetHeightM ?? 0.54
      )
    : null;

  const currentPlanetHeightM =
    isPlanetOllie && planetOllieInfo
      ? computeOllieHeight(
          userValue / planetOllieInfo.massKg,
          planetOllieInfo.gravityMs2
        )
      : null;

  const exactForDisplay =
    isPlanetOllie && planetOllieInfo
      ? planetOllieInfo.requiredImpulseNs
      : challenge.exactAnswer;

  const handleNumberInput = (raw: string) => {
    const parsed = parseFloat(raw);
    if (Number.isFinite(parsed)) {
      onChangeValue(parsed);
    }
  };

  const renderStars = (count: number) => {
    return Array.from({ length: 3 }, (_, idx) => (
      <span
        key={idx}
        className={`star-icon ${idx < count ? "filled" : "empty"}`}
      >
        ★
      </span>
    ));
  };

  return (
    <aside className="hud-panel mission-panel" aria-label="Solve-Then-Send Challenge">
      {/* Header badges */}
      <div className="mission-badges">
        <span className={`sport-badge ${sportMeta.className}`}>
          {sportMeta.icon} {sportMeta.label}
        </span>
        <span className="tier-pill">{challenge.tier}</span>
      </div>

      <h2 className="mission-title">{challenge.title}</h2>
      <p className="mission-prompt">{challenge.prompt}</p>

      {/* Given parameters */}
      <div className="given-grid">
        {givenChips.map((chip) => (
          <div key={chip.label} className="given-chip">
            <span className="given-label">{chip.label}</span>
            <strong className="given-val">{chip.value}</strong>
          </div>
        ))}
      </div>

      {/* Special Planet Gravity Selector for skate-planet-ollie */}
      {isPlanetOllie && planetOllieInfo && (
        <div className="planet-card">
          <div className="planet-card-header">
            <span className="section-label">Planet Gravity Lab</span>
            <span className="planet-height-preview">
              Predicted peak:{" "}
              <strong>{currentPlanetHeightM?.toFixed(2)} m</strong>
            </span>
          </div>
          <div className="planet-pill-row">
            {OLLIE_PLANETS.map((pid) => {
              const preset = PLANET_PRESETS[pid];
              const active = pid === planetId;
              return (
                <button
                  key={pid}
                  type="button"
                  className={`planet-pill ${active ? "active" : ""}`}
                  onClick={() => onChangePlanet(pid)}
                >
                  <span>{preset.emoji}</span>
                  <span>{preset.label}</span>
                  <small>{preset.gravityMs2} m/s²</small>
                </button>
              );
            })}
          </div>
          <p className="planet-note">
            On <strong>{PLANET_PRESETS[planetId].label}</strong>, clearing the
            0.54 m rail takes{" "}
            <strong>{planetOllieInfo.requiredImpulseNs.toFixed(1)} N·s</strong>{" "}
            — while Earth&apos;s 195.3 N·s pop launches{" "}
            <strong>
              {planetOllieInfo.earthImpulseHeightOnPlanetM.toFixed(2)} m
            </strong>{" "}
            high!
          </p>
        </div>
      )}

      {/* Formula + Progressive Hints toolbar */}
      <div className="helper-row">
        <button
          type="button"
          className={`helper-toggle ${showFormula ? "active" : ""}`}
          onClick={() => setShowFormula((v) => !v)}
        >
          {showFormula ? "📐 Hide Formula" : "📐 Show Formula"}
        </button>
        <button
          type="button"
          className="helper-toggle hint-btn"
          onClick={() =>
            setHintLevel((lvl) =>
              lvl < challenge.hints.length ? lvl + 1 : 0
            )
          }
        >
          💡{" "}
          {hintLevel === 0
            ? "Need a Hint?"
            : hintLevel < challenge.hints.length
              ? `Next Hint (${hintLevel}/${challenge.hints.length})`
              : "Hide Hints"}
        </button>
      </div>

      {showFormula && (
        <div className="formula-box">
          <code>{challenge.formulaDisplay}</code>
        </div>
      )}

      {hintLevel > 0 && (
        <div className="hints-box">
          {challenge.hints.slice(0, hintLevel).map((hint, idx) => (
            <div key={idx} className="hint-item">
              <span className="hint-badge">{idx + 1}</span>
              <span>{hint}</span>
            </div>
          ))}
        </div>
      )}

      {/* Answer Numeric Input + Synced Slider */}
      <div className="answer-box">
        <div className="answer-header">
          <label htmlFor="challenge-answer-input" className="answer-label">
            {challenge.variableLabel}
          </label>
          <div className="answer-input-wrap">
            <input
              id="challenge-answer-input"
              type="number"
              className="answer-number"
              min={challenge.min}
              max={challenge.max}
              step={challenge.step}
              value={Number.isFinite(userValue) ? userValue : ""}
              onChange={(e) => handleNumberInput(e.target.value)}
            />
            <span className="answer-unit">{challenge.unit}</span>
          </div>
        </div>

        <input
          type="range"
          className="answer-slider"
          min={challenge.min}
          max={challenge.max}
          step={challenge.step}
          value={Math.min(challenge.max, Math.max(challenge.min, userValue))}
          onChange={(e) => onChangeValue(parseFloat(e.target.value))}
          aria-label={challenge.variableLabel}
        />

        <div className="slider-bounds">
          <span>
            {challenge.min} {challenge.unit}
          </span>
          <span>
            {challenge.max} {challenge.unit}
          </span>
        </div>
      </div>

      {/* Primary Action Buttons */}
      <div className="action-row">
        <button
          type="button"
          className="send-it-btn"
          onClick={onSendIt}
        >
          {status === "running" ? "🚀 RE-SEND IT!" : "🚀 SEND IT!"}
        </button>
        <button
          type="button"
          className="secondary-btn"
          onClick={onReset}
          title="Reset simulation (Shortcut: R)"
        >
          ↺ Reset
        </button>
      </div>

      {/* Show Solution Toggle */}
      <div className="solution-row">
        <button
          type="button"
          className={`solution-toggle ${showSolution ? "open" : ""}`}
          onClick={() => setShowSolution((v) => !v)}
        >
          🎯 {showSolution ? "Hide Solution" : "Show Solution"}
        </button>

        {showSolution && (
          <div className="solution-card">
            <span>
              Exact {isPlanetOllie ? `(${PLANET_PRESETS[planetId].label})` : ""}:{" "}
              <strong>
                {exactForDisplay.toFixed(2)} {challenge.unit}
              </strong>
            </span>
            <button
              type="button"
              className="apply-exact-btn"
              onClick={() =>
                onChangeValue(Number(exactForDisplay.toFixed(2)))
              }
            >
              Load Exact
            </button>
          </div>
        )}
      </div>

      {/* Live Result Banner */}
      {outcome && outcome.challengeId === challenge.id && (
        <div
          className={`result-banner ${
            outcome.evaluation.passed ? "passed" : "missed"
          }`}
        >
          <div className="result-top">
            <span className="result-status">
              {outcome.evaluation.passed ? "MISSION CLEARED" : "TRY AGAIN"}
            </span>
            <div className="result-stars" aria-label={`${outcome.evaluation.stars} out of 3 stars`}>
              {renderStars(outcome.evaluation.stars)}
            </div>
          </div>

          <div className="result-headline">{outcome.headline}</div>
          <p className="result-detail">{outcome.detail}</p>

          <div className="result-footer">
            <span className="result-error">
              Error: <strong>{outcome.evaluation.errorPct.toFixed(1)}%</strong>{" "}
              ({outcome.metricLabel}: {outcome.metricValue})
            </span>
            <button
              type="button"
              className="next-challenge-btn"
              onClick={onNextChallenge}
            >
              Next Challenge →
            </button>
          </div>
        </div>
      )}
    </aside>
  );
};

export default SolveThenSendPanel;
