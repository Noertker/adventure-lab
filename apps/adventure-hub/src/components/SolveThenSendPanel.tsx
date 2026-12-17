import React, { useEffect, useState } from "react";
import {
  LEARNING_TIERS,
  PLANET_PRESETS,
  computeOllieHeight,
  getLearningTierMeta,
  solvePlanetOllie,
  type ChallengeEvaluation,
  type ChallengeId,
  type ChallengeSpec,
  type LearningTier,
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
  learningTier: LearningTier;
  onChangeTier: (tier: LearningTier) => void;
  userValue: number;
  onChangeValue: (value: number) => void;
  planetId: PlanetId;
  onChangePlanet: (planetId: PlanetId) => void;
  status: "ready" | "running" | "finished";
  outcome: LabRunOutcome | null;
  streakCount: number;
  missCount: number;
  fullGameUrl: string;
  fullGameName: string;
  onSendIt: () => void;
  onReset: () => void;
  onNextChallenge: () => void;
}

const SPORT_META = {
  skate: { icon: "🛹", label: "SKATE", className: "sport-skate" },
  snow: { icon: "🏔️", label: "SNOW", className: "sport-snow" },
  surf: { icon: "🌊", label: "SURF", className: "sport-surf" },
  bike: { icon: "🚵", label: "BIKE", className: "sport-bike" }
} as const;

const TIER_SHORT_LABELS: Readonly<Record<LearningTier, string>> = {
  elementary: "Elementary",
  middle: "Middle",
  high: "High School",
  college: "College"
};

const TIER_ORDER: readonly LearningTier[] = [
  "elementary",
  "middle",
  "high",
  "college"
];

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
        {
          label: "Bonus Ollie",
          value: `0.45 m → ${p.bonusOllieSpeedMs.toFixed(2)} m/s`
        }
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
        {
          label: "Seawater ρ",
          value: `${p.seawaterDensityKgM3.toFixed(0)} kg/m³`
        },
        {
          label: "Support Target",
          value: `${(p.targetSupportRatio * 100).toFixed(0)}% F_g`
        }
      ];
    case "bike-canyon-drop":
      return [
        { label: "Drop Δy", value: `${p.dropM.toFixed(1)} m` },
        { label: "Canyon Gap Δz", value: `${p.gapM.toFixed(1)} m` },
        { label: "Catch Slope", value: `${p.catchSlopeDeg.toFixed(0)}°` },
        { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
  }
}

export const SolveThenSendPanel: React.FC<SolveThenSendPanelProps> = ({
  challenge,
  learningTier,
  onChangeTier,
  userValue,
  onChangeValue,
  planetId,
  onChangePlanet,
  status,
  outcome,
  streakCount,
  missCount,
  fullGameUrl,
  fullGameName,
  onSendIt,
  onReset,
  onNextChallenge
}) => {
  const [step1Open, setStep1Open] = useState(true);
  const [step2Open, setStep2Open] = useState(true);
  const [selectedChoiceIdx, setSelectedChoiceIdx] = useState<number | null>(
    null
  );
  const [showWorkedSolution, setShowWorkedSolution] = useState(false);

  // Immediately expand Step 1 and reset interactive check state on challenge or tier switch
  useEffect(() => {
    setStep1Open(true);
    setStep2Open(true);
    setSelectedChoiceIdx(null);
    setShowWorkedSolution(false);
  }, [challenge.id, learningTier]);

  const sportMeta = SPORT_META[challenge.sport];
  const tierMeta = getLearningTierMeta(learningTier);
  const guided = challenge.guidedByTier[learningTier];
  const step1 = guided.steps[0];
  const step2 = guided.steps[1];
  const step3 = guided.steps[2];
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

  const baseTolerance =
    isPlanetOllie && planetOllieInfo && planetId !== "earth"
      ? Math.max(4.0, planetOllieInfo.requiredImpulseNs * 0.04)
      : challenge.tolerance;
  const effectiveTolerance = baseTolerance * guided.toleranceMult;

  // Guided Compass for Elementary & Middle tiers (encouraging directional nudge without spoiling exact value)
  const showCompass =
    learningTier === "elementary" || learningTier === "middle";
  const diffFromTarget = userValue - exactForDisplay;
  const absDiff = Math.abs(diffFromTarget);
  let compassLabel = "";
  let compassTone: "target" | "close" | "guide" = "guide";
  if (showCompass) {
    if (absDiff <= effectiveTolerance) {
      compassLabel = "🎯 Right in the target zone!";
      compassTone = "target";
    } else if (absDiff <= effectiveTolerance * 2.15) {
      compassLabel =
        diffFromTarget < 0
          ? "🔥 Getting very close! Nudge a little higher"
          : "🔥 Getting very close! Nudge a little lower";
      compassTone = "close";
    } else if (diffFromTarget < 0) {
      compassLabel = "🧭 Try a bit higher";
      compassTone = "guide";
    } else {
      compassLabel = "🧭 Try a bit lower";
      compassTone = "guide";
    }
  }

  const chosenAnswer =
    selectedChoiceIdx !== null && step1?.checkChoices
      ? step1.checkChoices[selectedChoiceIdx] ?? null
      : null;
  const step1Answered = chosenAnswer !== null;
  const step1Correct = chosenAnswer?.isCorrect ?? false;

  const tierIndex = TIER_ORDER.indexOf(learningTier);
  const nextTier: LearningTier | null =
    tierIndex >= 0 && tierIndex < TIER_ORDER.length - 1
      ? TIER_ORDER[tierIndex + 1]
      : null;
  const prevTier: LearningTier | null =
    tierIndex > 0 ? TIER_ORDER[tierIndex - 1] : null;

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

  const currentOutcome =
    outcome && outcome.challengeId === challenge.id ? outcome : null;
  const outcomeCoachMessage = currentOutcome
    ? currentOutcome.evaluation.passed
      ? guided.successCoach
      : currentOutcome.evaluation.direction === "too_low"
        ? guided.tooLowCoach
        : guided.tooHighCoach
    : null;

  return (
    <aside
      className="hud-panel mission-panel"
      aria-label="4-Tier Guided Physics Coach"
    >
      {/* Header Badges + Streak */}
      <div className="mission-badges">
        <span className={`sport-badge ${sportMeta.className}`}>
          {sportMeta.icon} {sportMeta.label}
        </span>
        <div className="mission-badge-right">
          {streakCount > 0 && (
            <span className="streak-pill" title="Consecutive missions cleared">
              🔥 {streakCount}
            </span>
          )}
          <span className="tier-pill">{tierMeta.gradeBand}</span>
        </div>
      </div>

      {/* 4-Tier Live Pill Switcher */}
      <div
        className="tier-switcher"
        role="group"
        aria-label="Choose Guided Math Level"
      >
        {LEARNING_TIERS.map((t) => {
          const active = t.id === learningTier;
          return (
            <button
              key={t.id}
              type="button"
              className={`tier-switch-btn ${active ? "active" : ""}`}
              onClick={() => onChangeTier(t.id)}
              title={`${t.label} (${t.gradeBand}): ${t.shortDesc}`}
            >
              <span className="tier-switch-emoji" aria-hidden="true">
                {t.emoji}
              </span>
              <span className="tier-switch-label">
                {TIER_SHORT_LABELS[t.id]}
              </span>
            </button>
          );
        })}
      </div>

      <h2 className="mission-title">{challenge.title}</h2>

      {/* 15-Second Physics Hook Card */}
      <div className="concept-hook-card">
        <div className="concept-hook-header">
          <span className="concept-hook-badge">⚡ 15-SECOND PHYSICS HOOK</span>
          <span className="concept-hook-tier">
            {tierMeta.emoji} {tierMeta.label}
          </span>
        </div>
        <p className="concept-hook-text">{guided.conceptHook}</p>
      </div>

      <p className="mission-prompt">{guided.prompt}</p>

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

      {/* ====================================================================
          3-Step Guided Solver Stepper
         ==================================================================== */}
      <div className="guided-stepper">
        {/* STEP 1: Concept Quick-Check (Expanded Immediately by Default!) */}
        {step1 && (
          <div
            className={`guided-step-card ${step1Open ? "open" : ""} ${
              step1Correct ? "completed" : ""
            }`}
          >
            <button
              type="button"
              className="guided-step-header"
              onClick={() => setStep1Open((v) => !v)}
              aria-expanded={step1Open}
            >
              <span className="step-num-badge">
                {step1Correct ? "✓" : "1"}
              </span>
              <span className="step-title-text">{step1.title}</span>
              <span
                className={`step-status-pill ${
                  step1Correct
                    ? "done"
                    : step1Answered
                      ? "nudged"
                      : "start"
                }`}
              >
                {step1Correct
                  ? "Checked!"
                  : step1Answered
                    ? "Try Again"
                    : "Start Here"}
              </span>
            </button>

            {step1Open && (
              <div className="guided-step-body">
                <p className="step-instruction">{step1.instruction}</p>

                {step1.checkPrompt && step1.checkChoices && (
                  <div className="quick-check-box">
                    <div className="quick-check-prompt">
                      <span className="quick-check-tag">Quick Check</span>
                      <span>{step1.checkPrompt}</span>
                    </div>

                    <div className="quick-check-choices">
                      {step1.checkChoices.map((choice, idx) => {
                        const isPicked = selectedChoiceIdx === idx;
                        const choiceState = isPicked
                          ? choice.isCorrect
                            ? "correct"
                            : "wrong"
                          : "";
                        return (
                          <button
                            key={idx}
                            type="button"
                            className={`quick-choice-btn ${choiceState}`}
                            onClick={() => {
                              setSelectedChoiceIdx(idx);
                              setStep2Open(true);
                            }}
                          >
                            <span className="choice-letter">
                              {String.fromCharCode(65 + idx)}
                            </span>
                            <span className="choice-label">{choice.label}</span>
                          </button>
                        );
                      })}
                    </div>

                    {chosenAnswer && (
                      <div
                        className={`quick-check-feedback ${
                          chosenAnswer.isCorrect ? "is-correct" : "is-wrong"
                        }`}
                      >
                        <span className="feedback-icon" aria-hidden="true">
                          {chosenAnswer.isCorrect ? "✅" : "💡"}
                        </span>
                        <span>{chosenAnswer.explanation}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* STEP 2: Formula, Givens, Dial & Guided Compass */}
        {step2 && (
          <div
            className={`guided-step-card ${step2Open ? "open" : ""} ${
              step1Answered ? "ready-highlight" : ""
            }`}
          >
            <button
              type="button"
              className="guided-step-header"
              onClick={() => setStep2Open((v) => !v)}
              aria-expanded={step2Open}
            >
              <span className="step-num-badge">2</span>
              <span className="step-title-text">{step2.title}</span>
              <span
                className={`step-status-pill ${
                  step1Answered ? "ready" : "neutral"
                }`}
              >
                {step1Answered ? "Ready!" : "Solve"}
              </span>
            </button>

            {step2Open && (
              <div className="guided-step-body">
                <p className="step-instruction">{step2.instruction}</p>

                {/* Tier-Matched Formula */}
                <div className="formula-box">
                  <code>{guided.formula}</code>
                </div>

                {/* Given Parameter Chips */}
                <div className="given-grid">
                  {givenChips.map((chip) => (
                    <div key={chip.label} className="given-chip">
                      <span className="given-label">{chip.label}</span>
                      <strong className="given-val">{chip.value}</strong>
                    </div>
                  ))}
                </div>

                {/* Answer Numeric Input + Synced Slider */}
                <div className="answer-box">
                  <div className="answer-header">
                    <label
                      htmlFor="challenge-answer-input"
                      className="answer-label"
                    >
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
                    value={Math.min(
                      challenge.max,
                      Math.max(challenge.min, userValue)
                    )}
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

                  {/* Guided Compass for Elementary & Middle Tiers */}
                  {showCompass && (
                    <div className={`guided-compass tone-${compassTone}`}>
                      {compassLabel}
                    </div>
                  )}
                </div>

                {/* On-Demand Worked Step-by-Step Toggle */}
                <div className="worked-solution-wrap">
                  <button
                    type="button"
                    className={`worked-toggle-btn ${
                      showWorkedSolution ? "open" : ""
                    }`}
                    onClick={() => setShowWorkedSolution((v) => !v)}
                  >
                    <span>
                      📖{" "}
                      {showWorkedSolution
                        ? "Hide Worked Step-by-Step"
                        : "Show Worked Step-by-Step"}
                    </span>
                    <span aria-hidden="true">
                      {showWorkedSolution ? "▴" : "▾"}
                    </span>
                  </button>

                  {showWorkedSolution && (
                    <div className="worked-solution-card">
                      <div className="worked-solution-lines">
                        {guided.workedSolution.split("\n").map((line, i) => (
                          <p key={i} className="worked-line">
                            {line}
                          </p>
                        ))}
                      </div>
                      <div className="worked-exact-row">
                        <span>
                          Exact{" "}
                          {isPlanetOllie
                            ? `(${PLANET_PRESETS[planetId].label})`
                            : ""}
                          :{" "}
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
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* STEP 3: Send It! */}
        {step3 && (
          <div className="guided-step-card step3-card open">
            <div className="step3-header-row">
              <span className="step-num-badge step3-badge">3</span>
              <span className="step-title-text">{step3.title}</span>
            </div>
            <p className="step-instruction">{step3.instruction}</p>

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
          </div>
        )}
      </div>

      {/* ====================================================================
          Adaptive Outcome Coach Card
         ==================================================================== */}
      {currentOutcome && (
        <div
          className={`result-banner ${
            currentOutcome.evaluation.passed ? "passed" : "missed"
          }`}
        >
          <div className="result-top">
            <span className="result-status">
              {currentOutcome.evaluation.passed
                ? "MISSION CLEARED"
                : "TRY AGAIN"}
            </span>
            <div
              className="result-stars"
              aria-label={`${currentOutcome.evaluation.stars} out of 3 stars`}
            >
              {renderStars(currentOutcome.evaluation.stars)}
            </div>
          </div>

          <div className="result-headline">{currentOutcome.headline}</div>

          {/* Tier-Tailored Coach Guidance */}
          {outcomeCoachMessage && (
            <div className="coach-quote-box">
              <span className="coach-quote-tag">
                {tierMeta.emoji} {tierMeta.label} Coach
              </span>
              <p className="result-detail">{outcomeCoachMessage}</p>
            </div>
          )}

          <div className="result-metric-line">
            <span>
              Error:{" "}
              <strong>
                {currentOutcome.evaluation.errorPct.toFixed(1)}%
              </strong>
            </span>
            <span>
              {currentOutcome.metricLabel}:{" "}
              <strong>{currentOutcome.metricValue}</strong>
            </span>
          </div>

          {/* Adaptive Level-Up or Guided Step-Down Prompt */}
          {currentOutcome.evaluation.passed && nextTier && (
            <button
              type="button"
              className="adaptive-levelup-btn"
              onClick={() => onChangeTier(nextTier)}
            >
              ⬆️ Level Up to {getLearningTierMeta(nextTier).label}!
            </button>
          )}

          {!currentOutcome.evaluation.passed && missCount >= 2 && prevTier && (
            <button
              type="button"
              className="adaptive-stepdown-btn"
              onClick={() => onChangeTier(prevTier)}
            >
              🌱 Try {getLearningTierMeta(prevTier).label} Guided Mode
            </button>
          )}

          {/* Celebrate into Full 3D Game + Next Challenge */}
          <div className="result-footer">
            {currentOutcome.evaluation.passed && (
              <a
                href={fullGameUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="play-full-game-link"
              >
                🎮 Play Full {fullGameName} ↗
              </a>
            )}
            <button
              type="button"
              className="next-challenge-btn"
              onClick={onNextChallenge}
            >
              Next Experiment →
            </button>
          </div>
        </div>
      )}
    </aside>
  );
};

export default SolveThenSendPanel;
