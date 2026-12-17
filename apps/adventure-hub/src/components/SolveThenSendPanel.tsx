import React, { useEffect, useRef, useState } from "react";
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
  masteryScore: number;
  masteryStreak: number;
  problemNumber: number;
  fullGameUrl: string;
  fullGameName: string;
  inspectorOpen: boolean;
  onToggleInspector: () => void;
  onUsedHint: () => void;
  onNewProblem: () => void;
  onSendIt: () => void;
  onReset: () => void;
  onNextChallenge: () => void;
}

const SPORT_META = {
  skate: { icon: "🛹", label: "Skate Lab", className: "sport-skate" },
  snow: { icon: "🏔️", label: "SnowLab", className: "sport-snow" },
  surf: { icon: "🌊", label: "SwellLab", className: "sport-surf" },
  bike: { icon: "🚵", label: "Bike Lab", className: "sport-bike" }
} as const;

function getChallengeIcon(challenge: ChallengeSpec): string {
  if (challenge.id === "bike-fraction-bridge") return "🌉";
  if (challenge.id === "snow-algebra-gondola") return "⚖️";
  return SPORT_META[challenge.sport].icon;
}

function formatLinearTerm(coeff: number, constant: number): string {
  if (coeff === 0) return `${constant} kg`;
  const xPart = coeff === 1 ? "x" : `${coeff}x`;
  if (constant === 0) return xPart;
  return constant > 0 ? `${xPart} + ${constant}` : `${xPart} − ${Math.abs(constant)}`;
}

function formatAnswerNumber(val: number, challenge: ChallengeSpec): string {
  if (challenge.answerDenominator !== undefined || challenge.step >= 1) {
    return String(Math.round(val));
  }
  return challenge.step < 0.2 ? val.toFixed(2) : val.toFixed(1);
}

const TIER_SHORT_LABELS: Readonly<Record<LearningTier, string>> = {
  elementary: "Elem",
  middle: "Middle",
  high: "High",
  college: "College"
};

const TIER_ORDER: readonly LearningTier[] = [
  "elementary",
  "middle",
  "high",
  "college"
];

const OLLIE_PLANETS: readonly PlanetId[] = ["moon", "mars", "earth", "jupiter"];

function getCompactFacts(
  challenge: ChallengeSpec,
  tier: LearningTier,
  planetId: PlanetId
): { label: string; value: string }[] {
  const p = challenge.params;
  const planet = PLANET_PRESETS[planetId];
  const simple = tier === "elementary" || tier === "middle";

  switch (challenge.id) {
    case "skate-10-stair-gap": {
      const fallSec = Math.sqrt((2 * p.dropM) / planet.gravityMs2);
      return simple
        ? [
            { label: "Stair Drop", value: `${p.dropM.toFixed(1)} m` },
            { label: "Gap Across", value: `${p.gapM.toFixed(1)} m` },
            { label: "Fall Time", value: `${fallSec.toFixed(2)} sec` }
          ]
        : [
            { label: "Drop Δy", value: `${p.dropM.toFixed(2)} m` },
            { label: "Gap Δz", value: `${p.gapM.toFixed(2)} m` },
            { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
          ];
    }
    case "skate-planet-ollie":
      return [
        { label: simple ? "Skater Mass" : "Mass m", value: `${p.massKg.toFixed(0)} kg` },
        { label: simple ? "Rail Height" : "Height h", value: `${p.targetHeightM.toFixed(2)} m` },
        { label: `${planet.label} g`, value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
    case "snow-park-sweet-spot":
      return [
        { label: simple ? "Ramp Angle" : "Angle α", value: `${p.angleDeg.toFixed(0)}°` },
        { label: simple ? "Jump Length" : "Range R", value: `${p.targetRangeM.toFixed(1)} m` },
        { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
    case "snow-energy-drop":
      return [
        { label: simple ? "Hill Steepness" : "Slope θ", value: `${p.slopeDeg.toFixed(0)}°` },
        { label: simple ? "Goal Speed" : "Target v", value: `${p.targetSpeedMs.toFixed(1)} m/s` },
        { label: "Gravity g", value: `${planet.gravityMs2.toFixed(2)} m/s²` }
      ];
    case "surf-hollow-barrel":
      return [
        { label: simple ? "Reef Slope" : "tan β", value: `${p.beachSlope.toFixed(2)}` },
        { label: simple ? "Wave Height" : "Swell H₀", value: `${p.swellHeightM.toFixed(1)} m` },
        { label: simple ? "Barrel Goal" : "Target ξ", value: `${p.targetXi.toFixed(2)}` }
      ];
    case "surf-buoyancy-catch":
      return [
        { label: simple ? "Surfer Weight" : "Mass m", value: `${p.massKg.toFixed(0)} kg` },
        { label: simple ? "Seawater" : "Density ρ", value: `${p.seawaterDensityKgM3.toFixed(0)} kg/m³` },
        { label: "Float Goal", value: `${(p.targetSupportRatio * 100).toFixed(0)}%` }
      ];
    case "bike-canyon-drop": {
      const airSec = Math.sqrt((2 * p.dropM) / planet.gravityMs2);
      return simple
        ? [
            { label: "Cliff Drop", value: `${p.dropM.toFixed(1)} m` },
            { label: "Canyon Gap", value: `${p.gapM.toFixed(1)} m` },
            { label: "Air Time", value: `${airSec.toFixed(2)} sec` }
          ]
        : [
            { label: "Drop Δy", value: `${p.dropM.toFixed(1)} m` },
            { label: "Gap Δz", value: `${p.gapM.toFixed(1)} m` },
            { label: "Catch Slope", value: `${p.catchSlopeDeg.toFixed(0)}°` }
          ];
    }
    case "bike-fraction-bridge": {
      const denom = Math.max(1, Math.round(p.denominator ?? 8));
      const existingNum = Math.max(0, Math.round(p.existingNum ?? 3));
      const targetNum = Math.max(1, Math.round(p.targetNum ?? denom));
      return [
        { label: "Bridge Parts", value: `${denom}` },
        { label: "Already Built", value: `${existingNum}/${denom}` },
        { label: "Goal", value: `${targetNum}/${denom}` }
      ];
    }
    case "snow-algebra-gondola": {
      const leftA = p.leftCoeffA ?? 2;
      const leftB = p.leftConstB ?? 4;
      const rightC = p.rightCoeffC ?? 0;
      const rightD = p.rightConstD ?? 14;
      return [
        { label: "Left Side", value: formatLinearTerm(leftA, leftB) },
        { label: "Right Side", value: formatLinearTerm(rightC, rightD) },
        { label: "Goal", value: "Level Scale!" }
      ];
    }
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
  masteryScore,
  masteryStreak,
  problemNumber,
  fullGameUrl,
  fullGameName,
  inspectorOpen,
  onToggleInspector,
  onUsedHint,
  onNewProblem,
  onSendIt,
  onReset,
  onNextChallenge
}) => {
  // Clean 3-stage walkthrough (1: Meet the Physics -> 2: Quick Question -> 3: Dial & Send!)
  const [stage, setStage] = useState<1 | 2 | 3>(1);
  const [selectedChoiceIdx, setSelectedChoiceIdx] = useState<number | null>(null);
  const [showWorkedSolution, setShowWorkedSolution] = useState(false);
  const prevChallengeIdRef = useRef<ChallengeId>(challenge.id);

  // Switch experiment -> Stage 1; New Problem on same experiment -> jump straight to Stage 3!
  useEffect(() => {
    if (prevChallengeIdRef.current !== challenge.id) {
      prevChallengeIdRef.current = challenge.id;
      setStage(1);
    } else if (problemNumber > 1) {
      setStage(3);
    }
    setSelectedChoiceIdx(null);
    setShowWorkedSolution(false);
  }, [challenge.id, problemNumber]);

  // Reset check & hint when changing tier, keeping current stage
  useEffect(() => {
    setSelectedChoiceIdx(null);
    setShowWorkedSolution(false);
  }, [learningTier]);

  const challengeIcon = getChallengeIcon(challenge);
  const tierMeta = getLearningTierMeta(learningTier);
  const guided = challenge.guidedByTier[learningTier];
  const step1 = guided.steps[0];
  const facts = getCompactFacts(challenge, learningTier, planetId);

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

  const showCompass = learningTier === "elementary" || learningTier === "middle";
  const diffFromTarget = userValue - exactForDisplay;
  const absDiff = Math.abs(diffFromTarget);
  let compassLabel = "";
  let compassTone: "target" | "close" | "guide" = "guide";
  if (showCompass) {
    const closeWindow =
      effectiveTolerance === 0 ? 1 : effectiveTolerance * 2.15;
    if (absDiff <= effectiveTolerance) {
      compassLabel = "🎯 Right in the sweet spot! Ready to send!";
      compassTone = "target";
    } else if (absDiff <= closeWindow) {
      compassLabel =
        diffFromTarget < 0
          ? "🔥 Super close — nudge a little higher"
          : "🔥 Super close — nudge a little lower";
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

  const tierIndex = TIER_ORDER.indexOf(learningTier);
  const nextTier: LearningTier | null =
    tierIndex >= 0 && tierIndex < TIER_ORDER.length - 1
      ? TIER_ORDER[tierIndex + 1]
      : null;
  const prevTier: LearningTier | null =
    tierIndex > 0 ? TIER_ORDER[tierIndex - 1] : null;

  const currentOutcome =
    outcome && outcome.challengeId === challenge.id ? outcome : null;

  const outcomeCoachMessage = currentOutcome
    ? currentOutcome.evaluation.passed
      ? guided.successCoach
      : currentOutcome.evaluation.direction === "too_low"
        ? guided.tooLowCoach
        : guided.tooHighCoach
    : null;

  // ── RUNNING STATE: Minimize to a sleek floating pill so kids see 95% 3D action! ──
  if (status === "running") {
    const runningAction =
      challenge.id === "bike-fraction-bridge"
        ? "watch the planks hold!"
        : challenge.id === "snow-algebra-gondola"
          ? "watch the balance scale!"
          : "watch gravity work!";
    const runningValue =
      challenge.answerDenominator !== undefined
        ? `${Math.round(userValue)}/${challenge.answerDenominator}`
        : `${formatAnswerNumber(userValue, challenge)} ${challenge.unit}`;
    return (
      <div className="walkthrough-running-pill" aria-live="polite">
        <span className="running-dot" />
        <span>
          {challengeIcon} Testing <strong>{runningValue}</strong> —{" "}
          {runningAction}
        </span>
      </div>
    );
  }

  const showingResult = status === "finished" && currentOutcome !== null;
  const liveVisualCaption =
    challenge.id === "bike-fraction-bridge"
      ? "🪵 Watch the planks snap across the canyon!"
      : challenge.id === "snow-algebra-gondola"
        ? "⚖️ Watch the balance beam tilt!"
        : challenge.id === "surf-hollow-barrel"
          ? "🌊 Watch the wave lip curl!"
          : challenge.id === "surf-buoyancy-catch"
            ? "🏄 Watch the board float or sink!"
            : "🔵 Watch the blue landing arc move!";
  const eqTemplateParts =
    challenge.equationTemplate && challenge.equationTemplate.includes("?")
      ? challenge.equationTemplate.split("?")
      : null;

  return (
    <aside
      className="walkthrough-card"
      aria-label="Guided Physics Walkthrough"
    >
      {/* Top Row: Step Progress Dots + Compact Tier Switcher */}
      <div className="wt-top-row">
        <div className="wt-steps" role="tablist" aria-label="Walkthrough Steps">
          {(
            [
              { n: 1, label: "1. Idea" },
              { n: 2, label: "2. Think" },
              { n: 3, label: "3. Send!" }
            ] as const
          ).map((s) => {
            const active = !showingResult && stage === s.n;
            const done = showingResult || stage > s.n;
            return (
              <button
                key={s.n}
                type="button"
                role="tab"
                aria-selected={active}
                className={`wt-step-pill ${active ? "active" : ""} ${done ? "done" : ""}`}
                onClick={() => {
                  if (showingResult) onReset();
                  setStage(s.n);
                }}
              >
                {done && !active ? "✓ " : ""}
                {s.label}
              </button>
            );
          })}
        </div>

        <div className="wt-tier-mastery-row">
          <div className="wt-tier-row" role="group" aria-label="Math Level">
            {LEARNING_TIERS.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`wt-tier-chip ${t.id === learningTier ? "active" : ""}`}
                onClick={() => onChangeTier(t.id)}
                title={`${t.label} (${t.gradeBand})`}
              >
                {t.emoji} {TIER_SHORT_LABELS[t.id]}
              </button>
            ))}
          </div>
          <div
            className="wt-mastery-badge"
            title={`Skill Mastery: ${masteryScore}/100${masteryStreak > 0 ? ` · ${masteryStreak} hint-free streak` : ""}`}
          >
            <span className="wt-mastery-label">Mastery</span>
            <strong>{masteryScore}/100</strong>
            {masteryStreak > 0 && (
              <span className="wt-mastery-streak">🔥{masteryStreak}</span>
            )}
          </div>
        </div>
      </div>

      {/* ── STAGE 4: RESULT & LEARN CARD ── */}
      {showingResult && currentOutcome ? (
        <div
          className={`wt-body wt-result ${
            currentOutcome.evaluation.passed ? "passed" : "missed"
          }`}
        >
          <div className="wt-result-head">
            <div>
              <div className="wt-stars">
                {Array.from({ length: 3 }, (_, idx) => (
                  <span
                    key={idx}
                    className={`star-icon ${
                      idx < currentOutcome.evaluation.stars ? "filled" : "empty"
                    }`}
                  >
                    ★
                  </span>
                ))}
              </div>
              <h3 className="wt-title">{currentOutcome.headline}</h3>
            </div>
            <div className="wt-metric-pill">
              <span>{currentOutcome.metricLabel}</span>
              <strong>{currentOutcome.metricValue}</strong>
            </div>
          </div>

          <p className="wt-copy">{outcomeCoachMessage}</p>

          <div className="wt-actions">
            {!currentOutcome.evaluation.passed ? (
              <>
                <button
                  type="button"
                  className="wt-btn wt-btn-primary"
                  onClick={() => {
                    onReset();
                    setStage(3);
                  }}
                >
                  ↺ Adjust &amp; Try Again
                </button>
                <button
                  type="button"
                  className="wt-btn wt-btn-ghost"
                  onClick={onNewProblem}
                  title="Generate a fresh math problem and reshape the 3D stunt"
                >
                  🎲 New Problem
                </button>
                {missCount >= 2 && prevTier && (
                  <button
                    type="button"
                    className="wt-btn wt-btn-secondary"
                    onClick={() => {
                      onChangeTier(prevTier);
                      onReset();
                      setStage(2);
                    }}
                  >
                    {getLearningTierMeta(prevTier).emoji} Try{" "}
                    {getLearningTierMeta(prevTier).label}
                  </button>
                )}
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="wt-btn wt-btn-primary"
                  onClick={onNextChallenge}
                >
                  Next Experiment →
                </button>
                <button
                  type="button"
                  className="wt-btn wt-btn-ghost"
                  onClick={onNewProblem}
                  title="Generate a fresh math problem and reshape the 3D stunt"
                >
                  🎲 New Problem
                </button>
                {nextTier && (
                  <button
                    type="button"
                    className="wt-btn wt-btn-levelup"
                    onClick={() => {
                      onChangeTier(nextTier);
                      onReset();
                      setStage(2);
                    }}
                  >
                    ⬆️ Try {getLearningTierMeta(nextTier).label}
                  </button>
                )}
                <a
                  href={fullGameUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="wt-btn wt-btn-game"
                >
                  🎮 Play {fullGameName} ↗
                </a>
              </>
            )}
          </div>

          <div className="wt-result-footer">
            <button
              type="button"
              className="wt-text-link"
              onClick={onToggleInspector}
            >
              🔬 {inspectorOpen ? "Hide" : "Inspect"} Forces, Energy &amp; Replay
            </button>
            {streakCount > 1 && (
              <span className="wt-streak-note">🔥 {streakCount} in a row!</span>
            )}
          </div>
        </div>
      ) : stage === 1 ? (
        /* ── STAGE 1: MEET THE PHYSICS (CLEAN & FRIENDLY!) ── */
        <div className="wt-body">
          <div className="wt-eyebrow">
            {challengeIcon} {challenge.title} · {tierMeta.emoji} {tierMeta.label}
          </div>
          <h3 className="wt-title">{guided.conceptHook}</h3>

          {challenge.mathLibStory && (
            <div className="wt-story-card">
              <span className="wt-story-badge">📖 Adventure Mission</span>
              <p className="wt-story-text">{challenge.mathLibStory}</p>
            </div>
          )}

          <div className="wt-facts-row">
            {facts.map((f) => (
              <div key={f.label} className="wt-fact">
                <span>{f.label}</span>
                <strong>{f.value}</strong>
              </div>
            ))}
          </div>

          <div className="wt-actions">
            <button
              type="button"
              className="wt-btn wt-btn-primary"
              onClick={() => setStage(2)}
            >
              Start Walkthrough →
            </button>
            <button
              type="button"
              className="wt-btn wt-btn-ghost"
              onClick={() => setStage(3)}
            >
              Jump to Slider
            </button>
          </div>
        </div>
      ) : stage === 2 ? (
        /* ── STAGE 2: ONE QUICK THINK QUESTION ── */
        <div className="wt-body">
          <div className="wt-eyebrow">🧠 Step 2 · Quick Physics Check</div>
          <h3 className="wt-question">{step1?.checkPrompt ?? guided.prompt}</h3>

          {step1?.checkChoices && (
            <div className="wt-choices">
              {step1.checkChoices.map((choice, idx) => {
                const isSelected = selectedChoiceIdx === idx;
                const stateClass =
                  selectedChoiceIdx === null
                    ? ""
                    : isSelected
                      ? choice.isCorrect
                        ? "correct"
                        : "wrong"
                      : choice.isCorrect && chosenAnswer && !chosenAnswer.isCorrect
                        ? "reveal-correct"
                        : "";
                return (
                  <button
                    key={choice.label}
                    type="button"
                    className={`wt-choice-btn ${stateClass}`}
                    onClick={() => setSelectedChoiceIdx(idx)}
                  >
                    <span className="wt-choice-letter">
                      {String.fromCharCode(65 + idx)}
                    </span>
                    <span>{choice.label}</span>
                  </button>
                );
              })}
            </div>
          )}

          {chosenAnswer && (
            <div
              className={`wt-choice-feedback ${
                chosenAnswer.isCorrect ? "correct" : "wrong"
              }`}
            >
              <strong>
                {chosenAnswer.isCorrect ? "✓ Awesome!" : "💡 Good try —"}
              </strong>{" "}
              {chosenAnswer.explanation}
            </div>
          )}

          <div className="wt-actions">
            <button
              type="button"
              className="wt-btn wt-btn-ghost"
              onClick={() => setStage(1)}
            >
              ← Back
            </button>
            <button
              type="button"
              className="wt-btn wt-btn-primary"
              onClick={() => setStage(3)}
            >
              {chosenAnswer ? "Next: Dial & Send! →" : "Skip to Slider →"}
            </button>
          </div>
        </div>
      ) : (
        /* ── STAGE 3: UNMISTAKABLE MATH QUESTION -> TYPE OR DIAL & SEND IT! ── */
        <div className="wt-body">
          <div className="wt-eyebrow-row">
            <div className="wt-eyebrow">
              🧮 Step 3 · Solve{problemNumber > 1 ? ` · Problem #${problemNumber}` : " the Math Problem"}
            </div>
            <button
              type="button"
              className="wt-mini-ghost-btn"
              onClick={onNewProblem}
              title="Generate a fresh math problem & reshape the 3D stunt"
            >
              🎲 New Problem
            </button>
          </div>

          {/* Bold Roadschool Atlas Adventure Story / Math Question Prompt */}
          <h3 className="wt-question">
            {challenge.mathLibStory ?? guided.prompt}
          </h3>

          {/* Highlighted Symbolic Equation Box with Exact "?" Slot(s) */}
          <div className="wt-math-equation-box">
            <span className="wt-eq-label">EQUATION</span>
            <div className="wt-eq-line">
              {eqTemplateParts ? (
                <span className="wt-eq-template">
                  {eqTemplateParts.map((part, idx) => (
                    <React.Fragment key={idx}>
                      {part && <code>{part}</code>}
                      {idx < eqTemplateParts.length - 1 && (
                        <span className="wt-eq-blank">?</span>
                      )}
                    </React.Fragment>
                  ))}
                </span>
              ) : (
                <>
                  <code>{challenge.equationTemplate ?? guided.formula}</code>
                  <span className="wt-eq-equals">=</span>
                  <span className="wt-eq-blank">?</span>
                </>
              )}
            </div>
          </div>

          {/* Planet gravity buttons only on the Planet Ollie puzzle */}
          {isPlanetOllie && planetOllieInfo && (
            <div className="wt-planet-strip">
              {OLLIE_PLANETS.map((pid) => {
                const preset = PLANET_PRESETS[pid];
                return (
                  <button
                    key={pid}
                    type="button"
                    className={`wt-planet-btn ${pid === planetId ? "active" : ""}`}
                    onClick={() => onChangePlanet(pid)}
                  >
                    {preset.emoji} {preset.label}
                  </button>
                );
              })}
              <span className="wt-planet-peak">
                Peak: <strong>{currentPlanetHeightM?.toFixed(2)} m</strong>
              </span>
            </div>
          )}

          {/* Direct Typed Math Answer Input (Fraction Blank when answerDenominator is set!) + Synced Slider */}
          <div className="wt-answer-row">
            <label className="wt-answer-label" htmlFor="wt-math-answer">
              Your Answer ({challenge.variableLabel}):
            </label>
            <div
              className={`wt-answer-input-wrap ${
                challenge.answerDenominator !== undefined ? "fraction-wrap" : ""
              }`}
            >
              <input
                id="wt-math-answer"
                type="number"
                className="wt-answer-input"
                min={challenge.min}
                max={challenge.max}
                step={challenge.step}
                value={
                  challenge.answerDenominator !== undefined ||
                  challenge.step >= 1
                    ? Math.round(userValue)
                    : Number(userValue.toFixed(2))
                }
                onChange={(e) => {
                  const parsed = parseFloat(e.target.value);
                  if (Number.isFinite(parsed)) {
                    onChangeValue(parsed);
                  }
                }}
              />
              {challenge.answerDenominator !== undefined ? (
                <>
                  <span className="wt-frac-slash" aria-hidden="true">
                    /
                  </span>
                  <span className="wt-frac-denom">
                    {challenge.answerDenominator}
                  </span>
                </>
              ) : (
                <span className="wt-answer-unit">{challenge.unit}</span>
              )}
            </div>
          </div>

          <input
            type="range"
            className="wt-range"
            min={challenge.min}
            max={challenge.max}
            step={challenge.step}
            value={userValue}
            onChange={(e) => onChangeValue(parseFloat(e.target.value))}
          />

          <div className="wt-range-bounds">
            <span>
              {challenge.answerDenominator !== undefined
                ? `${challenge.min}/${challenge.answerDenominator}`
                : `${challenge.min} ${challenge.unit}`}
            </span>
            <span>{liveVisualCaption}</span>
            <span>
              {challenge.answerDenominator !== undefined
                ? `${challenge.max}/${challenge.answerDenominator}`
                : `${challenge.max} ${challenge.unit}`}
            </span>
          </div>

          {showCompass && (
            <div className={`wt-compass tone-${compassTone}`}>
              {compassLabel}
            </div>
          )}

          {showWorkedSolution && (
            <div className="wt-worked-box">
              <div className="wt-worked-text">{guided.workedSolution}</div>
              <button
                type="button"
                className="wt-load-exact-btn"
                onClick={() =>
                  onChangeValue(
                    challenge.answerDenominator !== undefined ||
                      challenge.step >= 1
                      ? Math.round(exactForDisplay)
                      : Number(exactForDisplay.toFixed(2))
                  )
                }
              >
                Fill in{" "}
                {challenge.answerDenominator !== undefined
                  ? `${Math.round(exactForDisplay)}/${challenge.answerDenominator}`
                  : `${formatAnswerNumber(exactForDisplay, challenge)} ${challenge.unit}`}
              </button>
            </div>
          )}

          <div className="wt-actions">
            <button
              type="button"
              className="wt-btn wt-btn-send"
              onClick={onSendIt}
            >
              🚀 Test Answer &amp; SEND IT!
            </button>
            <button
              type="button"
              className="wt-btn wt-btn-ghost"
              onClick={() => {
                setShowWorkedSolution((v) => {
                  const next = !v;
                  if (next) onUsedHint();
                  return next;
                });
              }}
            >
              {showWorkedSolution ? "Hide Hint" : "💡 Math Hint"}
            </button>
          </div>
        </div>
      )}
    </aside>
  );
};
