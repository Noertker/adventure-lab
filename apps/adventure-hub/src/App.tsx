import React, { useCallback, useEffect, useState } from "react";
import {
  CHALLENGES,
  CHALLENGE_LIST,
  DEFAULT_FIDELITY,
  PLANET_LIST,
  getChallengesBySport,
  type ChallengeId,
  type ChallengeSport,
  type EnergySnapshot,
  type PhysicsFidelity,
  type PlanetId
} from "@adventure-lab/physics";
import { FbdHudPanel } from "./components/FbdHudPanel";
import {
  SolveThenSendPanel,
  type LabRunOutcome
} from "./components/SolveThenSendPanel";
import { LabScene, type LabTelemetry } from "./scene/LabScene";

type AppView = "lab" | "hub";

const INITIAL_ENERGY: EnergySnapshot = {
  kineticTransJ: 0,
  kineticRotJ: 0,
  potentialGravJ: 0,
  mechanicalTotalJ: 0,
  workFrictionJ: 0,
  workDragJ: 0,
  workThrustJ: 0,
  lastImpulseNs: 0,
  speedMs: 0,
  heightM: 0
};

const INITIAL_TELEMETRY: LabTelemetry = {
  simTime: 0,
  status: "ready",
  forces: [],
  energy: INITIAL_ENERGY,
  pose: {
    x: 0,
    y: 1.8,
    z: 3.2,
    vx: 0,
    vy: 0,
    vz: 0,
    pitch: 0,
    yaw: 0,
    roll: 0,
    wheelSpin: 0,
    wavePhase: 0,
    airborne: false
  },
  replayCount: 0,
  replayDuration: 0,
  replayNormalized: 0,
  outcome: null,
  liveMetrics: [],
  massKg: 60
};

interface HubSportCard {
  id: ChallengeSport;
  name: string;
  emoji: string;
  tagline: string;
  accent: string;
  physicsTopics: string[];
  description: string;
}

const HUB_SPORTS: readonly HubSportCard[] = [
  {
    id: "surf",
    name: "SwellLab",
    emoji: "🌊",
    tagline: "Surf & Ocean Wave Hydrodynamics",
    accent: "card-surf",
    physicsTopics: [
      "Airy Deep-Water Dispersion",
      "Iribarren Breaker Classification",
      "Archimedes Board Buoyancy"
    ],
    description:
      "Sculpt ocean swells, tune seabed reef slopes to dial plunging hollow barrels, and shape custom surfboards in seawater."
  },
  {
    id: "snow",
    name: "SnowLab",
    emoji: "🏔️",
    tagline: "Alpine Slopes, Kickers & Conservation of Energy",
    accent: "card-snow",
    physicsTopics: [
      "30° Inclined-Plane Dynamics",
      "Gravitational Potential → Kinetic",
      "Projectile Sweet-Spot Range"
    ],
    description:
      "Position alpine start gates using Conservation of Energy, feel Coulomb snow friction, and stomp 18-meter terrain park jumps."
  },
  {
    id: "skate",
    name: "Skate Lab",
    emoji: "🛹",
    tagline: "Stair Gaps, Planetary Ollies & Impulse",
    accent: "card-skate",
    physicsTopics: [
      "2D Projectile Gap Kinematics",
      "Impulse-Momentum Theorem (J = m·Δv)",
      "Planetary Gravity (Moon → Jupiter)"
    ],
    description:
      "Solve exact roll-off velocities to clear concrete 10-stair sets and pop ollies on Earth, Mars, Jupiter, and the Moon."
  }
];

interface RoadmapLab {
  name: string;
  emoji: string;
  subtitle: string;
  concepts: string;
}

const COMING_SOON_LABS: readonly RoadmapLab[] = [
  {
    name: "WingLab",
    emoji: "🪂",
    subtitle: "Wingsuit & Paraglider Aerodynamics",
    concepts: "Lift-to-Drag Ratio (L/D) · Terminal Velocity · Thermal Updrafts"
  },
  {
    name: "BikeLab",
    emoji: "🚵",
    subtitle: "Downhill MTB & Pump Track Physics",
    concepts: "Centripetal Berm Banking · Suspension Damping · Rotational Inertia"
  },
  {
    name: "ClimbLab",
    emoji: "🧗",
    subtitle: "Bouldering Statics & Fall Factor Lab",
    concepts: "Static Friction Cones · Rope Elasticity · Torque & Center of Mass"
  }
];

const SPORT_ICON: Record<ChallengeSport, string> = {
  skate: "🛹",
  snow: "🏔️",
  surf: "🌊"
};

export const App: React.FC = () => {
  const [view, setView] = useState<AppView>("lab");
  const [challengeId, setChallengeId] =
    useState<ChallengeId>("skate-10-stair-gap");
  const [guesses, setGuesses] = useState<Record<ChallengeId, number>>(() => {
    const map = {} as Record<ChallengeId, number>;
    for (const c of CHALLENGE_LIST) {
      map[c.id] = c.defaultGuess;
    }
    return map;
  });
  const [bestStars, setBestStars] = useState<Partial<Record<ChallengeId, number>>>(
    {}
  );

  const [planetId, setPlanetId] = useState<PlanetId>("earth");
  const [fidelity, setFidelity] = useState<PhysicsFidelity>(DEFAULT_FIDELITY);
  const [vectorsVisible, setVectorsVisible] = useState(true);
  const [frozen, setFrozen] = useState(false);
  const [selectedForceId, setSelectedForceId] = useState<string | null>(null);

  const [sendNonce, setSendNonce] = useState(0);
  const [resetNonce, setResetNonce] = useState(0);
  const [scrubNonce, setScrubNonce] = useState(0);
  const [scrubNormalized, setScrubNormalized] = useState(1);

  const [telemetry, setTelemetry] = useState<LabTelemetry>(INITIAL_TELEMETRY);

  const activeChallenge = CHALLENGES[challengeId];
  const currentGuess = guesses[challengeId];

  const handleSelectChallenge = useCallback((id: ChallengeId) => {
    setChallengeId(id);
    setFrozen(false);
    setSelectedForceId(null);
    // Reset to Earth gravity unless switching to planet ollie (kids can always change planet after)
    if (id !== "skate-planet-ollie") {
      setPlanetId("earth");
    }
    setView("lab");
  }, []);

  const handleGuessChange = useCallback(
    (val: number) => {
      setGuesses((prev) => ({ ...prev, [challengeId]: val }));
    },
    [challengeId]
  );

  const handleSendIt = useCallback(() => {
    setFrozen(false);
    setSendNonce((n) => n + 1);
  }, []);

  const handleReset = useCallback(() => {
    setFrozen(false);
    setResetNonce((n) => n + 1);
  }, []);

  const handleToggleFreeze = useCallback(() => {
    setFrozen((f) => !f);
  }, []);

  const handleScrubReplay = useCallback((u: number) => {
    setFrozen(true);
    setScrubNormalized(u);
    setScrubNonce((n) => n + 1);
  }, []);

  const handleNextChallenge = useCallback(() => {
    const idx = CHALLENGE_LIST.findIndex((c) => c.id === challengeId);
    const next = CHALLENGE_LIST[(idx + 1) % CHALLENGE_LIST.length];
    handleSelectChallenge(next.id);
  }, [challengeId, handleSelectChallenge]);

  const handleTelemetry = useCallback((next: LabTelemetry) => {
    setTelemetry(next);
    const outcome: LabRunOutcome | null = next.outcome;
    if (outcome && outcome.evaluation.stars > 0) {
      setBestStars((prev) => {
        const cur = prev[outcome.challengeId] ?? 0;
        if (outcome.evaluation.stars > cur) {
          return { ...prev, [outcome.challengeId]: outcome.evaluation.stars };
        }
        return prev;
      });
    }
  }, []);

  // Global keyboard shortcuts: [V] Force Vectors, [T] Freeze-Frame, [R] Reset
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.tagName === "TEXTAREA")
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const key = e.key.toLowerCase();
      if (key === "v") {
        e.preventDefault();
        setVectorsVisible((v) => !v);
      } else if (key === "t") {
        e.preventDefault();
        setFrozen((f) => !f);
      } else if (key === "r") {
        e.preventDefault();
        setFrozen(false);
        setResetNonce((n) => n + 1);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const totalStarsEarned = CHALLENGE_LIST.reduce(
    (sum, c) => sum + (bestStars[c.id] ?? 0),
    0
  );
  const maxStars = CHALLENGE_LIST.length * 3;

  return (
    <div className="app-shell">
      {/* Top Adventure Lab Navigation & Global STEM Bar */}
      <header className="top-bar">
        <div className="brand-group">
          <div className="brand-logo" aria-hidden="true">
            ⚡
          </div>
          <div className="brand-text">
            <span className="brand-title">ADVENTURE LAB</span>
            <span className="brand-subtitle">PHYSICS &amp; STEM PLATFORM</span>
          </div>
        </div>

        {/* View Tabs */}
        <nav className="view-tabs" aria-label="Primary Navigation">
          <button
            type="button"
            className={`view-tab ${view === "lab" ? "active" : ""}`}
            onClick={() => setView("lab")}
          >
            🧪 Solve-Then-Send Lab
          </button>
          <button
            type="button"
            className={`view-tab ${view === "hub" ? "active" : ""}`}
            onClick={() => setView("hub")}
          >
            🧭 Adventure Hub
          </button>
        </nav>

        {/* Global STEM Controls */}
        <div className="stem-toolbar">
          <button
            type="button"
            className={`toolbar-pill ${vectorsVisible ? "on" : ""}`}
            onClick={() => setVectorsVisible((v) => !v)}
            title="Toggle 3D Force Vectors (V)"
          >
            <span className="pill-key">V</span> Vectors{" "}
            <strong>{vectorsVisible ? "ON" : "OFF"}</strong>
          </button>

          <button
            type="button"
            className={`toolbar-pill ${frozen ? "frozen" : ""}`}
            onClick={handleToggleFreeze}
            title="Toggle Freeze-Frame Pause (T)"
          >
            <span className="pill-key">T</span>{" "}
            {frozen ? "Frozen" : "Freeze"}
          </button>

          {/* Textbook vs Arcade Fidelity Toggle */}
          <div className="fidelity-switch" role="group" aria-label="Physics Fidelity">
            <button
              type="button"
              className={`fidelity-btn ${fidelity === "textbook" ? "active" : ""}`}
              onClick={() => setFidelity("textbook")}
              title="Idealized Textbook Physics (zero air drag / frictionless ramps)"
            >
              Textbook
            </button>
            <button
              type="button"
              className={`fidelity-btn ${fidelity === "arcade" ? "active" : ""}`}
              onClick={() => setFidelity("arcade")}
              title="Real-World Drag & Friction enabled"
            >
              Arcade
            </button>
          </div>

          {/* Planet Gravity Dropdown */}
          <label className="planet-select-wrap" title="Select Planetary Gravity">
            <span className="sr-only">Planet Gravity</span>
            <select
              className="planet-select"
              value={planetId}
              onChange={(e) => setPlanetId(e.target.value as PlanetId)}
            >
              {PLANET_LIST.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.emoji} {p.label} ({p.gravityMs2.toFixed(2)} m/s²)
                </option>
              ))}
            </select>
          </label>
        </div>
      </header>

      {/* Main Workspace Area — WebGPU Canvas stays mounted underneath to avoid context churn */}
      <main className="workspace">
        {/* 6-Challenge Selector Strip (visible in Lab view) */}
        {view === "lab" && (
          <div className="challenge-strip" role="tablist" aria-label="STEM Challenges">
            {CHALLENGE_LIST.map((c) => {
              const active = c.id === challengeId;
              const earned = bestStars[c.id] ?? 0;
              return (
                <button
                  key={c.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  className={`challenge-tab sport-${c.sport} ${active ? "active" : ""}`}
                  onClick={() => handleSelectChallenge(c.id)}
                >
                  <span className="challenge-tab-icon">{SPORT_ICON[c.sport]}</span>
                  <span className="challenge-tab-title">{c.title}</span>
                  {earned > 0 && (
                    <span className="challenge-tab-stars" aria-label={`${earned} stars`}>
                      {"★".repeat(earned)}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        )}

        {/* Full-Bleed 3D WebGPU Stage */}
        <div className="stage-container">
          <LabScene
            challengeId={challengeId}
            userValue={currentGuess}
            planetId={planetId}
            fidelity={fidelity}
            vectorsVisible={vectorsVisible}
            frozen={frozen}
            selectedForceId={selectedForceId}
            sendNonce={sendNonce}
            resetNonce={resetNonce}
            scrubNonce={scrubNonce}
            scrubNormalized={scrubNormalized}
            onTelemetry={handleTelemetry}
            onSelectForce={setSelectedForceId}
          />

          {/* Floating Left & Right HUD Panels in Solve-Then-Send Lab View */}
          {view === "lab" && (
            <>
              <SolveThenSendPanel
                challenge={activeChallenge}
                userValue={currentGuess}
                onChangeValue={handleGuessChange}
                planetId={planetId}
                onChangePlanet={setPlanetId}
                status={telemetry.status}
                outcome={telemetry.outcome}
                onSendIt={handleSendIt}
                onReset={handleReset}
                onNextChallenge={handleNextChallenge}
              />

              <FbdHudPanel
                forces={telemetry.forces}
                energy={telemetry.energy}
                massKg={telemetry.massKg}
                selectedForceId={selectedForceId}
                onSelectForce={setSelectedForceId}
                frozen={frozen}
                onToggleFreeze={handleToggleFreeze}
                replayCount={telemetry.replayCount}
                replayDuration={telemetry.replayDuration}
                replayNormalized={telemetry.replayNormalized}
                simTime={telemetry.simTime}
                onScrubReplay={handleScrubReplay}
                vectorsVisible={vectorsVisible}
                onToggleVectors={() => setVectorsVisible((v) => !v)}
                liveMetrics={telemetry.liveMetrics}
              />
            </>
          )}

          {/* Adventure Hub Launcher Overlay */}
          {view === "hub" && (
            <section className="hub-overlay" aria-label="Adventure Hub All Games">
              <div className="hub-inner">
                <div className="hub-hero">
                  <div>
                    <span className="hub-eyebrow">
                      REAL-TIME WEBGPU PHYSICS SANDBOXES
                    </span>
                    <h1 className="hub-heading">
                      Solve the Physics. Send the Trick.
                    </h1>
                    <p className="hub-subheading">
                      Every Adventure Lab sport shares the same deterministic
                      120 Hz analytical physics engine — with live 3D Free-Body
                      Diagrams, Mechanical Energy conservation meters, and
                      freeze-frame replay scrubbers.
                    </p>
                  </div>
                  <div className="hub-progress-card">
                    <span className="progress-label">STEM Mission Stars</span>
                    <div className="progress-score">
                      <span className="progress-star">★</span>
                      <strong>
                        {totalStarsEarned} / {maxStars}
                      </strong>
                    </div>
                    <button
                      type="button"
                      className="hub-resume-btn"
                      onClick={() => setView("lab")}
                    >
                      Return to Active Lab →
                    </button>
                  </div>
                </div>

                {/* Live Sport Launcher Cards */}
                <div className="hub-grid">
                  {HUB_SPORTS.map((sport) => {
                    const sportChallenges = getChallengesBySport(sport.id);
                    return (
                      <article
                        key={sport.id}
                        className={`hub-card ${sport.accent}`}
                      >
                        <div className="hub-card-top">
                          <span className="hub-card-emoji">{sport.emoji}</span>
                          <div>
                            <h2 className="hub-card-title">{sport.name}</h2>
                            <p className="hub-card-tagline">{sport.tagline}</p>
                          </div>
                        </div>

                        <p className="hub-card-desc">{sport.description}</p>

                        <div className="topic-list">
                          {sport.physicsTopics.map((topic) => (
                            <span key={topic} className="topic-chip">
                              {topic}
                            </span>
                          ))}
                        </div>

                        <div className="hub-challenges-list">
                          <span className="hub-challenges-label">
                            Solve-Then-Send Missions
                          </span>
                          {sportChallenges.map((ch) => {
                            const stars = bestStars[ch.id] ?? 0;
                            return (
                              <button
                                key={ch.id}
                                type="button"
                                className="hub-mission-btn"
                                onClick={() => handleSelectChallenge(ch.id)}
                              >
                                <div className="hub-mission-info">
                                  <strong>{ch.title}</strong>
                                  <span>{ch.tier}</span>
                                </div>
                                <div className="hub-mission-right">
                                  {stars > 0 && (
                                    <span className="hub-stars">
                                      {"★".repeat(stars)}
                                    </span>
                                  )}
                                  <span className="hub-go">Launch →</span>
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </article>
                    );
                  })}
                </div>

                {/* Coming Soon Roadmap Strip */}
                <div className="roadmap-section">
                  <div className="roadmap-header">
                    <span className="hub-eyebrow">EXPANSION ROADMAP</span>
                    <h3>Coming Soon to Adventure Lab</h3>
                  </div>
                  <div className="roadmap-grid">
                    {COMING_SOON_LABS.map((lab) => (
                      <div key={lab.name} className="roadmap-card">
                        <div className="roadmap-top">
                          <span className="roadmap-emoji">{lab.emoji}</span>
                          <div>
                            <h4>{lab.name}</h4>
                            <p>{lab.subtitle}</p>
                          </div>
                          <span className="soon-pill">Coming Soon</span>
                        </div>
                        <div className="roadmap-concepts">{lab.concepts}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </section>
          )}
        </div>
      </main>
    </div>
  );
};

export default App;
