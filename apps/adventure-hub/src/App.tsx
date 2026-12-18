import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CHALLENGES,
  CHALLENGE_LIST,
  DEFAULT_FIDELITY,
  LEARNING_TIERS,
  PLANET_LIST,
  generateDynamicChallenge,
  getLearningTierMeta,
  type ChallengeId,
  type ChallengeSpec,
  type ChallengeSport,
  type EnergySnapshot,
  type LearningTier,
  type PhysicsFidelity,
  type PlanetId
} from "@adventure-lab/physics";
import type { Session } from "@supabase/supabase-js";
import { FbdHudPanel } from "./components/FbdHudPanel";
import { ParentAuthModal } from "./components/ParentAuthModal";
import {
  SolveThenSendPanel,
  type LabRunOutcome
} from "./components/SolveThenSendPanel";
import { LabScene, type LabTelemetry } from "./scene/LabScene";
import {
  ATLAS_URL,
  addLocalExplorer,
  getActiveExplorerId,
  getMastery,
  isCloudSyncEnabled,
  listExplorers,
  loadExplorersForSession,
  loadMasteryForSession,
  recordAttemptForSession,
  setActiveExplorerId,
  type ExplorerProfile,
  type LabSkillMastery
} from "./services/labMastery";
import {
  getInitialSession,
  signOutParent,
  subscribeAuthSession
} from "./suite/supabaseClient";

type AppView = "hub" | "lab";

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

interface PlayableGameCard {
  id: string;
  name: string;
  emoji: string;
  url: string;
  tagline: string;
  highlights: string;
  accent: string;
  badge: string;
  tags: readonly string[];
}

const PLAYABLE_GAMES: readonly PlayableGameCard[] = [
  {
    id: "swell-lab",
    name: "SwellLab",
    emoji: "🌊",
    url: "https://noertker.github.io/swell-lab/",
    tagline: "Surf & Ocean Wave Simulator",
    highlights:
      "Custom surfboard shaping room, 30 ft swells, Mavericks / Huntington / San O presets, sharks, sea lions & earnable Dolphin Escort Pod!",
    accent: "game-swell",
    badge: "Ocean Sim",
    tags: [
      "30 ft Swells",
      "Board Shaping Room",
      "Mavericks · Huntington · San O",
      "Dolphin Escort Pod"
    ]
  },
  {
    id: "snow-lab",
    name: "SnowLab",
    emoji: "🏔️",
    url: "https://noertker.github.io/snow-lab/",
    tagline: "Big Mountain, Terrain Park & Arcade Ski/Snowboard",
    highlights:
      "Ride bears & moose, freeze bears with snowballs, rescue Jerrys, Porcupine Snowmobile rescue, rail-to-rail transfers, creek log grinds & full run replays!",
    accent: "game-snow",
    badge: "Alpine Arcade",
    tags: [
      "Ride Bears & Moose",
      "Snowball Freeze",
      "Porcupine Snowmobile",
      "Full Run Replays"
    ]
  },
  {
    id: "bike-lab",
    name: "Bike Lab",
    emoji: "🚵",
    url: "https://noertker.github.io/bike-lab/",
    tagline: "Red Bull Rampage, Red Rock Spine & Jump Designer",
    highlights:
      "Pure gravity downhill, hydraulic disc brakes, 12.5m Spine Mega Drop, 360° Flatspin Bike Kick-Outs & interactive Jump/Drop Kinematics Designer!",
    accent: "game-bike",
    badge: "Freeride MTB",
    tags: [
      "12.5m Mega Drop",
      "360° Flatspins",
      "Hydraulic Disc Brakes",
      "Jump Kinematics Designer"
    ]
  },
  {
    id: "snowflake-story",
    name: "Snowflake and the Prisoners",
    emoji: "🐺",
    url: "https://noertker.github.io/snowflake-story/",
    tagline: "5-Level 3D Story Adventure",
    highlights:
      "Play as Snowflake the grey husky, saw jail bars, blast 24/7 cameras with Marshy's Cookie Bombs, befriend Voyage the wise owl & drop with 50 fake parachutes!",
    accent: "game-snowflake",
    badge: "Story Adventure",
    tags: [
      "5 Story Levels",
      "Marshy's Cookie Bombs",
      "Voyage the Wise Owl",
      "50 Fake Parachutes"
    ]
  },
  {
    id: "skate-lab",
    name: "Skate Lab",
    emoji: "🛹",
    url: "https://noertker.github.io/skate-lab/",
    tagline: "3D Street Plaza & Arcade Skateboarding",
    highlights:
      "Kickflips, 360° grinds, manuals, stairs & realistic impulse-momentum ollie physics!",
    accent: "game-skate",
    badge: "Street Skate",
    tags: [
      "Kickflips & 360° Grinds",
      "Manuals & Stairs",
      "3D Street Plaza",
      "Impulse-Momentum Ollies"
    ]
  }
];

const SPORT_ICON: Record<ChallengeSport, string> = {
  skate: "🛹",
  snow: "🏔️",
  surf: "🌊",
  bike: "🚵"
};

function getChallengeIcon(challenge: ChallengeSpec): string {
  if (challenge.id === "bike-fraction-bridge") return "🌉";
  if (challenge.id === "snow-algebra-gondola") return "⚖️";
  return SPORT_ICON[challenge.sport];
}

const SPORT_LABEL: Record<ChallengeSport, string> = {
  skate: "Skate Lab",
  snow: "SnowLab",
  surf: "SwellLab",
  bike: "Bike Lab"
};

const SPORT_FULL_GAME: Record<ChallengeSport, { name: string; url: string }> = {
  skate: { name: "Skate Lab", url: "https://noertker.github.io/skate-lab/" },
  snow: { name: "SnowLab", url: "https://noertker.github.io/snow-lab/" },
  surf: { name: "SwellLab", url: "https://noertker.github.io/swell-lab/" },
  bike: { name: "Bike Lab", url: "https://noertker.github.io/bike-lab/" }
};

const TIER_STORAGE_KEY = "gravity-lab-tier";

function loadSavedTier(): LearningTier {
  try {
    const raw = window.localStorage.getItem(TIER_STORAGE_KEY);
    if (
      raw === "elementary" ||
      raw === "middle" ||
      raw === "high" ||
      raw === "college"
    ) {
      return raw;
    }
  } catch {
    // Ignore storage read errors in restricted contexts
  }
  return "middle";
}

export const App: React.FC = () => {
  const [view, setView] = useState<AppView>("hub");
  const [challengeId, setChallengeId] =
    useState<ChallengeId>("skate-10-stair-gap");
  const [learningTier, setLearningTier] = useState<LearningTier>(loadSavedTier);
  const [streakCount, setStreakCount] = useState(0);
  const [missCount, setMissCount] = useState(0);
  const lastProcessedOutcomeRef = useRef<LabRunOutcome | null>(null);
  const lastRecordedSendNonceRef = useRef<number>(0);

  // Roadschool Atlas Contract v1 — Dual-Mode Auth, Explorers & Mastery (Cloud when enabled + signed in, Local Guest otherwise)
  const [authSession, setAuthSession] = useState<Session | null>(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [syncNotice, setSyncNotice] = useState<string | null>(null);
  const [explorers, setExplorers] = useState<ExplorerProfile[]>(() =>
    listExplorers()
  );
  const [activeExplorerId, setActiveExplorerIdState] = useState<string>(() =>
    getActiveExplorerId()
  );
  const [masteryList, setMasteryList] = useState<LabSkillMastery[]>(() =>
    getMastery(getActiveExplorerId())
  );
  const [explorerMenuOpen, setExplorerMenuOpen] = useState(false);
  const [newExplorerName, setNewExplorerName] = useState("");
  const explorerMenuRef = useRef<HTMLDivElement | null>(null);
  const authSessionRef = useRef<Session | null>(null);
  authSessionRef.current = authSession;

  // Dynamic Parametric Problem Generator state
  // problemSeed === 0 => canonical CHALLENGES[challengeId]; > 0 => generateDynamicChallenge(...)
  const [problemSeed, setProblemSeed] = useState<number>(0);
  const [seedMastery, setSeedMastery] = useState<number>(0);
  const [problemNumber, setProblemNumber] = useState<number>(1);
  const [usedHint, setUsedHint] = useState<boolean>(false);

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
  const [vectorsVisible, setVectorsVisible] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [frozen, setFrozen] = useState(false);
  const [selectedForceId, setSelectedForceId] = useState<string | null>(null);

  const [sendNonce, setSendNonce] = useState(0);
  const [resetNonce, setResetNonce] = useState(0);
  const [scrubNonce, setScrubNonce] = useState(0);
  const [scrubNormalized, setScrubNormalized] = useState(1);

  const [telemetry, setTelemetry] = useState<LabTelemetry>(INITIAL_TELEMETRY);

  const masteryBySkillId = useMemo(() => {
    const map = new Map<string, LabSkillMastery>();
    for (const m of masteryList) {
      map.set(m.skill_id, m);
    }
    return map;
  }, [masteryList]);

  const activeExplorer = useMemo(
    () => explorers.find((e) => e.id === activeExplorerId) ?? explorers[0],
    [explorers, activeExplorerId]
  );

  const activeChallenge: ChallengeSpec = useMemo(() => {
    if (problemSeed === 0) {
      return CHALLENGES[challengeId];
    }
    return generateDynamicChallenge(
      challengeId,
      learningTier,
      seedMastery,
      problemSeed
    );
  }, [challengeId, learningTier, problemSeed, seedMastery]);

  const currentSkillMastery = masteryBySkillId.get(activeChallenge.skillId);
  const currentMasteryScore = currentSkillMastery?.mastery_score ?? 0;
  const currentMasteryStreak = currentSkillMastery?.streak ?? 0;

  const currentGuess = guesses[challengeId];
  const activeTierMeta = getLearningTierMeta(learningTier);
  const activeFullGame = SPORT_FULL_GAME[activeChallenge.sport];

  // Keep refs synced for telemetry callback (avoids re-binding LabScene callback every render)
  const activeChallengeRef = useRef<ChallengeSpec>(activeChallenge);
  const activeExplorerIdRef = useRef<string>(activeExplorerId);
  const learningTierRef = useRef<LearningTier>(learningTier);
  const usedHintRef = useRef<boolean>(usedHint);
  const sendNonceRef = useRef<number>(sendNonce);
  const planetIdRef = useRef<PlanetId>(planetId);

  useEffect(() => {
    activeChallengeRef.current = activeChallenge;
    activeExplorerIdRef.current = activeExplorerId;
    learningTierRef.current = learningTier;
    usedHintRef.current = usedHint;
    sendNonceRef.current = sendNonce;
    planetIdRef.current = planetId;
  }, [
    activeChallenge,
    activeExplorerId,
    learningTier,
    usedHint,
    sendNonce,
    planetId
  ]);

  // Keep slider value inside activeChallenge's dynamic [min, max] if tier changes while on a generated problem
  useEffect(() => {
    setGuesses((prev) => {
      const cur = prev[activeChallenge.id];
      if (
        !Number.isFinite(cur) ||
        cur < activeChallenge.min ||
        cur > activeChallenge.max
      ) {
        return { ...prev, [activeChallenge.id]: activeChallenge.defaultGuess };
      }
      return prev;
    });
  }, [activeChallenge]);

  // Subscribe to Roadschool Atlas PKCE auth session when cloud sync env flag is enabled
  useEffect(() => {
    if (!isCloudSyncEnabled) return;
    let active = true;
    getInitialSession().then((s) => {
      if (active) setAuthSession(s);
    });
    const unsub = subscribeAuthSession((s) => {
      if (active) setAuthSession(s);
    });
    return () => {
      active = false;
      unsub();
    };
  }, []);

  // Refresh explorers & mastery whenever auth session changes
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const list = await loadExplorersForSession(authSession);
        if (cancelled) return;
        setExplorers(list);
        const nextId = getActiveExplorerId(list);
        setActiveExplorerIdState(nextId);
        if (nextId) {
          const m = await loadMasteryForSession(authSession, nextId);
          if (!cancelled) setMasteryList(m);
        } else {
          setMasteryList([]);
        }
        setSyncNotice(null);
      } catch (err) {
        if (!cancelled) {
          setSyncNotice(
            err instanceof Error
              ? err.message
              : "Could not load Roadschool Atlas family explorers."
          );
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [authSession]);

  // Close explorer popover on outside click or Escape
  useEffect(() => {
    if (!explorerMenuOpen) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (
        explorerMenuRef.current &&
        !explorerMenuRef.current.contains(e.target as Node)
      ) {
        setExplorerMenuOpen(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExplorerMenuOpen(false);
    };
    window.addEventListener("mousedown", handleClickOutside);
    window.addEventListener("keydown", handleKey);
    return () => {
      window.removeEventListener("mousedown", handleClickOutside);
      window.removeEventListener("keydown", handleKey);
    };
  }, [explorerMenuOpen]);

  useEffect(() => {
    try {
      window.localStorage.setItem(TIER_STORAGE_KEY, learningTier);
    } catch {
      // Ignore storage write errors
    }
  }, [learningTier]);

  const handleSwitchExplorer = useCallback(
    (id: string) => {
      setActiveExplorerId(id);
      setActiveExplorerIdState(id);
      setExplorerMenuOpen(false);
      loadMasteryForSession(authSessionRef.current, id)
        .then((rows) => setMasteryList(rows))
        .catch(() => {});
    },
    []
  );

  const handleAddExplorer = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      const trimmed = newExplorerName.trim();
      if (!trimmed) return;
      const created = addLocalExplorer(trimmed);
      setExplorers(listExplorers());
      setActiveExplorerIdState(created.id);
      setMasteryList(getMastery(created.id));
      setNewExplorerName("");
      setExplorerMenuOpen(false);
    },
    [newExplorerName]
  );

  const handleChangeTier = useCallback((tier: LearningTier) => {
    setLearningTier(tier);
    setMissCount(0);
  }, []);

  const handleSelectChallenge = useCallback(
    (id: ChallengeId, preservePlanet = false) => {
      setChallengeId(id);
      setProblemSeed(0);
      setSeedMastery(0);
      setProblemNumber(1);
      setUsedHint(false);
      setMissCount(0);
      setFrozen(false);
      setSelectedForceId(null);
      setGuesses((prev) => ({ ...prev, [id]: CHALLENGES[id].defaultGuess }));
      if (!preservePlanet && id !== "skate-planet-ollie") {
        setPlanetId("earth");
      }
      setView("lab");
    },
    []
  );

  const handleNewProblem = useCallback(() => {
    const nextSeed =
      problemSeed === 0
        ? (Date.now() % 90000) + 1000
        : problemSeed + 1 + (Date.now() % 97);
    const snapshotMastery = currentMasteryScore;
    const nextChallenge = generateDynamicChallenge(
      challengeId,
      learningTier,
      snapshotMastery,
      nextSeed
    );
    setProblemSeed(nextSeed);
    setSeedMastery(snapshotMastery);
    setProblemNumber((n) => n + 1);
    setUsedHint(false);
    setMissCount(0);
    setFrozen(false);
    setGuesses((prev) => ({
      ...prev,
      [challengeId]: nextChallenge.defaultGuess
    }));
    setResetNonce((n) => n + 1);
  }, [challengeId, currentMasteryScore, learningTier, problemSeed]);

  const handleUsedHint = useCallback(() => {
    setUsedHint(true);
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
    if (!outcome) {
      lastProcessedOutcomeRef.current = null;
      return;
    }
    if (outcome !== lastProcessedOutcomeRef.current) {
      lastProcessedOutcomeRef.current = outcome;
      if (outcome.evaluation.passed) {
        setStreakCount((s) => s + 1);
        setMissCount(0);
      } else {
        setStreakCount(0);
        setMissCount((m) => m + 1);
      }
      if (outcome.evaluation.stars > 0) {
        setBestStars((prev) => {
          const cur = prev[outcome.challengeId] ?? 0;
          if (outcome.evaluation.stars > cur) {
            return { ...prev, [outcome.challengeId]: outcome.evaluation.stars };
          }
          return prev;
        });
      }
    }

    // Record Contract v1 attempt once per completed simulation run (deduplicated per sendNonce!)
    const currentSendNonce = sendNonceRef.current;
    const ch = activeChallengeRef.current;
    if (
      next.status === "finished" &&
      currentSendNonce > 0 &&
      lastRecordedSendNonceRef.current !== currentSendNonce &&
      outcome.challengeId === ch.id
    ) {
      lastRecordedSendNonceRef.current = currentSendNonce;
      const ev = outcome.evaluation;
      const explorerId = activeExplorerIdRef.current;
      if (explorerId) {
        recordAttemptForSession(authSessionRef.current, {
          explorer_id: explorerId,
          experiment_id: ch.experimentId,
          skill_id: ch.skillId,
          tier: learningTierRef.current,
          params_json: {
            ...ch.params,
            ...(ch.id === "skate-planet-ollie"
              ? { planetId: planetIdRef.current }
              : {})
          },
          user_answer: String(ev.userValue),
          exact_answer: String(ev.exactAnswer),
          error_pct: ev.errorPct,
          used_hint: usedHintRef.current,
          passed: ev.passed
        })
          .then((updatedMastery) => {
            setMasteryList(updatedMastery);
            setSyncNotice(null);
          })
          .catch((err) => {
            setSyncNotice(
              err instanceof Error
                ? err.message
                : "Could not sync attempt to Roadschool Atlas."
            );
          });
      }
    }
  }, []);

  // Global keyboard shortcuts (active in 3D Physics Lab): [V] Force Vectors, [T] Freeze-Frame, [R] Reset
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (view !== "lab") return;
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
  }, [view]);

  const totalStarsEarned = CHALLENGE_LIST.reduce(
    (sum, c) => sum + (bestStars[c.id] ?? 0),
    0
  );
  const maxStars = CHALLENGE_LIST.length * 3;

  const scrollToSection = useCallback((sectionId: string) => {
    const el = document.getElementById(sectionId);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, []);

  return (
    <div className="app-shell">
      {/* Top Adventure Lab Navigation & Global STEM Bar */}
      <header className="top-bar">
        <button
          type="button"
          className="brand-group brand-btn"
          onClick={() => setView("hub")}
          title="Go to Adventure Lab Portal"
        >
          <div className="brand-logo" aria-hidden="true">
            🧭
          </div>
          <div className="brand-text">
            <span className="brand-title">ADVENTURE LAB</span>
            <span className="brand-subtitle">3D STORIES, GAMES &amp; PHYSICS LAB</span>
          </div>
        </button>

        {/* View Tabs */}
        <nav className="view-tabs" aria-label="Primary Navigation">
          <button
            type="button"
            className={`view-tab ${view === "hub" ? "active" : ""}`}
            onClick={() => setView("hub")}
          >
            🎮 Games &amp; Portal
          </button>
          <button
            type="button"
            className={`view-tab ${view === "lab" ? "active" : ""}`}
            onClick={() => setView("lab")}
          >
            🧪 3D Physics Lab
          </button>
        </nav>

        {/* Right Controls: Clean minimal toolbar in Lab view, Star Counter + Lab CTA in Portal view + Explorer Picker */}
        <div className="top-bar-right">
          {view === "lab" ? (
            <div className="stem-toolbar">
              {/* Compact Experiment Switcher Dropdown (replaces giant 7-tab second row!) */}
              <label className="planet-select-wrap" title="Switch 3D Experiment">
                <span className="sr-only">Switch Experiment</span>
                <select
                  className="planet-select challenge-dropdown"
                  value={challengeId}
                  onChange={(e) =>
                    handleSelectChallenge(e.target.value as ChallengeId)
                  }
                >
                  {CHALLENGE_LIST.map((c) => {
                    const earned = bestStars[c.id] ?? 0;
                    return (
                      <option key={c.id} value={c.id}>
                        {getChallengeIcon(c)} {c.title}
                        {earned > 0 ? ` (${"★".repeat(earned)})` : ""}
                      </option>
                    );
                  })}
                </select>
              </label>

              <button
                type="button"
                className={`toolbar-pill ${vectorsVisible ? "on" : ""}`}
                onClick={() => setVectorsVisible((v) => !v)}
                title="Toggle 3D Force Arrows (V)"
              >
                <span className="pill-key">V</span> Force Arrows{" "}
                <strong>{vectorsVisible ? "ON" : "OFF"}</strong>
              </button>

              <button
                type="button"
                className={`toolbar-pill ${inspectorOpen ? "on" : ""}`}
                onClick={() => setInspectorOpen((o) => !o)}
                title="Open Detailed Physics Inspector (Free-Body Diagram, Energy & Slow-Mo Replay)"
              >
                🔬 Inspector <strong>{inspectorOpen ? "ON" : "OFF"}</strong>
              </button>

              {inspectorOpen && (
                <>
                  <button
                    type="button"
                    className={`toolbar-pill ${frozen ? "frozen" : ""}`}
                    onClick={handleToggleFreeze}
                    title="Toggle Freeze-Frame Pause (T)"
                  >
                    <span className="pill-key">T</span>{" "}
                    {frozen ? "Frozen" : "Freeze"}
                  </button>

                  <div
                    className="fidelity-switch"
                    role="group"
                    aria-label="Physics Fidelity"
                  >
                    <button
                      type="button"
                      className={`fidelity-btn ${fidelity === "textbook" ? "active" : ""}`}
                      onClick={() => setFidelity("textbook")}
                      title="Idealized Textbook Physics"
                    >
                      Textbook
                    </button>
                    <button
                      type="button"
                      className={`fidelity-btn ${fidelity === "arcade" ? "active" : ""}`}
                      onClick={() => setFidelity("arcade")}
                      title="Real-World Drag & Friction"
                    >
                      Real Drag
                    </button>
                  </div>

                  <label
                    className="planet-select-wrap"
                    title="Select Planetary Gravity"
                  >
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
                </>
              )}
            </div>
          ) : (
            <div className="portal-header-actions">
              <div
                className="header-stars-pill"
                title="STEM Experiment Stars Earned"
              >
                <span className="header-star-icon">★</span>
                <strong>
                  {totalStarsEarned} / {maxStars}
                </strong>
                <span>Lab Stars</span>
              </div>
              <button
                type="button"
                className="header-lab-cta"
                onClick={() => setView("lab")}
              >
                🧪 Open 3D Lab →
              </button>
            </div>
          )}

          {/* Compact Roadschool Atlas Explorer Switcher Pill (visible in both Portal & Lab views!) */}
          <div className="explorer-picker-wrap" ref={explorerMenuRef}>
            <button
              type="button"
              className={`explorer-pill-btn ${explorerMenuOpen ? "open" : ""}`}
              onClick={() => setExplorerMenuOpen((o) => !o)}
              aria-expanded={explorerMenuOpen}
              aria-haspopup="dialog"
              title="Switch Explorer Profile"
            >
              <span aria-hidden="true">👤</span>
              <span className="explorer-pill-name">
                {activeExplorer?.name ?? "Explorer"}
              </span>
              <span className="explorer-pill-caret" aria-hidden="true">
                ▾
              </span>
            </button>

            {explorerMenuOpen && (
              <div
                className="explorer-popover"
                role="dialog"
                aria-label="Explorer Profile Switcher"
              >
                <div className="explorer-popover-head">
                  <span>Who&apos;s Playing?</span>
                  <span
                    className={`explorer-mode-tag ${
                      isCloudSyncEnabled && authSession ? "synced" : ""
                    }`}
                  >
                    {isCloudSyncEnabled && authSession
                      ? "☁️ Cloud Synced"
                      : "Local Guest"}
                  </span>
                </div>

                {syncNotice && (
                  <div className="explorer-sync-error">{syncNotice}</div>
                )}

                <div className="explorer-list">
                  {explorers.length === 0 && isCloudSyncEnabled && authSession ? (
                    <p className="explorer-empty-note">
                      No children found on this Roadschool Atlas account yet.
                      Add a child in Roadschool Atlas to track progress!
                    </p>
                  ) : (
                    explorers.map((exp) => {
                      const isActive = exp.id === activeExplorerId;
                      return (
                        <button
                          key={exp.id}
                          type="button"
                          className={`explorer-row-btn ${isActive ? "active" : ""}`}
                          onClick={() => handleSwitchExplorer(exp.id)}
                        >
                          <span
                            className="explorer-row-avatar"
                            aria-hidden="true"
                          >
                            {exp.avatar}
                          </span>
                          <span className="explorer-row-name">{exp.name}</span>
                          {isActive && (
                            <span
                              className="explorer-row-check"
                              aria-hidden="true"
                            >
                              ✓
                            </span>
                          )}
                        </button>
                      );
                    })
                  )}
                </div>

                {!(isCloudSyncEnabled && authSession) && (
                  <form
                    className="explorer-add-form"
                    onSubmit={handleAddExplorer}
                  >
                    <input
                      type="text"
                      className="explorer-add-input"
                      placeholder="+ Add Guest Explorer"
                      maxLength={24}
                      value={newExplorerName}
                      onChange={(e) => setNewExplorerName(e.target.value)}
                    />
                    <button
                      type="submit"
                      className="explorer-add-submit"
                      disabled={!newExplorerName.trim()}
                    >
                      + Add
                    </button>
                  </form>
                )}

                <div className="explorer-popover-footer">
                  {isCloudSyncEnabled ? (
                    authSession ? (
                      <div className="explorer-cloud-actions">
                        <a
                          href={ATLAS_URL}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="explorer-atlas-link"
                        >
                          🧭 Manage Children ↗
                        </a>
                        <button
                          type="button"
                          className="explorer-signout-btn"
                          onClick={() => {
                            signOutParent().catch(() => {});
                            setExplorerMenuOpen(false);
                          }}
                        >
                          Sign Out
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        className="explorer-signin-btn"
                        onClick={() => {
                          setExplorerMenuOpen(false);
                          setAuthModalOpen(true);
                        }}
                      >
                        🔑 Parent Sign-In (Roadschool Atlas)
                      </button>
                    )
                  ) : (
                    <>
                      <a
                        href={ATLAS_URL}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="explorer-atlas-link"
                      >
                        🧭 Roadschool Atlas ↗
                      </a>
                      <p className="explorer-sync-note">
                        Guest Mode active · Cloud family sync activates on
                        adventure.roadschoolatlas.com
                      </p>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Workspace Area — WebGPU Canvas stays mounted underneath to avoid context churn */}
      <main className="workspace">
        {/* Full-Bleed 3D WebGPU Stage */}
        <div className="stage-container">
          <LabScene
            challenge={activeChallenge}
            challengeId={challengeId}
            learningTier={learningTier}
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

          {/* Clean Floating Walkthrough Card + Optional Physics Inspector in 3D Lab View */}
          {view === "lab" && (
            <>
              <SolveThenSendPanel
                challenge={activeChallenge}
                learningTier={learningTier}
                onChangeTier={handleChangeTier}
                userValue={currentGuess}
                onChangeValue={handleGuessChange}
                planetId={planetId}
                onChangePlanet={setPlanetId}
                status={telemetry.status}
                outcome={telemetry.outcome}
                streakCount={streakCount}
                missCount={missCount}
                masteryScore={currentMasteryScore}
                masteryStreak={currentMasteryStreak}
                problemNumber={problemNumber}
                fullGameUrl={activeFullGame.url}
                fullGameName={activeFullGame.name}
                inspectorOpen={inspectorOpen}
                onToggleInspector={() => setInspectorOpen((o) => !o)}
                onUsedHint={handleUsedHint}
                onNewProblem={handleNewProblem}
                onSendIt={handleSendIt}
                onReset={handleReset}
                onNextChallenge={handleNextChallenge}
              />

              {inspectorOpen && (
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
              )}
            </>
          )}

          {/* Unified Adventure Lab Games, Stories & Guided 3D Physics Experiments Portal */}
          {view === "hub" && (
            <section
              className="hub-overlay"
              aria-label="Adventure Lab Games, Stories and Guided 3D Physics Experiments Portal"
            >
              <div className="hub-inner">
                {/* Vibrant Welcome Hero */}
                <div className="hub-hero">
                  <div className="hub-hero-copy">
                    <span className="hub-eyebrow">
                      🧭 ADVENTURE LAB · 3D STORIES, GAMES &amp; GRAVITY PHYSICS LAB
                    </span>
                    <h1 className="hub-heading">
                      Play 3D Adventures. Master Real Physics!
                    </h1>
                    <p className="hub-subheading">
                      Launch straight into 5 custom-built 3D browser games — from
                      surfing 30 ft ocean barrels and riding mountain bears to
                      stomp-landing canyon mega-drops and rescuing prisoners with
                      Snowflake — then dive into {CHALLENGE_LIST.length} guided
                      3D physics experiments tailored from Elementary to College!
                    </p>
                    <div className="hero-actions">
                      <button
                        type="button"
                        className="hero-btn hero-btn-primary"
                        onClick={() => scrollToSection("games-section")}
                      >
                        🎮 Play 5 Games Now
                      </button>
                      <button
                        type="button"
                        className="hero-btn hero-btn-secondary"
                        onClick={() => scrollToSection("experiments-section")}
                      >
                        🧪 Explore {CHALLENGE_LIST.length} Guided Experiments
                      </button>
                    </div>
                  </div>

                  <div className="hub-progress-card">
                    <div className="hero-stat-row">
                      <div className="hero-stat">
                        <strong>5</strong>
                        <span>3D Games</span>
                      </div>
                      <div className="hero-stat-divider" aria-hidden="true" />
                      <div className="hero-stat">
                        <strong>{CHALLENGE_LIST.length}</strong>
                        <span>Physics Labs</span>
                      </div>
                    </div>
                    <div className="progress-divider" />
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
                      Launch 3D Physics Lab →
                    </button>
                  </div>
                </div>

                {/* ============================================================
                    SECTION 1: Playable 3D Games (Play Now!)
                   ============================================================ */}
                <div id="games-section" className="portal-section">
                  <div className="section-banner">
                    <div>
                      <span className="section-kicker kicker-games">
                        🎮 SECTION 1 · PLAY NOW IN YOUR BROWSER
                      </span>
                      <h2 className="section-heading">
                        Playable 3D Games (Play Now!)
                      </h2>
                      <p className="section-desc">
                        Every game runs live in 3D right in your browser — pick
                        your world and click <strong>Play Game</strong>!
                      </p>
                    </div>
                    <span className="section-count-pill">
                      5 Games Live · Free to Play
                    </span>
                  </div>

                  <div className="games-grid">
                    {PLAYABLE_GAMES.map((game) => (
                      <article
                        key={game.id}
                        className={`game-card ${game.accent}`}
                      >
                        <div className="game-card-banner">
                          <div className="game-emoji-bubble" aria-hidden="true">
                            {game.emoji}
                          </div>
                          <div className="game-banner-meta">
                            <div className="game-badge-row">
                              <span className="game-live-dot" />
                              <span className="game-badge-text">
                                {game.badge}
                              </span>
                            </div>
                            <h3 className="game-card-title">{game.name}</h3>
                            <p className="game-card-tagline">{game.tagline}</p>
                          </div>
                        </div>

                        <div className="game-card-body">
                          <p className="game-card-desc">{game.highlights}</p>

                          <div className="game-tags">
                            {game.tags.map((tag) => (
                              <span key={tag} className="game-tag">
                                {tag}
                              </span>
                            ))}
                          </div>

                          <a
                            href={game.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="play-game-btn"
                          >
                            <span className="play-tri" aria-hidden="true">
                              ▶
                            </span>
                            <span>Play Game</span>
                            <span className="play-ext" aria-hidden="true">
                              ↗
                            </span>
                          </a>
                        </div>
                      </article>
                    ))}
                  </div>
                </div>

                {/* ============================================================
                    SECTION 2: Guided 3D Physics Experiments (4-Tier Solve-Then-Send Lab)
                   ============================================================ */}
                <div id="experiments-section" className="portal-section">
                  <div className="section-banner">
                    <div>
                      <span className="section-kicker kicker-lab">
                        🧪 SECTION 2 · 4-TIER GUIDED 3D PHYSICS LAB
                      </span>
                      <h2 className="section-heading">
                        Guided 3D Physics Experiments
                      </h2>
                      <p className="section-desc">
                        Pick your math level below and click any of the{" "}
                        <strong>{CHALLENGE_LIST.length} experiments</strong> to
                        launch straight into step-by-step guided coaching, live
                        3D Force Vectors, and planetary gravity testing!
                      </p>
                    </div>
                    <button
                      type="button"
                      className="section-cta-btn"
                      onClick={() => setView("lab")}
                    >
                      Open Full 3D Lab →
                    </button>
                  </div>

                  {/* Pick Your Math Level — 4-Tier Selector Bar */}
                  <div
                    className="portal-tier-bar"
                    role="group"
                    aria-label="Pick Your Math Level"
                  >
                    <div className="portal-tier-heading">
                      <span className="portal-tier-kicker">
                        🎯 PICK YOUR MATH LEVEL
                      </span>
                      <span className="portal-tier-active-desc">
                        {activeTierMeta.emoji} {activeTierMeta.label} (
                        {activeTierMeta.gradeBand}) — {activeTierMeta.shortDesc}
                      </span>
                    </div>
                    <div className="portal-tier-pills">
                      {LEARNING_TIERS.map((t) => {
                        const active = t.id === learningTier;
                        return (
                          <button
                            key={t.id}
                            type="button"
                            className={`portal-tier-pill ${active ? "active" : ""}`}
                            onClick={() => handleChangeTier(t.id)}
                          >
                            <span className="portal-tier-emoji" aria-hidden="true">
                              {t.emoji}
                            </span>
                            <span className="portal-tier-meta">
                              <strong>{t.label}</strong>
                              <small>{t.gradeBand}</small>
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Interactive STEM Lab Capabilities & Planetary Gravity Picker */}
                  <div className="lab-features-bar">
                    <div className="lab-feature-chips">
                      <span className="lab-feature-chip">
                        <kbd>V</kbd> Live 3D Force Vectors
                      </span>
                      <span className="lab-feature-chip">
                        <kbd>T</kbd> Freeze-Frame &amp; Free-Body Diagrams
                      </span>
                      <span className="lab-feature-chip">
                        ⚡ Mechanical Energy Meter
                      </span>
                    </div>

                    <div
                      className="portal-planet-picker"
                      role="group"
                      aria-label="Choose Planetary Gravity for 3D Lab"
                    >
                      <span className="planet-picker-label">Gravity:</span>
                      {PLANET_LIST.map((p) => (
                        <button
                          key={p.id}
                          type="button"
                          className={`portal-planet-btn ${planetId === p.id ? "active" : ""}`}
                          onClick={() => setPlanetId(p.id)}
                          title={`${p.label} gravity (${p.gravityMs2.toFixed(2)} m/s²)`}
                        >
                          <span>{p.emoji}</span>
                          <span>{p.label}</span>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* All 9 Built-In Guided 3D Physics & Adventure Math Experiments */}
                  <div className="experiments-grid">
                    {CHALLENGE_LIST.map((ch) => {
                      const stars = bestStars[ch.id] ?? 0;
                      const tierGuided = ch.guidedByTier[learningTier];
                      const skillMastery = masteryBySkillId.get(ch.skillId);
                      const chIcon = getChallengeIcon(ch);
                      return (
                        <article
                          key={ch.id}
                          className={`experiment-card exp-${ch.sport}`}
                        >
                          <div className="experiment-top">
                            <span
                              className={`exp-sport-pill sport-${ch.sport}`}
                            >
                              {chIcon} {SPORT_LABEL[ch.sport]}
                            </span>
                            <span className="exp-tier-pill">
                              {activeTierMeta.emoji} {activeTierMeta.label}
                            </span>
                            <span
                              className="exp-stars"
                              aria-label={`${stars} of 3 stars earned`}
                            >
                              {[1, 2, 3].map((n) => (
                                <span
                                  key={n}
                                  className={
                                    n <= stars ? "exp-star-on" : "exp-star-off"
                                  }
                                >
                                  ★
                                </span>
                              ))}
                            </span>
                          </div>

                          <h3 className="experiment-title">{ch.title}</h3>
                          <p className="experiment-prompt">
                            {tierGuided.prompt}
                          </p>

                          <div className="experiment-formula">
                            <code>{tierGuided.formula}</code>
                          </div>

                          {skillMastery && skillMastery.attempts > 0 && (
                            <div className="exp-mastery-box">
                              <div className="exp-mastery-head">
                                <span className="exp-mastery-score">
                                  Mastery{" "}
                                  <strong>{skillMastery.mastery_score}/100</strong>
                                </span>
                                {skillMastery.streak > 0 && (
                                  <span
                                    className="exp-mastery-streak"
                                    title="Consecutive hint-free passes"
                                  >
                                    🔥 {skillMastery.streak}
                                  </span>
                                )}
                              </div>
                              <div
                                className="exp-mastery-track"
                                aria-hidden="true"
                              >
                                <div
                                  className="exp-mastery-fill"
                                  style={{
                                    width: `${Math.min(100, Math.max(4, skillMastery.mastery_score))}%`
                                  }}
                                />
                              </div>
                            </div>
                          )}

                          <button
                            type="button"
                            className="experiment-launch-btn"
                            onClick={() => handleSelectChallenge(ch.id, true)}
                          >
                            <span>
                              {activeTierMeta.emoji} Start Guided Experiment
                            </span>
                            <span aria-hidden="true">→</span>
                          </button>
                        </article>
                      );
                    })}
                  </div>
                </div>

                {/* Portal Footer */}
                <footer className="hub-footer">
                  <span>
                    🧭 <strong>Adventure Lab</strong> — Kids&apos; 3D Adventure Stories, Action Sports &amp; Deterministic 120 Hz
                    Physics &amp; 3D Action Games
                  </span>
                  <span className="hub-footer-keys">
                    Lab Shortcuts: <kbd>V</kbd> Force Vectors · <kbd>T</kbd>{" "}
                    Freeze-Frame · <kbd>R</kbd> Reset
                  </span>
                </footer>
              </div>
            </section>
          )}
        </div>
      </main>

      <ParentAuthModal
        open={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
      />
    </div>
  );
};

export default App;
