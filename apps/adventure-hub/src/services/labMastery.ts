/**
 * Roadschool Atlas Suite Contract (v1) — Local Guest Mastery Mirror & Progress Store
 *
 * Strictly implements the exact data shapes, slug validation, and EMA mastery formula
 * defined in `docs/SUITE_CONTRACT.md`:
 *   - Value: 100 for a pass without a hint, 60 for a pass with a hint, 0 for a miss.
 *   - Score: round(0.8 * previous + 0.2 * value), clamped 0..100.
 *   - Streak: counts consecutive passes WITHOUT a hint; resets to 0 on hint-pass or miss.
 *   - Tier: the tier of the latest attempt.
 *
 * Status: Roadschool Atlas's shared Supabase tables (`lab_problem_attempts`, `lab_skill_mastery`)
 * are proposed and NOT yet live in production. This module intentionally performs ZERO remote
 * Supabase writes and stores guest family progress in `localStorage` so it can be swapped 1-for-1
 * with the suite's shared `labMastery.ts` once the Roadschool Atlas migration runs.
 */

import type { LearningTier } from "@adventure-lab/physics";

export type LabId = "adventure" | "financial" | "music" | "atlas";

export const LAB_ID: LabId =
  (import.meta.env.VITE_LAB_ID as LabId | undefined) ?? "adventure";

export const ATLAS_URL: string =
  (import.meta.env.VITE_ATLAS_URL as string | undefined) ??
  "https://www.roadschoolatlas.com";

export const SLUG_REGEX = /^[a-z0-9][a-z0-9_.-]{0,63}$/;

export interface ExplorerProfile {
  id: string;
  name: string;
  avatar: string;
  isLocalGuest: boolean;
}

export interface LabAttemptInput {
  explorer_id: string;
  lab_id?: LabId;
  experiment_id: string;
  skill_id: string;
  tier: LearningTier;
  params_json: Record<string, unknown>;
  user_answer: string;
  exact_answer: string;
  error_pct: number | null;
  used_hint: boolean;
  passed: boolean;
}

export interface LabAttemptRecord extends LabAttemptInput {
  id: string;
  lab_id: LabId;
  created_at: string;
}

export interface LabSkillMastery {
  explorer_id: string;
  lab_id: LabId;
  skill_id: string;
  mastery_score: number; // 0..100
  current_tier: LearningTier;
  streak: number;
  attempts: number;
  updated_at: string;
}

const EXPLORERS_STORAGE_KEY = "roadschool-al-explorers-v1";
const ACTIVE_EXPLORER_KEY = "roadschool-al-active-explorer-v1";
const ATTEMPTS_STORAGE_KEY = "roadschool-al-attempts-v1";
const MASTERY_STORAGE_KEY = "roadschool-al-mastery-v1";

const DEFAULT_EXPLORER: ExplorerProfile = {
  id: "guest-explorer-1",
  name: "Guest Explorer",
  avatar: "🧭",
  isLocalGuest: true
};

const AVATAR_CHOICES = ["🧭", "🏄", "🏂", "🚵", "🛹", "🐺", "🦊", "🦉", "🚀", "⚡"];

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function writeJson<T>(key: string, value: T): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

function masteryMapKey(explorerId: string, labId: LabId, skillId: string): string {
  return `${explorerId}::${labId}::${skillId}`;
}

export function computeNextMasteryScore(
  previousScore: number,
  passed: boolean,
  usedHint: boolean
): number {
  const value = passed ? (usedHint ? 60 : 100) : 0;
  return Math.max(0, Math.min(100, Math.round(0.8 * previousScore + 0.2 * value)));
}

export function listExplorers(): ExplorerProfile[] {
  const saved = readJson<ExplorerProfile[]>(EXPLORERS_STORAGE_KEY, []);
  if (!Array.isArray(saved) || saved.length === 0) {
    writeJson(EXPLORERS_STORAGE_KEY, [DEFAULT_EXPLORER]);
    return [DEFAULT_EXPLORER];
  }
  return saved;
}

export function getActiveExplorerId(): string {
  const explorers = listExplorers();
  try {
    const savedId = window.localStorage.getItem(ACTIVE_EXPLORER_KEY);
    if (savedId && explorers.some((e) => e.id === savedId)) {
      return savedId;
    }
  } catch {
    // ignore
  }
  return explorers[0].id;
}

export function setActiveExplorerId(explorerId: string): void {
  try {
    window.localStorage.setItem(ACTIVE_EXPLORER_KEY, explorerId);
  } catch {
    // ignore
  }
}

export function addLocalExplorer(name: string, avatar?: string): ExplorerProfile {
  const trimmed = name.trim().slice(0, 24) || "Explorer";
  const explorers = listExplorers();
  const next: ExplorerProfile = {
    id: `guest-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    name: trimmed,
    avatar: avatar || AVATAR_CHOICES[explorers.length % AVATAR_CHOICES.length],
    isLocalGuest: true
  };
  const updated = [...explorers, next];
  writeJson(EXPLORERS_STORAGE_KEY, updated);
  setActiveExplorerId(next.id);
  return next;
}

export function getMastery(explorerId: string, labId: LabId = LAB_ID): LabSkillMastery[] {
  const allMap = readJson<Record<string, LabSkillMastery>>(MASTERY_STORAGE_KEY, {});
  return Object.values(allMap).filter(
    (m) => m.explorer_id === explorerId && m.lab_id === labId
  );
}

export function getSkillMastery(
  explorerId: string,
  skillId: string,
  labId: LabId = LAB_ID
): LabSkillMastery | null {
  const allMap = readJson<Record<string, LabSkillMastery>>(MASTERY_STORAGE_KEY, {});
  return allMap[masteryMapKey(explorerId, labId, skillId)] ?? null;
}

export function getRecentAttempts(
  explorerId: string,
  limit = 20,
  labId: LabId = LAB_ID
): LabAttemptRecord[] {
  const all = readJson<LabAttemptRecord[]>(ATTEMPTS_STORAGE_KEY, []);
  return all
    .filter((a) => a.explorer_id === explorerId && a.lab_id === labId)
    .slice(-limit)
    .reverse();
}

/**
 * Records an immutable attempt locally and updates the local mirror of `lab_skill_mastery`
 * using the exact Roadschool Atlas Contract v1 EMA formula.
 */
export function recordAttempt(input: LabAttemptInput): {
  attempt: LabAttemptRecord;
  mastery: LabSkillMastery;
} {
  const labId = input.lab_id ?? LAB_ID;
  if (!SLUG_REGEX.test(input.experiment_id)) {
    throw new Error(`Invalid contract experiment_id slug: "${input.experiment_id}"`);
  }
  if (!SLUG_REGEX.test(input.skill_id)) {
    throw new Error(`Invalid contract skill_id slug: "${input.skill_id}"`);
  }

  const nowIso = new Date().toISOString();
  const attempt: LabAttemptRecord = {
    id: `att-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    explorer_id: input.explorer_id,
    lab_id: labId,
    experiment_id: input.experiment_id,
    skill_id: input.skill_id,
    tier: input.tier,
    params_json: input.params_json,
    user_answer: input.user_answer.slice(0, 500),
    exact_answer: input.exact_answer.slice(0, 500),
    error_pct: input.error_pct !== null ? Math.max(0, Number(input.error_pct.toFixed(3))) : null,
    used_hint: Boolean(input.used_hint),
    passed: Boolean(input.passed),
    created_at: nowIso
  };

  // Append-only attempt log (keep latest 400 in localStorage)
  const existingAttempts = readJson<LabAttemptRecord[]>(ATTEMPTS_STORAGE_KEY, []);
  const nextAttempts = [...existingAttempts, attempt].slice(-400);
  writeJson(ATTEMPTS_STORAGE_KEY, nextAttempts);

  // Mirror DB-computed lab_skill_mastery trigger formula exactly
  const allMastery = readJson<Record<string, LabSkillMastery>>(MASTERY_STORAGE_KEY, {});
  const mKey = masteryMapKey(attempt.explorer_id, labId, attempt.skill_id);
  const prev = allMastery[mKey];

  const prevScore = prev ? prev.mastery_score : 0;
  const nextScore = computeNextMasteryScore(prevScore, attempt.passed, attempt.used_hint);
  const nextStreak = attempt.passed && !attempt.used_hint ? (prev ? prev.streak : 0) + 1 : 0;

  const mastery: LabSkillMastery = {
    explorer_id: attempt.explorer_id,
    lab_id: labId,
    skill_id: attempt.skill_id,
    mastery_score: nextScore,
    current_tier: attempt.tier,
    streak: nextStreak,
    attempts: (prev ? prev.attempts : 0) + 1,
    updated_at: nowIso
  };

  allMastery[mKey] = mastery;
  writeJson(MASTERY_STORAGE_KEY, allMastery);

  return { attempt, mastery };
}
