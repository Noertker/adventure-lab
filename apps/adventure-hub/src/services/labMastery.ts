/**
 * Adventure Lab Dual-Mode Progress & Mastery Adapter (Roadschool Atlas Suite Contract v1)
 *
 * - When `isCloudSyncEnabled` is true AND a parent is signed in via PKCE Supabase Auth,
 *   all reads & writes delegate verbatim to `src/suite/labMastery.ts` (`listExplorers`,
 *   `recordAttempt`, `getMastery`).
 * - Otherwise, runs seamlessly in Local Guest Mode (`localStorage`) mirroring the exact
 *   database EMA trigger formula (`round(0.8 * prev + 0.2 * value)`).
 */

import type { Session } from "@supabase/supabase-js";
import type { LearningTier } from "@adventure-lab/physics";
import {
  SLUG,
  getMastery as fetchCloudMastery,
  listExplorers as fetchCloudExplorers,
  recordAttempt as insertCloudAttempt,
  type LabAttemptInput as CloudAttemptInput,
  type LabId,
  type LabSkillMastery as CloudSkillMastery
} from "../suite/labMastery";
import { ATLAS_URL, LAB_ID, isCloudSyncEnabled, supabase } from "../suite/supabaseClient";

export { ATLAS_URL, LAB_ID, isCloudSyncEnabled, type LabId };
export const SLUG_REGEX = SLUG;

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

function avatarForName(name: string, index: number): string {
  let hash = index;
  for (let i = 0; i < name.length; i++) {
    hash = (hash * 31 + name.charCodeAt(i)) >>> 0;
  }
  return AVATAR_CHOICES[hash % AVATAR_CHOICES.length];
}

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

// ── Local Guest Mode Helpers ────────────────────────────────────────────────

export function listExplorers(): ExplorerProfile[] {
  const saved = readJson<ExplorerProfile[]>(EXPLORERS_STORAGE_KEY, []);
  if (!Array.isArray(saved) || saved.length === 0) {
    writeJson(EXPLORERS_STORAGE_KEY, [DEFAULT_EXPLORER]);
    return [DEFAULT_EXPLORER];
  }
  return saved;
}

export function getActiveExplorerId(explorersOverride?: ExplorerProfile[]): string {
  const explorers = explorersOverride ?? listExplorers();
  if (explorers.length === 0) return "";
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

  const existingAttempts = readJson<LabAttemptRecord[]>(ATTEMPTS_STORAGE_KEY, []);
  const nextAttempts = [...existingAttempts, attempt].slice(-400);
  writeJson(ATTEMPTS_STORAGE_KEY, nextAttempts);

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

// ── Unified Dual-Mode Async API (Cloud when signed in & enabled, Local Guest otherwise) ──

function normalizeCloudMastery(rows: CloudSkillMastery[]): LabSkillMastery[] {
  return rows.map((r) => ({
    explorer_id: r.explorer_id,
    lab_id: r.lab_id,
    skill_id: r.skill_id,
    mastery_score: r.mastery_score,
    current_tier: r.current_tier,
    streak: r.streak,
    attempts: r.attempts,
    updated_at: r.updated_at
  }));
}

export async function loadExplorersForSession(
  session: Session | null
): Promise<ExplorerProfile[]> {
  if (isCloudSyncEnabled && supabase && session) {
    const rows = await fetchCloudExplorers(supabase);
    return rows.map((r, idx) => ({
      id: r.id,
      name: r.name,
      avatar: avatarForName(r.name, idx),
      isLocalGuest: false
    }));
  }
  return listExplorers();
}

export async function loadMasteryForSession(
  session: Session | null,
  explorerId: string
): Promise<LabSkillMastery[]> {
  if (!explorerId) return [];
  if (isCloudSyncEnabled && supabase && session) {
    const rows = await fetchCloudMastery(supabase, explorerId, LAB_ID);
    return normalizeCloudMastery(rows);
  }
  return getMastery(explorerId, LAB_ID);
}

export async function recordAttemptForSession(
  session: Session | null,
  input: LabAttemptInput
): Promise<LabSkillMastery[]> {
  if (isCloudSyncEnabled && supabase && session) {
    const payload: CloudAttemptInput = {
      explorer_id: input.explorer_id,
      lab_id: input.lab_id ?? LAB_ID,
      experiment_id: input.experiment_id,
      skill_id: input.skill_id,
      tier: input.tier,
      params_json: input.params_json,
      user_answer: input.user_answer.slice(0, 500),
      exact_answer: input.exact_answer.slice(0, 500),
      error_pct:
        input.error_pct !== null ? Math.max(0, Number(input.error_pct.toFixed(3))) : null,
      used_hint: Boolean(input.used_hint),
      passed: Boolean(input.passed)
    };
    await insertCloudAttempt(supabase, payload);
    const updated = await fetchCloudMastery(supabase, input.explorer_id, LAB_ID);
    return normalizeCloudMastery(updated);
  }

  recordAttempt(input);
  return getMastery(input.explorer_id, LAB_ID);
}
