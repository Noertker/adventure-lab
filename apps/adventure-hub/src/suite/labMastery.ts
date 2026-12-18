/**
 * Roadschool Atlas suite: shared mastery contract (v1).
 * Copy this file verbatim into each lab (e.g. src/suite/labMastery.ts).
 * It matches docs/suite/lab_mastery.proposed.sql in the Roadschool Atlas repo.
 */
import type { SupabaseClient } from '@supabase/supabase-js';

export const LAB_IDS = ['adventure', 'financial', 'music', 'atlas'] as const;
export type LabId = (typeof LAB_IDS)[number];

export const TIERS = ['elementary', 'middle', 'high', 'college'] as const;
export type Tier = (typeof TIERS)[number];

/** Lowercase slug, 1-64 chars: letters, digits, `_ . -`. Namespace by lab, e.g. `swell-lab.wave-speed`. */
export const SLUG = /^[a-z0-9][a-z0-9_.-]{0,63}$/;

/** A child on the parent's account (table `explorer`). Children never sign in themselves. */
export type Explorer = { id: string; name: string };

/** What a lab sends after each answered problem. user_id is filled in by the database. */
export type LabAttemptInput = {
  explorer_id: string;
  lab_id: LabId;
  experiment_id: string;
  skill_id: string;
  tier: Tier;
  /** Problem parameters, a JSON object of at most 4 KB. */
  params_json?: Record<string, unknown>;
  user_answer?: string | null; // <= 500 chars
  exact_answer?: string | null; // <= 500 chars
  /** Absolute percentage error, >= 0. Null when it doesn't apply. */
  error_pct?: number | null;
  used_hint?: boolean;
  passed: boolean;
};

export type LabAttempt = LabAttemptInput & { id: string; user_id: string; created_at: string };

/** Read-only: the database computes it from attempts. */
export type LabSkillMastery = {
  user_id: string;
  explorer_id: string;
  lab_id: LabId;
  skill_id: string;
  mastery_score: number; // 0..100
  current_tier: Tier;
  streak: number;
  attempts: number;
  updated_at: string;
};

/** The signed-in parent's children, to pick who is playing. */
export const listExplorers = async (supabase: SupabaseClient): Promise<Explorer[]> => {
  const { data, error } = await supabase.from('explorer').select('id, name').order('name');
  if (error) throw error;
  return data ?? [];
};

/** Record one answered problem. Mastery updates on the server; never write it yourself. */
export const recordAttempt = async (supabase: SupabaseClient, attempt: LabAttemptInput): Promise<void> => {
  if (!SLUG.test(attempt.experiment_id) || !SLUG.test(attempt.skill_id)) {
    throw new Error('experiment_id and skill_id must be lowercase slugs');
  }
  const { error } = await supabase.from('lab_problem_attempts').insert(attempt);
  if (error) throw error;
};

/** A child's mastery, optionally for one lab. */
export const getMastery = async (supabase: SupabaseClient, explorerId: string, labId?: LabId): Promise<LabSkillMastery[]> => {
  let query = supabase.from('lab_skill_mastery').select('*').eq('explorer_id', explorerId);
  if (labId) query = query.eq('lab_id', labId);
  const { data, error } = await query.order('updated_at', { ascending: false });
  if (error) throw error;
  return (data ?? []) as LabSkillMastery[];
};
