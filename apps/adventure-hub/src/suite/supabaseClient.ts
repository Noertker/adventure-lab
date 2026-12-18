/**
 * Roadschool Atlas Suite Contract (v1) — PKCE Browser Supabase Client
 *
 * Strictly gated behind `VITE_ENABLE_CLOUD_SYNC === "true"` AND both
 * `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY` being set.
 * Never embeds any service-role key, and performs ZERO remote DB calls
 * while cloud sync is disabled.
 */

import { createClient, type Session, type SupabaseClient } from "@supabase/supabase-js";
import type { LabId } from "./labMastery";

const SUPABASE_URL = (import.meta.env.VITE_SUPABASE_URL as string | undefined)?.trim() ?? "";
const SUPABASE_ANON_KEY =
  (import.meta.env.VITE_SUPABASE_ANON_KEY as string | undefined)?.trim() ?? "";

export const LAB_ID: LabId =
  (import.meta.env.VITE_LAB_ID as LabId | undefined) ?? "adventure";

export const ATLAS_URL: string =
  (import.meta.env.VITE_ATLAS_URL as string | undefined) ??
  "https://www.roadschoolatlas.com";

/**
 * Only true when explicitly enabled via env flag AND URL + anon key are configured.
 * Keeps public GitHub Pages 100% Guest Mode until Roadschool Atlas runs the DB migration
 * and the app moves to its dedicated `adventure.roadschoolatlas.com` subdomain.
 */
export const isCloudSyncEnabled: boolean =
  import.meta.env.VITE_ENABLE_CLOUD_SYNC === "true" &&
  SUPABASE_URL.length > 0 &&
  SUPABASE_ANON_KEY.length > 0;

export const supabase: SupabaseClient | null = isCloudSyncEnabled
  ? createClient(SUPABASE_URL, SUPABASE_ANON_KEY, {
      auth: {
        flowType: "pkce",
        persistSession: true,
        detectSessionInUrl: true
      }
    })
  : null;

/** Exact path-scoped redirect URL for PKCE magic links (Contract v1 §5). */
export function getAuthRedirectUrl(): string {
  if (typeof window === "undefined") return ATLAS_URL;
  return `${window.location.origin}${window.location.pathname}`;
}

export async function getInitialSession(): Promise<Session | null> {
  if (!supabase) return null;
  const { data, error } = await supabase.auth.getSession();
  if (error) return null;
  return data.session;
}

export function subscribeAuthSession(
  onChange: (session: Session | null) => void
): () => void {
  if (!supabase) return () => {};
  const {
    data: { subscription }
  } = supabase.auth.onAuthStateChange((_event, session) => {
    onChange(session);
  });
  return () => subscription.unsubscribe();
}

export async function sendParentMagicLink(email: string): Promise<void> {
  if (!supabase) {
    throw new Error("Roadschool Atlas cloud sync is not enabled in this build.");
  }
  const { error } = await supabase.auth.signInWithOtp({
    email: email.trim(),
    options: {
      emailRedirectTo: getAuthRedirectUrl(),
      shouldCreateUser: false
    }
  });
  if (error) throw error;
}

export async function signInParentWithPassword(
  email: string,
  password: string
): Promise<void> {
  if (!supabase) {
    throw new Error("Roadschool Atlas cloud sync is not enabled in this build.");
  }
  const { error } = await supabase.auth.signInWithPassword({
    email: email.trim(),
    password
  });
  if (error) throw error;
}

export async function signOutParent(): Promise<void> {
  if (!supabase) return;
  const { error } = await supabase.auth.signOut();
  if (error) throw error;
}
