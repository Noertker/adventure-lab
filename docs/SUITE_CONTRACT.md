# Roadschool Atlas suite contract (v1)

Every lab (Adventure, Financial, Music) connects to the **Roadschool Atlas Supabase project** the same way. Roadschool Atlas owns the database, sign-in and family profiles. Labs only read the family's own children and record problem attempts.

> Status: **proposed.** The two tables below don't exist in production yet. Don't ship lab code that writes to them until Roadschool Atlas has run the migration.

## 1. Who is who

| Concept | Table | Notes |
|---|---|---|
| Parent / account | `auth.users` | The only login. Parents sign in; children never do. |
| Child | `explorer` (`id`, `owner_id`, `name`) | Owned by the parent. A lab asks "who's playing?" from this list. |
| Public name | `user_profile` (`owner_id`, `username`) | Don't show it in a lab unless needed. |

Every progress row carries **both** `user_id` (the parent) and `explorer_id` (the child). The database refuses an `explorer_id` that belongs to another account.

## 2. Tables

### `lab_problem_attempts`: labs INSERT one row per answered problem

| Column | Type | Rule |
|---|---|---|
| `id` | uuid | set by the database |
| `user_id` | uuid | defaults to the signed-in parent; must equal it |
| `explorer_id` | uuid | a child on that account |
| `lab_id` | text | `adventure` \| `financial` \| `music` \| `atlas` |
| `experiment_id` | text | slug `^[a-z0-9][a-z0-9_.-]{0,63}$`, e.g. `swell-lab.wave-speed` |
| `skill_id` | text | same slug rule, e.g. `physics.wave-speed` |
| `tier` | text | `elementary` \| `middle` \| `high` \| `college` |
| `params_json` | jsonb | object, at most 4 KB |
| `user_answer`, `exact_answer` | text | at most 500 chars each |
| `error_pct` | numeric | ≥ 0, or null |
| `used_hint` | boolean | default false |
| `passed` | boolean | required |
| `created_at` | timestamptz | set by the database |

Attempts can't be edited. A parent can delete their own.

### `lab_skill_mastery`: read-only, computed by the database

Key: (`explorer_id`, `lab_id`, `skill_id`). Columns: `user_id`, `mastery_score` (0–100), `current_tier`, `streak`, `attempts`, `updated_at`.

Labs never write this table. Each inserted attempt updates it:
- **Value:** 100 for a pass without a hint, 60 for a pass with a hint, 0 for a miss.
- **Score:** `round(0.8 × previous + 0.2 × value)`.
- **Streak:** counts passes without a hint, and resets on anything else.
- **Tier:** the tier of the latest attempt.

## 3. Access rules (RLS)

- **Signed out:** no access to either table.
- **Signed in:** read, insert and delete only rows where `user_id` is your own account. A parent dashboard is just the signed-in parent reading their own rows.
- **Not allowed:** updating attempts, or writing mastery directly.
- **Deleting a child or the account** deletes their lab history.
- Pods, moderators and other families get **no** access.

## 4. Connecting

Use the browser client with the **anon (public) key** only. Never put the service-role key in a lab: it skips every rule above.

```ts
import { createClient } from '@supabase/supabase-js';
export const supabase = createClient(import.meta.env.VITE_SUPABASE_URL, import.meta.env.VITE_SUPABASE_ANON_KEY, {
  auth: { flowType: 'pkce', persistSession: true, detectSessionInUrl: true },
});
```

Then use `listExplorers`, `recordAttempt` and `getMastery` from `labMastery.ts`, copied unchanged into each lab.

### Environment variables (Vite)

| Variable | Value |
|---|---|
| `VITE_SUPABASE_URL` | production `https://yffelfcckiymgklabqgm.supabase.co`; staging `https://yeztjswqqfckktmcasne.supabase.co` |
| `VITE_SUPABASE_ANON_KEY` | the project's anon / publishable key, from Supabase → Project Settings → API |
| `VITE_LAB_ID` | `adventure`, `financial` or `music` |
| `VITE_ATLAS_URL` | `https://www.roadschoolatlas.com` (for "Create an account" and "Manage children" links) |

Account creation, child profiles, billing and account deletion stay in Roadschool Atlas. Labs link there instead of rebuilding them.

## 5. Auth redirect URLs to allow

Add these in Supabase → Authentication → URL Configuration (production and staging). Each sign-in or email link from a lab must pass `redirectTo` / `emailRedirectTo` with one of them.

```
https://noertker.github.io/adventure-lab/**
http://localhost:5173/**
http://127.0.0.1:5173/**
<financial-lab production URL>/**
<music-lab production URL>/**
```

Keep each pattern scoped to its own path. Never allow a bare `https://noertker.github.io/**`.

## 6. Known limits

- **GitHub Pages is a shared origin.** Every repo under `noertker.github.io` shares one browser origin. Any page published there can read a signed-in Adventure Lab session from local storage. Before kids' accounts are used there, move each lab to its own subdomain, such as `adventure.roadschoolatlas.com`.
- **No shared sign-in yet.** Each lab is a separate origin, so families sign in once per lab. Shared sign-in across `*.roadschoolatlas.com` would need cookie-based sessions scoped to that domain, as a later step.
- **3D stack:** `@threegpu/fiber` with `three/webgpu`, which the suite helps maintain. It's early (0.1.x), so pin an exact version in every lab and upgrade all labs together.
