import React, { useState } from "react";
import {
  ATLAS_URL,
  sendParentMagicLink,
  signInParentWithPassword
} from "../suite/supabaseClient";

export interface ParentAuthModalProps {
  open: boolean;
  onClose: () => void;
}

export const ParentAuthModal: React.FC<ParentAuthModalProps> = ({
  open,
  onClose
}) => {
  const [mode, setMode] = useState<"magic" | "password">("magic");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [sentMagic, setSentMagic] = useState(false);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.trim()) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      if (mode === "magic") {
        await sendParentMagicLink(email);
        setSentMagic(true);
      } else {
        await signInParentWithPassword(email, password);
        onClose();
      }
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Could not sign in right now.";
      setErrorMsg(msg);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="parent-auth-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Roadschool Atlas Parent Sign-In"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="parent-auth-card">
        <div className="parent-auth-head">
          <div>
            <div className="parent-auth-eyebrow">🧭 ROADSCHOOL ATLAS FAMILY SYNC</div>
            <h2 className="parent-auth-title">Parent Sign-In</h2>
          </div>
          <button
            type="button"
            className="parent-auth-close"
            onClick={onClose}
            aria-label="Close"
          >
            ✕
          </button>
        </div>

        <p className="parent-auth-sub">
          Parents sign in with their Roadschool Atlas account, then pick which
          child is playing from the Explorer menu. Children never need a login.
        </p>

        {sentMagic ? (
          <div className="parent-auth-sent">
            <strong>Check your email!</strong>
            <p>
              We sent a sign-in link to <code>{email}</code>. Click it on this
              device to sync your explorers&apos; progress.
            </p>
            <button
              type="button"
              className="wt-btn wt-btn-primary"
              onClick={() => {
                setSentMagic(false);
                onClose();
              }}
            >
              Done
            </button>
          </div>
        ) : (
          <form className="parent-auth-form" onSubmit={handleSubmit}>
            <div className="parent-auth-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "magic"}
                className={`parent-auth-tab ${mode === "magic" ? "active" : ""}`}
                onClick={() => {
                  setMode("magic");
                  setErrorMsg(null);
                }}
              >
                ✉️ Magic Link
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "password"}
                className={`parent-auth-tab ${mode === "password" ? "active" : ""}`}
                onClick={() => {
                  setMode("password");
                  setErrorMsg(null);
                }}
              >
                🔑 Password
              </button>
            </div>

            <label className="parent-auth-field">
              <span>Parent Email</span>
              <input
                type="email"
                required
                autoComplete="email"
                placeholder="parent@example.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </label>

            {mode === "password" && (
              <label className="parent-auth-field">
                <span>Password</span>
                <input
                  type="password"
                  required
                  autoComplete="current-password"
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </label>
            )}

            {errorMsg && <div className="parent-auth-error">{errorMsg}</div>}

            <button
              type="submit"
              className="wt-btn wt-btn-primary"
              disabled={busy || !email.trim()}
            >
              {busy
                ? "Connecting..."
                : mode === "magic"
                  ? "Send Sign-In Link"
                  : "Sign In"}
            </button>
          </form>
        )}

        <div className="parent-auth-footer">
          <span>New to Roadschool Atlas?</span>
          <a href={ATLAS_URL} target="_blank" rel="noopener noreferrer">
            Create an account on Roadschool Atlas ↗
          </a>
        </div>
      </div>
    </div>
  );
};
