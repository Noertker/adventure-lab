# Adventure Lab

**Adventure Lab** is a WebGPU 3D physics-based action sports & STEM education platform uniting **SwellLab**, **SnowLab**, **Skate Lab**, and future physics-powered sports under one shared glass-box physics core.

## Monorepo Structure

- `packages/physics` (`@adventure-lab/physics`) — Pure-TypeScript analytical physics core:
  - 120 Hz fixed sub-stepping & RK4/Symplectic Euler integrators (`integrator.ts`)
  - Live `ForceRegistry` & Free-Body Diagram force accumulator (`forces.ts`)
  - 3D projectile kinematics, trajectory arc predictor & angular momentum $L = I\omega$ (`kinematics.ts`)
  - Real-time mechanical energy, work & impulse tracker (`energy.ts`)
  - Heightfields, Coulomb friction, quadratic fluid drag, 3D polyline rails & inverted-pendulum balance (`surface.ts`)
  - **Arcade vs. Textbook Mode** fidelity & Planet Gravity presets (`fidelity.ts`)
  - 30 Hz pose + force + energy replay scrubber (`replay.ts`)
  - Verified **"Solve-Then-Send"** math & kinematics challenge definitions (`challenges.ts`)
- `apps/adventure-hub` (`@adventure-lab/hub`) — Interactive 3D **Adventure Lab** launcher & STEM Physics Playground featuring:
  - Live **3D Color-Coded Force Vectors** (`[V]`) + **2D Free-Body Diagram & Energy HUD**
  - **Freeze-Frame Inspector** (`[T]`) to pause mid-air/mid-carve, orbit around vectors, and inspect live substituted equations
  - Playable **"Solve-Then-Send"** challenges across **Skate**, **Snow**, and **Surf** with live predicted vs. actual trajectories
- `docs/PHYSICS_AUDIT.md` — Saved cross-project physics & STEM architecture audit across SwellLab, SnowLab, and Skate Lab.

## Commands

```bash
npm install
npm run test:physics
npm run dev
npm run build
```
