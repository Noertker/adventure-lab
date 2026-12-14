# Adventure Lab — Cross-Project Physics & STEM Architecture Audit

> [!NOTE]
> Audited directly from source across all three **Adventure Lab** projects:
> - **SwellLab**: [surf-sim](file:///Users/noertker/.gemini/antigravity/scratch/surf-sim) (`waveField.ts`, `surfPhysics.ts`, `SurfScene.tsx`)
> - **SnowLab**: [snow-lab](file:///Users/noertker/.gemini/antigravity/scratch/snow-lab) (`mountainField.ts`, `snowPhysics.ts`, `SnowScene.tsx`)
> - **Skate Lab**: [skate-lab](file:///Users/noertker/.gemini/antigravity/scratch/skate-lab) (`worldBuilder.ts`, `skatePhysics.ts`, `SkateScene.tsx`)

---

## 1. Library & Architecture Audit

### External Physics Libraries: **None (100% Custom Analytical TypeScript)**
All three projects share an identical frontend stack (`@react-three/fiber`, `@threegpu/fiber`, `three 0.185.0`, `react 19.1.0`, `typescript 5.8.2`, `vite 6.2.0`) with **zero third-party physics libraries** (no Rapier, Cannon, Ammo, Jolt, or Box2D). Each game runs a custom zero-GC analytical TypeScript physics step mutating a flat state struct inside a priority `-1` R3F `useFrame` loop.

### Timestepping & Integrator Comparison (Key Parity Gap)

| Project | Timestep Strategy | Integrator | Damping / Smoothing | STEM Teaching Risk |
| :--- | :--- | :--- | :--- | :--- |
| **SwellLab** | **Semi-fixed 120 Hz sub-stepping** (`FIXED_STEP_DT = 1/120`, cap `0.1s`) | Symplectic Euler | `Math.exp(-k * dt)` + clamped lerps | **Gold standard** — frame-rate-independent trajectories |
| **SnowLab** | **Variable single-step `dt`** (clamped to `0.08s`) | Symplectic Euler | `expDamp(λ, dt)` | At `30 m/s × 0.08 s = 2.4 m/frame`, jump apexes & rail hits vary slightly by FPS |
| **Skate Lab** | **Variable single-step `dt`** (clamped to `0.05s`) | Symplectic Euler | `Math.exp(-k * dt)` + `Math.min(1, dt * k)` | Ollie peak height & rail lock-on windows vary across 30–144 Hz |

> [!WARNING]
> **Bug caught during audit:** In [skate-lab/src/App.tsx](file:///Users/noertker/.gemini/antigravity/scratch/skate-lab/src/App.tsx#L24-L34), `DEFAULT_SETUP` sets a stale `popTension: 0.85` property instead of the actual `BoardSetup` fields (`ollieHeightScale`, `gravity`, `pushPower`, `rollingDrag`, `airSpinSpeed`, `railInstability`) defined in [skate-lab/src/sim/types.ts](file:///Users/noertker/.gemini/antigravity/scratch/skate-lab/src/sim/types.ts#L34-L45), so the engine currently falls back to `??` defaults.

### Shared vs. Domain-Specific Patterns Already Present
- **Identical across all 3 games:** World coordinate frame (`+Y` up, `-Z` forward/downhill/shoreward, `+X` right, forward unit vector $(\sin\psi, -\cos\psi)$), analytical heightfields + finite-difference normals mirrored 1-to-1 between CPU physics and 3D rendering, math utilities (`clamp`, `smoothstep`, `expDamp`, PRNGs), and a 4-state kinematic loop (`surface carve ↔ ballistic flight ↔ constrained feature ↔ wipeout`).
- **Unique domain physics:**
  - **SwellLab**: Airy wave dispersion, Iribarren breaker classification, Newton-Raphson wave inversion, 5-point floatation pose, Froude hull speed, energy-conserving 2D fin slip-angle hydrodynamics.
  - **SnowLab**: Procedural alpine terrain (cliffs, couloirs, moguls), exact 3D tangent-plane launch velocity, 3D vector quadratic aero drag, 30 Hz deterministic replay + slow-mo scrubber, snowball lead-targeting ballistics.
  - **Skate Lab**: 3D polyline rail projection + slope-kink impulses, coupled inverted-pendulum balance ODEs (rails & manuals), rolling-without-slipping wheel kinematics ($\omega = v/r$), and live tunable physics sliders.

---

## 2. Real Physics Models vs. Arcade Approximations

### SwellLab ([waveField.ts](file:///Users/noertker/.gemini/antigravity/scratch/surf-sim/src/sim/waveField.ts), [surfPhysics.ts](file:///Users/noertker/.gemini/antigravity/scratch/surf-sim/src/sim/surfPhysics.ts))
- **Real Physics Already Implemented:**
  - **Airy deep-water dispersion:** $L_0 = \frac{g T^2}{2\pi}$ and $c_0 = \frac{g T}{2\pi}$
  - **Iribarren surf similarity parameter:** $\xi = \frac{\tan\beta_{\text{eff}}}{\sqrt{H_0 / L_0}}$ classifying spilling, peeling, plunging, and slab breakers
  - **Shallow-water solitary wave speed & Green's Law shoaling:** $c = \sqrt{g(d + 0.38 H_b)}$, $H \propto d^{-p}$
  - **Archimedes buoyancy ratio & Froude hull speed:** $V/m$ (L/kg), $v_{\text{hull}} \approx 0.76\sqrt{L_{\text{ft}}}$
  - **Swing inertia & drag regimes:** $I \propto L^{1.42} m W^{0.35}$, linear + quadratic hydrodynamic drag, energy-conserving 2D fin slip-angle damping, and true $g = 9.81\text{ m/s}^2$ world-Y projectile flight on lip airs.
- **Arcade Divergences (Toggle Off in Textbook Mode):**
  - Compressed visual wave travel speed (`3.1–6.8 m/s`), `1.52×` slope gravity multiplier, default `speedBoost = 0.40` jet propulsion, and mid-air lateral assist.

### SnowLab ([mountainField.ts](file:///Users/noertker/.gemini/antigravity/scratch/snow-lab/src/sim/mountainField.ts), [snowPhysics.ts](file:///Users/noertker/.gemini/antigravity/scratch/snow-lab/src/sim/snowPhysics.ts))
- **Real Physics Already Implemented:**
  - **Signed inclined-plane gravity:** $a_g = g\sin(\theta_{\text{slope}})\cos(\psi_{\text{heading}})$ (accelerates downhill, decelerates uphill!)
  - **Exact 3D tangent-plane ballistic launch:** enforces $\vec{v} \cdot \vec{n} = 0 \implies v_y = -\frac{n_x v_x + n_z v_z}{n_y}$
  - **3D vector quadratic air drag in flight:** $\vec{a}_D = -c_d |\vec{v}| \vec{v}$ with lower drag coefficient when tucked in a grab
  - **Parabolic snowball ballistics & lead targeting:** exact kinematic intercept $\vec{p}_{\text{lead}} = \vec{p}_0 + \vec{v} t_{\text{flight}}$.
- **Arcade Divergences (Toggle Off in Textbook Mode):**
  - Three different gravity multipliers (`1.24–1.58×` on slope, `1.42×` in flight, `0.42×` on snowballs), missing explicit Coulomb sliding friction ($\mu_k g \cos\theta$) separate from quadratic air drag, `minCruiseMs` floor, and fixed `+0.9 m/s²` rail acceleration.

### Skate Lab ([worldBuilder.ts](file:///Users/noertker/.gemini/antigravity/scratch/skate-lab/src/sim/worldBuilder.ts), [skatePhysics.ts](file:///Users/noertker/.gemini/antigravity/scratch/skate-lab/src/sim/skatePhysics.ts))
- **Real Physics Already Implemented:**
  - **Inverted-pendulum balance ODE (rails & manuals):** $\ddot{\phi} = k_{\text{instab}}\phi - c\dot{\phi} + u_{\text{steer}} + \epsilon(t)$
  - **3D polyline rail tangential forces & kink impulses:** exact segment tangent projection minus wax-scaled friction
  - **Energy-consistent ollie scaling:** $v_{y0} \propto \sqrt{h \cdot g}$
  - **Rolling-without-slipping wheel kinematics:** $\omega = v / r$ (`56 mm` skate wheels, `0.34 m` car wheels, `0.32 m` bike wheels).
- **Arcade Divergences (Toggle Off in Textbook Mode):**
  - Super-Earth default gravity (`21.5 m/s²`) with separate uphill/downhill/rail gravity constants, linear rolling drag (`-v * rollingDrag`) instead of Coulomb rolling resistance + quadratic aero drag, mid-air lateral `airDrift`, and constant spin speed instead of angular momentum conservation ($L = I\omega$).

---

## 3. Recommended Shared Architecture: `@adventure-lab/physics`

> [!IMPORTANT]
> **Recommendation: Pure-TypeScript Analytical Educational Core (`@adventure-lab/physics`) — NOT Rapier/Cannon as the primary solver.**
>
> Rigid-body constraint engines emit noisy Baumgarte contact impulses and friction-cone solver jitter that break clean textbook Free-Body Diagrams and introduce small numeric discrepancies on "Solve-Then-Send" problems. A **glass-box pure-TS analytical engine** gives <0.1% match to classroom equations, zero WASM overhead on Chromebooks, 1-to-1 WebGPU shader parity, and effortless unit testing of energy/momentum conservation. (Rapier3D WASM can remain an optional isolated plugin only if a future game needs multi-body ragdolls or destructible stacks.)

```mermaid
flowchart TD
    subgraph Core["@adventure-lab/physics (Shared Pure-TS Core)"]
        INT["integrator.ts (120 Hz Substep / RK4)"]
        FRC["forces.ts (Force Accumulator + Live FBD Registry)"]
        KIN["kinematics.ts (3D Ballistics, Trajectory Arc, L = I*w)"]
        ENG["energy.ts (K, Ug, W_nc, Impulse Tracker)"]
        SRF["surface.ts (Heightfields, Coulomb, Drag, 3D Polylines, Pendulum)"]
        FID["fidelity.ts (Arcade vs. Textbook Mode + Planet Gravity)"]
        RPL["replay.ts (30 Hz Pose + Force + Energy Scrubber)"]
    end

    subgraph SharedUI["@adventure-lab/scene & @adventure-lab/ui"]
        FBD3D["ForceVectorOverlay (3D Color-Coded Arrows)"]
        FBD2D["FbdHudPanel + Energy Bars + Freeze-Frame Inspector"]
        CHAL["SolveThenSendEngine (Hints, Math Input, Trajectory Compare)"]
    end

    Core --> SharedUI
    Core --> SWELL["SwellLab (Hydrodynamics & Waves)"]
    Core --> SNOW["SnowLab (Alpine Slopes & Ballistics)"]
    Core --> SKATE["Skate Lab (Rails, Pendulums & Ollies)"]
    Core --> FUTURE["Future Labs (WingLab, BikeLab, ClimbLab, DiveLab...)"]
```

---

## 4. Interactive STEM & Math-Problem Gameplay Blueprint

### A. Unified Live Force Vectors & Free-Body Diagram (`[V]` Overlay + `[T]` Freeze-Frame)
Because every sport integrates directly from `ForceRegistry` ($\vec{a} = \frac{1}{m}\sum\vec{F}_i$), the 3D arrows and Newton readouts are **100% mathematically coupled** to the simulation:

- **Gravity ($\vec{F}_g = m\vec{g}$):** Crimson (`#ef4444`)
- **Normal / Surface Reaction ($\vec{F}_N$):** Emerald (`#10b981`)
- **Friction / Edge Bite ($\vec{F}_f$):** Amber (`#f59e0b`)
- **Fluid / Air Drag ($\vec{F}_D$):** Violet (`#a855f7`)
- **Lift / Buoyancy ($\vec{F}_L, \vec{F}_B$):** Sky Cyan (`#0ea5e9`)
- **Thrust / Impulse ($\vec{F}_T$):** Lime (`#84cc16`)
- **Centripetal Carve Force ($\vec{F}_c = mv^2/r$):** Gold Dashed (`#facc15`)

Pressing **`[T]`** freezes the action mid-air or mid-carve so students can orbit around the 3D force arrows, view a 2D rotated Free-Body Diagram + stacked mechanical energy bar ($K + U_g + E_{\text{thermal}}$), and click any arrow to inspect its live substituted equation (e.g., $F_D = \frac{1}{2}(1.225)(0.65)(0.48)(18.2)^2 = 63.2\text{ N}$).

### B. "Solve-Then-Send" Math & Kinematics Challenges
**Loop:** **1. Inspect** (3D laser-tape measurements on the feature) → **2. Solve & Set** (compute the unknown variable with optional tiered hints) → **3. SEND IT!** (deterministic Textbook Mode run with live dotted trajectory & force arrows) → **4. Compare** (predicted vs. actual landing + Mastery Stars).

| Sport | Middle School | High School | AP Physics 1 |
| :--- | :--- | :--- | :--- |
| **SwellLab** | **Lineup Intercept** ($d = vt$): Compute wave ETA ($36\text{ m}$ at $6\text{ m/s} \implies 6\text{ s}$) & paddle intercept distance. | **Shaping Buoyancy & Reef Speed** ($F_B = \rho V g$, $c = \sqrt{gd}$): Shape minimum board volume ($34.15\text{ L}$) to catch a $1.6\text{ m}$-reef wave. | **Dial the Hollow Barrel** ($L_0 = \frac{gT^2}{2\pi}$, $\xi = \frac{\tan\beta}{\sqrt{H_0/L_0}}$): Solve for swell period $T = 15.4\text{ s}$ to hit plunging $\xi = 1.50$. |
| **SnowLab** | **Start-Gate Energy Drop** ($U_g = K$): Place the start gate $20\text{ m}$ up a $30^\circ$ ramp to reach $14\text{ m/s}$ at the lip. | **Stomp the Park Sweet Spot** ($R = \frac{v_0^2\sin 2\alpha}{g}$): Compute takeoff speed ($14.28\text{ m/s}$) for an $18\text{ m}$, $30^\circ$ tabletop. | **Couloir Exit Check** (Work-Energy + Friction): Compute exit speed after a $60\text{ m}$ couloir ($\mu_k = 0.12$) and exact hockey-stop braking distance ($29.0\text{ m}$). |
| **Skate Lab** | **Clear the 10-Stair Gap** ($\Delta y = 1.80\text{ m}, \Delta z = 4.20\text{ m}$): Solve roll-off speed ($6.93\text{ m/s}$) vs. with a $0.45\text{ m}$ ollie ($4.29\text{ m/s}$). | **Moon vs. Earth Ollie** ($J = m\Delta v$, $h = \frac{v^2}{2g}$): Predict height on Earth ($0.82\text{ m}$), Mars ($2.16\text{ m}$), and Moon ($4.94\text{ m}$), then switch gravity live! | **Handrail Wax & Tuck 360**: Solve friction equilibrium $\mu_k = \tan(23.2^\circ) = 0.429$, plus angular momentum tuck ($I_f/I_0 = 0.637$) to complete a $360^\circ$. |

### C. Future Adventure Lab Sports Mapped to Physics Topics
- **WingLab / ParaLab** (Paragliding / Wingsuit): Lift vs. drag ($C_L(\alpha), C_D(\alpha)$), glide ratio $L/D$, terminal velocity, wind vector addition.
- **BikeLab / DirtLab** (BMX Pump Track & MTB): Vertical loop minimum speed ($v_{\min} = \sqrt{5gR}$), banked berm centripetal force ($\tan\theta = v^2/rg$), torque & gear ratios.
- **ClimbLab / RopeLab** (Canyon Rope Swing & Climbing): Pendulum period ($T = 2\pi\sqrt{L/g}$), static tension vectors, Hooke's Law dynamic rope stretch ($F = -kx$).
- **DiveLab / TrampLab** (Platform Diving & Trampoline): Angular momentum ($I_1\omega_1 = I_2\omega_2$ tuck/pike/layout), spring potential energy ($U_s = \frac{1}{2}kx^2$), water-entry impulse.
- **KayakLab / FoilLab** (Whitewater & Hydrofoil): Relative velocity river crossing ($\vec{v}_{\text{net}} = \vec{v}_{\text{boat}} + \vec{v}_{\text{river}}$), hydrofoil lift & cavitation.
- **AstroLab** (Lunar Rover & Orbital Parkour): Universal gravitation ($F = Gm_1m_2/r^2$), orbital velocity, momentum recoil.
