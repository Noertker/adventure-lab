/**
 * Physics fidelity modes (Arcade vs. Textbook) and planetary gravity/atmosphere presets.
 */

export type PhysicsFidelity = "arcade" | "textbook";

export type PlanetId = "moon" | "mars" | "earth" | "jupiter" | "arcade_skate";

export interface PlanetPreset {
  readonly id: PlanetId;
  readonly label: string;
  readonly emoji: string;
  readonly gravityMs2: number;
  readonly rhoKgM3: number;
  readonly educationalNote: string;
}

export const STANDARD_GRAVITY_MS2 = 9.81;
export const STANDARD_AIR_DENSITY_KG_M3 = 1.225;

export const PLANET_PRESETS: Readonly<Record<PlanetId, PlanetPreset>> = {
  moon: {
    id: "moon",
    label: "Moon",
    emoji: "🌙",
    gravityMs2: 1.62,
    rhoKgM3: 0,
    educationalNote:
      "1/6th Earth gravity (1.62 m/s²) and near-vacuum (ρ = 0 kg/m³): ollies fly 6.06× higher with zero aerodynamic drag."
  },
  mars: {
    id: "mars",
    label: "Mars",
    emoji: "🔴",
    gravityMs2: 3.71,
    rhoKgM3: 0.02,
    educationalNote:
      "38% Earth gravity (3.71 m/s²) and thin CO₂ atmosphere (ρ = 0.02 kg/m³): jumps reach 2.64× Earth height with negligible air drag."
  },
  earth: {
    id: "earth",
    label: "Earth",
    emoji: "🌍",
    gravityMs2: 9.81,
    rhoKgM3: 1.225,
    educationalNote:
      "Standard sea-level textbook reference: g = 9.81 m/s² and ISA air density ρ = 1.225 kg/m³."
  },
  jupiter: {
    id: "jupiter",
    label: "Jupiter",
    emoji: "🟠",
    gravityMs2: 24.79,
    rhoKgM3: 0.16,
    educationalNote:
      "2.53× Earth gravity (24.79 m/s²) at the 1-bar cloud deck: massive downward acceleration shrinks airtime to 40% of Earth."
  },
  arcade_skate: {
    id: "arcade_skate",
    label: "Arcade Skate",
    emoji: "🛹",
    gravityMs2: 21.5,
    rhoKgM3: 1.225,
    educationalNote:
      "Classic action-sports game gravity (21.5 m/s² ≈ 2.19g): creates snappy, responsive ollies compared to floatier 1g Earth physics."
  }
} as const;

export const PLANET_LIST: readonly PlanetPreset[] = [
  PLANET_PRESETS.moon,
  PLANET_PRESETS.mars,
  PLANET_PRESETS.earth,
  PLANET_PRESETS.jupiter,
  PLANET_PRESETS.arcade_skate
];

export const DEFAULT_FIDELITY: PhysicsFidelity = "textbook";

export function getPlanetPreset(id: PlanetId): PlanetPreset {
  return PLANET_PRESETS[id];
}
