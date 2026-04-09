"""
Cell — the atomic unit of simulation.

The cell has something to lose (energy, membrane). The brain (genome code)
decides what to do about it. No goals, no rewards.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim.brain import Action, Brain
    from sim.config import Config
    from sim.genome import Genome


@dataclass
class LocalEnvironment:
    nutrients: float
    damage: float
    ambient: float
    crowding: float
    grad_x: float
    grad_y: float


@dataclass
class TickResult:
    died: bool = False
    death_cause: str = ""
    divide: bool = False
    new_x: float = 0.0
    new_y: float = 0.0


@dataclass
class Cell:
    id: str
    genome: Genome
    brain: Brain

    energy: float
    membrane: float
    waste: float

    x: float
    y: float

    parent_id: str | None
    generation: int
    lineage_id: str

    age: int = 0

    def __post_init__(self) -> None:
        # Previous-tick values for delta sensing — initialised to current state
        self._energy_last: float = self.energy
        self._membrane_last: float = self.membrane

    # ------------------------------------------------------------------
    # Tick
    # ------------------------------------------------------------------
    def tick(self, env: LocalEnvironment, config: Config) -> TickResult:
        # Snapshot state from end of previous tick for delta sensing
        energy_before = self._energy_last
        membrane_before = self._membrane_last

        # 1. Metabolism
        self.energy -= config.base_metabolism
        self.energy -= self.genome.extra_loci_count(config) * config.genome_size_cost
        # 2. Waste → membrane degradation
        self.waste += config.waste_rate
        self.membrane -= self.waste * config.waste_membrane_damage
        # 3. Environmental damage
        if env.damage > 0:
            self.membrane -= env.damage
        # 4. Brain decides (exec genome code)
        sensory = self.sense(env, energy_before, membrane_before)
        action = self.brain.get_action(self.genome, sensory)
        # 5. Execute action
        self._execute(action, env, config)
        # 6. Death conditions
        if self.energy <= 0:
            return TickResult(died=True, death_cause="starvation",
                              new_x=self.x, new_y=self.y)
        if self.membrane <= 0:
            return TickResult(died=True, death_cause="membrane_failure",
                              new_x=self.x, new_y=self.y)
        # 7. Record this tick's final state for next-tick delta sensing
        self._energy_last = self.energy
        self._membrane_last = self.membrane
        self.age += 1
        if action.divide and self.energy >= 0.8 and env.crowding < config.crowding_limit:
            return TickResult(divide=True, new_x=self.x, new_y=self.y)
        return TickResult(new_x=self.x, new_y=self.y)

    # ------------------------------------------------------------------
    # Sensing
    # ------------------------------------------------------------------
    def sense(self, env: LocalEnvironment,
              energy_last: float = 0.0, membrane_last: float = 1.0) -> dict:
        """
        Returns the full sensory dict passed into decide().
        Named params (energy..grad_y) are matched by position; everything else
        lands in **params — including s0/s1 (cell memory), deltas, and genome floats.
        """
        return {
            "energy": round(self.energy, 3),
            "membrane": round(self.membrane, 3),
            "nutrients_here": round(env.nutrients, 3),
            "damage_here": round(env.damage, 3),
            "crowding": round(env.crowding, 3),
            "grad_x": round(env.grad_x, 3),
            "grad_y": round(env.grad_y, 3),
            # Trend sensing — was the last tick good or bad?
            "energy_delta": round(self.energy - energy_last, 4),
            "membrane_delta": round(self.membrane - membrane_last, 4),
            # Persistent cell memory slots — code can read AND write s0/s1
            "s0": round(self.brain.state.get("s0", 0.0), 4),
            "s1": round(self.brain.state.get("s1", 0.0), 4),
        }

    # ------------------------------------------------------------------
    # Action execution
    # ------------------------------------------------------------------
    def _execute(self, action: Action, env: LocalEnvironment, config: Config) -> None:
        import math

        mag = math.sqrt(action.move_x ** 2 + action.move_y ** 2)
        if mag > 0:
            nx, ny = action.move_x / mag, action.move_y / mag
            self.energy -= config.move_speed * config.move_energy_cost
        else:
            nx = ny = 0.0

        self.x = max(0.0, min(config.world_size, self.x + nx * config.move_speed))
        self.y = max(0.0, min(config.world_size, self.y + ny * config.move_speed))

        # Consume nutrients
        consumed = min(env.nutrients, config.max_consume_rate)
        self.energy = min(1.0, self.energy + consumed * config.nutrient_energy_value)

        # Ambient harvest
        self.energy = min(1.0, self.energy + env.ambient)

        # Membrane repair
        if action.invest_membrane > 0.5 and self.energy > config.membrane_repair_cost:
            self.energy -= config.membrane_repair_cost
            self.membrane = min(1.0, self.membrane + config.membrane_repair_rate)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------
    @classmethod
    def spawn(
        cls,
        genome: Genome,
        brain: Brain,
        x: float,
        y: float,
        energy: float = 0.7,
        parent_id: str | None = None,
    ) -> Cell:
        return cls(
            id=str(uuid.uuid4()),
            genome=genome,
            brain=brain,
            energy=energy,
            membrane=1.0,
            waste=0.0,
            x=x,
            y=y,
            parent_id=parent_id,
            generation=genome.generation,
            lineage_id=genome.lineage_id,
        )

    def __repr__(self) -> str:
        return (
            f"Cell({self.id[:8]} gen={self.generation} "
            f"E={self.energy:.2f} M={self.membrane:.2f} "
            f"@({self.x:.0f},{self.y:.0f}))"
        )
