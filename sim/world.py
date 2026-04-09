"""
World — 2D environment. Resource patches, damage zones, population management.

With code-genome brains, the tick loop is dramatically simpler:
  - No parallel Ollama calls per tick (Ollama only fires at reproduction)
  - No query intervals (exec is microseconds, runs every tick)
  - LocalEnvironment computed once per cell via vectorised crowding
"""
from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sim.config import Config

from sim.brain import Brain
from sim.cell import Cell, LocalEnvironment, TickResult
from sim.evolution import divide
from sim.genome import Genome


@dataclass
class ResourcePatch:
    x: float
    y: float
    radius: float
    level: float
    max_level: float
    regen_rate: float


@dataclass
class DamageZone:
    x: float
    y: float
    radius: float
    strength: float
    nutrient_bonus: float


@dataclass
class WorldSnapshot:
    tick: int
    cells: list[dict]
    patches: list[dict]
    damage_zones: list[dict]
    stats: dict


class World:
    SENSOR_RADIUS = 10.0
    _CROWDING_MAX = math.pi * SENSOR_RADIUS ** 2 / 4.0

    def __init__(self, config: Config) -> None:
        self.config = config
        self.tick_count: int = 0
        self.cells: list[Cell] = []
        self.patches: list[ResourcePatch] = []
        self.damage_zones: list[DamageZone] = []

        # Executor kept for potential parallel code mutations at reproduction
        self._executor = ThreadPoolExecutor(max_workers=config.brain_workers)

        self._tick_births = 0
        self._tick_deaths = 0

        self._init_environment()
        self._seed_population()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _init_environment(self) -> None:
        cfg = self.config
        for _ in range(cfg.num_resource_patches):
            self.patches.append(ResourcePatch(
                x=random.uniform(15, cfg.world_size - 15),
                y=random.uniform(15, cfg.world_size - 15),
                radius=random.uniform(15, 28),
                level=random.uniform(0.7, 1.0),
                max_level=1.0,
                regen_rate=random.uniform(0.003, 0.01),
            ))
        for _ in range(cfg.num_damage_zones):
            patch = random.choice(self.patches)   # zones overlap patches — the Gap
            self.damage_zones.append(DamageZone(
                x=patch.x + random.uniform(-5, 5),
                y=patch.y + random.uniform(-5, 5),
                radius=random.uniform(10, 18),
                strength=random.uniform(0.004, 0.012),
                nutrient_bonus=cfg.damage_zone_nutrient_bonus,
            ))

    def _seed_population(self) -> None:
        cfg = self.config
        for _ in range(cfg.initial_population):
            patch = random.choice(self.patches)
            angle = random.uniform(0, 2 * math.pi)
            r = random.uniform(0, patch.radius * 0.7)
            x = max(1.0, min(cfg.world_size - 1, patch.x + math.cos(angle) * r))
            y = max(1.0, min(cfg.world_size - 1, patch.y + math.sin(angle) * r))
            self.cells.append(Cell.spawn(
                genome=Genome.random(cfg),
                brain=Brain(),
                x=x,
                y=y,
                energy=random.uniform(0.55, 0.85),
            ))

    # ------------------------------------------------------------------
    # Main tick — clean and simple now that brains run synchronously
    # ------------------------------------------------------------------
    def tick(self) -> WorldSnapshot:
        cfg = self.config
        self._tick_births = 0
        self._tick_deaths = 0

        # 1. Regenerate nutrients
        for patch in self.patches:
            patch.level = min(patch.max_level, patch.level + patch.regen_rate)

        # 2. Compute all local environments (vectorised crowding)
        envs = self._compute_all_envs()

        # 3. Tick all cells
        random.shuffle(self.cells)
        to_remove: list[int] = []
        births: list[Cell] = []

        for i, cell in enumerate(self.cells):
            result: TickResult = cell.tick(envs[cell.id], cfg)
            if result.died:
                to_remove.append(i)
                self._tick_deaths += 1
            elif result.divide:
                child = divide(cell, cfg)
                births.append(child)
                self._tick_births += 1

        # 4. Apply deaths then births
        for i in reversed(to_remove):
            self.cells.pop(i)
        self.cells.extend(births)

        # 5. Population cap — cull weakest
        if len(self.cells) > cfg.population_cap:
            excess = len(self.cells) - cfg.population_cap
            self._cull_weakest(excess)
            self._tick_deaths += excess

        self.tick_count += 1
        return self._snapshot()

    # ------------------------------------------------------------------
    # Vectorised environment computation
    # ------------------------------------------------------------------
    def _compute_all_envs(self) -> dict[str, LocalEnvironment]:
        if not self.cells:
            return {}
        positions = np.array([[c.x, c.y] for c in self.cells], dtype=np.float32)
        crowdings = self._vectorised_crowding(positions)
        return {
            cell.id: self._local_env(cell, float(crowdings[i]))
            for i, cell in enumerate(self.cells)
        }

    def _vectorised_crowding(self, positions: np.ndarray) -> np.ndarray:
        if len(positions) <= 1:
            return np.zeros(len(positions))
        diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        dists = np.sqrt((diff ** 2).sum(axis=2))
        in_range = (dists < self.SENSOR_RADIUS) & (dists > 0)
        counts = in_range.sum(axis=1).astype(np.float32)
        return np.minimum(1.0, counts / self._CROWDING_MAX)

    def _local_env(self, cell: Cell, crowding: float) -> LocalEnvironment:
        cfg = self.config
        nutrients = 0.0
        grad_x, grad_y = 0.0, 0.0
        nearest_dist = float("inf")

        for patch in self.patches:
            d = _dist(cell.x, cell.y, patch.x, patch.y)
            if d < patch.radius:
                nutrients += patch.level * (1.0 - d / patch.radius)
            if d < nearest_dist and patch.level > 0.1:
                nearest_dist = d
                if d > 0:
                    grad_x = (patch.x - cell.x) / d
                    grad_y = (patch.y - cell.y) / d

        damage = 0.0
        for zone in self.damage_zones:
            d = _dist(cell.x, cell.y, zone.x, zone.y)
            if d < zone.radius:
                frac = 1.0 - d / zone.radius
                damage += zone.strength * frac
                nutrients *= 1.0 + (zone.nutrient_bonus - 1.0) * frac

        return LocalEnvironment(
            nutrients=min(1.0, nutrients),
            damage=min(1.0, damage),
            ambient=cfg.ambient_energy,
            crowding=crowding,
            grad_x=grad_x,
            grad_y=grad_y,
        )

    # ------------------------------------------------------------------
    # Culling and snapshot
    # ------------------------------------------------------------------
    def _cull_weakest(self, n: int) -> None:
        self.cells.sort(key=lambda c: c.energy + c.membrane)
        self.cells = self.cells[n:]

    def _snapshot(self) -> WorldSnapshot:
        cells_data = [
            {
                "id": c.id,
                "x": round(c.x, 1),
                "y": round(c.y, 1),
                "energy": round(c.energy, 3),
                "membrane": round(c.membrane, 3),
                "generation": c.generation,
                "lineage_id": c.lineage_id,
                "age": c.age,
                "param_count": len(c.genome.params),
            }
            for c in self.cells
        ]
        return WorldSnapshot(
            tick=self.tick_count,
            cells=cells_data,
            patches=[{"x": p.x, "y": p.y, "radius": p.radius, "level": round(p.level, 3)}
                     for p in self.patches],
            damage_zones=[{"x": z.x, "y": z.y, "radius": z.radius, "strength": z.strength}
                          for z in self.damage_zones],
            stats=_compute_stats(self.cells, self.tick_count,
                                 self._tick_births, self._tick_deaths),
        )

    def __del__(self) -> None:
        self._executor.shutdown(wait=False)


def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def _compute_stats(cells: list[Cell], tick: int, births: int, deaths: int) -> dict:
    if not cells:
        return {"tick": tick, "population": 0, "births": births, "deaths": deaths}
    energies = [c.energy for c in cells]
    membranes = [c.membrane for c in cells]
    generations = [c.generation for c in cells]
    param_counts = [len(c.genome.params) for c in cells]
    return {
        "tick": tick,
        "population": len(cells),
        "mean_energy": round(sum(energies) / len(energies), 3),
        "mean_membrane": round(sum(membranes) / len(membranes), 3),
        "mean_generation": round(sum(generations) / len(generations), 1),
        "max_generation": max(generations),
        "unique_lineages": len(set(c.lineage_id for c in cells)),
        "mean_param_count": round(sum(param_counts) / len(param_counts), 2),
        "births": births,
        "deaths": deaths,
    }
