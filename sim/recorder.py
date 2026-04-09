"""
Recorder — tracks lineage events and population statistics.

Everything here is append-only. The recorder observes the world; it never
modifies it. Export methods produce data for post-run analysis or the API.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim.cell import Cell
    from sim.world import WorldSnapshot


@dataclass
class BirthEvent:
    tick: int
    cell_id: str
    parent_id: str | None
    lineage_id: str
    generation: int
    genome_param_count: int


@dataclass
class DeathEvent:
    tick: int
    cell_id: str
    lineage_id: str
    cause: str
    age: int
    generation: int


class Recorder:
    def __init__(self) -> None:
        self.births: list[BirthEvent] = []
        self.deaths: list[DeathEvent] = []
        self.stats_history: list[dict] = []
        self._start_time: float = time.time()

    def record_birth(self, tick: int, cell: Cell) -> None:
        self.births.append(BirthEvent(
            tick=tick,
            cell_id=cell.id,
            parent_id=cell.parent_id,
            lineage_id=cell.lineage_id,
            generation=cell.generation,
            genome_param_count=len(cell.genome.params),
        ))

    def record_death(self, tick: int, cell: Cell, cause: str) -> None:
        self.deaths.append(DeathEvent(
            tick=tick,
            cell_id=cell.id,
            lineage_id=cell.lineage_id,
            cause=cause,
            age=cell.age,
            generation=cell.generation,
        ))

    def record_snapshot(self, snapshot: WorldSnapshot) -> None:
        self.stats_history.append({
            **snapshot.stats,
            "elapsed_s": round(time.time() - self._start_time, 1),
        })

    def export_stats_csv(self, path: str) -> None:
        if not self.stats_history:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.stats_history[0].keys())
            writer.writeheader()
            writer.writerows(self.stats_history)

    def export_lineage_json(self, path: str) -> None:
        data = {
            "births": [vars(b) for b in self.births],
            "deaths": [vars(d) for d in self.deaths],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def summary(self) -> str:
        if not self.stats_history:
            return "No data recorded."
        last = self.stats_history[-1]
        elapsed = last.get("elapsed_s", 0)
        return (
            f"Tick {last['tick']} | Pop {last['population']} | "
            f"MeanE={last['mean_energy']:.2f} | MeanM={last['mean_membrane']:.2f} | "
            f"Gen={last.get('mean_generation', '?')} | "
            f"Lineages={last.get('unique_lineages', '?')} | "
            f"{elapsed}s elapsed"
        )
