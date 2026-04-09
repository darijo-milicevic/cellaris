"""
Genome — float params dict + an executable Python function string.

The `code` field IS the cell's brain. It defines a `decide()` function that
maps sensory inputs to actions. Evolution mutates both the float params and
the code itself (via Ollama). Cells whose code produces better decisions in
their local environment outcompete neighbours. No fitness function. Selection
through survival.

Mutation operates at two speeds:
  Fast  — Gaussian noise on float params (every reproduction)
  Slow  — Ollama generates a code variation (8% of reproductions)
"""
from __future__ import annotations

import random
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim.config import Config

# ------------------------------------------------------------------
# The base code every founding cell inherits.
# Ollama mutations diverge from this template over generations.
# p0, p1 reference the genome's float params — giving params meaning.
# As gene duplication adds p2, p3..., evolved code will start using them.
# ------------------------------------------------------------------
BASE_CODE = '''\
def decide(energy, membrane, nutrients_here, damage_here, crowding, grad_x, grad_y, **params):
    p0 = float(params.get("p0", 0.0))  # risk tolerance [-1, 1]
    p1 = float(params.get("p1", 0.0))  # energy reserve offset [-1, 1]

    # Protect membrane when integrity is low
    if membrane < 0.4 + p0 * 0.15:
        return {"move_x": grad_x, "move_y": grad_y, "invest_membrane": 0.8, "divide": False}

    # Reproduce when energy reserves are sufficient
    if energy > 0.82 + p1 * 0.08 and crowding < 0.6:
        return {"move_x": 0.0, "move_y": 0.0, "invest_membrane": 0.0, "divide": True}

    # Seek nutrients by default
    return {"move_x": grad_x, "move_y": grad_y, "invest_membrane": 0.0, "divide": False}
'''


@dataclass
class Genome:
    params: dict[str, float]   # generic floats; names like p0, p1, ... or evolved labels
    code: str                  # executable Python — the cell's decision function
    lineage_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    generation: int = 0

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------
    def mutate_params(self, config: Config) -> dict[str, float]:
        mutated = {}
        lo, hi = config.param_range
        for k, v in self.params.items():
            if random.random() < config.param_mutation_rate:
                noise = random.gauss(0, config.param_mutation_scale * (hi - lo))
                mutated[k] = max(lo, min(hi, v + noise))
            else:
                mutated[k] = v

        # Gene duplication — new param that future code mutations can reference
        if random.random() < config.param_duplication_rate and self.params:
            source = random.choice(list(self.params.keys()))
            new_key = f"p{len(mutated)}"
            noise = random.gauss(0, config.param_mutation_scale * (hi - lo) * 2)
            mutated[new_key] = max(lo, min(hi, self.params[source] + noise))

        return mutated

    def copy_with_mutation(self, config: Config, mutated_code: str | None = None) -> Genome:
        """
        Produce a child genome.
        mutated_code — supplied by Brain.mutate_code() when Ollama fires.
        If None, the parent code is inherited unchanged (params still mutate).
        """
        return Genome(
            params=self.mutate_params(config),
            code=mutated_code if mutated_code is not None else self.code,
            lineage_id=self.lineage_id,
            generation=self.generation + 1,
        )

    def crossover(self, other: Genome, config: Config) -> Genome:
        all_keys = set(self.params) | set(other.params)
        blended = {}
        for k in all_keys:
            a = self.params.get(k)
            b = other.params.get(k)
            if a is None:
                blended[k] = b
            elif b is None:
                blended[k] = a
            else:
                blended[k] = (a + b) / 2.0
        code = self.code if random.random() < 0.5 else other.code
        return Genome(
            params=blended,
            code=code,
            lineage_id=self.lineage_id,
            generation=max(self.generation, other.generation) + 1,
        )

    def extra_loci_count(self, config: Config) -> int:
        return max(0, len(self.params) - config.initial_param_count)

    @classmethod
    def random(cls, config: Config) -> Genome:
        lo, hi = config.param_range
        params = {f"p{i}": random.uniform(lo, hi) for i in range(config.initial_param_count)}
        return cls(params=params, code=BASE_CODE)

    def __repr__(self) -> str:
        return (
            f"Genome(gen={self.generation}, params={len(self.params)}, "
            f"lineage={self.lineage_id[:8]})"
        )
