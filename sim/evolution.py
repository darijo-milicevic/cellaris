"""
Evolution — reproduction and code variation.

At reproduction:
  - Float params always mutate (Gaussian noise)
  - The decide() code mutates via Ollama at rate `prompt_mutation_rate`
  - If Ollama is unavailable, params mutate but code is inherited unchanged

The code mutation is where genuine novelty enters the population.
A cell whose mutated code enters a damage zone (because the code now says
"damage_here is acceptable when nutrients_here is high") will outcompete
in that niche if it survives.
"""
from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim.config import Config

from sim.brain import Brain, add_structural_branch
from sim.cell import Cell
from sim.genome import Genome


def divide(parent: Cell, config: Config) -> Cell:
    """Asexual reproduction with param mutation and occasional code mutation."""
    mutated_code = None
    if random.random() < config.prompt_mutation_rate:
        mutated_code = parent.brain.mutate_code(parent.genome.code, config)

    child_genome = parent.genome.copy_with_mutation(config, mutated_code)

    # Structural branch insertion: two triggers
    new_keys = set(child_genome.params) - set(parent.genome.params)
    if new_keys and random.random() < 0.6:
        # Gene duplication fired — insert a branch referencing the new param (60% chance)
        new_key = next(iter(new_keys))
        child_genome.code = add_structural_branch(child_genome.code, new_key)
    elif not new_keys and random.random() < 0.03:
        # Base rate: occasionally insert a branch referencing a random existing param
        if child_genome.params:
            random_key = random.choice(list(child_genome.params.keys()))
            child_genome.code = add_structural_branch(child_genome.code, random_key)

    parent.energy *= 0.5
    child_energy = parent.energy

    angle = random.uniform(0, 2 * math.pi)
    offset = random.uniform(1.0, 3.0)
    cx = max(0.0, min(config.world_size, parent.x + math.cos(angle) * offset))
    cy = max(0.0, min(config.world_size, parent.y + math.sin(angle) * offset))

    return Cell.spawn(
        genome=child_genome,
        brain=Brain(),
        x=cx,
        y=cy,
        energy=child_energy,
        parent_id=parent.id,
    )
