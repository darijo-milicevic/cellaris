from dataclasses import dataclass, field


@dataclass
class Config:
    # --- World ---
    world_size: float = 200.0
    tick_rate: int = 30             # ticks/sec target (lower for Ollama latency)

    # --- Population ---
    initial_population: int = 30   # small — each cell calls Ollama
    population_cap: int = 300

    # --- Genome ---
    initial_param_count: int = 8   # generic floats p0..p7
    param_range: tuple = (-1.0, 1.0)

    # --- Energy / Metabolism ---
    base_metabolism: float = 0.003
    genome_size_cost: float = 0.0005   # extra cost per param beyond initial_param_count
    nutrient_energy_value: float = 0.06
    max_consume_rate: float = 0.3      # nutrients consumed per tick at location
    move_speed: float = 2.0            # world units per tick
    move_energy_cost: float = 0.0005   # per unit moved

    # --- Membrane ---
    waste_rate: float = 0.0003            # 3× faster waste accumulation → pressure arrives sooner
    waste_membrane_damage: float = 0.001  # 2× damage per unit of waste
    membrane_repair_rate: float = 0.1      # integrity/tick when investing
    membrane_repair_cost: float = 0.02     # energy/tick when investing
    crowding_limit: float = 0.75

    # --- Mutation ---
    param_mutation_rate: float = 0.15      # prob per param to mutate
    param_mutation_scale: float = 0.12     # gaussian sigma
    param_duplication_rate: float = 0.05   # prob of adding a new param on division
    prompt_mutation_rate: float = 0.08     # prob of promot variation on division
    crossover_rate: float = 0.01

    # --- Environment ---
    num_resource_patches: int = 8
    num_damage_zones: int = 6             # more damage zones = more Gap opportunities
    damage_zone_nutrient_bonus: float = 3.0  # richer reward inside zones — worth the risk
    ambient_energy: float = 0.0008            # baseline harvestable anywhere

    # --- Brain / Ollama ---
    # Ollama is used ONLY for code mutation at reproduction, not per-tick decisions.
    # Per-tick decisions come from exec'ing the genome's code (microseconds, no LLM).
    ollama_model: str = "phi3:mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_temperature: float = 0.65     # higher = more creative code mutations
    brain_workers: int = 4               # parallel code mutations at reproduction
    fallback_heuristic: bool = False     # if True, skip Ollama code mutation (params still evolve)

    # --- Recorder ---
    stats_interval: int = 50             # ticks between stat snapshots
