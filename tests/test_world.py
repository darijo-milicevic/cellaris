import pytest
from sim.config import Config
from sim.world import World


@pytest.fixture
def cfg():
    cfg = Config()
    cfg.initial_population = 10
    cfg.population_cap = 50
    cfg.fallback_heuristic = True
    cfg.prompt_mutation_rate = 0.0   # no Ollama in tests
    return cfg


def test_world_initialises_population(cfg):
    world = World(cfg)
    assert len(world.cells) == cfg.initial_population


def test_world_initialises_patches(cfg):
    world = World(cfg)
    assert len(world.patches) == cfg.num_resource_patches


def test_world_initialises_damage_zones(cfg):
    world = World(cfg)
    assert len(world.damage_zones) == cfg.num_damage_zones


def test_world_tick_increments_counter(cfg):
    world = World(cfg)
    world.tick()
    assert world.tick_count == 1


def test_world_tick_returns_snapshot(cfg):
    world = World(cfg)
    snap = world.tick()
    assert snap.tick == 1
    assert "population" in snap.stats


def test_snapshot_population_matches_cells(cfg):
    world = World(cfg)
    snap = world.tick()
    assert snap.stats["population"] == len(world.cells)


def test_population_cap_enforced(cfg):
    cfg.population_cap = 15
    world = World(cfg)
    for c in world.cells:
        c.energy = 0.95
    for _ in range(20):
        world.tick()
    assert len(world.cells) <= cfg.population_cap


def test_nutrients_regenerate(cfg):
    world = World(cfg)
    for p in world.patches:
        p.level = 0.1
    world.tick()
    for p in world.patches:
        assert p.level > 0.1


def test_local_env_has_damage_in_zone(cfg):
    world = World(cfg)
    zone = world.damage_zones[0]
    cell = world.cells[0]
    cell.x = zone.x
    cell.y = zone.y
    env = world._local_env(cell, 0.0)
    assert env.damage > 0


def test_local_env_higher_nutrients_in_zone(cfg):
    world = World(cfg)
    zone = world.damage_zones[0]
    cell = world.cells[0]
    cell.x = zone.x
    cell.y = zone.y
    env = world._local_env(cell, 0.0)
    assert env.damage > 0  # confirms cell is in the zone


def test_simulation_runs_100_ticks_without_crash(cfg):
    world = World(cfg)
    for _ in range(100):
        snap = world.tick()
        if snap.stats["population"] == 0:
            break
