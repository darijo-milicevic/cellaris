import pytest
from sim.brain import Brain, _compile
from sim.cell import Cell, LocalEnvironment
from sim.config import Config
from sim.genome import Genome, BASE_CODE


@pytest.fixture
def cfg():
    return Config()


@pytest.fixture
def healthy_env():
    return LocalEnvironment(
        nutrients=0.8, damage=0.0, ambient=0.001,
        crowding=0.1, grad_x=0.0, grad_y=0.0,
    )


@pytest.fixture
def empty_env():
    return LocalEnvironment(
        nutrients=0.0, damage=0.0, ambient=0.0,
        crowding=0.0, grad_x=0.0, grad_y=0.0,
    )


def make_cell(cfg: Config, energy: float = 0.7, code: str = BASE_CODE) -> Cell:
    genome = Genome.random(cfg)
    genome.code = code
    return Cell.spawn(genome=genome, brain=Brain(), x=100.0, y=100.0, energy=energy)


# ------------------------------------------------------------------
# Brain / code execution
# ------------------------------------------------------------------
def test_base_code_compiles():
    fn = _compile(BASE_CODE)
    assert fn is not None and callable(fn)


def test_base_code_returns_valid_action():
    fn = _compile(BASE_CODE)
    result = fn(energy=0.6, membrane=0.9, nutrients_here=0.5, damage_here=0.0,
                crowding=0.2, grad_x=0.5, grad_y=0.3)
    assert "move_x" in result and "divide" in result


def test_base_code_divides_when_energy_high():
    fn = _compile(BASE_CODE)
    result = fn(energy=0.95, membrane=0.9, nutrients_here=0.5, damage_here=0.0,
                crowding=0.1, grad_x=0.0, grad_y=0.0, p0=0.0, p1=0.0)
    assert result["divide"] is True


def test_base_code_no_divide_when_crowded():
    fn = _compile(BASE_CODE)
    result = fn(energy=0.95, membrane=0.9, nutrients_here=0.5, damage_here=0.0,
                crowding=0.9, grad_x=0.0, grad_y=0.0, p0=0.0, p1=0.0)
    assert result["divide"] is False


def test_base_code_repairs_membrane_when_low():
    fn = _compile(BASE_CODE)
    result = fn(energy=0.7, membrane=0.2, nutrients_here=0.5, damage_here=0.0,
                crowding=0.1, grad_x=0.0, grad_y=0.0, p0=0.0, p1=0.0)
    assert result["invest_membrane"] > 0


def test_invalid_code_returns_none():
    assert _compile("this is not python") is None


def test_code_without_decide_returns_none():
    assert _compile("x = 1 + 1") is None


# ------------------------------------------------------------------
# Cell lifecycle
# ------------------------------------------------------------------
def test_cell_survives_healthy_env(cfg, healthy_env):
    cell = make_cell(cfg, energy=0.7)
    result = cell.tick(healthy_env, cfg)
    assert not result.died


def test_cell_dies_from_starvation(cfg, empty_env):
    cell = make_cell(cfg, energy=0.0)
    result = cell.tick(empty_env, cfg)
    assert result.died
    assert result.death_cause == "starvation"


def test_cell_membrane_degraded_by_damage(cfg):
    env = LocalEnvironment(nutrients=0.5, damage=0.5, ambient=0.001,
                           crowding=0.1, grad_x=0.0, grad_y=0.0)
    cell = make_cell(cfg, energy=0.7)
    initial_m = cell.membrane
    cell.tick(env, cfg)
    assert cell.membrane < initial_m


def test_cell_gains_energy_from_nutrients(cfg, healthy_env):
    cell = make_cell(cfg, energy=0.3)
    cell.tick(healthy_env, cfg)
    assert cell.energy > 0.3 - cfg.base_metabolism - 0.01  # net positive


def test_cell_age_increments(cfg, healthy_env):
    cell = make_cell(cfg, energy=0.7)
    assert cell.age == 0
    cell.tick(healthy_env, cfg)
    assert cell.age == 1


def test_divide_signal_fires(cfg, healthy_env):
    # Use code that always divides
    code = "def decide(**k): return {'move_x':0,'move_y':0,'invest_membrane':0,'divide':True}"
    cell = make_cell(cfg, energy=0.9, code=code)
    result = cell.tick(healthy_env, cfg)
    assert result.divide


def test_no_divide_when_crowded(cfg):
    crowded_env = LocalEnvironment(nutrients=0.8, damage=0.0, ambient=0.001,
                                   crowding=0.95, grad_x=0.0, grad_y=0.0)
    cell = make_cell(cfg, energy=0.9)
    result = cell.tick(crowded_env, cfg)
    # crowding > crowding_limit blocks division regardless of code output
    assert not result.divide


def test_cell_stays_in_world_bounds(cfg, healthy_env):
    code = "def decide(**k): return {'move_x':1.0,'move_y':1.0,'invest_membrane':0,'divide':False}"
    genome = Genome.random(cfg)
    genome.code = code
    cell = Cell.spawn(genome=genome, brain=Brain(),
                      x=cfg.world_size - 0.1, y=cfg.world_size - 0.1)
    cell.tick(healthy_env, cfg)
    assert 0 <= cell.x <= cfg.world_size
    assert 0 <= cell.y <= cfg.world_size


def test_membrane_repairs_when_low(cfg, healthy_env):
    cell = make_cell(cfg, energy=0.7)
    cell.membrane = 0.2  # well below 0.4 threshold in BASE_CODE
    cell.tick(healthy_env, cfg)
    assert cell.membrane > 0.2


def test_sense_returns_correct_keys(cfg, healthy_env):
    cell = make_cell(cfg, energy=0.7)
    s = cell.sense(healthy_env)
    for key in ("energy", "membrane", "nutrients_here", "damage_here",
                "crowding", "grad_x", "grad_y"):
        assert key in s
