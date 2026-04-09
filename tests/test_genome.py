import random
import pytest
from sim.config import Config
from sim.genome import Genome, BASE_CODE
from sim.brain import add_structural_branch, _mutate_floats, _compile


@pytest.fixture
def cfg():
    return Config()


def test_random_genome_has_correct_param_count(cfg):
    g = Genome.random(cfg)
    assert len(g.params) == cfg.initial_param_count


def test_params_within_range(cfg):
    for _ in range(20):
        g = Genome.random(cfg)
        lo, hi = cfg.param_range
        for v in g.params.values():
            assert lo <= v <= hi


def test_random_genome_has_base_code(cfg):
    g = Genome.random(cfg)
    assert "def decide" in g.code


def test_mutation_stays_in_range(cfg):
    g = Genome.random(cfg)
    cfg.param_mutation_rate = 1.0
    mutated = g.mutate_params(cfg)
    lo, hi = cfg.param_range
    for v in mutated.values():
        assert lo <= v <= hi


def test_mutation_can_add_param(cfg):
    cfg.param_duplication_rate = 1.0
    g = Genome.random(cfg)
    mutated = g.mutate_params(cfg)
    assert len(mutated) == len(g.params) + 1


def test_copy_with_mutation_increments_generation(cfg):
    g = Genome.random(cfg)
    child = g.copy_with_mutation(cfg)
    assert child.generation == g.generation + 1


def test_copy_with_mutation_preserves_lineage(cfg):
    g = Genome.random(cfg)
    child = g.copy_with_mutation(cfg)
    assert child.lineage_id == g.lineage_id


def test_copy_accepts_code_override(cfg):
    g = Genome.random(cfg)
    new_code = "def decide(**kwargs): return {'move_x':0,'move_y':0,'invest_membrane':0,'divide':False}"
    child = g.copy_with_mutation(cfg, mutated_code=new_code)
    assert child.code == new_code


def test_crossover_blends_params(cfg):
    random.seed(42)
    a = Genome.random(cfg)
    b = Genome.random(cfg)
    child = a.crossover(b, cfg)
    for k in set(a.params) & set(b.params):
        lo = min(a.params[k], b.params[k])
        hi = max(a.params[k], b.params[k])
        assert lo - 1e-9 <= child.params[k] <= hi + 1e-9


def test_extra_loci_count_zero_at_initial(cfg):
    g = Genome.random(cfg)
    assert g.extra_loci_count(cfg) == 0


def test_extra_loci_count_increases_after_duplication(cfg):
    cfg.param_duplication_rate = 1.0
    g = Genome.random(cfg)
    child = g.copy_with_mutation(cfg)
    assert child.extra_loci_count(cfg) == 1


# ------------------------------------------------------------------
# Structural mutation / float cleanup
# ------------------------------------------------------------------
def test_add_structural_branch_inserts_code():
    original_lines = BASE_CODE.count('\n')
    result = add_structural_branch(BASE_CODE, "p42")
    assert result.count('\n') > original_lines
    assert "p42" in result


def test_add_structural_branch_stays_compilable():
    result = add_structural_branch(BASE_CODE, "p99")
    assert _compile(result) is not None


def test_mutate_floats_collapses_multi_minus():
    code = 'x = ---0.0500\ny = ----0.1000\n'
    result = _mutate_floats(code, rate=0.0)  # rate=0: no noise, just cleanup
    assert '---' not in result
    assert '----' not in result


def test_divide_with_duplication_inserts_branch(cfg):
    from sim.brain import Brain
    from sim.cell import Cell
    from sim.evolution import divide
    cfg.param_duplication_rate = 1.0  # always duplicate
    g = Genome.random(cfg)
    parent = Cell.spawn(genome=g, brain=Brain(), x=50.0, y=50.0, energy=0.9)
    # Run divide many times; at least one should insert a branch (30% chance each)
    inserted = False
    for _ in range(30):
        child = divide(parent, cfg)
        new_keys = set(child.genome.params) - set(g.params)
        if new_keys and any(k in child.genome.code for k in new_keys):
            inserted = True
            assert _compile(child.genome.code) is not None
            break
    assert inserted, "Expected at least one structural branch insertion in 30 trials"
