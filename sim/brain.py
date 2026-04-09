"""
Brain — compiles and executes the genome's code string each tick.

Code mutation uses two mechanisms at different rates:
  1. Float literal mutation (always) — Gaussian noise on every number
     literal in the code string. Fast, reliable, always valid. This is
     the primary driver of code evolution — thresholds drift toward
     whatever values survive selection.
  2. Structural mutation via Ollama (rare, ~1%) — asks the LLM to add
     a new branch or condition. Only fires if the model produces valid
     compilable output. Falls back silently if not.

Security: exec runs in a restricted namespace. No imports, no file access,
no builtins beyond basic arithmetic and logic.
"""
from __future__ import annotations

import logging
import math
import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim.config import Config
    from sim.genome import Genome

log = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Restricted execution environment for genome code
# No imports, no file I/O, no dangerous builtins
# ------------------------------------------------------------------
_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "round": round,
    "float": float, "int": int, "bool": bool, "len": len,
    "sum": sum, "any": any, "all": all,
    "True": True, "False": False, "None": None,
}
_SAFE_MATH = {
    "sqrt": math.sqrt, "exp": math.exp, "tanh": math.tanh,
    "sin": math.sin, "cos": math.cos, "log": math.log,
    "pi": math.pi, "inf": math.inf,
}

# Ollama mutation prompt — tells the model exactly what to change and what not to touch
_MUTATION_PROMPT = """\
You are mutating the decision function of an artificial organism evolving in a 2D resource landscape.

Sensory inputs available to the function:
  energy          [0-1]   (0 = starvation death)
  membrane        [0-1]   (0 = membrane failure death)
  nutrients_here  [0-1]   (nutrient density at current position)
  damage_here     [0-1]   (environmental damage — some areas have BOTH high damage AND high nutrients)
  crowding        [0-1]   (local population density)
  grad_x, grad_y  [-1,1]  (unit vector toward nearest nutrient source)
  **params        dict    (genome floats AND extra sensory channels, all accessible via params.get())
    p0, p1, ...           genome float params, each in [-1, 1]
    energy_delta  [-1,1]  change in energy since last tick (positive = gaining, negative = losing)
    membrane_delta[-1,1]  change in membrane since last tick
    s0, s1        [-1,1]  persistent memory slots — survive between ticks, writable via return dict

Rules — do not break these:
  - Function signature must stay exactly: def decide(energy, membrane, nutrients_here, damage_here, crowding, grad_x, grad_y, **params)
  - Must return a dict with keys: move_x [-1,1], move_y [-1,1], invest_membrane [0,1], divide [bool]
  - May optionally include s0 and/or s1 in the return dict to write persistent memory (e.g. "s0": energy_delta)
  - No imports. No print. No loops. No file access. Only arithmetic and if/else.
  - Maximum 20 lines of code inside the function.
  - Only return the Python code block, no explanation, no markdown fences.

Introduce ONE small variation: change a threshold, add a branch, or reference a genome param differently.

Original:
{code}

Variation:"""


@dataclass
class Action:
    move_x: float = 0.0
    move_y: float = 0.0
    invest_membrane: float = 0.0
    divide: bool = False


_DEFAULT_ACTION = Action()


class Brain:
    def __init__(self) -> None:
        self._decide_fn = None         # compiled callable, cached
        self._cached_code: str = ""    # detect genome code changes
        self.state: dict = {"s0": 0.0, "s1": 0.0}  # persistent memory across ticks

    # ------------------------------------------------------------------
    # Decision — called every tick, pure Python exec
    # ------------------------------------------------------------------
    def get_action(self, genome: Genome, sensory: dict) -> Action:
        # Recompile only when the genome's code changes (e.g. after reproduction)
        if genome.code != self._cached_code:
            self._decide_fn = _compile(genome.code)
            self._cached_code = genome.code

        if self._decide_fn is not None:
            try:
                result = self._decide_fn(**sensory, **genome.params)
                # Extract memory writes — code can update s0/s1 in its return dict
                for k in ("s0", "s1"):
                    if k in result:
                        try:
                            self.state[k] = max(-1.0, min(1.0, float(result[k])))
                        except (TypeError, ValueError):
                            pass
                return _parse_action(result)
            except Exception as exc:
                log.debug("decide() raised %s — stumbling.", exc)

        return _heuristic(sensory)

    # ------------------------------------------------------------------
    # Code mutation — called by evolution.py at reproduction
    # ------------------------------------------------------------------
    def mutate_code(self, code: str, config: Config) -> str:
        """
        Two-stage mutation:
        1. Float literal mutation — always fires, mutates numeric thresholds.
        2. Structural mutation via Ollama — rare (~1%), adds new branches.
        """
        # Stage 1: mutate float literals in the code (point mutations)
        mutated = _mutate_floats(code)

        # Stage 2: structural mutation via Ollama (rare)
        if random.random() < 0.01 and not config.fallback_heuristic:
            mutated = self._ollama_structural_mutation(mutated, config)

        return mutated

    def _ollama_structural_mutation(self, code: str, config: Config) -> str:
        """Ask Ollama to add one new branch to the decide() function."""
        try:
            import ollama
            resp = ollama.generate(
                model=config.ollama_model,
                prompt=_MUTATION_PROMPT.format(code=code),
                options={"temperature": 0.8, "num_predict": 350},
                timeout=15,
            )
            candidate = resp["response"].strip()
            if candidate.startswith("```"):
                lines = candidate.splitlines()
                candidate = "\n".join(
                    l for l in lines if not l.strip().startswith("```")
                )
            if _compile(candidate) is not None:
                log.info("Structural mutation accepted (%d chars).", len(candidate))
                return candidate
        except Exception as exc:
            log.debug("Structural mutation failed (%s).", exc)
        return code


# ------------------------------------------------------------------
# Module-level helpers (no state)
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# Structural mutation templates
# Each template inserts a new if-branch that references a new param.
# {{...}} escapes to {…} after .format(p=param_key).
# The param's evolved value becomes the behavioral threshold.
# ------------------------------------------------------------------
_STRUCTURAL_TEMPLATES = [
    # Flee from high damage
    (
        '    # Evolved: flee high damage\n'
        '    if damage_here > abs(params.get("{p}", 0.5)):\n'
        '        return {{"move_x": -grad_x, "move_y": -grad_y, "invest_membrane": 0.3, "divide": False}}\n'
    ),
    # Stay in damage zone when nutrients are rich — the poisonous frog behaviour
    (
        '    # Evolved: exploit damage-zone nutrients\n'
        '    if damage_here > 0.003 and nutrients_here > abs(params.get("{p}", 0.4)):\n'
        '        return {{"move_x": grad_x * 0.4, "move_y": grad_y * 0.4, "invest_membrane": 0.5, "divide": False}}\n'
    ),
    # Escape crowding by moving away
    (
        '    # Evolved: escape crowding\n'
        '    if crowding > abs(params.get("{p}", 0.65)):\n'
        '        return {{"move_x": -grad_x, "move_y": -grad_y, "invest_membrane": 0.0, "divide": False}}\n'
    ),
    # Panic-seek nutrients when energy is critically low
    (
        '    # Evolved: energy urgency\n'
        '    if energy < abs(params.get("{p}", 0.3)):\n'
        '        return {{"move_x": grad_x, "move_y": grad_y, "invest_membrane": 0.0, "divide": False}}\n'
    ),
    # Divide opportunistically when sitting on a rich nutrient patch
    (
        '    # Evolved: nutrient-patch opportunism\n'
        '    if nutrients_here > abs(params.get("{p}", 0.55)) and energy > 0.75:\n'
        '        return {{"move_x": 0.0, "move_y": 0.0, "invest_membrane": 0.0, "divide": True}}\n'
    ),
    # Aggressive membrane repair when inside a damage zone
    (
        '    # Evolved: in-zone membrane defence\n'
        '    if damage_here > 0.002 and membrane < abs(params.get("{p}", 0.6)):\n'
        '        return {{"move_x": grad_x, "move_y": grad_y, "invest_membrane": 0.9, "divide": False}}\n'
    ),
    # Flee when energy is declining fast — trend-aware escape
    (
        '    # Evolved: energy-loss escape\n'
        '    if params.get("energy_delta", 0.0) < -abs(params.get("{p}", 0.02)):\n'
        '        return {{"move_x": -grad_x, "move_y": -grad_y, "invest_membrane": 0.0, "divide": False}}\n'
    ),
    # Chase nutrients when energy improving — momentum following
    (
        '    # Evolved: momentum follow\n'
        '    if params.get("energy_delta", 0.0) > abs(params.get("{p}", 0.01)):\n'
        '        return {{"move_x": grad_x, "move_y": grad_y, "invest_membrane": 0.0, "divide": False}}\n'
    ),
    # Use s0 as a memory flag — stay put when recently well-fed
    (
        '    # Evolved: memory anchor\n'
        '    if params.get("s0", 0.0) > abs(params.get("{p}", 0.3)) and nutrients_here > 0.2:\n'
        '        return {{"move_x": 0.0, "move_y": 0.0, "invest_membrane": 0.1, "divide": False, "s0": params.get("energy_delta", 0.0)}}\n'
    ),
    # Write membrane trend to s1 and flee when membrane declining
    (
        '    # Evolved: membrane memory\n'
        '    if params.get("membrane_delta", 0.0) < -abs(params.get("{p}", 0.015)):\n'
        '        return {{"move_x": grad_x * 0.5, "move_y": grad_y * 0.5, "invest_membrane": 0.7, "divide": False, "s1": membrane}}\n'
    ),
]

_FLOAT_RE = re.compile(r'-*\b(\d+\.\d+)\b')
_MULTI_MINUS_RE = re.compile(r'-{2,}')


def add_structural_branch(code: str, param_key: str) -> str:
    """Insert a randomly chosen if-branch referencing param_key before the final return."""
    template = random.choice(_STRUCTURAL_TEMPLATES)
    branch = template.format(p=param_key)
    last_return_pos = code.rfind('\n    return ')
    if last_return_pos == -1:
        return code
    candidate = code[:last_return_pos] + '\n' + branch + code[last_return_pos:]
    if _compile(candidate) is not None:
        log.info("Structural branch inserted referencing %s.", param_key)
        return candidate
    return code


def _mutate_floats(code: str, rate: float = 0.35, scale: float = 0.06) -> str:
    """
    Mutate float literals in the code string with Gaussian noise.
    Matches optional leading minus signs so they don't accumulate across generations.
    Also collapses any multi-minus sequences (---0.05 → -0.05 or 0.05) left by prior bugs.
    """
    # First collapse any accumulated ---...0.123 sequences
    code = _MULTI_MINUS_RE.sub(lambda m: '-' if len(m.group()) % 2 == 1 else '', code)

    def replace(m: re.Match) -> str:
        if random.random() < rate:
            original = float(m.group())
            mutated = original + random.gauss(0, scale * max(abs(original), 0.1))
            return f"{mutated:.4f}"
        return m.group()
    return _FLOAT_RE.sub(replace, code)


def _compile(code: str):
    """
    Compile a genome code string and return the `decide` callable,
    or None if compilation or initial exec fails.
    """
    try:
        ns = {"__builtins__": _SAFE_BUILTINS, **_SAFE_MATH}
        exec(compile(code, "<genome>", "exec"), ns)  # noqa: S102
        fn = ns.get("decide")
        return fn if callable(fn) else None
    except Exception as exc:
        log.debug("Genome compile failed: %s", exc)
        return None


def _parse_action(result: dict) -> Action:
    return Action(
        move_x=max(-1.0, min(1.0, float(result.get("move_x", 0.0)))),
        move_y=max(-1.0, min(1.0, float(result.get("move_y", 0.0)))),
        invest_membrane=max(0.0, min(1.0, float(result.get("invest_membrane", 0.0)))),
        divide=bool(result.get("divide", False)),
    )


def _heuristic(sensory: dict) -> Action:
    """Simple gradient-following fallback when code fails to exec."""
    gx = sensory.get("grad_x", 0.0) + random.gauss(0, 0.15)
    gy = sensory.get("grad_y", 0.0) + random.gauss(0, 0.15)
    mag = math.sqrt(gx ** 2 + gy ** 2) or 1.0
    invest = 0.4 if sensory.get("membrane", 1.0) < 0.4 else 0.0
    return Action(
        move_x=gx / mag,
        move_y=gy / mag,
        invest_membrane=invest,
        divide=sensory.get("energy", 0.0) > 0.85,
    )
