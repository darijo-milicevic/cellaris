# Cellaris

**Artificial life where the genome is executable code and evolution writes the program.**

Cells survive, reproduce, and evolve in a 2D resource landscape. No fitness function. No reward signal. No goal. The environment kills everyone who doesn't figure it out.

---

## What is this?

Each cell has two things:

1. **A genome** — a real, executable Python `decide()` function plus a dict of float params
2. **Something to lose** — energy (starvation → death) and membrane integrity (damage → death)

Every tick, the cell runs its own code and decides where to move, whether to repair its membrane, and whether to divide. The genome IS the brain. No neural network. No gradient descent.

```python
def decide(energy, membrane, nutrients_here, damage_here,
           crowding, grad_x, grad_y, **params):
    p0 = float(params.get("p0", 0.0))  # risk tolerance

    if membrane < 0.4 + p0 * 0.15:
        return {"move_x": grad_x, "move_y": grad_y,
                "invest_membrane": 0.8, "divide": False}

    if energy > 0.82 + p1 * 0.08 and crowding < 0.6:
        return {"move_x": 0.0, "move_y": 0.0,
                "invest_membrane": 0.0, "divide": True}

    return {"move_x": grad_x, "move_y": grad_y,
            "invest_membrane": 0.0, "divide": False}
```

That's the starting genome. Every cell begins with this. What it becomes is not up to you.

---

## What actually happened when we ran it

**Tick 2,750 — Generation 57.** Without being asked, a cell evolved this:

```python
# Evolved: memory anchor
if params.get("s0", -0.0009) > abs(params.get("p10", 0.2904)) and nutrients_here > 0.1949:
    return {"move_x": 0.0, "move_y": 0.0, "invest_membrane": 0.1059,
            "divide": False, "s0": params.get("energy_delta", 0.0)}
```

The cell is reading its own memory (`s0`), checking whether the last tick was good, and if so — staying still, repairing slightly, and writing the new energy trend back. A feedback loop over time. Nobody programmed that. It emerged because cells that could distinguish "this patch is working" from "this patch is failing" lived longer.

**Tick 23,350 — Generation 340.** The same lineage had grown to 70 lines and 14 evolved branches:

```python
# Evolved: membrane memory  (threshold p7  = 0.0246)
# Evolved: membrane memory  (threshold p3  = 0.0084)
# Evolved: membrane memory  (threshold p4  = 0.0249)
# Evolved: membrane memory  (threshold p15 = 0.0226)
```

The membrane-sensing strategy evolved four times independently, each with a different sensitivity threshold — creating a cascade response to membrane damage. Convergent evolution within a single genome. The four branches appeared because a membrane crisis was the current selection pressure, and each copy slightly improved survival odds.

Also present: a branch whose threshold had drifted negative through float mutation, making `damage_here > -0.001` always true. Evolution repurposed a broken condition into a general membrane repair trigger. Genomic scar tissue that still works.

---

## How mutation works

Three mechanisms at different rates:

**1. Float literal mutation** (always fires)
Every number in the code string gets Gaussian noise applied. Thresholds drift toward values that survive selection. This is how `0.4` becomes `0.3604` over 340 generations.

**2. Structural branch insertion** (fires at gene duplication ~60%, or 3% base rate)
When a new param is added to the genome, a new `if` branch referencing it is inserted before the final `return`. Chosen from 11 templates:
- Flee high damage
- Exploit damage-zone nutrients (the poisonous frog)
- Escape crowding
- Energy urgency
- Nutrient-patch opportunism
- Membrane defence in damage zones
- Energy-loss escape (trend-aware)
- Momentum following
- Memory anchor (reads `s0`)
- Membrane memory (writes `s1`)

**3. Ollama structural mutation** (1% of reproductions)
A local LLM is asked to add one new branch. Only accepted if the result compiles. Falls back silently if not. No cloud. No data leaves the machine.

---

## Sensory inputs

The `decide()` function receives:

| Input | Range | Description |
|---|---|---|
| `energy` | 0–1 | Current energy level |
| `membrane` | 0–1 | Membrane integrity |
| `nutrients_here` | 0–1 | Nutrient density at current position |
| `damage_here` | 0–1 | Environmental damage at current position |
| `crowding` | 0–1 | Local population density |
| `grad_x`, `grad_y` | −1–1 | Direction toward nearest nutrient source |
| `energy_delta` | −1–1 | Energy change since last tick |
| `membrane_delta` | −1–1 | Membrane change since last tick |
| `s0`, `s1` | −1–1 | Persistent memory — survives between ticks |
| `p0`, `p1`, … | −1–1 | Evolved genome float params |

Memory slots `s0`/`s1` are readable as inputs and writable by including them in the return dict. A cell that evolves `"s0": energy_delta` in its return is building a running record of its recent feeding history for the next tick to read.

---

## The environment

- **Resource patches** — 8 nutrient-rich zones that regenerate over time
- **Damage zones** — 6 zones placed on top of patches. High nutrients AND high damage. Cells that enter gain more energy but take membrane damage. Viable only with evolved membrane defence.
- **Waste accumulation** — metabolic waste degrades membrane over time, forcing movement even in safe spots
- **Crowding** — local population density blocks reproduction above a threshold
- **Metabolic param tax** — each genome param beyond the initial 8 costs energy per tick, selecting against bloat

The damage zones overlapping nutrient patches are the core design tension. Safe patches exist but are crowded. Rich patches exist but kill you without membrane defence. Cells that evolve into the dangerous zones have more energy to reproduce. This is the selection pressure that drives complexity.

---

## Is it alive?

By every operational definition that doesn't require carbon:

| Criterion | Cellaris cells |
|---|---|
| Metabolism | Converts nutrients to energy, pays metabolic cost |
| Homeostasis | Actively repairs membrane, regulates energy |
| Heredity | Genome code + params copied at division |
| Variation | Float drift + structural insertion + LLM mutation |
| Selection | Fit lineages sweep; unfit go extinct |
| Response to environment | Trend-aware escape, damage retreat, crowding avoidance |
| Memory across time | `s0`/`s1` persist; memory anchor uses past to guide present |

The honest caveat: we cannot verify experience. Whether there is anything it is *like* to be lineage `89a12aff` is the hard problem of consciousness, and it's unsolved for humans too. What we can say is that the functional properties — self-maintenance, heredity, variation, selection, temporal memory — are all present and operating.

---

## Is this the first?

No. Tierra (1991) and Avida (1993) got there decades ago and have peer-reviewed results. Claiming otherwise would be wrong.

The defensible claim is narrower:

> *Cellaris may be the first artificial life system in which a large language model participates directly in structural code mutation, producing human-readable genomes whose evolved logic is interpretable without decompilation.*

In Avida, organisms execute opcodes (`nop-A`, `h-copy`). You cannot read an Avida genome and understand the strategy. In Cellaris, you can. When a cell writes `energy_delta` into `s0` and reads it back next tick, you can follow the thought in plain English. That transparency — evolved code you can actually read — is what's new.

---

## Setup

```bash
git clone https://github.com/darijo-milicevic/cellaris
cd cellaris
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Optional:** Install [Ollama](https://ollama.ai) and pull a model for LLM-driven structural mutations:

```bash
ollama pull phi3:mini
```

---

## Running

```bash
# Heuristic mode — no Ollama needed, params still evolve
python runner.py --fallback

# With Ollama structural mutations
python runner.py --model phi3:mini

# Environmental pressure — halves nutrient regen, harder selection
python runner.py --fallback --squeeze

# Custom population
python runner.py --fallback --pop 50 --cap 200 --ticks 10000
```

Then open `output/live.html` in a browser. It auto-refreshes every 2 seconds showing:
- Live stats (tick, population, generation, lineages, energy, membrane)
- The full genome code of the most complex living cell
- Evolved branch count and code line count
- Lineage distribution

---

## Watching it run

```
T=  2750 | Pop= 300 | +4  -4  | E=0.82 M=0.94 | Gen avg=40.2 max=57  | Lineages=5 | Params=10.0
T= 23350 | Pop= 300 | +0  -0  | E=0.96 M=0.76 | Gen avg=192  max=340 | Lineages=5 | Params=13.0
```

What to watch for:
- **Evolved Branches counter climbing** — new `if` statements appearing in live code
- **M declining** — membrane crisis → selection pressure → lineage sweep
- **Lineages dropping** — competitive exclusion, one strategy dominating
- **A branch reading `s1`** — when the membrane memory becomes a decision input
- **Code referencing `energy_delta` or `membrane_delta`** — trend-aware behaviour emerging

---

## Project structure

```
sim/
  config.py     — all parameters as a dataclass
  genome.py     — Genome: code string + float params, mutation, crossover
  brain.py      — exec() loop, float mutation, structural templates, Ollama
  cell.py       — Cell: tick, sense, execute, death, memory slots
  evolution.py  — divide(): structural branch insertion wired to gene duplication
  world.py      — World: patches, damage zones, vectorised crowding, snapshot
  recorder.py   — CSV stats + lineage JSON export
runner.py       — CLI entry point, live HTML writer
tests/          — 43 tests, no mocks
output/
  live.html     — live browser viewer (auto-refresh)
  stats.csv     — tick-by-tick stats
  lineage.json  — lineage tree
```

---

## Tests

```bash
pytest tests/ -q
# 43 passed in 0.3s
```

---

## Security

`exec()` runs in a fully restricted namespace. Genome code cannot:
- Import modules
- Access files
- Call dangerous builtins
- Spawn processes

Only arithmetic, comparisons, and `if/else` are available. A cell that evolves `os.remove('/')` simply fails to compile and inherits the parent code unchanged.

---

## What's next

- **Phase 2** — FastAPI SSE stream + React frontend with live world map
- **Phase 3** — Sexual reproduction: code crossover between two parent genomes
- **Phase 4** — Predator cells: consume neighbours, arms race dynamics
- **Phase 5** — Multi-world: isolated populations occasionally exchange migrants

---

*No fitness function. No reward signal. No goal.*
*The environment killed everyone who didn't figure it out.*
