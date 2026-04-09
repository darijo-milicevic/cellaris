"""
runner.py — CLI simulation entry point.

Usage:
    python runner.py                        # run with defaults
    python runner.py --model llama3.2       # use a different Ollama model
    python runner.py --ticks 5000           # run for fixed number of ticks
    python runner.py --fallback             # heuristic brain (no Ollama needed)
    python runner.py --pop 20 --cap 150     # smaller population

Press Ctrl+C to stop. Stats exported to ./output/ on exit.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

from sim.config import Config

# --- Graceful shutdown flag ---
_stop = threading.Event()

def _handle_sigint(sig, frame):
    print("\n\nCtrl+C received — finishing current tick then stopping...")
    _stop.set()

signal.signal(signal.SIGINT, _handle_sigint)
from sim.recorder import Recorder
from sim.world import World


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cellaris — AI cell simulation")
    p.add_argument("--model", default=None, help="Ollama model name")
    p.add_argument("--ticks", type=int, default=0, help="Run N ticks then stop (0 = infinite)")
    p.add_argument("--pop", type=int, default=None, help="Initial population")
    p.add_argument("--cap", type=int, default=None, help="Population cap")
    p.add_argument("--fallback", action="store_true", help="Disable Ollama code mutation (params still evolve)")
    p.add_argument("--no-prompt-mutation", action="store_true",
                   help="Disable Ollama-driven prompt mutation")
    p.add_argument("--stats-every", type=int, default=50, help="Print stats every N ticks")
    p.add_argument("--output", default="output", help="Output directory for exports")
    p.add_argument("--squeeze", action="store_true",
                   help="Halve patch regen rates (environmental pressure)")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.model:
        cfg.ollama_model = args.model
    if args.pop:
        cfg.initial_population = args.pop
    if args.cap:
        cfg.population_cap = args.cap
    if args.fallback:
        cfg.fallback_heuristic = True
    if args.no_prompt_mutation:
        cfg.prompt_mutation_rate = 0.0
    cfg.stats_interval = args.stats_every
    return cfg


def _write_live_html(world, snapshot, path: str) -> None:
    """Write a self-refreshing HTML page showing the live genome code."""
    s = snapshot.stats
    # Pick the cell with the most complex code (most lines or most params)
    showcase = max(world.cells, key=lambda c: len(c.genome.params))
    code_html = showcase.genome.code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    params_str = ", ".join(f"{k}: {round(v, 3)}" for k, v in sorted(showcase.genome.params.items()))
    evolved_branches = showcase.genome.code.count("# Evolved:")
    code_lines = showcase.genome.code.count("\n")

    # Collect lineage counts
    from collections import Counter
    lineage_counts = Counter(c.lineage_id[:8] for c in world.cells)
    lineage_rows = "\n".join(
        f"<tr><td>{lid}</td><td>{cnt}</td></tr>"
        for lid, cnt in lineage_counts.most_common(10)
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="2">
  <title>Cellaris Live — T={s['tick']}</title>
  <style>
    body {{ font-family: monospace; background: #0d1117; color: #e6edf3; margin: 0; padding: 20px; }}
    h1 {{ color: #58a6ff; margin: 0 0 4px; }}
    .stats {{ display: flex; gap: 24px; flex-wrap: wrap; margin: 12px 0; }}
    .stat {{ background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 8px 14px; }}
    .stat .label {{ font-size: 11px; color: #8b949e; text-transform: uppercase; }}
    .stat .value {{ font-size: 22px; font-weight: bold; color: #58a6ff; }}
    .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 16px; margin: 12px 0; }}
    .panel h2 {{ margin: 0 0 10px; font-size: 14px; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }}
    pre {{ margin: 0; white-space: pre-wrap; font-size: 13px; line-height: 1.6; color: #a5d6ff; }}
    .params {{ font-size: 11px; color: #7ee787; word-break: break-all; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    td, th {{ padding: 4px 10px; text-align: left; border-bottom: 1px solid #21262d; }}
    th {{ color: #8b949e; font-weight: normal; }}
    .badge {{ display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 11px;
              background: #1f6feb; color: #e6edf3; margin-left: 6px; }}
    .refresh {{ font-size: 11px; color: #484f58; margin-top: 16px; }}
  </style>
</head>
<body>
  <h1>Cellaris <span class="badge">LIVE</span></h1>

  <div class="stats">
    <div class="stat"><div class="label">Tick</div><div class="value">{s['tick']:,}</div></div>
    <div class="stat"><div class="label">Population</div><div class="value">{s['population']}</div></div>
    <div class="stat"><div class="label">Gen avg / max</div><div class="value">{s['mean_generation']:.0f} / {s['max_generation']}</div></div>
    <div class="stat"><div class="label">Lineages</div><div class="value">{s['unique_lineages']}</div></div>
    <div class="stat"><div class="label">Energy</div><div class="value">{s['mean_energy']:.2f}</div></div>
    <div class="stat"><div class="label">Membrane</div><div class="value">{s['mean_membrane']:.2f}</div></div>
    <div class="stat"><div class="label">Params avg</div><div class="value">{s['mean_param_count']:.0f}</div></div>
    <div class="stat"><div class="label">Births / Deaths</div><div class="value">+{s['births']} / -{s['deaths']}</div></div>
    <div class="stat"><div class="label">Evolved Branches</div><div class="value" style="color:#7ee787">{evolved_branches}</div></div>
    <div class="stat"><div class="label">Code Lines</div><div class="value">{code_lines}</div></div>
  </div>

  <div class="panel">
    <h2>Most Complex Genome — gen {showcase.generation}, lineage {showcase.lineage_id[:8]} ({len(showcase.genome.params)} params, {evolved_branches} evolved branches)</h2>
    <pre>{code_html}</pre>
    <div class="params" style="margin-top:10px">{params_str}</div>
  </div>

  <div class="panel">
    <h2>Lineage Distribution (top 10)</h2>
    <table>
      <tr><th>Lineage</th><th>Cells</th></tr>
      {lineage_rows}
    </table>
  </div>

  <div class="refresh">Auto-refreshes every 2 seconds &mdash; {s['tick']} ticks logged</div>
</body>
</html>"""
    try:
        with open(path, "w") as f:
            f.write(html)
    except OSError:
        pass


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    print("=" * 60)
    print("  Cellaris — Artificial Life Simulation")
    print("=" * 60)
    print(f"  Model : {cfg.ollama_model}")
    print(f"  Pop   : {cfg.initial_population} (cap {cfg.population_cap})")
    print(f"  Code mutation (Ollama): {'disabled (--fallback)' if cfg.fallback_heuristic else f'{cfg.prompt_mutation_rate:.0%} per reproduction'}")
    print("=" * 60)
    print("Press Ctrl+C to stop.\n")

    world = World(cfg)
    recorder = Recorder()

    os.makedirs(args.output, exist_ok=True)

    if args.squeeze:
        for patch in world.patches:
            patch.regen_rate *= 0.5
        print("  [squeeze] Patch regen halved — environment is harsher.")

    # Rolling accumulators for the display interval
    interval_births = 0
    interval_deaths = 0

    try:
        while not _stop.is_set():
            t0 = time.monotonic()
            snapshot = world.tick()

            interval_births += snapshot.stats.get("births", 0)
            interval_deaths += snapshot.stats.get("deaths", 0)

            if world.tick_count % cfg.stats_interval == 0:
                recorder.record_snapshot(snapshot)
                s = snapshot.stats
                print(
                    f"T={s['tick']:>6} | "
                    f"Pop={s['population']:>4} | "
                    f"+{interval_births:<3} -{interval_deaths:<3} | "
                    f"E={s['mean_energy']:.2f} M={s['mean_membrane']:.2f} | "
                    f"Gen avg={s['mean_generation']:.1f} max={s['max_generation']} | "
                    f"Lineages={s['unique_lineages']} | "
                    f"Params={s['mean_param_count']:.1f}"
                )
                interval_births = 0
                interval_deaths = 0

                # Every 500 ticks, print the code of the oldest living cell
                if s["tick"] % 500 == 0 and world.cells:
                    oldest = max(world.cells, key=lambda c: c.generation)
                    print(f"\n--- Oldest cell (gen {oldest.generation}, lineage {oldest.lineage_id[:8]}) ---")
                    print(oldest.genome.code)
                    print(f"  params: { {k: round(v,3) for k,v in oldest.genome.params.items()} }")
                    print("---\n")

                # Write live HTML viewer every stats interval
                if world.cells:
                    _write_live_html(world, snapshot, os.path.join(args.output, "live.html"))

                if s["population"] == 0:
                    print("\nExtinction event. Simulation ended.")
                    break

            if args.ticks and world.tick_count >= args.ticks:
                print(f"\nReached {args.ticks} ticks. Stopping.")
                break

            # Throttle to tick_rate
            elapsed = time.monotonic() - t0
            sleep = (1.0 / cfg.tick_rate) - elapsed
            if sleep > 0:
                time.sleep(sleep)

    except KeyboardInterrupt:
        pass  # handled by signal handler above

    finally:
        stats_path = os.path.join(args.output, "stats.csv")
        lineage_path = os.path.join(args.output, "lineage.json")
        recorder.export_stats_csv(stats_path)
        recorder.export_lineage_json(lineage_path)
        print(f"\nExported → {stats_path}")
        print(f"Exported → {lineage_path}")
        print(f"\nFinal: {recorder.summary()}")


if __name__ == "__main__":
    main()
