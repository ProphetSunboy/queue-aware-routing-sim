import argparse
from collections import deque
from pathlib import Path
import random

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns


def build_grid(n: int = 6, seed: int = 42) -> nx.DiGraph:
    """Builds a strongly connected n x n directed grid with randomized link parameters."""
    rng = random.Random(seed)
    graph = nx.grid_2d_graph(n, n).to_directed()
    for u, v in graph.edges():
        graph[u][v].update(
            length=rng.randint(2, 5),
            capacity=rng.randint(4, 8),
        )
    return graph


def make_bridge_grid(base_graph: nx.DiGraph) -> nx.DiGraph:
    """Creates a two-bridge bottleneck topology by removing cross-cut edges except rows 1 and 4."""
    graph = base_graph.copy()
    n = int(len(graph) ** 0.5)
    cut_col = n // 2 - 1
    for row in range(n):
        if row not in (1, 4):
            graph.remove_edge((row, cut_col), (row, cut_col + 1))
            graph.remove_edge((row, cut_col + 1), (row, cut_col))
    return graph


def choose_next_edge(
    graph: nx.DiGraph,
    current_node: tuple[int, int],
    dest_node: tuple[int, int],
    road_buffers: dict[tuple, deque],
    is_motivated: bool,
    k: float,
    rng: random.Random,
    random_detour: bool = False,
) -> tuple[int, int] | None:
    """Selects the next outgoing node via Dijkstra's algorithm using dynamic queue weights."""

    def edge_weight(u: tuple[int, int], v: tuple[int, int], data: dict) -> float:
        if random_detour and is_motivated:
            return data["length"] * rng.uniform(1.0, 2.5)
        multiplier = k if is_motivated else 1.0
        return data["length"] + len(road_buffers[(u, v)]) * multiplier

    path = nx.shortest_path(graph, current_node, dest_node, weight=edge_weight)
    return path[1] if len(path) > 1 else None


def run_simulation(
    graph: nx.DiGraph,
    alpha: float = 0.3,
    k: float = 1.0,
    seed: int = 0,
    steps: int = 200,
    green_phase: int = 4,
    lam: float = 5.0,
    random_detour: bool = False,
) -> dict:
    """Runs a single discrete-time mesoscopic traffic simulation episode."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed=seed)

    nodes = list(graph.nodes())
    in_edges = {v: list(graph.in_edges(v)) for v in nodes}
    spawn_buffers = {v: deque() for v in nodes}
    road_buffers = {e: deque() for e in graph.edges()}

    finished_all = []
    finished_motivated = []
    finished_selfish = []

    for t in range(steps):
        # 1. Demand generation (Poisson arrivals)
        num_arrivals = np_rng.poisson(lam=lam)
        for _ in range(num_arrivals):
            src, dst = rng.sample(nodes, 2)
            is_motivated = rng.random() < alpha
            nxt = choose_next_edge(
                graph, src, dst, road_buffers, is_motivated, k, rng, random_detour
            )
            first_edge = (src, nxt)
            edge_data = graph[src][nxt]

            vehicle = {
                "dest": dst,
                "motivated": is_motivated,
                "born_at": t,
                "ready_at": t + edge_data["length"],
            }
            if len(road_buffers[first_edge]) < edge_data["capacity"]:
                road_buffers[first_edge].append(vehicle)
            else:
                spawn_buffers[src].append(vehicle)

        # 2. Signalized intersection traversal & spillback
        for v in nodes:
            incoming = in_edges[v]
            if not incoming:
                continue

            u, _ = incoming[(t // green_phase) % len(incoming)]
            active_queue = road_buffers[(u, v)]

            if active_queue and active_queue[0]["ready_at"] <= t:
                vehicle = active_queue[0]
                travel_time = t - vehicle["born_at"]

                if v == vehicle["dest"]:
                    active_queue.popleft()
                    finished_all.append(travel_time)
                    if vehicle["motivated"]:
                        finished_motivated.append(travel_time)
                    else:
                        finished_selfish.append(travel_time)
                else:
                    nxt = choose_next_edge(
                        graph, v, vehicle["dest"], road_buffers,
                        vehicle["motivated"], k, rng, random_detour
                    )
                    nxt_edge = (v, nxt)
                    nxt_data = graph[v][nxt]

                    # Transfer only if downstream edge has capacity (otherwise spillback occurs)
                    if len(road_buffers[nxt_edge]) < nxt_data["capacity"]:
                        active_queue.popleft()
                        vehicle["ready_at"] = t + nxt_data["length"]
                        road_buffers[nxt_edge].append(vehicle)

            # 3. Release vehicles waiting in virtual entry buffer
            still_waiting = deque()
            while spawn_buffers[v]:
                vehicle = spawn_buffers[v].popleft()
                nxt = choose_next_edge(
                    graph, v, vehicle["dest"], road_buffers,
                    vehicle["motivated"], k, rng, random_detour
                )
                nxt_edge = (v, nxt)
                nxt_data = graph[v][nxt]

                if len(road_buffers[nxt_edge]) < nxt_data["capacity"]:
                    vehicle["ready_at"] = t + nxt_data["length"]
                    road_buffers[nxt_edge].append(vehicle)
                else:
                    still_waiting.append(vehicle)
            spawn_buffers[v] = still_waiting

    # 4. Aggregate censored metrics (to prevent survivorship bias)
    spawn_remains = sum(len(q) for q in spawn_buffers.values())
    road_remains = sum(len(q) for q in road_buffers.values())
    total_spawned = len(finished_all) + spawn_remains + road_remains
    completion_rate = len(finished_all) / total_spawned if total_spawned else 0.0

    unfinished_all = []
    unfinished_motivated = []
    unfinished_selfish = []

    for queue in list(road_buffers.values()) + list(spawn_buffers.values()):
        for vehicle in queue:
            censored_time = steps - vehicle["born_at"]
            unfinished_all.append(censored_time)
            if vehicle["motivated"]:
                unfinished_motivated.append(censored_time)
            else:
                unfinished_selfish.append(censored_time)

    all_times = finished_all + unfinished_all
    motivated_times = finished_motivated + unfinished_motivated
    selfish_times = finished_selfish + unfinished_selfish

    return {
        "alpha": alpha,
        "k": k,
        "seed": seed,
        "lam": lam,
        "mean_time_censored": float(np.mean(all_times)),
        "mean_time_finished": float(np.mean(finished_all)) if finished_all else np.nan,
        "mean_time_motivated": float(np.mean(motivated_times)) if motivated_times else np.nan,
        "mean_time_selfish": float(np.mean(selfish_times)) if selfish_times else np.nan,
        "completion_rate": completion_rate,
        "finished_count": len(finished_all),
        "road_remains": road_remains,
        "spawn_remains": spawn_remains,
    }


def run_experiment_grid(
    graph: nx.DiGraph,
    alphas: list[float],
    ks: list[float],
    seeds: list[int],
    lam: float = 5.0,
    random_detour: bool = False,
    output_csv: str | None = None,
) -> pd.DataFrame:
    """Executes a parameter sweep over (alpha, k, seed) and optionally saves results to CSV."""
    records = []
    for alpha in alphas:
        for k in ks:
            for seed in seeds:
                res = run_simulation(
                    graph=graph,
                    alpha=alpha,
                    k=k,
                    seed=seed,
                    lam=lam,
                    random_detour=random_detour,
                )
                records.append(res)

    df = pd.DataFrame(records)
    if output_csv:
        df.to_csv(output_csv, index=False)
    return df


def plot_all_figures(
    df_grid: pd.DataFrame,
    df_baseline: pd.DataFrame,
    df_bridges: pd.DataFrame,
    output_dir: str = "figures",
) -> None:
    """Generates publication-ready PDF and PNG figures from experiment DataFrames."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    })

    # --- Figure 1: Network Topologies ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    g_full = nx.grid_2d_graph(6, 6)
    pos = {node: node for node in g_full.nodes()}

    nx.draw(
        g_full, pos, ax=axes[0], node_size=140,
        node_color="#2b5c8f", edge_color="#888888", width=1.8
    )
    axes[0].set_title("(a) Full Grid Network (High Redundancy)", pad=14)

    g_bridge = g_full.copy()
    bridges = [((2, 1), (3, 1)), ((2, 4), (3, 4))]
    for r in range(6):
        if r not in (1, 4):
            g_bridge.remove_edge((2, r), (3, r))

    regular_edges = [
        e for e in g_bridge.edges() if e not in bridges and (e[1], e[0]) not in bridges
    ]
    nx.draw_networkx_nodes(g_bridge, pos, ax=axes[1], node_size=140, node_color="#2b5c8f")
    nx.draw_networkx_edges(g_bridge, pos, edgelist=regular_edges, ax=axes[1], edge_color="#888888", width=1.8)
    nx.draw_networkx_edges(
        g_bridge, pos, edgelist=bridges, ax=axes[1],
        edge_color="#d9381e", width=3.5, label="Bottleneck Bridges"
    )
    axes[1].axvline(2.5, color="#4da6ff", linestyle="--", linewidth=2, alpha=0.8, label="River Cut")
    axes[1].set_title("(b) Two-Bridge Network (Topological Bottleneck)", pad=14)
    axes[1].axis("off")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path / "fig1_topologies.pdf")
    plt.savefig(out_path / "fig1_topologies.png")
    plt.close()

    # --- Figure 2: 2D Response Heatmaps ---
    piv_time = df_grid.pivot_table(index="alpha", columns="k", values="mean_time_censored")
    piv_done = df_grid.pivot_table(index="alpha", columns="k", values="completion_rate") * 100

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    sns.heatmap(
        piv_time, annot=True, fmt=".2f", cmap="YlOrRd",
        ax=axes[0], cbar_kws={"label": "Ticks"}
    )
    axes[0].set_title("(a) Mean Travel Time (Lower is Better)", pad=10)
    axes[0].set_xlabel("Incentive Sensitivity Multiplier (k)")
    axes[0].set_ylabel("Motivated Drivers Share (α)")

    for col, row in [(5, 1), (1, 4)]:
        axes[0].add_patch(plt.Rectangle((col, row), 1, 1, fill=False, edgecolor="#1b4f72", lw=2.5))

    sns.heatmap(
        piv_done, annot=True, fmt=".0f", cmap="YlGnBu",
        ax=axes[1], cbar_kws={"label": "Completion (%)"}
    )
    axes[1].set_title("(b) Trip Completion Rate (%)", pad=10)
    axes[1].set_xlabel("Incentive Sensitivity Multiplier (k)")
    axes[1].set_ylabel("Motivated Drivers Share (α)")

    plt.tight_layout()
    plt.savefig(out_path / "fig2_heatmaps.pdf")
    plt.savefig(out_path / "fig2_heatmaps.png")
    plt.close()

    # --- Figure 3: Policy & Topology Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    df_smart = df_grid[df_grid["k"] == df_grid["k"].max()]

    series = [
        (df_smart, "Full Grid: Queue-Aware (k=3.0)", "#1f77b4", "o", "-"),
        (df_baseline, "Full Grid: Random Detour Baseline", "#d62728", "s", "--"),
        (df_bridges, "Two Bridges: Queue-Aware (k=3.0)", "#ff7f0e", "^", "-."),
    ]

    for sub_df, label, color, marker, ls in series:
        grp = sub_df.groupby("alpha").agg(
            t_mean=("mean_time_censored", "mean"),
            t_std=("mean_time_censored", "std"),
            d_mean=("completion_rate", lambda s: s.mean() * 100),
            d_std=("completion_rate", lambda s: s.std() * 100),
        )
        x = grp.index.values

        axes[0].plot(x, grp["t_mean"], label=label, color=color, marker=marker, linestyle=ls, linewidth=2)
        axes[0].fill_between(x, grp["t_mean"] - grp["t_std"], grp["t_mean"] + grp["t_std"], color=color, alpha=0.15)

        axes[1].plot(x, grp["d_mean"], label=label, color=color, marker=marker, linestyle=ls, linewidth=2)
        axes[1].fill_between(x, grp["d_mean"] - grp["d_std"], grp["d_mean"] + grp["d_std"], color=color, alpha=0.15)

    axes[0].set_title("(a) Mean Travel Time vs. Motivated Share (λ=5.0)", pad=10)
    axes[0].set_xlabel("Motivated Drivers Share (α)")
    axes[0].set_ylabel("Mean Travel Time (ticks)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper left")

    axes[1].set_title("(b) Trip Completion Rate vs. Motivated Share (λ=5.0)", pad=10)
    axes[1].set_xlabel("Motivated Drivers Share (α)")
    axes[1].set_ylabel("Completed Trips (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(out_path / "fig3_comparison.pdf")
    plt.savefig(out_path / "fig3_comparison.png")
    plt.close()


def print_summary_tables(datasets: dict[str, pd.DataFrame]) -> None:
    """Prints formatted summary tables to console."""
    for name, df in datasets.items():
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        print(f"Selfish cohort mean time:   {df['mean_time_selfish'].mean():.2f}")
        print(f"Motivated cohort mean time: {df['mean_time_motivated'].mean():.2f}")
        print("\n--- Mean Travel Time (ticks) ---")
        print(df.pivot_table(index="alpha", columns="k", values="mean_time_censored").round(2))
        print("\n--- Trip Completion Rate ---")
        print(df.pivot_table(index="alpha", columns="k", values="completion_rate").round(2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue-Aware Mixed-Autonomy Routing Simulation")
    parser.add_argument("--run", action="store_true", help="Run full simulations and overwrite CSV files")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for CSV results")
    parser.add_argument("--fig-dir", type=str, default="figures", help="Directory for output figures")
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    grid_csv = data_path / "res_grid.csv"
    base_csv = data_path / "res_base.csv"
    bridges_csv = data_path / "res_bridges_lam5.csv"

    if args.run or not (grid_csv.exists() and base_csv.exists() and bridges_csv.exists()):
        print("Running simulations (this may take several minutes)...")
        g_full = build_grid(n=6, seed=42)
        g_bridge = make_bridge_grid(g_full)

        alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ks = [1.0, 1.3, 1.6, 2.0, 2.5, 3.0]
        seeds = list(range(20))

        df_grid = run_experiment_grid(g_full, alphas, ks, seeds, lam=5.0, output_csv=str(grid_csv))
        df_base = run_experiment_grid(g_full, alphas, [1.0], seeds, lam=5.0, random_detour=True, output_csv=str(base_csv))
        df_bridges = run_experiment_grid(g_bridge, alphas, [3.0], seeds, lam=5.0, output_csv=str(bridges_csv))
    else:
        print(f"Loading cached results from '{data_path}/'...")
        df_grid = pd.read_csv(grid_csv)
        df_base = pd.read_csv(base_csv)
        df_bridges = pd.read_csv(bridges_csv)

    print_summary_tables({
        "FULL GRID (QUEUE-AWARE)": df_grid,
        "FULL GRID (RANDOM DETOUR BASELINE)": df_base,
        "TWO-BRIDGE BOTTLENECK (QUEUE-AWARE)": df_bridges,
    })

    plot_all_figures(df_grid, df_base, df_bridges, output_dir=args.fig_dir)
    print(f"\nFigures saved successfully to '{args.fig_dir}/'.")


if __name__ == "__main__":
    main()
