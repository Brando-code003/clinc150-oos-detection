"""
COMP 6721 - Assignment 1 - Programming 1
Route planning with UCS, Greedy best-first search, and A*.
"""

import heapq
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


# Problem definition

COORDS = {
    "S": (0, 0), "A": (2, 3), "B": (3, 0), "C": (4, -3),
    "D": (5, 2), "E": (6, 0), "F": (7, -2), "H": (8, 1),
    "G": (10, 0), "J": (1, 8), "K": (3, 8),
}

EDGES = {
    "S": [("A", 4), ("B", 6), ("J", 9)],
    "A": [("C", 5), ("D", 4)],
    "B": [("D", 5), ("E", 8)],
    "C": [("F", 4)],
    "D": [("E", 3), ("H", 6)],
    "E": [("G", 9), ("H", 7)],
    "F": [("H", 4)],
    "H": [("G", 6)],
    "J": [("K", 3)],
    "K": [("E", 10)],
    "G": [],
}

START, GOAL = "S", "G"



# Heuristic: Euclidean distance to the goal

def heuristic(node, goal=GOAL):
    (x1, y1), (x2, y2) = COORDS[node], COORDS[goal]
    return math.hypot(x1 - x2, y1 - y2)


def check_consistency():
    """Check h(u) <= c(u,v) + h(v) on every directed edge.
    Violation = max(0, h(u) - (c(u,v) + h(v))). Returns (rows, max_violation)."""
    rows = []
    for u, succ in EDGES.items():
        for v, cost in succ:
            lhs = heuristic(u)
            rhs = cost + heuristic(v)
            violation = max(0.0, lhs - rhs)
            rows.append((u, v, cost, lhs, rhs, violation))
    return rows, max(r[5] for r in rows)



# One reusable best-first search routine

def best_first_search(mode, start=START, goal=GOAL):
    """mode = 'ucs' (priority g), 'greedy' (priority h), or 'astar' (priority g+h).

    Conventions (from the assignment):
      * a cheaper path to a frontier state updates its g-value and parent
        (a new heap entry is pushed; the old one becomes stale);
      * the goal is accepted when it is SELECTED from the queue;
      * ties are broken by insertion order (a running counter);
      * a state is counted as expanded when a NON-stale entry is selected
        (the goal is included in the count).
    """
    def priority(state, g_val):
        if mode == "ucs":
            return g_val
        if mode == "greedy":
            return heuristic(state, goal)
        if mode == "astar":
            return g_val + heuristic(state, goal)
        raise ValueError("mode must be 'ucs', 'greedy', or 'astar'")

    counter = 0
    g = {start: 0}
    parent = {start: None}
    closed = set()
    frontier = [(priority(start, 0), counter, start, 0)]   # (priority, tie-break, state, g at push)
    counter += 1
    expanded = 0
    order = []

    while frontier:
        _, _, state, g_at_push = heapq.heappop(frontier)

        # stale entry: state already expanded, or a cheaper path was found after this push
        if state in closed or g_at_push > g[state]:
            continue

        closed.add(state)
        expanded += 1
        order.append(state)

        if state == goal:                      # goal accepted when selected
            path = []
            cur = goal
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1], g[goal], expanded, order

        for nxt, cost in EDGES[state]:
            new_g = g[state] + cost
            if nxt not in closed and (nxt not in g or new_g < g[nxt]):
                g[nxt] = new_g
                parent[nxt] = state
                heapq.heappush(frontier, (priority(nxt, new_g), counter, nxt, new_g))
                counter += 1

    return None, math.inf, expanded, order



# Figures

CURVED = {("A", "C"): 0.3, ("K", "E"): -0.3}   # drawing only
METHODS = [("UCS", "ucs", "#1f6fb4"), ("Greedy", "greedy", "#c0392b"), ("A*", "astar", "#1e8449")]


def draw_routes(results, fname="p1_routes.png"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))
    for ax, (name, _, color) in zip(axes, METHODS):
        path, cost, expanded, order = results[name]
        path_edges = set(zip(path, path[1:]))
        for u, succ in EDGES.items():
            for v, c in succ:
                on = (u, v) in path_edges
                (x1, y1), (x2, y2) = COORDS[u], COORDS[v]
                rad = CURVED.get((u, v), 0.0)          # curve edges that would pass through a node
                ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                             mutation_scale=14, shrinkA=13, shrinkB=13,
                             connectionstyle=f"arc3,rad={rad}",
                             lw=3.2 if on else 1.1,
                             color=color if on else "#9aa0a6", zorder=1))
                dx, dy = x2 - x1, y2 - y1
                lx = (x1 + x2) / 2 + 0.5 * rad * dy
                ly = (y1 + y2) / 2 - 0.5 * rad * dx
                ax.text(lx, ly, str(c), fontsize=9, ha="center",
                        va="center", zorder=3,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
        for n, (x, y) in COORDS.items():
            exp = n in order
            ax.scatter([x], [y], s=520, zorder=2, color=color if exp else "#e5e7eb",
                       edgecolors="black", linewidths=1)
            ax.text(x, y, n, ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if exp else "black", zorder=4)
            ax.text(x, y - 0.62, f"h={heuristic(n):.2f}", ha="center", fontsize=7.5,
                    color="#444", zorder=4)
        ax.set_title(f"{name}\npath: {' → '.join(path)}\ncost = {cost:g}, expanded = {expanded}",
                     fontsize=11)
        ax.set_xlim(-1, 11); ax.set_ylim(-4.2, 9.2); ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.5, 0.02, "Coloured nodes = expanded; thick arrows = returned route; "
             "h = Euclidean distance to G.", ha="center", fontsize=9, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def draw_bar(results, fname="p1_expanded.png"):
    names = [m[0] for m in METHODS]
    vals = [results[n][2] for n in names]
    colors = [m[2] for m in METHODS]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, str(v), ha="center", va="bottom")
    ax.set_ylabel("expanded states")
    ax.set_title("States expanded from S to G")
    ax.set_ylim(0, max(vals) + 1.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


# Main

if __name__ == "__main__":
    print("Heuristic h(n) = Euclidean distance to G")
    for n in COORDS:
        print(f"  h({n}) = {heuristic(n):.3f}")

    rows, max_violation = check_consistency()
    print("\nConsistency check  h(u) <= c(u,v) + h(v)")
    print(f"  {'edge':<8}{'c':>4}{'h(u)':>9}{'c+h(v)':>9}{'violation':>11}  ok?")
    for u, v, c, lhs, rhs, viol in rows:
        print(f"  {u + '->' + v:<8}{c:>4}{lhs:>9.3f}{rhs:>9.3f}{viol:>11.3f}  {'yes' if viol == 0 else 'NO'}")
    print(f"  maximum consistency violation = {max_violation:.3f}")

    results = {}
    print("\nResults")
    print(f"  {'method':<8}{'path':<28}{'cost':>6}{'expanded':>10}   expansion order")
    for name, mode, _ in METHODS:
        path, cost, expanded, order = best_first_search(mode)
        results[name] = (path, cost, expanded, order)
        print(f"  {name:<8}{' -> '.join(path):<28}{cost:>6g}{expanded:>10}   {', '.join(order)}")

    draw_routes(results)
    draw_bar(results)
    print("\nSaved p1_routes.png and p1_expanded.png")
