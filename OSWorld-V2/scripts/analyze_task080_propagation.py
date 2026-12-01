import json
from collections import defaultdict, deque

p = "task080_artifact_graph.json"
g = json.load(open(p))

adj = defaultdict(set)
formula_cells = set()

for e in g["edges"]:
    adj[e["source"]].add(e["target"])
    formula_cells.add(e["target"])

def descendants(start):
    seen = set()
    q = deque([start])

    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)

    return seen

rows = []

for cell in formula_cells:
    ds = descendants(cell)

    important = [
        x for x in ds
        if x.startswith(("Coverage_Model!", "Summary!", "Charts_Input!", "Charts!"))
    ]

    rows.append((
        cell,
        len(ds),
        len(important),
        important[:8]
    ))

rows.sort(key=lambda x: (x[2], x[1]), reverse=True)

print("===== TOP PROPAGATION CELLS =====")
for cell, total, important_n, examples in rows[:30]:
    print(
        f"{cell:35s} downstream={total:3d} "
        f"important={important_n:3d}"
    )
    if examples:
        print("   ->", ", ".join(examples))

print("\n===== Headcount_Plan!F4 =====")
ds = descendants("Headcount_Plan!F4")
print("downstream =", len(ds))
for x in sorted(ds):
    print("  ", x)
