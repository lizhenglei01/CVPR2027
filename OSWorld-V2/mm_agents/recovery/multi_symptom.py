from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set, Any

from .artifact_graph import trace_ancestors


def trace_ancestors_multi(
    reverse: Dict[str, set[str]],
    symptoms: Iterable[str],
) -> Dict[str, Any]:
    """
    对多个最终结果候选分别反向追依赖，再合并。

    返回：
    - distances: 每个上游 artifact 到最近一个最终结果的最短距离
    - support:   有多少个最终结果都依赖这个 artifact
    - reached_from: 具体由哪些最终结果追到它
    """
    min_distance: Dict[str, int] = {}
    support: Dict[str, int] = defaultdict(int)
    reached_from: Dict[str, Set[str]] = defaultdict(set)

    symptom_list: List[str] = list(dict.fromkeys(symptoms))

    for symptom in symptom_list:
        distances = trace_ancestors(reverse, symptom)

        for artifact, distance in distances.items():
            support[artifact] += 1
            reached_from[artifact].add(symptom)

            if artifact not in min_distance:
                min_distance[artifact] = distance
            else:
                min_distance[artifact] = min(
                    min_distance[artifact],
                    distance,
                )

    return {
        "symptoms": symptom_list,
        "distances": min_distance,
        "support": dict(support),
        "reached_from": {
            artifact: sorted(items)
            for artifact, items in reached_from.items()
        },
    }
