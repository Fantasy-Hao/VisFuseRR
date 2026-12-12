"""Per-query page ranking metrics and their aggregate scores."""

import math
from collections import defaultdict
from statistics import mean

KS = (1, 3, 5, 10)


def query_metrics(ranking, relevant_pages, ks=KS):
    relevant = set(relevant_pages)
    if not relevant:
        raise ValueError("A query must have at least one ground-truth page")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate page identifiers in a ranking")

    metrics = {}
    for k in ks:
        retrieved = ranking[:k]
        hits = [rank for rank, uid in enumerate(retrieved, 1) if uid in relevant]
        n_hits = len(hits)
        precision_divisor = len(retrieved)
        ap_divisor = min(k, len(relevant))
        dcg = sum(1 / math.log2(rank + 1) for rank in hits)
        ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        precision_sum = sum(count / rank for count, rank in enumerate(hits, 1))
        metrics.update({
            f"Recall@{k}": n_hits / len(relevant),
            f"RecallAll@{k}": int(n_hits == len(relevant)),
            f"Hit@{k}": int(bool(hits)),
            f"Precision@{k}": n_hits / precision_divisor if precision_divisor else 0,
            f"NDCG@{k}": dcg / ideal_dcg,
            f"MAP@{k}": precision_sum / ap_divisor,
            f"MRR@{k}": 1 / hits[0] if hits else 0,
        })
    return metrics


def evaluate(queries, rankings, ks=KS, *, group_name="domain"):
    rows = []
    groups = defaultdict(list)
    for query in queries:
        qid, group = query["qid"], query["group"]
        if qid not in rankings:
            raise ValueError(f"No ranking for query {qid}")
        metrics = query_metrics(rankings[qid], query["gt_pages"], ks)
        rows.append({"qid": qid, "group": group, **metrics})
        groups[group].append(metrics)
    if not rows:
        raise ValueError("No evaluation queries")
    keys = [key for key in rows[0] if "@" in key]

    def averages(items):
        return {key: mean(item[key] for item in items) for key in keys}

    by_group = {
        group: {"n": len(items), **averages(items)} for group, items in sorted(groups.items())
    }
    return {
        "n": len(rows), "micro": averages(rows), "macro": averages(by_group.values()),
        f"by_{group_name}": by_group, "per_query": rows,
    }
