import math
from collections import defaultdict
from statistics import mean

KS = (1, 3, 5, 10)


def query_metrics(ranking, relevant_pages, ks=KS, *, grades=None):
    relevant = set(relevant_pages)
    if not relevant:
        raise ValueError("A query must have at least one ground-truth page")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate page identifiers in a ranking")

    metrics = {}
    gains = dict.fromkeys(relevant, 1) if grades is None else grades
    ideal_gains = sorted(gains.values(), reverse=True)
    for k in ks:
        retrieved = ranking[:k]
        hit_ranks = [rank for rank, uid in enumerate(retrieved, 1) if uid in relevant]
        # Graded ViDoRe runs use TREC cutoffs. Keep the existing document-local denominators.
        precision_divisor = k if grades is not None else len(retrieved)
        ap_divisor = len(relevant) if grades is not None else min(k, len(relevant))
        dcg = sum(gains[uid] / math.log2(rank + 1) for rank, uid in enumerate(retrieved, 1) if uid in relevant)
        ideal_dcg = sum(grade / math.log2(rank + 1)
                        for rank, grade in enumerate(ideal_gains[:k], 1))
        precision_sum = sum(hits / rank for hits, rank in enumerate(hit_ranks, 1))
        metrics.update({
            f"Recall@{k}": len(hit_ranks) / len(relevant),
            f"RecallAll@{k}": int(len(hit_ranks) == len(relevant)),
            f"Hit@{k}": int(bool(hit_ranks)),
            f"Precision@{k}": len(hit_ranks) / precision_divisor if precision_divisor else 0,
            f"NDCG@{k}": dcg / ideal_dcg,
            f"MAP@{k}": precision_sum / ap_divisor,
            f"MRR@{k}": 1 / hit_ranks[0] if hit_ranks else 0,
        })
    return metrics


def evaluate(queries, rankings, ks=KS):
    rows = []
    domains = defaultdict(list)
    for query in queries:
        qid, group = query["qid"], query["group"]
        metrics = query_metrics(rankings[qid], query["gt_pages"], ks, grades=query.get("gt_relevance"))
        rows.append({"qid": qid, "group": group, **metrics})
        domains[group].append(metrics)
    if not rows:
        raise ValueError("No evaluation queries")
    keys = [key for key in rows[0] if "@" in key]

    def averages(items):
        return {key: mean(item[key] for item in items) for key in keys}

    by_domain = {
        group: {"n": len(items), **averages(items)} for group, items in sorted(domains.items())
    }
    return {
        "n": len(rows), "micro": averages(rows), "macro": averages(by_domain.values()),
        "by_domain": by_domain, "per_query": rows,
    }
