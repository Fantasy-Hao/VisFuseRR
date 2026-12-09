"""Per-query page ranking metrics and their aggregate scores."""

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

    graded = grades is not None
    gains = grades if graded else dict.fromkeys(relevant, 1)
    if gains.keys() != relevant or any(not math.isfinite(gain) or gain <= 0 for gain in gains.values()):
        raise ValueError("Relevance gains must be positive and match the ground-truth pages")

    metrics = {}
    ideal_gains = sorted(gains.values(), reverse=True)
    for k in ks:
        retrieved = ranking[:k]
        hits = [(rank, gains[uid]) for rank, uid in enumerate(retrieved, 1) if uid in relevant]
        n_hits = len(hits)
        # Graded ViDoRe runs use TREC cutoffs. Keep the existing document-local denominators.
        precision_divisor = k if graded else len(retrieved)
        ap_divisor = len(relevant) if graded else min(k, len(relevant))
        dcg = sum(gain / math.log2(rank + 1) for rank, gain in hits)
        ideal_dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains[:k], 1))
        precision_sum = sum(count / rank for count, (rank, _) in enumerate(hits, 1))
        metrics.update({
            f"Recall@{k}": n_hits / len(relevant),
            f"RecallAll@{k}": int(n_hits == len(relevant)),
            f"Hit@{k}": int(bool(hits)),
            f"Precision@{k}": n_hits / precision_divisor if precision_divisor else 0,
            f"NDCG@{k}": dcg / ideal_dcg,
            f"MAP@{k}": precision_sum / ap_divisor,
            f"MRR@{k}": 1 / hits[0][0] if hits else 0,
        })
    return metrics


def evaluate(queries, rankings, ks=KS):
    rows = []
    domains = defaultdict(list)
    for query in queries:
        qid, group = query["qid"], query["group"]
        if qid not in rankings:
            raise ValueError(f"No ranking for query {qid}")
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
