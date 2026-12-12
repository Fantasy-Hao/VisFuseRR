"""Reranking comparisons and evidence localization metrics."""

from statistics import mean

from common.pages import is_normalized_box
from retriever.metrics import evaluate as evaluate_ranking


def evaluate(queries, before, results, *, group_name="domain"):
    after = {row["qid"]: row["ranking"] for row in results}
    if len(after) != len(results) or after.keys() != before.keys():
        raise ValueError("Rerank results must contain one row per query")
    for qid, ranking in after.items():
        baseline = before[qid]
        if len(ranking) != len(baseline) or set(ranking) != set(baseline):
            raise ValueError(f"Reranking changed the candidate set for query {qid}")
    fallback = sum("api_error" in row for row in results)
    return {
        "before": evaluate_ranking(queries, before, group_name=group_name),
        "after": evaluate_ranking(queries, after, group_name=group_name),
        "group_by": group_name,
        "run": {
            "total_queries": len(results),
            "reranked_queries": len(results) - fallback,
            "fallback_queries": fallback,
            "repaired_rankings": sum(bool(row.get("ranking_repaired")) for row in results),
        },
    }


def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def best_overlap(predicted, ground_truth):
    best_iou = best_containment = 0.0
    for box in predicted:
        area = box_area(box)
        for truth in ground_truth:
            width = max(0, min(box[2], truth[2]) - max(box[0], truth[0]))
            height = max(0, min(box[3], truth[3]) - max(box[1], truth[1]))
            intersection = width * height
            best_iou = max(best_iou, intersection / (area + box_area(truth) - intersection))
            best_containment = max(best_containment, intersection / area)
    return best_iou, best_containment


def evidence_by_page(result, ranking):
    rows = result.get("evidence", [])
    if not isinstance(rows, list):
        raise ValueError(f"Expected an evidence array for query {result['qid']}")
    predictions = {}
    for row in rows:
        uid = row.get("page_uid") if isinstance(row, dict) else None
        if type(uid) is not int:
            raise ValueError(f"Invalid evidence page ID for query {result['qid']}")
        if uid not in ranking:
            continue
        boxes = row.get("evidence_boxes")
        if uid in predictions or not isinstance(boxes, list) or not all(map(is_normalized_box, boxes)):
            raise ValueError(f"Invalid evidence boxes for query {result['qid']}, page {uid}")
        predictions[uid] = boxes
    return predictions


def evaluate_localization(queries, results):
    """Score localization on annotated pages, with missed pages counted end to end."""
    results_by_query = {row["qid"]: row for row in results}
    pages = []
    n_gt_pages = n_facts = covered_facts = 0
    for query in queries:
        qid = query["qid"]
        result = results_by_query[qid]
        predictions = evidence_by_page(result, set(result["ranking"]))
        truth_by_page = {uid: boxes for uid, boxes in query.get("gt_boxes", {}).items() if boxes}
        n_gt_pages += len(truth_by_page)
        for alternatives in query.get("gt_facts", []):
            n_facts += 1
            covered_facts += any(
                best_overlap(predictions.get(uid, []), [box])[0] >= 0.5
                for uid, box in alternatives
            )
        for uid in result["ranking"]:
            truth = truth_by_page.get(uid)
            if not truth:
                continue
            predicted = predictions.get(uid, [])
            iou, containment = best_overlap(predicted, truth)
            pages.append({
                "qid": qid, "page_uid": uid, "n_predicted_boxes": len(predicted),
                "n_gt_boxes": len(truth), "best_iou": iou, "best_containment": containment,
            })

    n = len(pages)
    matched = sum(page["best_iou"] >= 0.5 for page in pages)
    return {
        "n_pages": n,
        "n_gt_pages": n_gt_pages,
        "n_pages_with_predictions": sum(page["n_predicted_boxes"] > 0 for page in pages),
        "mean_iou": mean(page["best_iou"] for page in pages) if n else None,
        "IoU@0.5": matched / n if n else None,
        "end_to_end_IoU@0.5": matched / n_gt_pages if n_gt_pages else None,
        "n_gt_facts": n_facts,
        "fact_coverage@0.5": covered_facts / n_facts if n_facts else None,
        "mean_containment": mean(page["best_containment"] for page in pages) if n else None,
        "containment@0.5": mean(page["best_containment"] >= 0.5 for page in pages) if n else None,
        "per_page": pages,
    }
