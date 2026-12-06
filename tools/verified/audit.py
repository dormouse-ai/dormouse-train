"""Measurements that make the corpus's difficulty auditable.

Three baselines stand in for shortcuts a model could take:

* copy the prompt (or its last word) as the answer;
* memorize the answer distribution conditioned only on the prompt's shape,
  which is the strongest thing a model can do without reading the instance;
* memorize character n-grams of the training targets and decode greedily.

If any of them can reproduce a held-out target exactly, the corpus is not testing
the generating rule. The report records exact-match counts, not impressions.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .tasks import Task

SHAPE = tuple[str, str, str]


def copy_report(tasks: list[Task]) -> dict[str, object]:
    """How often the prompt, its last word, or its reverse is the target."""
    docs = len(tasks)
    equals_prompt = sum(task.target == task.prompt for task in tasks)
    target_in_prompt = sum(task.target in task.prompt for task in tasks)
    prompt_in_target = sum(task.prompt in task.target for task in tasks)
    equals_last_word = sum(
        task.target == task.prompt.split()[-1] for task in tasks if task.prompt.split()
    )
    return {
        "docs": docs,
        "target_equals_prompt": equals_prompt,
        "target_equals_prompt_rate": equals_prompt / max(1, docs),
        "target_is_substring_of_prompt": target_in_prompt,
        "prompt_is_substring_of_target": prompt_in_target,
        "target_equals_last_prompt_word": equals_last_word,
    }


def shape_marginal(
    train: dict[str, list[Task]], heldout: dict[str, list[Task]]
) -> dict[str, object]:
    """Predict the most frequent full target in the train bucket of the prompt's shape."""
    buckets: dict[SHAPE, Counter[str]] = defaultdict(Counter)
    per_kind: dict[str, Counter[str]] = defaultdict(Counter)
    for kind, tasks in train.items():
        for task in tasks:
            buckets[(task.kind, task.subtask, task.schema)][task.target] += 1
            per_kind[kind][task.target] += 1

    report: dict[str, object] = {"train_docs": sum(len(items) for items in train.values())}
    total_docs = 0
    total_exact = 0
    total_bucket_hits = 0
    modal_shares = []
    seen_modes = set()
    kind_rows = {}
    for kind, tasks in heldout.items():
        exact = 0
        hits = 0
        fallback = per_kind[kind].most_common(1)[0][0]
        for task in tasks:
            key = (task.kind, task.subtask, task.schema)
            table = buckets.get(key)
            if table:
                prediction = table.most_common(1)[0][0]
                hits += 1
                if key not in seen_modes:
                    seen_modes.add(key)
                    modal_shares.append(table.most_common(1)[0][1] / sum(table.values()))
            else:
                prediction = fallback
            exact += prediction == task.target
        total_docs += len(tasks)
        total_exact += exact
        total_bucket_hits += hits
        kind_rows[kind] = {
            "heldout_docs": len(tasks),
            "exact": exact,
            "exact_rate": exact / max(1, len(tasks)),
            "bucket_coverage": hits / max(1, len(tasks)),
        }
    report.update(
        {
            "heldout_docs": total_docs,
            "exact": total_exact,
            "exact_rate": total_exact / max(1, total_docs),
            "bucket_coverage": total_bucket_hits / max(1, total_docs),
            "distinct_buckets": len(buckets),
            "mean_bucket_modal_share": (
                sum(modal_shares) / len(modal_shares) if modal_shares else 0.0
            ),
            "per_kind": kind_rows,
        }
    )
    return report


def verdict_shortcut(heldout: dict[str, list[Task]]) -> dict[str, object]:
    """What a binary-answer shortcut would score on the string tasks that have a verdict."""
    rows = {}
    for subtask in ("palindrome", "balanced"):
        tasks = [task for task in heldout["strings"] if task.subtask == subtask]
        if not tasks:
            continue
        verdicts = [task.target.splitlines()[-1].removeprefix("out: ") for task in tasks]
        majority = Counter(verdicts).most_common(1)[0]
        rows[subtask] = {
            "heldout_docs": len(tasks),
            "majority_verdict": majority[0],
            "majority_accuracy": majority[1] / len(tasks),
        }
    return rows


def answer_diversity(tasks: list[Task]) -> dict[str, object]:
    """Distinct full targets in a split; repeated answers would make memorizing possible."""
    targets = [task.target for task in tasks]
    return {
        "docs": len(targets),
        "distinct": len(set(targets)),
        "distinct_ratio": len(set(targets)) / max(1, len(targets)),
    }


def overlap_report(
    train_texts: dict[str, list[str]],
    held_texts: dict[str, list[str]],
    sizes: tuple[int, ...] = (8, 13, 32),
) -> dict[str, object]:
    """Distinct character n-gram overlap of a train sample with a held-out sample."""
    train_docs = [text for texts in train_texts.values() for text in texts]
    held_docs = [text for texts in held_texts.values() for text in texts]
    rows = {}
    for size in sizes:
        train_grams = {
            text[start : start + size]
            for text in train_docs
            for start in range(max(0, len(text) - size + 1))
        }
        held_grams = {
            text[start : start + size]
            for text in held_docs
            for start in range(max(0, len(text) - size + 1))
        }
        rows[str(size)] = {
            "train_sample_docs": len(train_docs),
            "heldout_sample_docs": len(held_docs),
            "train_distinct_ngrams": len(train_grams),
            "heldout_distinct_ngrams": len(held_grams),
            "intersection": len(train_grams & held_grams),
            "heldout_fraction_present_in_train": (
                len(train_grams & held_grams) / max(1, len(held_grams))
            ),
        }
    return {"character_ngrams": rows}
