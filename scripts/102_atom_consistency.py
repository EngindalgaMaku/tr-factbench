"""Reproduce the post-hoc four-label consistency analysis without new inference.

Usage: python scripts/102_atom_consistency.py [PATH_TO_TR_FACTBENCH]
The path defaults to the repository root. Needs NumPy.
Reads the public archives and writes JSON to stdout only.
Uses pre-review development references. Invalid final labels count as errors.
Do not use constructed atom relations to derive model predictions.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

LABELS = ["supported", "partially_supported", "contradicted", "unverifiable"]
MODELS = {
    "GPT-4.1 mini": ("openai_gpt-4.1-mini", "gpt_4_1_mini"),
    "Llama 3.3 70B": ("meta-llama_llama-3.3-70b-instruct", "llama_3_3_70b"),
    "Gemma 4 26B": ("google_gemma-4-26b-a4b-it", "gemma_4_26b_moe_free"),
    "Qwen2.5 72B": ("qwen_qwen-2.5-72b-instruct", "qwen2_5_72b"),
}
MODES = ("zero_shot", "few_shot_8")


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def derive(relations):
    """The four rules in llm_baselines/prompts/system_tr_v1.txt."""
    kinds = set(relations)
    if not kinds or not kinds <= {"entailed", "contradicted", "not_in_context"}:
        return None
    if kinds == {"entailed"}:
        return 0
    if "entailed" in kinds:
        return 1
    return 2 if "contradicted" in kinds else 3


def scores(gold, pred):
    # Last column is for missing/invalid predictions.
    cm = np.bincount(gold * 5 + pred, minlength=20).reshape(4, 5)
    return float(macro(cm))


def macro(cm):
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(-1) + cm.sum(-2)[..., :4]
    return (2 * diag / np.maximum(1, denom)).mean(-1)


def bootstrap(gold, pred, groups, weights):
    counts = np.eye(20, dtype=np.int32)[(gold * 5 + pred)[groups]].sum(1, dtype=np.int32)
    return macro((weights @ counts).reshape(-1, 4, 5))


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).round(6).tolist()


def load_output(folder, ids, verify):
    rows = read(folder / "predictions.jsonl")
    final = {r["example_id"]: r for r in rows}
    assert len(rows) == len(final) == len(ids) and set(final) == set(ids)
    raw = {(r["example_id"], r["request_id"]): r["raw_content"]
           for r in read(folder / "raw_responses.jsonl")}
    if verify:
        logs = {r["example_id"]: r for r in read(folder / "request_log.jsonl")}
    pred, alt, rel = [], [], []
    for i in ids:
        r = final[i]
        label = r.get("predicted_label")
        y = LABELS.index(label) if label in LABELS else 4
        pred.append(y)
        atom_list = []
        if y < 4:
            content = raw[i, r["request_id"]]
            if verify:
                assert hashlib.sha256(content.encode()).hexdigest() == logs[i]["raw_content_sha256"]
            try:
                obj = json.loads(content)
            except json.JSONDecodeError:
                # Preserve the original pipeline's recoverable label, not its synthetic atom.
                if verify:
                    assert re.search(r'"label"\s*:\s*"([^"]+)"', content).group(1) == label
            else:
                assert obj["label"] == label
                atom_list = [x["relation"] for x in obj.get("atomic_propositions") or []]
        result = derive(atom_list)
        rel.append(atom_list if result is not None else [])
        alt.append(y if result is None else result)
    return np.array(pred), np.array(alt), rel


def analyze(root, split):
    test = split == "gold_v1.0"
    base = root / "data/evaluation"
    data = read(base / ("gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl"
                        if test else f"legacy_experiment_version/{split}.jsonl"))
    ids = [r["release_example_id" if test else "example_id"] for r in data]
    assert len(set(ids)) == len(ids)
    gold = np.array([LABELS.index(r["gold_label"]) for r in data])
    if test:
        context = {}
        for k, r in enumerate(data):
            context.setdefault(r["context"], []).append(k)
        groups = np.array(list(context.values()))
        assert groups.shape == (120, 4)
        draws = np.random.default_rng(42).integers(0, 120, size=(20000, 120))
        weights = np.zeros_like(draws, dtype=np.int32)
        np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
        path = root / "results/annotation/heldout_atoms/HELDOUT_ATOM_RELATIONS_v1.jsonl"
        ref = {r["release_example_id"]: r["atom_relations"] for r in read(path)}
        with (base / "gold_v1.0/agreement/AB_ALIGNED_480_v1.0.csv").open(encoding="utf-8-sig") as f:
            b = {r["release_example_id"]: r["B_label"] for r in csv.DictReader(f)}
        annotator_b = np.array([LABELS.index(b[i]) for i in ids])
    out = {}
    for model, aliases in MODELS.items():
        record = {}
        dist = {}
        for mode in MODES:
            folder = root / "results/llm_baselines" / split / aliases[0 if test else 1] / mode
            p, q, rel = load_output(folder, ids, test)
            pc = (gold == 1) & (p == 2)
            fixed = np.flatnonzero(pc & (q == 1))
            row = {
                "n": len(ids), "usable_lists": sum(bool(s) for s in rel),
                "reported_macro_f1": scores(gold, p), "derived_macro_f1": scores(gold, q),
                "disagreements": int(sum(p != q)),
                "corrected": int(sum((p != gold) & (q == gold))),
                "new_errors": int(sum((p == gold) & (q != gold))),
                "partial_labeled_contradicted": int(sum(pc)), "restored_partial": len(fixed)
            }
            if test:
                # Diagnostic only. Counts cannot establish semantic alignment.
                row["restored_same_relation_types"] = sum(
                    set(rel[j]) == set(ref[ids[j]]) for j in fixed)
                row["restored_same_relation_multiset"] = sum(
                    Counter(rel[j]) == Counter(ref[ids[j]]) for j in fixed)
                row["restored_different_types_ids"] = [
                    ids[j] for j in fixed if set(rel[j]) != set(ref[ids[j]])]
                row["vs_B_reported"] = scores(annotator_b, p)
                row["vs_B_derived"] = scores(annotator_b, q)
                original = bootstrap(gold, p, groups, weights)
                derived = bootstrap(gold, q, groups, weights)
                row["derived_minus_reported_ci"] = interval(derived - original)
                dist[mode] = (original, derived)
            record[mode] = row
        for index, key in enumerate(("reported", "derived")):
            name = key + "_8_minus_0"
            record[name] = record[MODES[1]][key+"_macro_f1"] - record[MODES[0]][key+"_macro_f1"]
            if test:
                record[name+"_ci"] = interval(dist[MODES[1]][index] - dist[MODES[0]][index])
        if test:
            record["change_in_demo_gain_ci"] = interval(
                (dist[MODES[1]][1] - dist[MODES[0]][1]) -
                (dist[MODES[1]][0] - dist[MODES[0]][0]))
        out[model] = record
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    print(json.dumps({s: analyze(root, s) for s in ("gold_v1.0", "dev_general", "dev_stress")},
                     indent=2, ensure_ascii=False))
