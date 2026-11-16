"""
scripts/99b_post_review_r2.py  (second-review analyses for the LRE manuscript, 2026-11-16)

1. Atom-level composition of the held-out claims (results/annotation/heldout_atoms/HELDOUT_ATOM_RELATIONS_v1.jsonl,
   the construction-time atom relations of every held-out claim).
2. Sensitivity of the label precedence: under a FEVER-style rule a claim with any refuted atom is contradicted,
   and a claim with no refuted atom but an atom absent from the context is unverifiable. Under that rule the
   four labels collapse to three (supported / refuted / not enough information). Gold labels are mapped with the
   atoms; predictions and annotator labels, which have no atoms, are mapped partially_supported -> refuted
   (112 of the 120 partially supported gold claims contain a refuted atom).
3. Easy/hard split defined by a model of a different architecture: a claim-only TF-IDF + linear SVM trained on
   the training split (same features as scripts/90_claim_only_shortcut_audit.py, claim_word), applied to the
   held-out set.
4. Question sharing within context groups, per split.
Usage: python scripts/99b_post_review_r2.py  ->  results/statistics/POST_REVIEW_R2_v1.json
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.svm import LinearSVC

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
OUT = ROOT / "results/statistics/POST_REVIEW_R2_v1.json"
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8-sig") if x.strip()]
eid = lambda r: r.get("release_example_id") or r["example_id"]
LABELS = ["supported", "partially_supported", "contradicted", "unverifiable"]
LLM = {"GPT-4.1 mini zero-shot": "openai_gpt-4.1-mini/zero_shot", "GPT-4.1 mini 8-shot": "openai_gpt-4.1-mini/few_shot_8",
       "Gemma 4 zero-shot": "google_gemma-4-26b-a4b-it/zero_shot", "Gemma 4 8-shot": "google_gemma-4-26b-a4b-it/few_shot_8",
       "Llama 3.3 zero-shot": "meta-llama_llama-3.3-70b-instruct/zero_shot", "Llama 3.3 8-shot": "meta-llama_llama-3.3-70b-instruct/few_shot_8",
       "Qwen2.5 zero-shot": "qwen_qwen-2.5-72b-instruct/zero_shot", "Qwen2.5 8-shot": "qwen_qwen-2.5-72b-instruct/few_shot_8"}
PRED3 = {"supported": "S", "partially_supported": "R", "contradicted": "R", "unverifiable": "N"}


def mf1(ref, pred, ids, labels):
    f = []
    for lab in labels:
        tp = sum(ref[i] == lab and pred[i] == lab for i in ids)
        fp = sum(ref[i] != lab and pred[i] == lab for i in ids)
        fn = sum(ref[i] == lab and pred[i] != lab for i in ids)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(labels)


def main():
    gold_rows = L(ROOT / "data/evaluation/gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl")
    gold = {eid(r): r["gold_label"] for r in gold_rows}
    group = {eid(r): r["context"] for r in gold_rows}
    ids = sorted(gold)
    ab = {r["release_example_id"]: r for r in csv.DictReader(open(ROOT / "data/evaluation/gold_v1.0/agreement/AB_ALIGNED_480_v1.0.csv", encoding="utf-8"))}
    A = {i: ab[i]["A_label"] for i in ids}
    B = {i: ab[i]["B_label"] for i in ids}
    sysp = {"Encoder": {eid(r): r["predicted_label"] for r in L(ROOT / "data/evaluation/gold_v1.0/verifier_hold/PREDICTIONS_v1.0.jsonl")}}
    for name, d in LLM.items():
        sysp[name] = {eid(r): r["predicted_label"] for r in L(ROOT / f"results/llm_baselines/gold_v1.0/{d}/predictions.jsonl")}
    sysp["Annotator B"] = B
    atoms = {r["release_example_id"]: r["atom_relations"] for r in L(ROOT / "results/annotation/heldout_atoms/HELDOUT_ATOM_RELATIONS_v1.jsonl")}
    res = {}

    # 1. composition
    comp = Counter((gold[i], tuple(sorted(set(atoms[i])))) for i in ids)
    res["atom_composition_by_gold_label"] = {f"{g}|{'+'.join(s)}": n for (g, s), n in sorted(comp.items())}
    res["atom_count_by_gold_label"] = {g: dict(sorted(Counter(len(atoms[i]) for i in ids if gold[i] == g).items())) for g in LABELS}

    # 2. FEVER-style precedence
    def gold3(i):
        if gold[i] == "supported":
            return "S"
        if gold[i] == "contradicted":
            return "R"
        if gold[i] == "unverifiable":
            return "N"
        return "R" if "contradicted" in atoms[i] else "N"
    g3 = {i: gold3(i) for i in ids}
    A3 = {i: PRED3[A[i]] for i in ids}
    B3 = {i: PRED3[B[i]] for i in ids}
    groups = defaultdict(list)
    for i in ids:
        groups[group[i]].append(i)
    keys = list(groups)
    rng = random.Random(42)
    draws = [[rng.choice(keys) for _ in keys] for _ in range(20000)]
    out = {}
    for k, p in sysp.items():
        p3 = {i: PRED3[p[i]] for i in ids}
        point = mf1(g3, p3, ids, ["S", "R", "N"])
        dist = sorted(mf1(g3, p3, [i for g in d for i in groups[g]], ["S", "R", "N"]) for d in draws)
        out[k] = {"macro_f1_3way": round(point, 3), "ci": [round(dist[int(0.025 * len(dist))], 3), round(dist[int(0.975 * len(dist)) - 1], 3)],
                  "macro_f1_4way": round(mf1(gold, p, ids, LABELS), 3)}
    res["fever_style_precedence"] = {
        "gold_distribution_3way": dict(Counter(g3.values())),
        "partially_supported_gold_to": dict(Counter(g3[i] for i in ids if gold[i] == "partially_supported")),
        "kappa_AB_4way": round(cohen_kappa_score([A[i] for i in ids], [B[i] for i in ids]), 3),
        "kappa_AB_3way": round(cohen_kappa_score([A3[i] for i in ids], [B3[i] for i in ids]), 3),
        "disagreements_AB_4way": sum(A[i] != B[i] for i in ids),
        "disagreements_AB_3way": sum(A3[i] != B3[i] for i in ids),
        "systems": out}

    # 3. easy/hard by a claim-only TF-IDF model trained on the training split
    train = L(ROOT / "data/primary/train.jsonl")
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([r["claim"] for r in train])
    clf = LinearSVC(C=1.0, class_weight="balanced", random_state=42).fit(X, [r["gold_label"] for r in train])
    tf = dict(zip([eid(r) for r in gold_rows], clf.predict(vec.transform([r["claim"] for r in gold_rows]))))
    easy = [i for i in ids if tf[i] == gold[i]]
    hard = [i for i in ids if tf[i] != gold[i]]
    res["easy_hard_tfidf_train"] = {
        "definition": "easy = claim-only TF-IDF + linear SVM trained on the training split predicts the gold label",
        "tfidf_heldout_macro_f1": round(mf1(gold, tf, ids, LABELS), 3),
        "n_easy": len(easy), "n_hard": len(hard),
        "systems": {k: {"easy": round(mf1(gold, p, easy, LABELS), 3), "hard": round(mf1(gold, p, hard, LABELS), 3),
                        "drop": round(mf1(gold, p, easy, LABELS) - mf1(gold, p, hard, LABELS), 3)} for k, p in sysp.items()},
        "hard_ids": hard}

    # 4. question sharing
    qs = {}
    for name, p in [("train", "data/primary/train.jsonl"), ("dev_general", "data/evaluation/preview_v0.1/dev_general.jsonl"),
                    ("dev_stress", "data/evaluation/preview_v0.1/dev_stress.jsonl"),
                    ("heldout", "data/evaluation/gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl")]:
        if not (ROOT / p).exists():
            continue
        g = defaultdict(set)
        for r in L(ROOT / p):
            g[r["context"]].add(r["question"])
        qs[name] = {"groups": len(g), "distinct_questions_per_group": dict(sorted(Counter(len(v) for v in g.values()).items()))}
    res["question_sharing"] = qs

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "easy_hard_tfidf_train"}, ensure_ascii=False, indent=1))
    e = res["easy_hard_tfidf_train"]
    print("TF-IDF", e["tfidf_heldout_macro_f1"], e["n_easy"], e["n_hard"])
    for k, v in e["systems"].items():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
