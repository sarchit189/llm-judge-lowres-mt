"""Build synthetic judge-training data (labels 1=bad, 3=average, 5=good) from MT pairs.

Good   (5): original GPT-4.1 translation.
Medium (3): minor programmatic errors (dropped words, local reordering, word substitution, number change, duplicated word).
Bad    (1): major errors (mismatched translation, truncation, shuffled words, heavy substitution, untranslated source).

Split is done by source sentence BEFORE corrupting, so no source appears in two splits.

Usage:
  python make_judge_data.py --input bhojpuri_synthetic_formal.json --outdir judge_data
  python make_judge_data.py --input bhojpuri_synthetic_formal.json --outdir judge_data --per-class 4000
"""
import argparse, json, os, random, re
from collections import Counter

PROMPT = ("<|im_start|>user\nRate this translation: 1 (bad), 3 (average), 5 (good). "
          "Respond with only a number.\nSource: {src}\nTranslation: {mt}\nScore:<|im_end|>\n<|im_start|>assistant\n")


def make_prompt(src, mt):
    return PROMPT.format(src=src[:400], mt=mt[:400])


def load_pairs(path):
    data = json.load(open(path, encoding="utf-8"))
    pairs = []
    for ex in data:
        tgt = ex.get("bho") or ex.get("tgt")  # Bhojpuri uses 'bho', Kazakh/Icelandic use 'tgt'
        if ex.get("en") and tgt:
            pairs.append({"src": ex["en"].strip(), "tgt": tgt.strip()})
    return pairs


# medium (minor) corruptions
def drop_words(ws, rng, pool):
    n = rng.choice([1, 2])
    idx = set(rng.sample(range(1, len(ws) - 1), min(n, len(ws) - 2)))
    return [w for i, w in enumerate(ws) if i not in idx]


def swap_adjacent(ws, rng, pool):
    ws = ws[:]
    for _ in range(rng.choice([1, 2])):
        i = rng.randrange(len(ws) - 1)
        ws[i], ws[i + 1] = ws[i + 1], ws[i]
    return ws


def substitute_few(ws, rng, pool):
    ws = ws[:]
    for i in rng.sample(range(len(ws)), min(rng.choice([1, 2]), len(ws))):
        ws[i] = rng.choice(pool)
    return ws


def duplicate_word(ws, rng, pool):
    i = rng.randrange(len(ws))
    return ws[:i + 1] + [ws[i]] + ws[i + 1:]


def change_number(ws, rng, pool):
    idx = [i for i, w in enumerate(ws) if re.fullmatch(r"\d+", w)]
    if not idx:
        return None
    i = rng.choice(idx)
    ws = ws[:]
    ws[i] = str(int(ws[i]) + rng.choice([-10, -3, -1, 1, 2, 5, 10, 100]))
    return ws


MEDIUM_OPS = {"drop_words": drop_words, "swap_adjacent": swap_adjacent, "substitute_few": substitute_few,
              "duplicate_word": duplicate_word, "change_number": change_number}


# bad (major) corruptions
def truncate(ws, rng, pool):
    return ws[:max(2, int(len(ws) * rng.uniform(0.25, 0.5)))]


def shuffle_all(ws, rng, pool):
    ws = ws[:]
    rng.shuffle(ws)
    return ws


def heavy_substitute(ws, rng, pool):
    ws = ws[:]
    for i in rng.sample(range(len(ws)), max(1, int(len(ws) * rng.uniform(0.35, 0.6)))):
        ws[i] = rng.choice(pool)
    return ws


BAD_OPS = {"truncate": truncate, "shuffle_all": shuffle_all, "heavy_substitute": heavy_substitute}
# 'mismatch' and 'untranslated' are handled separately in make_bad


def make_medium(p, rng, pool):
    ws = p["tgt"].split()
    if len(ws) < 6:
        return None
    names = list(MEDIUM_OPS)
    rng.shuffle(names)
    for name in names:
        out = MEDIUM_OPS[name](ws, rng, pool)
        if out and out != ws:
            return " ".join(out), name
    return None


def make_bad(p, rng, pool, all_tgts):
    ws = p["tgt"].split()
    name = rng.choice(["mismatch", "untranslated"] + list(BAD_OPS) * 2)
    if name == "mismatch":
        other = rng.choice(all_tgts)
        return (other, name) if other != p["tgt"] else None
    if name == "untranslated":
        return p["src"], name
    if len(ws) < 6:
        return None
    out = BAD_OPS[name](ws, rng, pool)
    return (" ".join(out), name) if out != ws else None


def build_split(pairs, per_class, rng):
    pool = [w for p in pairs for w in p["tgt"].split()]
    all_tgts = [p["tgt"] for p in pairs]
    rows = []

    def add(p, mt, label, corruption):
        rows.append({"src": p["src"], "mt": mt, "label": label, "corruption": corruption,
                     "text": make_prompt(p["src"], mt) + str(label) + "<|im_end|>"})

    k = min(per_class, len(pairs)) if per_class else len(pairs)
    for p in rng.sample(pairs, k):
        add(p, p["tgt"], 5, "none")
    for p in rng.sample(pairs, k):
        r = make_medium(p, rng, pool)
        if r:
            add(p, r[0], 3, r[1])
    for p in rng.sample(pairs, k):
        r = make_bad(p, rng, pool, all_tgts)
        if r:
            add(p, r[0], 1, r[1])
    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="judge_data")
    ap.add_argument("--per-class", type=int, default=0, help="0 = use all pairs for each class")
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    pairs = load_pairs(a.input)
    rng.shuffle(pairs)
    splits = {"test": pairs[:a.n_test], "val": pairs[a.n_test:a.n_test + a.n_val],
              "train": pairs[a.n_test + a.n_val:]}

    os.makedirs(a.outdir, exist_ok=True)
    for name, ps in splits.items():
        rows = build_split(ps, a.per_class if name == "train" else 0, rng)
        with open(os.path.join(a.outdir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(ps)} source pairs -> {len(rows)} examples, labels {dict(Counter(r['label'] for r in rows))}")
        print("   corruptions:", dict(Counter(r["corruption"] for r in rows)))


if __name__ == "__main__":
    main()
