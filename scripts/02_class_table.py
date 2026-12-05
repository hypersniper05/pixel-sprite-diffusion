"""Stage 2: turn raw sprites into a CLASS TABLE for the class-conditional stage.

    python scripts/02_class_table.py

Why a class table at all? The first model will not understand language - it
learns "draw class 17" where class 17 is, say, "castle". For that to teach it
anything, each class needs MANY example sprites (otherwise it just memorizes
one picture). So we filter:

    MIN_COUNT  - drop subjects with fewer than this many sprites
    CAP        - never use more than this many per class (balance the classes)
    TOP_N      - keep only the TOP_N biggest classes

Outputs:
    data/classes.json          list of class names (index -> name)
    data/sprite_classes.jsonl  {"file": ..., "cls": <index>} per kept sprite
    prints the distribution so you can see what the knobs did
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

# ---- knobs -----------------------------------------------------------------
MIN_COUNT = 15   # a class needs at least this many sprites to be learnable
CAP = 64         # balance: never train on more than this per class
TOP_N = 256      # how many classes the model will have
# The atlas has no plain "castle" - its vocabulary is hyper-specific. We
# checked the sprites (data/subject_check.png): these ARE the right pictures,
# they just have compound names. Force-include them as our demo classes.
MUST_HAVE = {
    "castle": "castle tower", "potion": "star-shaped potion bottle",
    "tree": "apple tree", "cat": "cat figurine", "mushroom": "mushroom monster",
    "house": "dollhouse", "ship": "cargo ship", "key": "dungeon key",
    "shield": "round shield", "wizard": "wizard staff",
    "treasure chest": "treasure chest", "torch": "torch",
    "frog": "frog", "crown": "imperial crown",
}
# ----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    rows = [json.loads(l) for l in open(DATA / "captions.jsonl", encoding="utf-8")]
    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r["subject"]].append(r["file"])

    big = {s: f for s, f in by_subject.items() if len(f) >= MIN_COUNT}
    ranked = sorted(big.items(), key=lambda kv: -len(kv[1]))[:TOP_N]
    # force demo classes in, even if they missed MIN_COUNT or the top-N cut
    have = {s for s, _ in ranked}
    for demo, subject in MUST_HAVE.items():
        if subject not in have and subject in by_subject:
            ranked.append((subject, by_subject[subject]))
            print(f"forced: '{demo}' -> '{subject}' ({len(by_subject[subject])} sprites)")
    classes = [s for s, _ in ranked]           # index -> subject name
    print(f"{len(rows)} sprites, {len(by_subject)} subjects total")
    print(f"{len(big)} subjects pass MIN_COUNT={MIN_COUNT}; keeping top {len(classes)}")

    kept = 0
    with open(DATA / "sprite_classes.jsonl", "w", encoding="utf-8") as f:
        for s, files in ranked:
            for name in files[:CAP]:
                f.write(json.dumps({"file": name, "cls": classes.index(s)}) + "\n")
                kept += 1
    (DATA / "classes.json").write_text(json.dumps(classes, indent=1), encoding="utf-8")

    sizes = Counter()
    for s, files in ranked:
        sizes[min(len(files), CAP)] += 1
    print(f"built {len(classes)} classes with {kept} sprites")
    print(f"examples: {classes[:12]}")
    print(f"sprite counts per class: min={min(len(f) for _, f in ranked)} "
          f"median={sorted(len(f) for _, f in ranked)[len(ranked)//2]} max={CAP}")


if __name__ == "__main__":
    main()
