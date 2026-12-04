#!/usr/bin/env python3
"""Merge post/comment CSVs into single tables for LLM annotation.

Produces (in this directory):
  merged_chunks.csv        - agent input: the 4 main threads, decoded, file-stem chunk_ids,
                             post chunks first, comments grouped by thread
  merged_ground_truth.csv  - same rows + the 5 annotation fields from ground_truth/ (responds_to dropped)
  few_shot_examples.jsonl  - one {"user", "assistant"} pair per file in few_shot_examples/,
                             annotations converted to the v2 output conventions
"""
import csv
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
MAIN_THREADS = ["AniClub58", "AniClub105", "AniClub162", "AniClub182"]
TEST = BASE / "test"
GT_DIR = BASE / "ground_truth"
FS_DIR = BASE / "few_shot_examples"

INPUT_COLS = ["chunk_id", "chunk_text", "comment_id", "parent_id", "post_id"]
ANN_COLS = ["discourse_act_type", "topic_type", "topic_label", "subject", "note"]

# discourse label in gt style -> v2 canonical label
DISCOURSE_MAP = {
    "statement": "Statement", "question": "Question", "answer": "Answer",
    "agreement": "Agreement", "disagreement": "Disagreement", "appreciation": "Appreciation",
    "negative_reaction": "Negative Reaction", "elaboration": "Elaboration",
    "humour": "Humour", "evaluation": "Evaluation", "suggestion": "Suggestion",
    "n/a": "n/a", "": "n/a",
}
TOPIC_TYPE_MAP = {
    "Textual_Metatextual_Material": "Textual_and_Metatextual_Material",
    "Individual_Experience": "Individual_Experience",
    "Social_Impact": "Social_Impact",
    "n/a": "n/a", "": "n/a",
}

ESCAPE_RE = re.compile(r"\\(u[0-9a-fA-F]{4}|\\|n|\")")


def decode(s):
    """Resolve JSON-style escapes stored as literal text. Fixpoint loop handles
    double-escaped sequences (e.g. \\\\u25b3 in gt subject fields)."""
    if s is None:
        return s
    prev = None
    for _ in range(10):
        if prev == s:
            break
        prev = s
        s = ESCAPE_RE.sub(
            lambda m: chr(int(m.group(1)[1:], 16)) if m.group(1).startswith("u")
            else {"\\": "\\", "n": "\n", '"': '"'}[m.group(1)],
            s,
        )
    return s


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stem(path):
    s = Path(path).name.removesuffix(".csv")
    return s.removesuffix("_gt")  # gt files must produce the same chunk_ids as the raw files


def order_comments(rows):
    """Group comment rows by thread: DFS from root comments (parent_id starts with t3_)."""
    by_comment = {}
    for r in rows:
        by_comment.setdefault(r["comment_id"], []).append(r)

    def sort_key(r):
        try:
            return [int(p) for p in r["chunk_id"].split(".")]
        except ValueError:
            return [0]

    for v in by_comment.values():
        v.sort(key=sort_key)

    children = {}
    roots = []
    for r in rows:
        pid = r["parent_id"]
        if pid.startswith("t3_"):
            roots.append(r["comment_id"])
        else:
            children.setdefault(pid, []).append(r["comment_id"])

    ordered, seen = [], set()

    def dfs(cid):
        if cid in seen:
            return
        seen.add(cid)
        ordered.extend(by_comment.get(cid, []))
        for child in children.get(cid, []):
            dfs(child)

    for root in sorted(set(roots)):
        dfs(root)
    for cid in by_comment:  # any orphans not reached
        dfs(cid)
    return ordered


def merge_thread(folder, post_pattern, comment_pattern, with_annotations=False):
    post_file = next(folder.glob(post_pattern))
    comment_file = next(folder.glob(comment_pattern))
    out = []
    for r in read_rows(post_file):
        row = {
            "chunk_id": f"{stem(post_file)}_{r['chunk_id']}",
            "chunk_text": decode(r["chunk_text"]),
            "comment_id": "",
            "parent_id": "",
            "post_id": r["post_id"],
        }
        if with_annotations:
            row.update({k: decode(r.get(k) or "n/a") for k in ANN_COLS})
        out.append(row)
    crows = read_rows(comment_file)
    for r in order_comments(crows):
        row = {
            "chunk_id": f"{stem(comment_file)}_{r['chunk_id']}",
            "chunk_text": decode(r["chunk_text"]),
            "comment_id": r["comment_id"],
            "parent_id": r["parent_id"],
            "post_id": r["post_id"],
        }
        if with_annotations:
            row.update({k: decode(r.get(k) or "n/a") for k in ANN_COLS})
        out.append(row)
    return out


def to_v2_annotation(row):
    """Convert a gt annotation row to the v2 output conventions."""
    discourse = DISCOURSE_MAP.get(row["discourse_act_type"].strip().lower(), row["discourse_act_type"])
    ttype = TOPIC_TYPE_MAP.get(row["topic_type"].strip(), row["topic_type"])
    tlabel = row["topic_label"].strip().lower().replace(" ", "_") or "n/a"
    # subject: gt uses comma separation and raw t3_ ids -> v2 uses | and post- prefix
    parts = [p.strip().strip("\\") for p in re.split(r"[|,]", row["subject"]) if p.strip()]
    subjects = ["post-" + p if p.startswith("t3_") else p for p in parts]
    subject = "|".join(subjects) if subjects else "n/a"
    note = "|".join(p.strip() for p in row["note"].split("|") if p.strip()) or "n/a"
    if discourse == "n/a":
        ttype = tlabel = subject = note = "n/a"
    return {
        "discourse_act_type": discourse,
        "topic_type": ttype,
        "topic_label": tlabel,
        "subject": subject,
        "note": note,
    }


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    # 1. main input
    main_rows = []
    for t in MAIN_THREADS:
        main_rows += merge_thread(TEST / t, "*_post.csv", "*_comments.csv")
    write_csv(TEST / "merged_chunks.csv", main_rows, INPUT_COLS)

    # 2. ground truth (same chunk_ids + annotations, responds_to dropped)
    gt_rows = []
    for t in MAIN_THREADS:
        gt_rows += merge_thread(GT_DIR / t, "*_post_gt.csv", "*_comments_gt.csv", with_annotations=True)
    write_csv(GT_DIR / "merged_ground_truth.csv", gt_rows, INPUT_COLS + ANN_COLS)

    # 3. few-shot example pairs in v2 format
    pairs = []
    fs_files = sorted(FS_DIR.glob("*.csv"))
    for f in fs_files:
        rows = []
        if "_post" in f.name:
            for r in read_rows(f):
                rows.append({
                    "chunk_id": f"{stem(f)}_{r['chunk_id']}",
                    "chunk_text": decode(r["chunk_text"]),
                    "comment_id": "", "parent_id": "", "post_id": r["post_id"],
                    **{k: decode(r.get(k) or "n/a") for k in ANN_COLS},
                })
        else:
            for r in order_comments(read_rows(f)):
                rows.append({
                    "chunk_id": f"{stem(f)}_{r['chunk_id']}",
                    "chunk_text": decode(r["chunk_text"]),
                    "comment_id": r["comment_id"], "parent_id": r["parent_id"], "post_id": r["post_id"],
                    **{k: decode(r.get(k) or "n/a") for k in ANN_COLS},
                })
        # user message: the CSV rows exactly as the agent will receive them
        import io
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=INPUT_COLS)
        w.writeheader()
        w.writerows([{k: r[k] for k in INPUT_COLS} for r in rows])
        user_msg = "Annotate the following rows of merged_chunks.csv:\n" + buf.getvalue()
        # assistant message: v2 JSON response
        anns = {r["chunk_id"]: to_v2_annotation(r) for r in rows}
        inv = {}
        for a in anns.values():
            if a["topic_label"] != "n/a":
                inv[(a["topic_type"], a["topic_label"])] = a["topic_type"]
        inventory = [
            {"topic_type": t, "label": l, "definition": ""} for (t, l) in sorted(inv)
        ]
        assistant_msg = json.dumps({"label_inventory": inventory, "annotations": anns}, ensure_ascii=False, indent=2)
        pairs.append({"user": user_msg, "assistant": assistant_msg})
    with open(BASE / "few_shot_examples/few_shot_examples.jsonl", "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ---- validation ----
    main_ids = [r["chunk_id"] for r in main_rows]
    gt_ids = [r["chunk_id"] for r in gt_rows]
    fs_ids = {json.loads(l)["user"] for l in open(BASE / "few_shot_examples.jsonl", encoding="utf-8")}
    fs_chunk_ids = set()
    for p in pairs:
        for r in csv.DictReader(io.StringIO(p["user"].split("\n", 1)[1])):
            fs_chunk_ids.add(r["chunk_id"])
    print(f"merged_chunks.csv:        {len(main_rows)} rows")
    print(f"merged_ground_truth.csv:  {len(gt_rows)} rows")
    print(f"few_shot_examples.jsonl:  {len(pairs)} pairs, {len(fs_chunk_ids)} example chunks")
    print(f"chunk_id order main==gt:   {main_ids == gt_ids}")
    print(f"chunk_id sets equal:      {set(main_ids) == set(gt_ids)}")
    print(f"few-shot disjoint from main: {fs_chunk_ids.isdisjoint(main_ids)}")
    leftover = [r["chunk_id"] for r in main_rows if "\\u" in r["chunk_text"] or "\\n" in r["chunk_text"]]
    print(f"rows with leftover escapes: {len(leftover)}")
    dup = len(main_ids) - len(set(main_ids))
    print(f"duplicate chunk_ids in main: {dup}")
    # sample
    print("sample main row:", main_rows[0]["chunk_id"], "| text head:", main_rows[0]["chunk_text"][:80].replace("\n", " "))
    print("sample gt row:", gt_rows[0]["chunk_id"], gt_rows[0][ANN_COLS[0]], gt_rows[0]["subject"][:60])


if __name__ == "__main__":
    main()
