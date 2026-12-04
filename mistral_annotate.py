from mistralai.client import Mistral  # mistralai>=3 has no top-level __init__; the client lives in mistralai.client (with mistralai<2, "from mistralai import Mistral" also works)
import pandas as pd
import os
import json
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent  # all file paths resolve relative to this script's directory, whatever the cwd

#load mistral model
# set in your shell: export MISTRAL_API_KEY="..." (or use a .env file with python-dotenv)
api_key = os.environ["MISTRAL_API_KEY"]
model = "mistral-large-latest"  # currently a reasoning model; keep streaming on so thinking chunks don't trip the read timeout
REASONING_EFFORT = "low"  # "none" is rejected by mistral-large-latest; low keeps thinking short so max_tokens is left for the JSON
MAX_TOKENS = 32768  # per-thread responses are <= ~124 annotations, so this is ample even after reasoning tokens
TIMEOUT_MS = 600_000  # per-request read timeout; with streaming it only fires if no bytes arrive for this long

client = Mistral(api_key=api_key, timeout_ms=TIMEOUT_MS)

#load prompt guidelines (v3: one thread per request, JSON-lines input, optional carried label_inventory)
main_guidelines = (BASE / 'guidelines/main_guidelines_v3.txt').read_text(encoding='utf-8')
discourse_guidelines = (BASE / 'guidelines/discourse_type_guidelines_v3.txt').read_text(encoding='utf-8')
topic_guidelines = (BASE / 'guidelines/topic_type_and_label_guidelines_v3.txt').read_text(encoding='utf-8')

#load merged chunk dataset; each request gets one thread's rows as JSON lines
merged_chunks_df = pd.read_csv(BASE / 'test/merged_chunks.csv')
INPUT_COLS = ["chunk_id", "chunk_text", "comment_id", "parent_id", "post_id"]
THREADS = list(dict.fromkeys(merged_chunks_df["chunk_id"].str.split("_").str[0]))  # first-seen order

def thread_df(thread):
  return merged_chunks_df[merged_chunks_df["chunk_id"].str.startswith(thread + "_")]

def data_message(df):
  return (
      "=== chunk data of this request: one JSON object per line, fields " + ",".join(INPUT_COLS) + " ===\n"
      + "\n".join(
          json.dumps({c: ("" if pd.isna(r[c]) else r[c]) for c in INPUT_COLS}, ensure_ascii=False)
          for _, r in df.iterrows()
      )
  )

#load few shot example pairs (one {"user","assistant"} object per line)
with open(BASE / 'few_shot_examples/few_shot_examples.jsonl', 'r') as file:
  example_pairs = [json.loads(line) for line in file if line.strip()]

ANN_COLS = ["discourse_act_type", "topic_type", "topic_label", "subject", "note"]
DISCOURSE_LABELS = {"Statement", "Question", "Answer", "Agreement", "Disagreement",
                    "Appreciation", "Negative Reaction", "Humour", "Elaboration",
                    "Evaluation", "Suggestion", "n/a"}

def build_messages(df, inventory=None, example_pairs=None):
  #zero shot and few shot must be identical except for the spliced-in example pairs
  msgs = [
      # compact JSON instruction lives here (not in the guideline files) because we parse the response anyway
      {"role": "system", "content": main_guidelines
        + "\nOutput the JSON object compactly: no indentation and no newlines or extra whitespace between tokens."},
      {"role": "user", "content": "=== discourse_type_guidelines_v3.txt ===\n" + discourse_guidelines},
      {"role": "user", "content": "=== topic_type_and_label_guidelines_v3.txt ===\n" + topic_guidelines},
  ]
  for pair in (example_pairs or []):
    msgs.append({"role": "user", "content": pair["user"]})
    msgs.append({"role": "assistant", "content": pair["assistant"]})
  if inventory is not None:  # carried state from previous threads (requests are stateless, so it goes in the prompt)
    msgs.append({"role": "user", "content": "=== label_inventory from previously annotated threads ===\n"
                 + json.dumps(inventory, ensure_ascii=False, separators=(",", ":"))})
  msgs.append({"role": "user", "content": data_message(df)})  #real data always last
  return msgs

def extract_text(content):
  # reasoning-capable models return a list of chunks (ThinkChunk/TextChunk); keep only the text
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    return "".join(getattr(c, "text", "") for c in content if getattr(c, "type", "text") == "text")
  return content if content is not None else ""

def is_timeout_error(e):
  # matches httpx2/httpcore2 ReadTimeout, ConnectTimeout, PoolTimeout, etc.
  return any("timeout" in c.__name__.lower() for c in type(e).__mro__)

def parse_and_validate(raw, expected_ids):
  result = json.loads(raw)
  annotations = result["annotations"]
  inventory = result["label_inventory"]

  if set(annotations.keys()) != set(expected_ids):
    raise ValueError(f"annotation keys != request chunk_ids; missing: {set(expected_ids) - set(annotations)}, "
                     f"extra: {set(annotations) - set(expected_ids)}")

  inv_labels = {(e["topic_type"], e["label"]) for e in inventory}
  problems = []
  for cid, a in annotations.items():
    if set(a.keys()) != set(ANN_COLS):
      problems.append(f"{cid}: fields {sorted(a.keys())}")
      continue
    if a["discourse_act_type"] not in DISCOURSE_LABELS:
      problems.append(f"{cid}: bad discourse_act_type {a['discourse_act_type']!r}")
    if a["discourse_act_type"] == "n/a":
      if any(a[c] != "n/a" for c in ANN_COLS[1:]):
        problems.append(f"{cid}: n/a discourse but other fields not n/a")
    elif a["topic_label"] != "n/a" and (a["topic_type"], a["topic_label"]) not in inv_labels:
      problems.append(f"{cid}: label not in inventory: {a['topic_type']}|{a['topic_label']}")
  if problems:
    raise ValueError("; ".join(problems[:20]))
  return result

def run_thread(name, thread, inventory, example_pairs, attempts=3):
  df = thread_df(thread)
  expected_ids = set(df["chunk_id"])
  raw = None
  result = None
  last_err = None
  t0 = time.time()
  for attempt in range(attempts):
    t_attempt = time.time()
    try:
      # stream so the read timeout applies between chunks, not to the whole generation
      parts = []
      t_last_progress = t_attempt
      extra = {}
      if REASONING_EFFORT is not None:
        extra["reasoning_effort"] = REASONING_EFFORT
      stream = client.chat.stream(
          model=model,
          temperature=0,
          max_tokens=MAX_TOKENS,
          response_format={"type": "json_object"},
          messages=build_messages(df, inventory, example_pairs),
          timeout_ms=TIMEOUT_MS,
          **extra,
      )
      last_event = None
      for event in stream:
        last_event = event
        choices = getattr(event.data, "choices", None)
        if choices:
          delta = choices[0].delta
          if delta is not None and delta.content:
            parts.append(extract_text(delta.content))
        if time.time() - t_last_progress >= 30:
          print(f"[{name} {thread}] attempt {attempt + 1}/{attempts}: {sum(len(p) for p in parts)} chars, "
                f"{time.time() - t_attempt:.0f}s elapsed")
          t_last_progress = time.time()
      raw = "".join(parts)
      fin = getattr(last_event.data.choices[0], "finish_reason", None) if getattr(last_event.data, "choices", None) else None
      usage = getattr(last_event.data, "usage", None)
      result = parse_and_validate(raw, expected_ids)
      print(f"[{name} {thread}] attempt {attempt + 1}/{attempts} succeeded in {time.time() - t_attempt:.1f}s "
            f"({len(raw)} chars, finish_reason={fin}, usage={usage})")
      break
    except Exception as e:  # network timeouts, HTTP errors, validation failures
      last_err = e
      print(f"[{name} {thread}] attempt {attempt + 1}/{attempts} failed after {time.time() - t_attempt:.1f}s: "
            f"{type(e).__name__}: {str(e)[:200]}")
      if raw:
        with open(BASE / f"{name}_{thread}_response_raw_attempt{attempt + 1}.txt", "w") as f:
          f.write(raw)
      if is_timeout_error(e):
        print(f"[{name} {thread}] timeout reached, stopping without further attempts")
        break
  if result is None:
    raise last_err
  with open(BASE / f"output/{name}/{name}_{thread}_response.json", "w") as f:
    f.write(raw)
  print(f"[{name} {thread}] done in {time.time() - t0:.1f}s, {len(result['annotations'])} annotations, "
        f"{len(result['label_inventory'])} inventory labels")
  return result

def run_annotation(name, example_pairs=None):
  t_start = time.time()
  all_annotations = {}
  inventory = None
  for i, thread in enumerate(THREADS):
    print(f"[{name}] thread {i + 1}/{len(THREADS)}: {thread} ({len(thread_df(thread))} chunks)")
    result = run_thread(name, thread, inventory, example_pairs)
    all_annotations.update(result["annotations"])
    inventory = result["label_inventory"]  # carried into the next request

  assert set(all_annotations.keys()) == set(merged_chunks_df["chunk_id"]), "not all chunks annotated"
  # final consistency check: every label used in the CSV must be in the final inventory (topic_labels_<run>.txt)
  used_labels = {(a["topic_type"], a["topic_label"]) for a in all_annotations.values() if a["topic_label"] != "n/a"}
  inv_labels = {(e["topic_type"], e["label"]) for e in inventory}
  assert used_labels <= inv_labels, f"labels used but missing from final inventory: {used_labels - inv_labels}"
  ann_df = pd.DataFrame.from_dict(all_annotations, orient="index")[ANN_COLS]
  out = merged_chunks_df.join(ann_df, on="chunk_id")
  out.to_csv(BASE / f"output/{name}/{name}_annotations.csv", index=False)
  with open(BASE / f"output/topic_labels_{name}.txt", "w") as f:
    for e in inventory:
      f.write(f"{e['topic_type']} | {e['label']} | {e['definition']}\n")
  print(f"Saved {name}: {len(out)} rows, {len(inventory)} labels, {time.time() - t_start:.1f}s total "
        f"-> {name}_annotations.csv, topic_labels_{name}.txt, per-thread *_response.json")
  return all_annotations, inventory

zero_shot_annotations, zero_shot_inventory = run_annotation("zero_shot")
few_shot_annotations, few_shot_inventory = run_annotation("few_shot", example_pairs)
