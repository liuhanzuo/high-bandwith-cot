"""Prepare one shared question-disjoint dataset for the six architecture arms."""
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gsm8k_generate import extract_answer

ROOT = Path("/data/GJY-HBC-small-B-20261203")
MODEL = "/data/model/GJY-HBC-Qwen2.5-Math-1.5B-Instruct"


def key(question):
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question)).strip()
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assets = json.loads((ROOT / "assets.json").read_text())
    train_source = pq.read_table(assets["gsm8k"][0]).to_pylist()
    test_source = pq.read_table(assets["gsm8k"][1]).to_pylist()
    train = [{"id": f"gsm8k-train-{index}", "question": row["question"],
              "completion": row["answer"], "final": extract_answer(row["answer"]),
              "source": "GSM8K-human"} for index, row in enumerate(train_source)]
    test = [{"id": f"gsm8k-test-{index}", "question": row["question"],
             "final": extract_answer(row["answer"])} for index, row in enumerate(test_source)]
    assert len(train) == 7473 and len(test) == 1319
    train.sort(key=lambda row: key(row["question"]))
    dev, pool = train[:200], train[200:]
    forbidden = {key(row["question"]) for row in dev + test}
    forbidden.update(key(row["question"]) for row in train)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    # Length filtering precedes arm construction so every arm sees exactly the same 20,000 targets.
    def fits(row):
        from scripts.gsm8k_block_train import encode
        prompt, answer = encode(tokenizer, row)
        return len(prompt) + len(answer) + 1 <= 1536 and len(answer) <= 1024
    candidates = [row for row in pool if fits(row)]
    removed = []
    meta = json.loads(Path(assets["metamath"]).read_text())
    meta.sort(key=lambda row: key(row.get("original_question") or row["query"]) + key(row["query"]))
    seen = set()
    for index, row in enumerate(meta):
        parent = row.get("original_question") or row["query"]
        parent_key, query_key = key(parent), key(row["query"])
        if parent_key in forbidden or query_key in forbidden or query_key in seen:
            removed.append({"index": index, "reason": "duplicate_or_heldout_question"})
            continue
        answer = extract_answer(row["response"])
        if answer is None:
            removed.append({"index": index, "reason": "answer_parse_failure"})
            continue
        record = {"id": f"metamath-{query_key[:20]}", "question": row["query"],
                  "completion": row["response"], "final": answer,
                  "source": "MetaMathQA-reference", "parent_question_hash": parent_key}
        if not fits(record):
            removed.append({"index": index, "reason": "shared_length_limit"})
            continue
        candidates.append(record)
        seen.add(query_key)
        if len(candidates) == 20000:
            break
    if len(candidates) != 20000:
        raise ValueError(f"Only {len(candidates)} usable SFT examples")
    assert not ({key(row["question"]) for row in candidates} & {key(row["question"]) for row in dev + test})
    destination = ROOT / "prepared"
    destination.mkdir(exist_ok=True)
    manifest = {"model_revision": assets["model_revision"], "sft_examples": len(candidates),
                "gsm8k_examples": sum(row["source"] == "GSM8K-human" for row in candidates),
                "metamath_examples": sum(row["source"] == "MetaMathQA-reference" for row in candidates),
                "dev_examples": len(dev), "test_examples": len(test),
                "rl_examples": len(pool), "seed": 0, "max_sequence": 1536,
                "data_origin": "GSM8K human solutions plus public MetaMathQA reference responses",
                "heldout_rule": "200 SHA256-ranked GSM8K questions excluded before SFT; MetaMath parent/query dedup",
                "paraphrase_rule": "Distinct MetaMath queries from one training parent stay in SFT together",
                "hashes": {}}
    for name, rows in (("sft.jsonl", candidates), ("dev.jsonl", dev), ("test.jsonl", test),
                       ("rl.jsonl", pool), ("removed.jsonl", removed)):
        manifest["hashes"][name] = write(destination / name, rows)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
