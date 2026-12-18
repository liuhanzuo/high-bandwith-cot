"""Recompute GSM8K metrics and check SFT and SWE counts without loading a model."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    report = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    test = read_csv("gsm8k_paired.csv")
    assert len(test) == len({row["id"] for row in test}) == 1319
    ar_time = report["matched"]["ar"]["eval_seconds"]
    for tag, name in (("ar", "ar"), ("math", "big2-mtp-std-k2"), ("mix", "gen-mtp-k2")):
        m = report["matched"][name]
        steps = sum(int(r[tag + "_steps"]) for r in test)
        tokens = sum(int(r[tag + "_tokens"]) for r in test)
        correct = sum(int(r[tag + "_correct"]) for r in test)
        assert correct == m["correct"]
        assert sum(int(r[tag + "_tokens"]) >= m["max_tokens"] for r in test) == m["max_length_count"]
        assert m["metrics"]["count"] == len(test)
        for key, value in (("accuracy", correct / len(test)), ("mean_tokens", tokens / len(test)),
                           ("mean_forward_steps", steps / len(test)), ("tokens_per_step", tokens / steps)):
            assert math.isclose(value, m["metrics"][key], abs_tol=1e-10)
        print(name, f"{correct}/{len(test)}", f"{correct / len(test):.2%}",
              f"{steps / len(test):.2f} forwards", f"{ar_time / m['eval_seconds']:.3f}x")
        if tag == "ar":
            continue
        lost = [r for r in test if r["ar_correct"] == "1" and r[tag + "_correct"] == "0"]
        gained = [r for r in test if r["ar_correct"] == "0" and r[tag + "_correct"] == "1"]
        assert (len(lost), len(gained)) == (m["ar_only"], m["k2_only"])
        print("  AR only", len(lost), "K2 only", len(gained), "AR-only at limit",
              sum(int(r[tag + "_tokens"]) >= m["max_tokens"] for r in lost))
        steps_log = read_csv(tag + "_train.csv")
        assert [int(r["step"]) for r in steps_log] == list(range(report["sft"][name]["steps"]))
        assert sum(r["skipped"] == "True" for r in steps_log) == report["sft"][name]["skipped"]
        assert all(math.isfinite(float(r["loss"])) for r in steps_log)
    swe = read_csv("swe_ar_snapshot.csv")
    s = report["swe_ar"]
    assert len(swe) == len({r["instance_id"] for r in swe}) == s["graded"]
    assert sum(int(r["resolved"]) for r in swe) == s["solved"]
    assert sum(int(r["submitted"]) for r in swe) == s["submitted"]
    assert sum(int(r["max_streak"]) >= 3 for r in swe) == s["looped"]
    assert dict(Counter(r["stop"] for r in swe)) == s["stops"]
    print("SWE-Gym AR snapshot", s["solved"], "resolved among", s["graded"], "graded")


if __name__ == "__main__":
    main()
