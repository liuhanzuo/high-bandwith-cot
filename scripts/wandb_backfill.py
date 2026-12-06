"""Backfill finished experiments into Weights & Biases (project ``high-bandwidth-cot``).

Each experiment becomes one run with a deterministic id, so re-running skips runs that already
exist (``--overwrite`` deletes and re-creates them). Groups:

* ``gsm8k-baseline``  Qwen3-8B AR (no training) on GSM8K test
* ``gsm8k-sft``       K-slot block SFT runs (independent/serial writer x standard/equations CoT)
* ``gsm8k-rl``        GRPO-style RL runs started from SFT checkpoints
* ``toy-dag-v3``      cold-start v3 teacher / writer / joint runs on the mod-5 DAG task
* ``summary``         accuracy-vs-forward-steps frontier table over all GSM8K runs

Credentials come from ``~/.netrc`` (``wandb login``); nothing secret is logged.
"""
import argparse
import json
import re
import time
from pathlib import Path

import wandb

PROJECT = "high-bandwidth-cot"
G = Path("/jfs/liuhanzuo/cot-research/gsm8k")
V3 = Path("/jfs/liuhanzuo/cot-research/v3")
EVAL_KEYS = ("accuracy", "mean_forward_steps", "mean_tokens", "tokens_per_step", "count")


def log_final(run, k, prefix, metrics):
    """Write final metrics into history (x-axis = K) so workspace line panels can plot them."""
    run.define_metric("K")
    run.define_metric(f"{prefix}/*", step_metric="K")
    run.log({"K": k, **{f"{prefix}/{key}": value for key, value in metrics.items()}})


def sealed_means(table):
    """Mean over seeds x sealed families for every numeric column of an audit table."""
    columns = table.columns
    means = {}
    for index, column in enumerate(columns):
        values = [row[index] for row in table.data if isinstance(row[index], (int, float)) and not isinstance(row[index], bool)]
        if values and column not in ("seed",):
            means[f"sealed_mean/{column}"] = sum(values) / len(values)
    return means


def run_id(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "-", name)[:120]


class Backfill:
    def __init__(self, entity, overwrite, only):
        self.api = wandb.Api()
        self.entity = entity or self.api.default_entity
        self.overwrite = overwrite
        self.only = only
        self.frontier = []
        self.url = None

    def existing(self, name):
        return list(self.api.runs(f"{self.entity}/{PROJECT}", filters={"display_name": name}))

    def start(self, name, group, config, job_type):
        if self.only and not any(token in name for token in self.only):
            return None
        found = self.existing(name)
        if found and not self.overwrite:
            print(f"skip existing {name}")
            return None
        for old in found:
            old.delete()
        # Deleted ids cannot be reused, so every upload gets a fresh id; dedup is by display name.
        rid = f"{run_id(name)}-{time.strftime('%m%d%H%M%S')}"
        run = wandb.init(project=PROJECT, entity=self.entity, id=rid, name=name, group=group,
                         job_type=job_type, config=config, reinit="finish_previous")
        self.url = run.url.rsplit("/runs/", 1)[0]
        return run

    # ---------------- GSM8K ----------------
    def baseline(self):
        path = G / "qwen3-8b-nothink-test.jsonl"
        rows = [json.loads(line) for line in open(path)]
        acc = sum(r["correct"] for r in rows) / len(rows)
        tokens = sum(r["completion_tokens"] for r in rows) / len(rows)
        self.frontier.append(("AR baseline (no training)", "Qwen3-8B", "standard", "ar", 1, "base", acc, tokens))
        path27 = Path("/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")
        if path27.exists():
            rows27 = [json.loads(line) for line in open(path27)]
            acc27 = sum(r["correct"] for r in rows27) / len(rows27)
            tok27 = sum(r["completion_tokens"] for r in rows27) / len(rows27)
            self.frontier.append(("AR baseline 27B (1024 tokens)", "Qwen3.8-27B", "standard", "ar", 1, "base", acc27, tok27))
            run27 = self.start("gsm8k-ar-baseline-Qwen3.8-27B", "gsm8k-baseline",
                               {"model": "Qwen/Qwen3.8-27B", "mode": "non-thinking greedy", "k": 1,
                                "format": "standard", "max_new_tokens": 1024}, "eval")
            if run27:
                log_final(run27, 1, "test", {"accuracy": acc27, "mean_forward_steps": tok27, "mean_tokens": tok27,
                                             "tokens_per_step": 1.0, "count": len(rows27)})
                run27.finish()
        run = self.start("gsm8k-ar-baseline", "gsm8k-baseline",
                         {"model": "Qwen/Qwen3-8B", "mode": "non-thinking greedy", "k": 1, "format": "standard"},
                         "eval")
        if run:
            log_final(run, 1, "test", {"accuracy": acc, "mean_forward_steps": tokens, "mean_tokens": tokens,
                                       "tokens_per_step": 1.0, "count": len(rows)})
            run.summary["test/truncated"] = sum(r["truncated"] for r in rows)
            run.finish()

    def sft(self):
        for directory in sorted(G.glob("blocks-*")):
            report_path = directory / "report.json"
            if not report_path.exists() or "nan-diverged" in directory.name:
                continue
            report = json.loads(report_path.read_text())
            args = report["args"]
            k = args["k"]
            writer = args.get("writer", "independent")
            fmt = args.get("format", "standard")
            accuracy = report["eval_after"]["accuracy"]
            steps = report["eval_after"]["mean_forward_steps"]
            model_name = Path(args.get("model", "Qwen3-8B")).name
            self.frontier.append((directory.name, model_name, fmt, writer, k, "sft", accuracy, steps))
            if "peak_cuda_gib" in report and report["peak_cuda_gib"] is None:
                report["peak_cuda_gib"] = 0.0
            tag = "" if model_name == "Qwen3-8B" else f"{model_name}-"
            name = f"gsm8k-sft-{tag}{fmt}-{writer}-k{k}" + ("-mixreader" if args.get("reader") == "mixing" else "")
            if "metamath" in str(args.get("traces", "")):
                name += "-metamath"
            name = args.get("wandb_name") or name   # match the live-logged run when there is one
            run = self.start(name, "gsm8k-sft",
                             {**args, "writer": writer, "format": fmt, "train_examples": report["train_examples"],
                              "mean_completion_tokens": report["mean_completion_tokens"],
                              "checkpoint_dir": str(directory)}, "sft")
            if not run:
                continue
            for entry in report["history"]:
                run.log({"train/loss": entry["loss"], "train/lora_grad_norm": entry["lora_grad_norm"],
                         "train/adapter_grad_norm": entry["adapter_grad_norm"]}, step=entry["step"])
            log_final(run, k, "test", {key: report["eval_after"][key] for key in EVAL_KEYS})
            summary = {}
            if "eval_before" in report:
                summary.update({f"test_before/{key}": report["eval_before"][key] for key in EVAL_KEYS})
            summary.update({"peak_cuda_gib": report["peak_cuda_gib"], "elapsed_minutes": report["elapsed_seconds"] / 60})
            run.summary.update(summary)
            run.finish()

    def rl(self):
        for directory in sorted(G.glob("rl-*")):
            report_path = directory / "report.json"
            if not report_path.exists():
                print(f"RL run not finished yet: {directory.name}")
                continue
            report = json.loads(report_path.read_text())
            args = report["args"]
            k = args["k"]
            model_name = Path(args.get("model", "Qwen3-8B")).name
            tag = "" if model_name == "Qwen3-8B" else f"{model_name}-"
            cap = args.get("max_new_tokens", 256)
            name = f"gsm8k-rl-{tag}{report['format']}-{report['writer_kind']}-k{k}" + (f"-cap{cap}" if cap < 256 else "")
            for tag in ("test_final", "test_best_dev"):
                self.frontier.append((f"{directory.name} ({tag})", model_name, report["format"], report["writer_kind"],
                                      k, f"rl:{tag}", report[tag]["accuracy"], report[tag]["mean_forward_steps"]))
            run = self.start(name, "gsm8k-rl", {**args, "writer": report["writer_kind"], "format": report["format"],
                                                "pool": report["pool"], "dev": report["dev"]}, "rl")
            if not run:
                continue
            dev = {entry["step"]: entry for entry in report["dev_evaluations"]}
            if 0 in dev:
                run.log({f"dev/{key}": dev[0][key] for key in EVAL_KEYS}, step=0)
            for entry in report["history"]:
                row = {f"rl/{key}": value for key, value in entry.items() if key != "step"}
                if entry["step"] in dev:
                    row.update({f"dev/{key}": dev[entry["step"]][key] for key in EVAL_KEYS})
                run.log(row, step=entry["step"])
            if "test_before" in report:
                log_final(run, k, "test_before", {key: report["test_before"][key] for key in EVAL_KEYS})
            log_final(run, k, "test", {key: report["test_final"][key] for key in EVAL_KEYS})
            log_final(run, k, "test_best_dev", {key: report["test_best_dev"][key] for key in EVAL_KEYS})
            run.summary.update({
                "best_dev_step": report["best_dev_step"],
                "elapsed_minutes": report["elapsed_seconds"] / 60,
            })
            run.finish()

    # ---------------- toy DAG v3 ----------------
    def toy(self):
        teacher = V3 / "teacher-sft-rw-r16.json"
        if teacher.exists():
            report = json.loads(teacher.read_text())
            run = self.start("toy-v3-teacher-sft-read-write", "toy-dag-v3", report["args"], "teacher-sft")
            if run:
                evals = {e["step"]: e for e in report["evaluations"]}
                for entry in report["history"]:
                    row = {f"train/{k}": v for k, v in entry.items() if k != "step"}
                    if entry["step"] in evals:
                        e = evals[entry["step"]]
                        for mode in ("no_block", "block_mode1", "block_mode2"):
                            for q, acc in enumerate(e[mode]["per_query_accuracy"]):
                                row[f"dev/{mode}/q{q}"] = acc
                        row.update({f"dev/expanded/{k}": v for k, v in e["block_writing"].items()})
                    run.log(row, step=entry["step"])
                sealed = V3 / "teacher-rw-sealed.json"
                if sealed.exists():
                    for key, value in json.loads(sealed.read_text())["results"].items():
                        for q, acc in enumerate(value["per_query_accuracy"]):
                            run.summary[f"sealed/{key}/q{q}"] = acc
                run.finish()
        for stem, label in (("writer-readteacher", "frozen-read-teacher"), ("writer-rwteacher", "frozen-rw-teacher"),
                            ("writer-rwteacher-cov", "frozen-rw-teacher-coverage")):
            path = V3 / f"{stem}.json"
            if not path.exists():
                continue
            report = json.loads(path.read_text())
            run = self.start(f"toy-v3-writer-{label}", "toy-dag-v3",
                             {**report["args"], "selected_lr": report["selected_lr"]}, "writer")
            if not run:
                continue
            curve = report["lr_sweep_dev_curves"][str(report["selected_lr"])]
            for entry in curve:
                run.log({f"dev/{k}": v for k, v in entry.items() if isinstance(v, (int, float)) and k != "step"},
                        step=entry["step"] + 1)
            table = wandb.Table(columns=["seed", "family", "passed", "exact_Z", "coverage", "effective_modes",
                                         "slot_entropy", "successful_draws"])
            for seed, audit in report["sealed_audits"].items():
                for family in ("sealed9000", "sealed19000"):
                    m = audit[family]["metrics"]
                    table.add_data(int(seed), family, audit[family]["passed"], m["exact_Z_mean"],
                                   m["reference_mode_coverage"], m["effective_mode_count_mean"],
                                   m["mean_slot_entropy"], m["successful_parent_draws"])
            run.log({"sealed_audit": table, **sealed_means(table)})
            run.summary["writer_stage_gate_passed"] = report["writer_stage_gate_passed"]
            run.finish()
        joint = V3 / "joint-rw.json"
        if joint.exists():
            report = json.loads(joint.read_text())
            run = self.start("toy-v3-joint-lora-writer", "toy-dag-v3", report["args"], "joint")
            if run:
                table = wandb.Table(columns=["seed", "family", "passed", "exact_Z", "coverage", "effective_modes",
                                             "slot_entropy", "query_s0_0", "query_s0_1", "query_sum"])
                for seed, seed_report in report["seeds"].items():
                    for entry in seed_report["dev_curve"]:
                        run.log({f"seed{seed}/dev/exact_Z": entry["exact_Z_mean"],
                                 f"seed{seed}/dev/coverage": entry["reference_mode_coverage"],
                                 f"seed{seed}/dev/effective_modes": entry["effective_mode_count_mean"],
                                 f"seed{seed}/train_step": entry["step"] + 1})
                    for family in ("sealed9000", "sealed19000"):
                        m = seed_report[family]["metrics"]
                        q = seed_report[family]["query_guard"]["block_mode1"]
                        table.add_data(int(seed), family, seed_report[family]["passed"], m["exact_Z_mean"],
                                       m["reference_mode_coverage"], m["effective_mode_count_mean"],
                                       m["mean_slot_entropy"], q[0], q[1], q[2])
                run.log({"sealed_audit": table, **sealed_means(table)})
                run.summary["writer_stage_gate_passed"] = report["writer_stage_gate_passed"]
                run.finish()

    def mtp(self):
        path = Path("/jfs/liuhanzuo/cot-research/gsm8k-27b/mtp-eval.json")
        if not path.exists():
            return
        report = json.loads(path.read_text())
        lossless, noverify = report["lossless"], report["noverify_k2"]
        self.frontier.append(("MTP speculative decoding (lossless)", "Qwen3.8-27B", "standard", "mtp-spec", 2, "mtp",
                              lossless["accuracy"], lossless["spec_mean_forward_steps"]))
        self.frontier.append(("MTP K=2 no-verify (no compression)", "Qwen3.8-27B", "standard", "mtp-noverify", 2, "mtp",
                              noverify["accuracy"], noverify["mean_forward_steps"]))

    def summary(self):
        if not self.frontier:
            return
        run = self.start("gsm8k-frontier-summary", "summary", {"note": "GSM8K test, all runs"}, "summary")
        if not run:
            return
        columns = ["run", "model", "format", "writer", "k", "stage", "test_accuracy", "forward_steps"]
        table = wandb.Table(columns=columns)
        for row in self.frontier:
            table.add_data(*row)
        charts = {
            "frontier_table": table,
            "accuracy_vs_forward_steps": wandb.plot.scatter(
                table, "forward_steps", "test_accuracy", title="GSM8K test accuracy vs forward steps per question"),
            "accuracy_by_run": wandb.plot.bar(table, "run", "test_accuracy", title="GSM8K test accuracy by run"),
        }
        # Accuracy vs K for each (format, writer) SFT series. Serial K=1 is the same model as independent K=1.
        series = {}
        for name, model, fmt, writer, k, stage, acc, _ in self.frontier:
            if stage == "sft":
                series.setdefault((model, fmt, writer), {})[k] = acc
        for (model, fmt, writer), points in series.items():
            if writer == "serial" and 1 not in points and 1 in series.get((model, fmt, "independent"), {}):
                points[1] = series[(model, fmt, "independent")][1]
        keys = sorted(series)
        if keys:
            charts["sft_accuracy_vs_k"] = wandb.plot.line_series(
                xs=[sorted(series[key]) for key in keys],
                ys=[[series[key][k] for k in sorted(series[key])] for key in keys],
                keys=[f"{model}/{fmt}/{writer}" for model, fmt, writer in keys],
                title="GSM8K SFT test accuracy vs K (block width)", xname="K")
        rl_rows = [row for row in self.frontier if row[5] == "rl:test_final"]
        if rl_rows:
            rl_table = wandb.Table(columns=columns)
            for row in rl_rows:
                rl_table.add_data(*row)
            charts["rl_test_accuracy"] = wandb.plot.bar(rl_table, "run", "test_accuracy",
                                                        title="GSM8K test accuracy after RL (final)")
        run.log(charts)
        run.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only", nargs="*", help="substring filters on run names")
    parser.add_argument("--parts", nargs="+", default=["baseline", "sft", "rl", "toy", "mtp", "summary"])
    args = parser.parse_args()
    backfill = Backfill(args.entity, args.overwrite, args.only)
    for part in ("baseline", "sft", "rl", "mtp", "toy", "summary"):
        if part in args.parts or part in ("baseline", "sft", "rl", "mtp") and "summary" in args.parts:
            # summary needs the frontier rows collected from baseline/sft/rl
            if part in args.parts:
                getattr(backfill, part)()
            else:
                saved_only = backfill.only
                backfill.only = ["__collect_only__"]
                getattr(backfill, part)()
                backfill.only = saved_only
    print(f"done: {backfill.url or PROJECT}")


if __name__ == "__main__":
    main()
