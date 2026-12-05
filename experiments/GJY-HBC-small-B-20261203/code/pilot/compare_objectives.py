import argparse

from dag_tasks import block_verifier, generate_dag_task
from optimization import compare_objectives


def two_mode_success(block):
    return int(block in {(0, 0), (1, 1)})


def run_comparison(steps=100, learning_rate=0.2, history=False):
    task = generate_dag_task(width=2, depth=1, modulus=5, seed=42)
    return {
        "two_mode": compare_objectives(
            [[0.1, -0.2], [0.3, 0.7]],
            two_mode_success,
            steps,
            learning_rate,
            history,
        ),
        "dag_shared_offset": compare_objectives(
            [[0.0, 0.1, -0.1, 0.2, -0.2]] * 3,
            block_verifier(task, 0),
            steps,
            learning_rate,
            history,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    results = run_comparison(args.steps, args.learning_rate, args.history)
    for task_name, runs in results.items():
        print(task_name)
        print("objective     z        cross    survival kappa    entropy  max_prob")
        for objective, run in runs.items():
            final = run["final"]
            print(
                f"{objective:<12} "
                f"{final['z']:.6f} {final['cross']:.6f} "
                f"{final['survival']:.6f} {final['kappa']:.6f} "
                f"{final['mean_slot_entropy']:.6f} {final['max_slot_probability']:.6f}"
            )


if __name__ == "__main__":
    main()
