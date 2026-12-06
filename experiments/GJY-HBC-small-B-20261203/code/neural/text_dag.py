"""Native-text DAG encoding for Qwen (cold-start v3).

The v2 codec appended 20 randomly initialised tokens and wrote every prompt token with them,
so the pretrained backbone read noise vectors. This codec writes the same DAG with ordinary
Qwen text tokens and uses the existing digit tokens ``0``..``4`` as block values, so the
backbone's arithmetic knowledge is available and no vocabulary resize is needed.

It exposes the interface used by ``build_coldstart_batch`` and the v2 objectives:
``value_base``/``modulus`` (contiguous digit ids), ``pad_id``, ``value_token``,
``encode_prompt``, ``encode_delayed_query``, ``delayed_query_answer`` and
``encode_value_block``.

Data splits are made by layer-0 configuration rather than by seed range, because layer-0
answers depend only on ``(x0, x1, op_0, right_0, op_1, right_1)`` (900 configurations for
width 2 and modulus 5). Seed-range splits share almost every configuration.
"""
import hashlib

import torch

from pilot.dag_tasks import DagTask, expected_layer, generate_dag_task

SPLIT_SALT = "hbcot-text-v3"
SPLIT_BUCKETS = {"train": range(0, 7), "dev": range(7, 8), "sealed": range(8, 10)}


def layer0_config(task: DagTask) -> tuple:
    return (
        tuple(value for _, value in task.inputs),
        tuple((operation.operator, operation.right) for operation in task.layers[0]),
    )


def config_split(task: DagTask) -> str:
    digest = hashlib.sha256((SPLIT_SALT + repr(layer0_config(task))).encode()).digest()
    bucket = digest[0] % 10
    for name, buckets in SPLIT_BUCKETS.items():
        if bucket in buckets:
            return name
    raise AssertionError("unreachable split bucket")


def make_split_tasks(split: str, base_seed: int, count: int, width: int = 2, depth: int = 2, modulus: int = 5):
    if split not in SPLIT_BUCKETS:
        raise ValueError(f"unknown split {split}")
    tasks = []
    seed = base_seed
    while len(tasks) < count:
        task = generate_dag_task(width=width, depth=depth, modulus=modulus, seed=seed)
        if config_split(task) == split:
            tasks.append(task)
        seed += 1
    return tasks


class TextDagCodec:
    BLOCK_HEADER = "\nBlock(k,s0_0+k,s0_1+k):"

    def __init__(self, tokenizer, modulus: int = 5):
        digits = [tokenizer.convert_tokens_to_ids(str(value)) for value in range(modulus)]
        if digits != list(range(digits[0], digits[0] + modulus)):
            raise ValueError("digit tokens are not contiguous in this tokenizer")
        self.tokenizer = tokenizer
        self.modulus = modulus
        self.value_base = digits[0]
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.value_base <= self.pad_id < self.value_base + modulus:
            raise ValueError("padding token collides with a value token")

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def task_text(self, task: DagTask) -> str:
        if task.modulus != self.modulus:
            raise ValueError("task modulus does not match the codec")
        lines = [f"All arithmetic is mod {self.modulus}."]
        lines.append(", ".join(f"{name}={value}" for name, value in task.inputs) + ".")
        for layer in task.layers:
            lines.append(", ".join(
                f"{operation.target}={operation.left}{operation.operator}{operation.right}"
                for operation in layer
            ) + ".")
        return "\n".join(lines)

    def encode_prompt(self, task: DagTask, include_answers: bool = False, include_block_header: bool = True) -> torch.Tensor:
        if include_answers:
            raise ValueError("the text codec never places answers in the prompt")
        text = self.task_text(task)
        if include_block_header:
            text += self.BLOCK_HEADER
        return torch.tensor(self._ids(text), dtype=torch.long)

    def query_text(self, task: DagTask, layer_index: int, query_index: int) -> str:
        operations = task.layers[layer_index]
        if query_index < len(operations):
            return f"\n{operations[query_index].target}="
        if query_index == len(operations):
            return f"\n{operations[0].target}+{operations[1].target}="
        raise ValueError("unknown delayed query")

    def encode_delayed_query(self, task: DagTask, layer_index: int, query_index: int) -> torch.Tensor:
        return torch.tensor(self._ids(self.query_text(task, layer_index, query_index)), dtype=torch.long)

    def delayed_query_answer(self, task: DagTask, layer_index: int, query_index: int) -> int:
        expected = expected_layer(task, layer_index)
        operations = task.layers[layer_index]
        if query_index < len(operations):
            return expected[operations[query_index].target]
        if query_index == len(operations):
            return sum(expected[operation.target] for operation in operations[:2]) % task.modulus
        raise ValueError("unknown delayed query")

    def value_token(self, value: int) -> int:
        if not 0 <= value < self.modulus:
            raise ValueError("value is outside the codec modulus")
        return self.value_base + value

    def decode_value(self, token: int) -> int:
        value = int(token) - self.value_base
        if not 0 <= value < self.modulus:
            raise ValueError("token is not a codec value")
        return value

    def encode_value_block(self, task: DagTask, layer_index: int, offset: int = 0) -> torch.Tensor:
        if not 0 <= offset < self.modulus:
            raise ValueError("offset is outside the codec modulus")
        expected = expected_layer(task, layer_index)
        values = [offset]
        values.extend(
            (expected[operation.target] + offset) % self.modulus
            for operation in task.layers[layer_index]
        )
        return torch.tensor([self.value_token(value) for value in values], dtype=torch.long)
