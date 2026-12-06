import random
from dataclasses import dataclass

OFFSET_TARGET = "__offset__"
OPERATORS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
}


@dataclass(frozen=True)
class Operation:
    target: str
    left: str
    operator: str
    right: str


@dataclass(frozen=True)
class Assignment:
    target: str
    value: int


@dataclass(frozen=True)
class DagTask:
    inputs: tuple[tuple[str, int], ...]
    layers: tuple[tuple[Operation, ...], ...]
    coefficients: tuple[int, ...]
    modulus: int

    @property
    def width(self) -> int:
        return len(self.inputs)

    @property
    def depth(self) -> int:
        return len(self.layers)


def generate_dag_task(width: int, depth: int, modulus: int, seed: int) -> DagTask:
    if width < 1 or depth < 1:
        raise ValueError("width and depth must be positive")
    if modulus < 3:
        raise ValueError("modulus must be at least three")
    rng = random.Random(seed)
    input_names = tuple(f"x{i}" for i in range(width))
    inputs = tuple((name, rng.randrange(modulus)) for name in input_names)
    layers = []
    previous = input_names
    for layer_index in range(depth):
        layer = []
        for slot in range(width):
            layer.append(
                Operation(
                    target=f"s{layer_index}_{slot}",
                    left=previous[slot],
                    operator=rng.choice(tuple(OPERATORS)),
                    right=rng.choice(previous),
                )
            )
        layers.append(tuple(layer))
        previous = tuple(operation.target for operation in layer)
    coefficients = tuple(rng.randrange(1, modulus) for _ in range(width))
    return DagTask(inputs, tuple(layers), coefficients, modulus)


def evaluate(task: DagTask) -> dict[str, int]:
    values = dict(task.inputs)
    for layer in task.layers:
        for operation in layer:
            if operation.target in values:
                raise ValueError("duplicate assignment target")
            if operation.left not in values or operation.right not in values:
                raise ValueError("operation references an unavailable value")
            function = OPERATORS[operation.operator]
            values[operation.target] = function(values[operation.left], values[operation.right]) % task.modulus
    return values


def expected_answer(task: DagTask) -> int:
    values = evaluate(task)
    targets = [operation.target for operation in task.layers[-1]]
    return sum(
        coefficient * values[target]
        for coefficient, target in zip(task.coefficients, targets)
    ) % task.modulus


def expected_layer(task: DagTask, layer_index: int) -> dict[str, int]:
    values = evaluate(task)
    return {
        operation.target: values[operation.target]
        for operation in task.layers[layer_index]
    }


def verify_layer(task: DagTask, layer_index: int, assignments: tuple[Assignment, ...]) -> bool:
    expected = expected_layer(task, layer_index)
    supplied = {}
    for assignment in assignments:
        if assignment.target in supplied:
            return False
        supplied[assignment.target] = assignment.value
    if set(supplied) == set(expected):
        return supplied == expected
    if OFFSET_TARGET not in supplied or set(supplied) != {OFFSET_TARGET, *expected}:
        return False
    offset = supplied[OFFSET_TARGET]
    if not 0 <= offset < task.modulus:
        return False
    return all(
        supplied[target] == (value + offset) % task.modulus
        for target, value in expected.items()
    )


def encode_layer(task: DagTask, layer_index: int, offset: int) -> tuple[Assignment, ...]:
    if not 0 <= offset < task.modulus:
        raise ValueError("offset must be in the task modulus")
    expected = expected_layer(task, layer_index)
    return (Assignment(OFFSET_TARGET, offset),) + tuple(
        Assignment(target, (value + offset) % task.modulus)
        for target, value in expected.items()
    )


def reference_layers(task: DagTask, encoded: bool = False) -> tuple[tuple[Assignment, ...], ...]:
    if encoded:
        return tuple(encode_layer(task, index, 0) for index in range(task.depth))
    return tuple(
        tuple(Assignment(target, value) for target, value in expected_layer(task, index).items())
        for index in range(task.depth)
    )


def rename_task(task: DagTask, names: dict[str, str]) -> DagTask:
    original_names = {name for name, _ in task.inputs}
    original_names.update(
        operation.target for layer in task.layers for operation in layer
    )
    if set(names) != original_names or len(set(names.values())) != len(names):
        raise ValueError("names must be a bijective renaming of every variable")
    if OFFSET_TARGET in names.values():
        raise ValueError("reserved assignment target")
    return DagTask(
        inputs=tuple((names[name], value) for name, value in task.inputs),
        layers=tuple(
            tuple(
                Operation(
                    names[operation.target],
                    names[operation.left],
                    operation.operator,
                    names[operation.right],
                )
                for operation in layer
            )
            for layer in task.layers
        ),
        coefficients=task.coefficients,
        modulus=task.modulus,
    )


def render_prompt(task: DagTask) -> str:
    inputs = ", ".join(f"{name}={value}" for name, value in task.inputs)
    rules = []
    for layer in task.layers:
        rules.extend(
            f"{operation.target}={operation.left}{operation.operator}{operation.right}"
            for operation in layer
        )
    final_targets = [operation.target for operation in task.layers[-1]]
    final = " + ".join(
        f"{coefficient}*{target}"
        for coefficient, target in zip(task.coefficients, final_targets)
    )
    return (
        f"All arithmetic is modulo {task.modulus}.\n"
        f"Inputs: {inputs}.\n"
        f"Operations: {'; '.join(rules)}.\n"
        f"Return the value of {final} modulo {task.modulus}."
    )


def block_verifier(task: DagTask, layer_index: int):
    targets = [OFFSET_TARGET] + [operation.target for operation in task.layers[layer_index]]

    def verify(block: tuple[int, ...]) -> int:
        if len(block) != len(targets):
            return 0
        return int(verify_layer(task, layer_index, tuple(
            Assignment(target, value) for target, value in zip(targets, block)
        )))

    return verify
