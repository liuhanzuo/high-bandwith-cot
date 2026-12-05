from dataclasses import dataclass

import torch

from pilot.dag_tasks import DagTask, expected_layer


@dataclass(frozen=True)
class DagTokenCodec:
    variables: dict[str, int]
    modulus: int
    value_base: int
    vocab_size: int
    token_offset: int = 0

    PAD = 0
    INPUT = 1
    ASSIGN = 2
    ADD = 3
    SUB = 4
    MUL = 5
    SEP = 6
    ANSWER = 7
    LAYER = 8
    SPECIAL_COUNT = 9

    @classmethod
    def from_task(cls, task: DagTask, vocab_size: int, token_offset: int = 0):
        if token_offset < 0:
            raise ValueError("token offset must be nonnegative")
        names = [name for name, _ in task.inputs]
        names.extend(operation.target for layer in task.layers for operation in layer)
        variables = {
            name: token_offset + cls.SPECIAL_COUNT + index
            for index, name in enumerate(names)
        }
        value_base = token_offset + cls.SPECIAL_COUNT + len(variables)
        if value_base + task.modulus > vocab_size:
            raise ValueError("vocabulary is too small for the DAG codec")
        return cls(variables, task.modulus, value_base, vocab_size, token_offset)

    @property
    def pad_id(self) -> int:
        return self.special_token(self.PAD)

    def special_token(self, token: int) -> int:
        return self.token_offset + token

    def variable_token(self, name: str) -> int:
        return self.variables[name]

    def value_token(self, value: int) -> int:
        if not 0 <= value < self.modulus:
            raise ValueError("value is outside the codec modulus")
        return self.value_base + value

    def decode_value(self, token: int) -> int:
        value = token - self.value_base
        if not 0 <= value < self.modulus:
            raise ValueError("token is not a codec value")
        return value

    def encode_prompt(self, task: DagTask, include_answers: bool = True) -> torch.Tensor:
        if task.modulus != self.modulus:
            raise ValueError("task modulus does not match the codec")
        tokens = []
        for name, value in task.inputs:
            tokens.extend([
                self.special_token(self.INPUT),
                self.variable_token(name),
                self.value_token(value),
                self.special_token(self.SEP),
            ])
        operators = {
            "+": self.special_token(self.ADD),
            "-": self.special_token(self.SUB),
            "*": self.special_token(self.MUL),
        }
        for layer in task.layers:
            tokens.append(self.special_token(self.LAYER))
            for operation in layer:
                tokens.extend([
                    self.variable_token(operation.target),
                    self.special_token(self.ASSIGN),
                    self.variable_token(operation.left),
                    operators[operation.operator],
                    self.variable_token(operation.right),
                    self.special_token(self.SEP),
                ])
        if include_answers:
            for operation, coefficient in zip(task.layers[-1], task.coefficients):
                tokens.extend([
                    self.special_token(self.ANSWER),
                    self.variable_token(operation.target),
                    self.value_token(coefficient),
                    self.special_token(self.SEP),
                ])
        return torch.tensor(tokens, dtype=torch.long)

    def encode_delayed_query(self, task: DagTask, layer_index: int, query_index: int) -> torch.Tensor:
        operations = task.layers[layer_index]
        tokens = [self.special_token(self.ANSWER)]
        if query_index < len(operations):
            tokens.append(self.variable_token(operations[query_index].target))
        elif query_index == len(operations):
            tokens.extend([
                self.variable_token(operations[0].target),
                self.special_token(self.ADD),
                self.variable_token(operations[1].target),
            ])
        else:
            raise ValueError("unknown delayed query")
        tokens.append(self.special_token(self.SEP))
        return torch.tensor(tokens, dtype=torch.long)

    def delayed_query_answer(self, task: DagTask, layer_index: int, query_index: int) -> int:
        expected = expected_layer(task, layer_index)
        operations = task.layers[layer_index]
        if query_index < len(operations):
            return expected[operations[query_index].target]
        if query_index == len(operations):
            return sum(expected[operation.target] for operation in operations[:2]) % task.modulus
        raise ValueError("unknown delayed query")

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

    def decode_value_block(self, tokens, width: int) -> tuple[int, ...]:
        values = tuple(self.decode_value(int(token)) for token in tokens)
        if len(values) != width + 1:
            raise ValueError("value block has the wrong width")
        return values
