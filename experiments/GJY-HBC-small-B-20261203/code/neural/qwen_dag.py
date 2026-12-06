from dataclasses import dataclass

from pilot.dag_tasks import DagTask

from .dag_codec import DagTokenCodec


@dataclass(frozen=True)
class DagVocabularyResize:
    codec: DagTokenCodec
    original_vocab_size: int
    new_vocab_size: int


def resize_qwen_for_dag(model, task: DagTask) -> DagVocabularyResize:
    original_vocab_size = model.get_input_embeddings().num_embeddings
    variable_count = len(task.inputs) + sum(len(layer) for layer in task.layers)
    added_tokens = DagTokenCodec.SPECIAL_COUNT + variable_count + task.modulus
    new_vocab_size = original_vocab_size + added_tokens
    codec = DagTokenCodec.from_task(
        task,
        vocab_size=new_vocab_size,
        token_offset=original_vocab_size,
    )
    model.resize_token_embeddings(new_vocab_size, mean_resizing=False)
    return DagVocabularyResize(codec, original_vocab_size, new_vocab_size)
