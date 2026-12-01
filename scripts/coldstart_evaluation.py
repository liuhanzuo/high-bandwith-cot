import torch

from neural import (
    consistent_legal_block_log_probs,
    functional_response_distillation_loss,
    legal_block_statistics,
    reader_distillation_loss,
    sample_consistent_blocks,
    two_mode_slot_cross_entropy,
    value_logits,
)
from scripts.qwen8b_full_sft import packet_forward


def evaluate_coldstart(
    model,
    writer,
    reader,
    codec,
    batch,
    draws: int = 64,
    readback_draws: int = 4,
    generator: torch.Generator | None = None,
) -> dict:
    device = batch.prompts.device
    query_count = batch.query_count
    batch_size = len(batch.tasks)
    prompts = batch.repeat_for_queries(batch.prompts)
    packets = batch.repeat_for_queries(batch.first_packets)
    with torch.no_grad(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        student = packet_forward(
            model,
            reader,
            prompts,
            packets,
            macro=True,
            queries=batch.queries,
            query_padding_id=codec.pad_id,
        )
        teacher = packet_forward(
            model,
            reader,
            prompts,
            packets,
            macro=False,
            queries=batch.queries,
            query_padding_id=codec.pad_id,
        )
        repeated_writer_logits = writer(student[:, batch.prompts.shape[1] - 1])
        student_response_logits = model.get_output_embeddings()(student[:, -1])
        teacher_response_logits = model.get_output_embeddings()(teacher[:, -1])
    writer_logits = repeated_writer_logits[::query_count]
    read_loss = reader_distillation_loss(
        student[:, batch.prompts.shape[1]].float(),
        teacher[:, batch.prompts.shape[1] + packets.shape[1] - 1].float(),
    )
    response = functional_response_distillation_loss(
        student_response_logits,
        teacher_response_logits,
        batch.answers,
        codec.value_base,
        codec.modulus,
    )
    write_loss = two_mode_slot_cross_entropy(
        repeated_writer_logits.float(),
        batch.repeat_for_queries(batch.first_packets),
        batch.repeat_for_queries(batch.second_packets),
        codec.value_base,
        codec.modulus,
    )
    legal_log_probabilities = consistent_legal_block_log_probs(
        writer_logits,
        batch.expected_states,
        codec.value_base,
        codec.modulus,
    )
    legal = legal_block_statistics(legal_log_probabilities)
    sampled = sample_consistent_blocks(
        writer_logits,
        batch.expected_states,
        codec.value_base,
        codec.modulus,
        draws=draws,
        generator=generator,
    )
    response_values = value_logits(student_response_logits, codec.value_base, codec.modulus)
    response_predictions = response_values.argmax(dim=-1) + codec.value_base
    teacher_forced_correct = (response_predictions == batch.answers).view(batch_size, query_count)

    actual_draws = min(readback_draws, draws)
    draw_tokens = sampled["tokens"][:actual_draws].permute(1, 0, 2)
    draw_success = sampled["success"][:actual_draws].permute(1, 0)
    sampled_prompts = batch.prompts.unsqueeze(1).expand(-1, actual_draws, -1).reshape(-1, batch.prompts.shape[1])
    sampled_packets = draw_tokens.reshape(-1, draw_tokens.shape[-1])
    sampled_queries = batch.queries.view(batch_size, query_count, -1).unsqueeze(1)
    sampled_queries = sampled_queries.expand(-1, actual_draws, -1, -1).reshape(-1, batch.queries.shape[-1])
    sampled_answers = batch.answers.view(batch_size, query_count).unsqueeze(1)
    sampled_answers = sampled_answers.expand(-1, actual_draws, -1).reshape(-1)
    with torch.no_grad(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        sampled_student = packet_forward(
            model,
            reader,
            sampled_prompts.repeat_interleave(query_count, dim=0),
            sampled_packets.repeat_interleave(query_count, dim=0),
            macro=True,
            queries=sampled_queries,
            query_padding_id=codec.pad_id,
        )
        sampled_logits = model.get_output_embeddings()(sampled_student[:, -1])
    sampled_predictions = value_logits(
        sampled_logits,
        codec.value_base,
        codec.modulus,
    ).argmax(dim=-1) + codec.value_base
    sampled_correct = (sampled_predictions == sampled_answers).view(
        batch_size,
        actual_draws,
        query_count,
    )
    sampled_joint = draw_success.unsqueeze(-1) & sampled_correct
    per_query_sampled = sampled_joint.float().mean(dim=(0, 1))
    if draw_success.any():
        conditional_accuracy = sampled_correct[draw_success].float().mean(dim=0)
    else:
        conditional_accuracy = torch.zeros(query_count, device=device)
    first_offsets = batch.first_packets[:, :1] - codec.value_base
    second_offsets = batch.second_packets[:, :1] - codec.value_base
    reference_offsets = torch.cat([first_offsets, second_offsets], dim=1)
    reference_probabilities = torch.gather(
        legal["conditional_mode_probabilities"],
        dim=1,
        index=reference_offsets,
    )
    selected_values = value_logits(writer_logits.float(), codec.value_base, codec.modulus)
    distribution = torch.softmax(selected_values, dim=-1)
    entropy = -(distribution * torch.log(distribution.clamp(min=1e-8))).sum(dim=-1)
    greedy_values = selected_values.argmax(dim=-1)
    greedy_tokens = greedy_values + codec.value_base
    return {
        "read_loss": read_loss.item(),
        "write_loss": write_loss.item(),
        "answer_cross_entropy": response.answer_cross_entropy.item(),
        "teacher_kl": response.teacher_kl.item(),
        "exact_Z_mean": legal["success_probability"].mean().item(),
        "exact_Z_min": legal["success_probability"].min().item(),
        "sampled_Z_mean": sampled["success_probability"].mean().item(),
        "sampled_Z_min": sampled["success_probability"].min().item(),
        "successful_draw_fraction": sampled["success"].float().mean().item(),
        "successful_parent_draws": int(sampled["success"].sum().item()),
        "per_query_sampled_success": per_query_sampled.tolist(),
        "min_query_sampled_success": per_query_sampled.min().item(),
        "per_query_conditional_answer_accuracy": conditional_accuracy.tolist(),
        "per_query_teacher_forced_answer_accuracy": teacher_forced_correct.float().mean(dim=0).tolist(),
        "reference_mode_coverage": (reference_probabilities >= 0.15).all(dim=-1).float().mean().item(),
        "reference_mode_probabilities_mean": reference_probabilities.mean(dim=0).tolist(),
        "effective_mode_count_mean": legal["effective_mode_count"].mean().item(),
        "effective_mode_count_min": legal["effective_mode_count"].min().item(),
        "zero_block_rate": (greedy_values == 0).all(dim=-1).float().mean().item(),
        "mean_slot_entropy": entropy.mean().item(),
        "first_reference_greedy_block_accuracy": (
            greedy_tokens == batch.first_packets
        ).all(dim=-1).float().mean().item(),
        "draws": draws,
        "readback_draws": actual_draws,
    }
