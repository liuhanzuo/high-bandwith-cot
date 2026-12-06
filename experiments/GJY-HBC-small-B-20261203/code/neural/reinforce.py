import torch


def score_function_loss(log_prob, reward, baseline=0.0):
    advantage = (reward - baseline).detach()
    return -(log_prob * advantage).mean()


def cross_reinforce_loss(
    a_block_log_prob,
    b_block_log_prob,
    a_suffix_log_prob,
    b_suffix_log_prob,
    c_suffix_log_prob,
    u_a,
    u_b,
    u_c,
    baseline=0.0,
):
    log_prob = (
        a_block_log_prob
        + b_block_log_prob
        + a_suffix_log_prob
        + b_suffix_log_prob
        + c_suffix_log_prob
    )
    return score_function_loss(log_prob, u_a * u_b * u_c, baseline=baseline)


def independent_reinforce_loss(
    a_block_log_prob,
    b_block_log_prob,
    d_block_log_prob,
    a_suffix_log_prob,
    b_suffix_log_prob,
    d_suffix_log_prob,
    u_a,
    u_b,
    u_d,
    baseline=0.0,
):
    log_prob = (
        a_block_log_prob
        + b_block_log_prob
        + d_block_log_prob
        + a_suffix_log_prob
        + b_suffix_log_prob
        + d_suffix_log_prob
    )
    return score_function_loss(log_prob, u_a * u_b * u_d, baseline=baseline)
