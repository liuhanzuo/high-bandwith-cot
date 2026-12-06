import unittest

import torch

from neural import cross_reinforce_loss, independent_reinforce_loss, score_function_loss


class ReinforceLossTest(unittest.TestCase):
    def test_score_function_detaches_reward(self):
        log_prob = torch.tensor([1.0, 2.0], requires_grad=True)
        reward = torch.tensor([2.0, 3.0], requires_grad=True)
        loss = score_function_loss(log_prob, reward)
        loss.backward()
        self.assertIsNone(reward.grad)
        torch.testing.assert_close(log_prob.grad, torch.tensor([-2.0, -3.0]) / 2)

    def test_cross_loss_uses_parents_and_three_suffixes(self):
        values = [torch.tensor(1.0, requires_grad=True) for _ in range(5)]
        rewards = [torch.tensor(1.0) for _ in range(3)]
        loss = cross_reinforce_loss(*values, *rewards)
        loss.backward()
        for value in values:
            self.assertEqual(value.grad.item(), -1.0)

    def test_failed_parent_produces_zero_cross_gradient(self):
        values = [torch.tensor(1.0, requires_grad=True) for _ in range(5)]
        loss = cross_reinforce_loss(
            *values,
            torch.tensor(0.0),
            torch.tensor(1.0),
            torch.tensor(1.0),
        )
        loss.backward()
        for value in values:
            self.assertEqual(value.grad.item(), 0.0)

    def test_independent_loss_uses_three_independent_blocks(self):
        values = [torch.tensor(1.0, requires_grad=True) for _ in range(6)]
        loss = independent_reinforce_loss(
            *values,
            torch.tensor(1.0),
            torch.tensor(1.0),
            torch.tensor(1.0),
        )
        loss.backward()
        for value in values:
            self.assertEqual(value.grad.item(), -1.0)

    def test_baseline_subtracts_detached_value(self):
        log_prob = torch.tensor([1.0], requires_grad=True)
        loss = score_function_loss(log_prob, torch.tensor([3.0]), baseline=torch.tensor([1.0]))
        loss.backward()
        self.assertEqual(log_prob.grad.item(), -2.0)


if __name__ == "__main__":
    unittest.main()
