import unittest

import torch
from torch.nn import functional as F

from compare_heads import Heads, factored_loss, joint_logp


class MovementHeadsTest(unittest.TestCase):
    def test_categorical_equivalence_in_value_and_gradient(self):
        logits = torch.tensor([[2., -1., 3.], [3., 1., -4.], [-3., 2., 0.]], requires_grad=True)
        movement = torch.logsumexp(logits[:, [0, 2]], 1) - logits[:, 1]
        scores = torch.stack([movement, logits[:, 0] - logits[:, 2]], 1)
        y = torch.arange(3)
        torch.testing.assert_close(joint_logp(scores), logits.log_softmax(1))
        loss = factored_loss(scores, y, 1)
        ce = F.cross_entropy(logits, y)
        torch.testing.assert_close(loss, ce)
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(ce, logits)[0])

    def test_stationary_mask_and_direction_weight(self):
        raw = torch.zeros(4, 2, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 1])
        base = torch.autograd.grad(factored_loss(raw, labels, 1), raw)[0]
        for weight in (2, 4):
            grad = torch.autograd.grad(factored_loss(raw, labels, weight), raw)[0]
            torch.testing.assert_close(grad[:, 0], base[:, 0])
            torch.testing.assert_close(grad[:, 1], weight * base[:, 1])
            self.assertTrue((grad[labels == 1, 1] == 0).all())
        stationary = torch.ones(4, dtype=torch.long)
        self.assertTrue(factored_loss(raw, stationary, 4).isfinite())

    def test_model_output_shapes(self):
        for mode, width in [('ce', 3), ('shared', 2), ('separate', 2)]:
            self.assertEqual(Heads(mode)(torch.zeros(2, 5, 54)).shape, (2, width))
