import unittest

import torch
from torch import nn

from minivoice.int8 import Packed, pack, quantize


class Int8Tests(unittest.TestCase):
    def test_zero_and_different_channel_ranges(self):
        w = torch.tensor([[0., 0., 0.], [-20., 2., 13.], [.002, .008, -.003]])
        values, scale = quantize(w)
        self.assertEqual(values.dtype, torch.int8)
        self.assertEqual(values[:, 1].tolist(), [0, 13, 127])
        self.assertTrue((scale > 0).all())
        self.assertTrue(((w - values * scale).abs() <= scale * .5001).all())
        self.assertTrue((values[0] == 0).all())

    def test_nonfinite_weights_rejected(self):
        with self.assertRaises(ValueError):
            quantize(torch.tensor([[float("inf")]]))

    def test_float_kernel_matches_explicit_weight_reconstruction(self):
        for layer, x in [(nn.Linear(3, 2), torch.randn(1, 5, 3)),
                         (nn.Conv1d(3, 6, 3, dilation=2, padding=2), torch.randn(2, 3, 11)),
                         (nn.Embedding(9, 4, padding_idx=0), torch.tensor([[1, 4, 0]]))]:
            packed = Packed(layer)
            with torch.no_grad():
                layer.weight.copy_(packed.values * packed.scale)
            torch.testing.assert_close(packed(x), layer(x))

    def test_compact_reload_retains_int8_storage(self):
        def make():
            return pack(nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)))

        first = make()
        with torch.device("meta"):
            second = make()
        second.load_state_dict(first.state_dict(), assign=True)
        x = torch.randn(2, 32)
        self.assertTrue(torch.equal(first(x), second(x)))
        self.assertEqual(second[0].values.dtype, torch.int8)
        self.assertEqual(list(second.parameters()), [])
