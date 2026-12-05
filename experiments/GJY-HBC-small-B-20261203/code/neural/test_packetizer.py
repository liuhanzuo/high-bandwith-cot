import unittest

import torch

from neural import pack_sequence, unpack_sequence


class PacketizerTest(unittest.TestCase):
    def test_roundtrip_for_partial_and_full_packets(self):
        for length in (1, 3, 4, 5, 9):
            with self.subTest(length=length):
                sequence = torch.arange(1, length + 1)
                packed = pack_sequence(sequence, slots=4, pad_id=0)
                self.assertEqual(packed.tokens.shape[1], 4)
                torch.testing.assert_close(unpack_sequence(packed), sequence)

    def test_partial_final_packet_is_padded(self):
        packed = pack_sequence(torch.tensor([1, 2, 3, 4, 5]), slots=4, pad_id=0)
        self.assertEqual(packed.tokens.tolist(), [[1, 2, 3, 4], [5, 0, 0, 0]])
        self.assertEqual(packed.lengths.tolist(), [4, 1])

    def test_invalid_lengths_are_rejected(self):
        packed = pack_sequence(torch.tensor([1, 2, 3, 4, 5]), slots=4, pad_id=0)
        invalid = type(packed)(packed.tokens, torch.tensor([2, 3]), 4, 0)
        with self.assertRaises(ValueError):
            unpack_sequence(invalid)

    def test_empty_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            pack_sequence(torch.tensor([]), slots=4, pad_id=0)


if __name__ == "__main__":
    unittest.main()
