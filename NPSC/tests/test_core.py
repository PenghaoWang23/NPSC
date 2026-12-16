import unittest
import hashlib
import numpy as np

from channel import ids_channel
from codec import encode_bits, decode_posterior, read_features, watermark_for_length
from config import LDPCConfig, WatermarkConfig, WATERMARK_SCHEME
from ldpc import make_systematic_ldpc
from settings import load_settings
from watermark_code import BASE_TO_IDX, BASE_TO_BITS, base_probs_to_data_llr


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.ldpc = LDPCConfig()
        self.wm = WatermarkConfig()
        self.bits = np.random.default_rng(23).integers(0, 2, 48, dtype=np.uint8)

    def test_default_configuration(self):
        cfg = load_settings()
        self.assertEqual(cfg["wm_cfg"].scheme, WATERMARK_SCHEME)
        self.assertEqual(cfg["ldpc_cfg"].n_code, 96)

    def test_shared_watermark_ignores_header(self):
        a = encode_bits(self.bits, 1, self.ldpc, self.wm)
        b = encode_bits(self.bits, 999, self.ldpc, self.wm)
        np.testing.assert_array_equal([BASE_TO_BITS[x][0] for x in a["dna"]],
                                      [BASE_TO_BITS[x][0] for x in b["dna"]])

    def test_watermark_hash_id_is_zero(self):
        expected = []
        for i in range(96):
            salt = (0x9E3779B1 ^ i) if i < 16 else 0
            text = f"{self.wm.global_seed}|0|{i % 128}|{salt}"
            expected.append(hashlib.blake2b(text.encode(), digest_size=8).digest()[0] & 1)
        np.testing.assert_array_equal(watermark_for_length(96, self.wm), expected)

    def test_systematic_encoding(self):
        encoded = encode_bits(self.bits, 13, self.ldpc, self.wm)
        code = make_systematic_ldpc(64, 32, seed=7)
        word = np.array(encoded["codeword_bits"])
        self.assertEqual(len(encoded["dna"]), 96)
        np.testing.assert_array_equal(word[16:64], self.bits)
        self.assertFalse(np.any((code.H @ word) % 2))

    def test_noiseless_demapping_and_ldpc(self):
        block = encode_bits(self.bits, 9, self.ldpc, self.wm)
        probs = np.eye(4)[[BASE_TO_IDX[b] for b in block["dna"]]]
        result = decode_posterior(probs, self.ldpc, self.wm)
        self.assertTrue(result["parity_check_satisfied"])
        self.assertEqual(result["user_bits"], self.bits.tolist())
        self.assertEqual(result["codeword_bits"], block["codeword_bits"])

    def test_feature_padding_and_truncation(self):
        features, mask = read_features(["ACGT", "T" * 12], 8)
        self.assertEqual(features.shape, (2, 8, 5))
        self.assertEqual(mask.sum(), 12)
        self.assertFalse(features[0, 4:].any())

    def test_invalid_reads_rejected(self):
        for reads in [[], [""], ["AN"]]:
            with self.assertRaises(ValueError):
                read_features(reads, 160)

    def test_invalid_user_bits_rejected(self):
        with self.assertRaises(ValueError):
            encode_bits([2] * 48, 0, self.ldpc, self.wm)

    def test_noiseless_channel(self):
        trace = ids_channel("ACGT", 0, 0, 0, np.random.default_rng(123))
        self.assertEqual(trace.noisy_seq, "ACGT")
        np.testing.assert_array_equal(trace.align_pos, np.arange(4))

    def test_channel_deterministic_for_seed(self):
        a = ids_channel("ACGT" * 24, .01, .01, .01, np.random.default_rng(123))
        b = ids_channel("ACGT" * 24, .01, .01, .01, np.random.default_rng(123))
        self.assertEqual(a.noisy_seq, b.noisy_seq)

    def test_llr_sign(self):
        llr = base_probs_to_data_llr(np.eye(4))
        np.testing.assert_array_equal(llr > 0, [True, False, True, False])


class NeuralTests(unittest.TestCase):
    def test_model_forward(self):
        import torch
        from model import WatermarkConformer
        torch.set_num_threads(1)
        torch.manual_seed(1)
        model = WatermarkConformer(5, 12, d_model=16, num_layers=1,
                                   num_heads=4, ff_mult=2, conv_kernel=3, max_read_len=20)
        features, mask = read_features(["ACGT" * 4, "TGCA" * 4], 20)
        out = model(torch.from_numpy(features)[None], torch.from_numpy(mask)[None])
        self.assertEqual(tuple(out["base_logits_per_copy"].shape), (1, 2, 12, 4))
        self.assertTrue(torch.isfinite(out["base_logits_per_copy"]).all())

    def test_bundled_checkpoint(self):
        import torch
        from checkpoint_utils import load_checkpoint, DEFAULT_CHECKPOINT
        _, model, ldpc, wm, _, _, _ = load_checkpoint(DEFAULT_CHECKPOINT, torch.device("cpu"))
        self.assertFalse(model.training)
        self.assertEqual(ldpc.n_code, 96)
        self.assertEqual(wm.feedback_strength, 4096)

    def test_dataset_features_match_inference(self):
        from config import ChannelConfig
        from dataset import DNAWatermarkDataset
        cfg = load_settings()
        ds = DNAWatermarkDataset(1, cfg["ldpc_cfg"], cfg["wm_cfg"], ChannelConfig(), 160, 2)
        sample = ds._build_item(0)
        feat, mask = read_features(sample.noisy_seq_list, 160)
        np.testing.assert_array_equal(feat, sample.input_feat)
        np.testing.assert_array_equal(mask, sample.input_mask)


if __name__ == "__main__":
    unittest.main()
