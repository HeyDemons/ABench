"""Sampler correctness includes preserving categorical marginals when selecting positions."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reference_sampler', ROOT / 'cases/U-DLM-005/example_submission/sampler.py')
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)


@unittest.skipIf(torch is None, 'requires PyTorch')
class ReferenceSamplerTest(unittest.TestCase):
    def generator(self, seed, batch):
        return SimpleNamespace(torch=torch.Generator().manual_seed(seed), batch=batch, device='cpu')

    def denoiser(self, probabilities):
        logp = torch.tensor(probabilities).log()
        self.calls = 0
        def denoise(x):
            self.calls += 1
            return logp.expand(*x.shape, -1)
        return denoise

    def test_reveal_order_does_not_bias_categorical_draws(self):
        # Keeping the most probable draws produces near-all token 0 here, even
        # though every individual multinomial call uses temperature one.
        denoise = self.denoiser([.7, .2, .1])
        x = sampler.sample(denoise, None, 96, 16, self.generator(19, 128))
        frequencies = torch.bincount(x.flatten(), minlength=3).float() / x.numel()
        torch.testing.assert_close(frequencies, torch.tensor([.7, .2, .1]), rtol=0, atol=.02)
        self.assertLessEqual(self.calls, 16)

    def test_prefix_budget_completion_and_reproducibility_at_each_nfe(self):
        prefix = torch.tensor([[2, 1, 0], [1, 2, 0]])
        for nfe in (1, 16, 32, 64):
            with self.subTest(nfe=nfe):
                denoise = self.denoiser([.7, .2, .1])
                x = sampler.sample(denoise, prefix, 33, nfe, self.generator(7, 2))
                self.assertTrue(torch.equal(x[:, :3], prefix))
                self.assertTrue(bool(((0 <= x) & (x < 3)).all()))
                self.assertLessEqual(self.calls, nfe)
                y = sampler.sample(denoise, prefix, 33, nfe, self.generator(7, 2))
                self.assertTrue(torch.equal(x, y))

    def test_fully_known_sequence_needs_no_model_call(self):
        prefix = torch.tensor([[1, 2, 0]])
        denoise = self.denoiser([.7, .2, .1])
        self.assertTrue(torch.equal(sampler.sample(denoise, prefix, 3, 0, self.generator(1, 1)), prefix))
        self.assertEqual(self.calls, 0)


if __name__ == '__main__':
    unittest.main()
