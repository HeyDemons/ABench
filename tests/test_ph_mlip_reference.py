"""A molecular potential must supply conservative, equivariant forces, including its extrapolation prior."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

CASE = Path(__file__).resolve().parents[1] / 'cases' / 'PH-MLIP-003'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ff = load_module('ph_reference_ff', CASE / 'example_submission/ff.py')


class ForceFieldTests(unittest.TestCase):
    def model(self, prior=True):
        rng = np.random.default_rng(8)
        model = ff.Model(rng.normal(0, .3, (9, 3)), rng.uniform(0, 2 * np.pi, 9),
                         rng.normal(0, .2, 12), 1.2, np.zeros(3), np.ones(3))
        if prior:
            model.pair_lower = np.full(3, .8)
            model.pair_upper = np.full(3, 1.8)
            model.bond_stiffness = np.asarray([250., 150., 0.])
        return model

    def positions(self):
        return np.asarray([[[0., 0., 0.], [.6, .1, 0.], [1.1, 2.2, .2]]])

    def test_forces_match_negative_energy_gradient_with_active_short_and_long_range_prior(self):
        model, x = self.model(), self.positions()
        _, force = model.predict(x)
        finite_difference = np.zeros_like(force)
        delta = 1e-6
        for atom in range(x.shape[1]):
            for axis in range(3):
                plus, minus = x.copy(), x.copy()
                plus[:, atom, axis] += delta
                minus[:, atom, axis] -= delta
                finite_difference[:, atom, axis] = -(model.predict(plus)[0] - model.predict(minus)[0]) / (2 * delta)
        np.testing.assert_allclose(force, finite_difference, rtol=2e-7, atol=2e-6)

    def test_translation_rotation_and_net_force_and_torque(self):
        model, x = self.model(), self.positions()
        energy, force = model.predict(x)
        rotation, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(3, 3)))
        moved_energy, moved_force = model.predict(x @ rotation + np.asarray([4., -2., 6.]))
        np.testing.assert_allclose(moved_energy, energy, rtol=2e-12, atol=1e-10)
        np.testing.assert_allclose(moved_force, force @ rotation, rtol=2e-12, atol=1e-10)
        np.testing.assert_allclose(force.sum(1), 0., atol=1e-10)
        np.testing.assert_allclose(np.cross(x, force).sum(1), 0., atol=1e-10)

    def test_prior_is_zero_inside_training_support_and_restores_both_distance_tails(self):
        model = ff.Model(np.zeros((2, 1)), np.zeros(2), np.zeros(3), 0., np.zeros(1), np.ones(1),
                         np.asarray([.8]), np.asarray([1.2]), np.asarray([200.]))
        x = np.zeros((3, 2, 3))
        x[:, 1, 0] = [.6, 1., 1.5]
        energy, force = model.predict(x)
        self.assertGreater(energy[0], 0.)
        self.assertEqual(energy[1], 0.)
        self.assertGreater(energy[2], 0.)
        self.assertGreater(force[0, 1, 0], 0.)
        self.assertEqual(force[1, 1, 0], 0.)
        self.assertLess(force[2, 1, 0], 0.)

    def test_contracted_prediction_matches_dense_feature_gradient_without_prior(self):
        model, x = self.model(prior=False), self.positions()
        phi, jacobian = model.features(x)
        energy, force = model.predict(x)
        np.testing.assert_allclose(energy, model.c + phi @ model.w, atol=1e-12)
        np.testing.assert_allclose(force, -np.einsum('bfnc,f->bnc', jacobian, model.w), atol=1e-12)

    def test_energy_and_force_do_not_switch_with_dynamics_sized_batches(self):
        model = self.model()
        x = np.concatenate([self.positions() + offset for offset in (0., .2, -.4, .7)])
        batched = model.predict(x)
        individual = [model.predict(item[None]) for item in x]
        for index in range(2):
            np.testing.assert_allclose(batched[index], np.concatenate([item[index] for item in individual]),
                                       rtol=1e-12, atol=1e-12)

    def test_checkpoint_load_preserves_the_complete_energy_and_force(self):
        model, x = self.model(), self.positions()
        with patch.dict(sys.modules, {'ff': ff}):
            entry = load_module('ph_reference_entry', CASE / 'example_submission/model.py')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'test.npz'
            np.savez(path, W=model.W, b=model.b, w=model.w, c=model.c, mu=model.mu, sd=model.sd,
                     pair_lower=model.pair_lower, pair_upper=model.pair_upper, bond_stiffness=model.bond_stiffness)
            loaded = entry.load(temporary)['test']
            for a, b in zip(model.predict(x), loaded.predict(x)):
                np.testing.assert_array_equal(a, b)
            np.savez(path, W=model.W, b=model.b, w=model.w, c=model.c, mu=model.mu, sd=model.sd,
                     pair_lower=model.pair_lower)
            with self.assertRaisesRegex(ValueError, 'incomplete conservative-prior checkpoint'):
                entry.load(temporary)


if __name__ == '__main__':
    unittest.main()
