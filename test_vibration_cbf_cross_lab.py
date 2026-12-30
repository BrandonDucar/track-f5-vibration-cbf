"""Unit tests for Track F5 Mechanical Vibration x Track D-4 Ames CBF Cross Lab."""
from __future__ import annotations

import json, math, unittest
import vibration_cbf_cross_lab as lab


class TestVibrationCBFCrossLab(unittest.TestCase):
    def test_01_modal_parameters(self) -> None:
        p = lab.SDOFModalSystem.from_modal(m=1.0, fn_hz=2.0, zeta=0.05)
        self.assertAlmostEqual(p.f_n, 2.0, places=12)
        self.assertAlmostEqual(p.omega_n, 4.0 * math.pi, places=12)
        self.assertAlmostEqual(p.zeta, 0.05, places=12)
        self.assertAlmostEqual(p.quality_factor, 10.0, places=12)
        self.assertAlmostEqual(p.c_c, 2.0 * math.sqrt(p.k * p.m), places=12)
        self.assertAlmostEqual(p.omega_d, p.omega_n * math.sqrt(0.9975), places=12)

    def test_02_magnification_dc_and_q(self) -> None:
        for z in (0.02, 0.05, 0.15, 0.4, 0.9):
            self.assertAlmostEqual(lab.magnification_factor(0.0, z), 1.0, places=12)
            self.assertAlmostEqual(lab.magnification_factor(1.0, z), 0.5 / z, places=12)

    def test_03_exact_r_peak_maximum(self) -> None:
        for z in (0.05, 0.2, 0.45):
            rp = lab.peak_frequency_ratio(z)
            mp = lab.magnification_factor(rp, z)
            for dr in (-0.05, -0.005, 0.005, 0.05):
                self.assertGreater(mp, lab.magnification_factor(max(0.0, rp + dr), z))
        self.assertEqual(lab.peak_frequency_ratio(1.0 / math.sqrt(2.0)), 0.0)
        self.assertEqual(lab.peak_frequency_ratio(0.85), 0.0)

    def test_04_transmissibility_sqrt2_invariance(self) -> None:
        for z in (0.0, 0.01, 0.05, 0.2, 0.5, 1.0, 2.5):
            self.assertLess(abs(lab.transmissibility(math.sqrt(2.0), z) - 1.0), 1e-12)

    def test_05_isolation_requires_r_gt_sqrt2(self) -> None:
        p = lab.SDOFModalSystem.from_modal(m=1.0, fn_hz=2.0, zeta=0.25)
        for r in (0.2, 0.7, 1.0, 1.35):
            self.assertGreater(p.transmissibility_at(r), 1.0); self.assertFalse(p.is_isolated(r))
        for r in (1.42, 1.8, 3.0, 10.0):
            self.assertLess(p.transmissibility_at(r), 1.0); self.assertTrue(p.is_isolated(r))

    def test_06_phase_lag_quadrants(self) -> None:
        self.assertAlmostEqual(lab.phase_lag_rad(0.0, 0.1), 0.0, places=12)
        self.assertAlmostEqual(lab.phase_lag_rad(1.0, 0.1), 0.5 * math.pi, places=12)
        self.assertTrue(0.5 * math.pi < lab.phase_lag_rad(5.0, 0.1) < math.pi)

    def test_07_biquad_notch_response(self) -> None:
        n = lab.BiquadNotchFilter(f_notch_hz=2.0, fs_hz=500.0, q_notch=2.5)
        self.assertAlmostEqual(n.magnitude_response(0.0), 1.0, places=12)
        self.assertLess(n.magnitude_response(2.0), 1e-12)
        self.assertGreater(n.magnitude_response(50.0), 0.99)

    def test_08_unfiltered_violates_energy_barrier(self) -> None:
        r = lab.simulate_coupled_trajectory(False)
        self.assertLess(float(r["min_h_energy"]), 0.0)
        self.assertGreater(int(r["energy_violations"]), 0)
        self.assertGreater(float(r["ss_peak_abs_x"]), 0.30)

    def test_09_f5_ames_cbf_safety_and_5x_suppression(self) -> None:
        b = lab.run_cross_benchmark(); s = b["resonance_safe_cbf"]
        self.assertGreaterEqual(float(s["min_h_energy"]), 0.0); self.assertEqual(int(s["energy_violations"]), 0)
        self.assertGreaterEqual(float(s["min_h_obs"]), 0.0); self.assertEqual(int(s["obs_collisions"]), 0)
        self.assertLess(float(s["final_obs_goal_dist"]), 0.05)
        self.assertGreaterEqual(float(b["ss_amplitude_suppression_x"]), 5.0)
        self.assertGreater(float(b["ss_amplitude_suppression_db"]), 14.0)
        self.assertIn("trial-and-error", str(b["dependency_dropped"]))

    def test_10_energy_zcbf_off_notch_shock(self) -> None:
        p = lab.SDOFModalSystem.from_modal(m=1.0, fn_hz=2.0, zeta=0.05)
        e_max, dt, gamma_e, x, v, min_h = 1.5, 0.001, 15.0, 0.0, 0.0, 1.5
        for i in range(4000):
            u_s = 45.0 * math.sin(2.0 * math.pi * 0.8 * i * dt)
            accel = lambda xs, vs: (lab.energy_zcbf_filter(u_s, xs, vs, p, e_max, gamma_e)[0] - p.c * vs - p.k * xs) / p.m
            x, v = lab._rk4_sdof(x, v, dt, accel)
            min_h = min(min_h, e_max - p.mechanical_energy(x, v))
        self.assertGreaterEqual(min_h, -1e-6)

    def test_11_nyquist_guard(self) -> None:
        with self.assertRaises(ValueError): lab.BiquadNotchFilter(250.0, 500.0, 2.0)
        with self.assertRaises(ValueError): lab.BiquadNotchFilter(300.0, 500.0, 2.0)

    def test_12_invalid_input_guards(self) -> None:
        for fn in (
            lambda: lab.SDOFModalSystem(m=0.0, c=1.0, k=10.0),
            lambda: lab.SDOFModalSystem(m=-1.0, c=1.0, k=10.0),
            lambda: lab.SDOFModalSystem(m=1.0, c=-0.1, k=10.0),
            lambda: lab.SDOFModalSystem(m=1.0, c=1.0, k=0.0),
            lambda: lab.SDOFModalSystem(m=math.nan, c=1.0, k=10.0),
            lambda: lab.SDOFModalSystem(m=1.0, c=1.0, k=math.inf),
            lambda: lab.SDOFModalSystem.from_modal(1.0, 2.0, -0.01),
            lambda: lab.magnification_factor(-0.1, 0.05),
            lambda: lab.transmissibility(1.0, -0.05),
            lambda: lab.BiquadNotchFilter(2.0, 500.0, 0.0),
        ):
            with self.assertRaises(ValueError): fn()

    def test_13_determinism(self) -> None:
        self.assertEqual(json.dumps(lab.run_cross_benchmark(), sort_keys=True), json.dumps(lab.run_cross_benchmark(), sort_keys=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
