"""Pure-Python Track F5 Mechanical Vibration x Track D-4 Ames CBF Cross Lab."""
from __future__ import annotations

from dataclasses import dataclass
import json, math
from typing import Callable, Sequence

Vec2 = tuple[float, float]


def _fin(*vals: float, label: str = "input") -> None:
    for v in vals:
        if isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{label} not finite: {v!r}")


def _pos(v: float, name: str) -> None:
    _fin(v, label=name)
    if v <= 0.0: raise ValueError(f"{name} <= 0: {v}")


def _nonneg(v: float, name: str) -> None:
    _fin(v, label=name)
    if v < 0.0: raise ValueError(f"{name} < 0: {v}")


def magnification_factor(r: float, zeta: float) -> float:
    """Steady-state magnification M(r, zeta) = 1/sqrt((1-r^2)^2 + (2*zeta*r)^2)."""
    _nonneg(r, "r"); _nonneg(zeta, "zeta")
    d = math.hypot(1.0 - r * r, 2.0 * zeta * r)
    return math.inf if d == 0.0 else 1.0 / d


def peak_frequency_ratio(zeta: float) -> float:
    """Exact resonance peak ratio sqrt(1 - 2*zeta^2) for zeta < 1/sqrt(2), else 0."""
    _nonneg(zeta, "zeta")
    disc = 1.0 - 2.0 * zeta * zeta
    return math.sqrt(disc) if disc > 1e-15 else 0.0


def phase_lag_rad(r: float, zeta: float) -> float:
    """Forced-response phase lag atan2(2*zeta*r, 1 - r^2) in [0, pi]."""
    _nonneg(r, "r"); _nonneg(zeta, "zeta")
    return math.atan2(2.0 * zeta * r, 1.0 - r * r)


def transmissibility(r: float, zeta: float) -> float:
    """Force/displacement transmissibility T(r, zeta)."""
    _nonneg(r, "r"); _nonneg(zeta, "zeta")
    den = math.hypot(1.0 - r * r, 2.0 * zeta * r)
    return math.inf if den == 0.0 else math.hypot(1.0, 2.0 * zeta * r) / den


@dataclass(frozen=True)
class SDOFModalSystem:
    """Viscously damped SDOF oscillator: m x'' + c x' + k x = u."""

    m: float = 1.0
    c: float = 0.4 * math.pi
    k: float = (4.0 * math.pi) ** 2

    def __post_init__(self) -> None:
        _pos(self.m, "m"); _nonneg(self.c, "c"); _pos(self.k, "k")

    @classmethod
    def from_modal(cls, m: float, fn_hz: float, zeta: float) -> SDOFModalSystem:
        """Build SDOF plant from mass m, natural frequency fn_hz, and zeta."""
        _pos(m, "m"); _pos(fn_hz, "fn_hz"); _nonneg(zeta, "zeta")
        k = m * (2.0 * math.pi * fn_hz) ** 2
        return cls(m=m, c=2.0 * zeta * math.sqrt(k * m), k=k)

    @property
    def omega_n(self) -> float: return math.sqrt(self.k / self.m)
    @property
    def f_n(self) -> float: return self.omega_n / (2.0 * math.pi)
    @property
    def c_c(self) -> float: return 2.0 * math.sqrt(self.k * self.m)
    @property
    def zeta(self) -> float: return self.c / self.c_c
    @property
    def omega_d(self) -> float:
        z = self.zeta
        return self.omega_n * math.sqrt(1.0 - z * z) if z < 1.0 else 0.0
    @property
    def quality_factor(self) -> float:
        z = self.zeta
        return math.inf if z == 0.0 else 1.0 / (2.0 * z)

    def mechanical_energy(self, x: float, v: float) -> float:
        """Total mechanical energy 0.5*k*x^2 + 0.5*m*v^2."""
        _fin(x, v, label="state")
        return 0.5 * self.k * x * x + 0.5 * self.m * v * v

    def magnification(self, r: float) -> float: return magnification_factor(r, self.zeta)
    def transmissibility_at(self, r: float) -> float: return transmissibility(r, self.zeta)
    def phase_at(self, r: float) -> float: return phase_lag_rad(r, self.zeta)

    def is_isolated(self, r: float) -> bool:
        """Isolation (T < 1) holds strictly for r > sqrt(2), invariant across zeta."""
        _nonneg(r, "r")
        return r > math.sqrt(2.0) and self.transmissibility_at(r) < 1.0

    def sweep_frf(self, r_values: Sequence[float]) -> list[dict[str, float | bool]]:
        """Evaluate M, T, phase, and isolation across normalized frequency ratios r."""
        z = self.zeta
        return [{"r": float(r), "M": self.magnification(r), "T": self.transmissibility_at(r),
                 "phi_rad": self.phase_at(r), "isolated": self.transmissibility_at(r) < 1.0, "zeta": z} for r in r_values]


class BiquadNotchFilter:
    """2nd-order digital biquad notch filter at f_notch with Nyquist guard."""

    def __init__(self, f_notch_hz: float, fs_hz: float, q_notch: float = 2.5) -> None:
        _pos(f_notch_hz, "f_notch_hz"); _pos(fs_hz, "fs_hz"); _pos(q_notch, "q_notch")
        if f_notch_hz >= 0.5 * fs_hz:
            raise ValueError(f"Nyquist violation: {f_notch_hz} >= {0.5 * fs_hz}")
        self.f_notch_hz, self.fs_hz, self.q_notch = float(f_notch_hz), float(fs_hz), float(q_notch)
        w0 = 2.0 * math.pi * self.f_notch_hz / self.fs_hz
        alpha, c0 = math.sin(w0) / (2.0 * self.q_notch), math.cos(w0)
        a0 = 1.0 + alpha
        self.b0, self.b1, self.b2 = 1.0 / a0, (-2.0 * c0) / a0, 1.0 / a0
        self.a1, self.a2 = (-2.0 * c0) / a0, (1.0 - alpha) / a0
        self._x1 = self._x2 = self._y1 = self._y2 = 0.0

    def reset(self) -> None:
        """Reset filter state."""
        self._x1 = self._x2 = self._y1 = self._y2 = 0.0

    def step(self, u: float) -> float:
        """Filter one sample."""
        _fin(u, label="u")
        y = self.b0 * u + self.b1 * self._x1 + self.b2 * self._x2 - self.a1 * self._y1 - self.a2 * self._y2
        self._x2, self._x1, self._y2, self._y1 = self._x1, float(u), self._y1, y
        return y

    def magnitude_response(self, freq_hz: float) -> float:
        """Exact DTFT magnitude |H(e^{j*2*pi*f/fs})|."""
        _nonneg(freq_hz, "freq_hz")
        if freq_hz > 0.5 * self.fs_hz:
            raise ValueError(f"freq_hz {freq_hz} > Nyquist {0.5 * self.fs_hz}")
        w = 2.0 * math.pi * freq_hz / self.fs_hz
        z1, z2 = complex(math.cos(w), -math.sin(w)), complex(math.cos(2.0 * w), -math.sin(2.0 * w))
        return abs((self.b0 + self.b1 * z1 + self.b2 * z2) / (1.0 + self.a1 * z1 + self.a2 * z2))


def obstacle_cbf_qp_2d(pos: Vec2, u_nom: Vec2, obs: Vec2, r_safe: float, gamma_obs: float, u_max: float) -> tuple[Vec2, float]:
    """Closed-form Track D-4 ZCBF-QP for h_obs(p) = ||p - obs||^2 - r_safe^2 >= 0."""
    _fin(pos[0], pos[1], u_nom[0], u_nom[1], obs[0], obs[1], label="vec2")
    _pos(r_safe, "r_safe"); _pos(gamma_obs, "gamma_obs"); _pos(u_max, "u_max")
    dx, dy = pos[0] - obs[0], pos[1] - obs[1]
    h = dx * dx + dy * dy - r_safe * r_safe
    n_nom = math.hypot(*u_nom)
    u = u_nom if (n_nom <= u_max or n_nom == 0.0) else (u_nom[0] * u_max / n_nom, u_nom[1] * u_max / n_nom)
    if abs(dx * u[1] - dy * u[0]) < 1e-6 * max(1.0, math.hypot(dx, dy) * math.hypot(*u)) and dx < 0.0:
        u = (u[0], u[1] + 0.35 * u_max)
        nu = math.hypot(*u)
        if nu > u_max: u = (u[0] * u_max / nu, u[1] * u_max / nu)
    a0, a1 = 2.0 * dx, 2.0 * dy
    a2, margin = a0 * a0 + a1 * a1, a0 * u[0] + a1 * u[1] + gamma_obs * h
    if margin >= 0.0 or a2 <= 1e-18: return u, h
    lam = -margin / a2
    up = (u[0] + lam * a0, u[1] + lam * a1)
    np = math.hypot(*up)
    return ((up[0] * u_max / np, up[1] * u_max / np) if np > u_max and np > 0.0 else up), h


def energy_zcbf_filter(u_nom: float, x: float, v: float, plant: SDOFModalSystem, e_max: float, gamma_e: float) -> tuple[float, float]:
    """Ames ZCBF filter: h_e(x,v) = E_max - (0.5*k*x^2 + 0.5*m*v^2) >= 0."""
    _fin(u_nom, x, v, label="cbf_input"); _pos(e_max, "e_max"); _pos(gamma_e, "gamma_e")
    h_e = e_max - plant.mechanical_energy(x, v)
    rhs, u_out = plant.c * v * v + gamma_e * h_e, float(u_nom)
    if (v > 1e-6 or v < -1e-6) and v * u_out > rhs: u_out = rhs / v
    if abs(v) <= 0.05 and h_e <= 0.02 * e_max:
        kx = plant.k * x
        if (x > 0.0 and u_out > kx) or (x < 0.0 and u_out < kx): u_out = kx
    return u_out, h_e


def _rk4_sdof(x: float, v: float, dt: float, accel_fn: Callable[[float, float], float]) -> tuple[float, float]:
    k1x, k1v = v, accel_fn(x, v)
    k2x, k2v = v + 0.5 * dt * k1v, accel_fn(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
    k3x, k3v = v + 0.5 * dt * k2v, accel_fn(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
    k4x, k4v = v + dt * k3v, accel_fn(x + dt * k3x, v + dt * k3v)
    return x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x), v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)


def simulate_coupled_trajectory(
    use_resonance_safe_cbf: bool, *, m: float = 1.0, fn_hz: float = 2.0, zeta: float = 0.05,
    e_max: float = 1.5, gamma_e: float = 10.0, q_notch: float = 2.5, f_exc_amp: float = 6.0,
    u_step_dc: float = 2.0, dt: float = 0.002, t_end: float = 10.0, ss_start: float = 6.0,
) -> dict[str, float | int | str]:
    """Simulate Track D-4 obstacle CBF coupled to flexible F5 actuator via RK4."""
    _pos(e_max, "e_max"); _pos(gamma_e, "gamma_e"); _pos(q_notch, "q_notch"); _nonneg(f_exc_amp, "f_exc_amp")
    _fin(u_step_dc, label="u_step_dc"); _pos(dt, "dt"); _pos(t_end, "t_end"); _nonneg(ss_start, "ss_start")
    if ss_start >= t_end: raise ValueError("ss_start >= t_end")
    plant = SDOFModalSystem.from_modal(m=m, fn_hz=fn_hz, zeta=zeta)
    notch = BiquadNotchFilter(f_notch_hz=plant.f_n, fs_hz=1.0 / dt, q_notch=q_notch)
    px, py, goal, obs, r_safe, g_obs, u_max_nav = 0.0, 0.0, (4.0, 0.0), (2.0, 0.0), 0.8, 2.0, 2.5
    x, v, e_viol, obs_col, ss_n = 0.0, 0.0, 0, 0, 0
    min_h_e, min_h_obs = e_max, (px - obs[0]) ** 2 + (py - obs[1]) ** 2 - r_safe * r_safe
    max_x = ss_max = ss_sq = 0.0
    for i in range(int(round(t_end / dt))):
        t = i * dt
        u_nav, h_obs = obstacle_cbf_qp_2d((px, py), (1.5 * (goal[0] - px), 1.5 * (goal[1] - py)), obs, r_safe, g_obs, u_max_nav)
        min_h_obs = min(min_h_obs, h_obs); obs_col += int(h_obs < -1e-9)
        px, py = px + dt * u_nav[0], py + dt * u_nav[1]
        u_raw = u_step_dc + 0.2 * math.hypot(*u_nav) + f_exc_amp * math.sin(plant.omega_n * t)
        if use_resonance_safe_cbf:
            u_filt = notch.step(u_raw)
            accel = lambda xs, vs: (energy_zcbf_filter(u_filt, xs, vs, plant, e_max, gamma_e)[0] - plant.c * vs - plant.k * xs) / plant.m
        else:
            accel = lambda xs, vs: (u_raw - plant.c * vs - plant.k * xs) / plant.m
        x, v = _rk4_sdof(x, v, dt, accel)
        h_e = e_max - plant.mechanical_energy(x, v)
        min_h_e = min(min_h_e, h_e); e_viol += int(h_e < -1e-9); max_x = max(max_x, abs(x))
        if t >= ss_start: ss_max, ss_sq, ss_n = max(ss_max, abs(x)), ss_sq + x * x, ss_n + 1
    return {
        "mode": "f5_ames_resonance_safe_cbf" if use_resonance_safe_cbf else "unfiltered_sharp_cbf",
        "fn_hz": plant.f_n, "zeta": plant.zeta, "Q": plant.quality_factor,
        "min_h_energy": min_h_e, "energy_violations": e_viol, "min_h_obs": min_h_obs,
        "obs_collisions": obs_col, "final_obs_goal_dist": math.hypot(goal[0] - px, goal[1] - py),
        "peak_abs_x": max_x, "ss_peak_abs_x": ss_max, "ss_rms_x": math.sqrt(ss_sq / max(1, ss_n)),
        "dc_expected_x": u_step_dc / plant.k,
    }


def run_cross_benchmark() -> dict[str, object]:
    """Compare unfiltered sharp controller vs F5 x Ames Resonance-Safe CBF."""
    unf, safe = simulate_coupled_trajectory(False), simulate_coupled_trajectory(True)
    amp_x = float(unf["ss_peak_abs_x"]) / float(safe["ss_peak_abs_x"])
    rms_x = float(unf["ss_rms_x"]) / float(safe["ss_rms_x"])
    return {
        "unfiltered": unf, "resonance_safe_cbf": safe,
        "ss_amplitude_suppression_x": amp_x, "ss_amplitude_suppression_db": 20.0 * math.log10(amp_x),
        "ss_rms_suppression_x": rms_x, "ss_rms_suppression_db": 20.0 * math.log10(rms_x),
        "cross_gains": "Track D-4 geometric CBFs stop exciting structural eigenmodes; Track F5 gains nonlinear forward-invariant energy ceilings h_energy >= 0.",
        "dependency_dropped": "trial-and-error gain detuning on physical prototypes",
    }


if __name__ == "__main__":
    p = SDOFModalSystem.from_modal(m=1.0, fn_hz=2.0, zeta=0.05)
    print(json.dumps({
        "module1_modal": {"omega_n": p.omega_n, "f_n": p.f_n, "c_c": p.c_c, "zeta": p.zeta, "omega_d": p.omega_d,
                          "Q": p.quality_factor, "r_peak": peak_frequency_ratio(p.zeta), "M_at_1": p.magnification(1.0),
                          "T_at_sqrt2": p.transmissibility_at(math.sqrt(2.0)), "T_at_2": p.transmissibility_at(2.0)},
        "module2_cross": run_cross_benchmark(),
    }, indent=2, sort_keys=True))
