"""Timestamped EKF with state history for latency-compensated vision updates.

State: [x, y, theta]. Motion input: (vx, vy, omega) in the field frame.
Vision updates may be stamped earlier than the latest state: the filter rolls
back to the observation time, applies the update, and replays the stored motion
inputs back to the present (same idea as WPILib's pose estimator).
"""
import numpy as np


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class PoseFilter:
    def __init__(self, x=0.0, y=0.0, theta=0.0, t0=0.0, P0=None,
                 process_xy=1e-3, process_theta=1e-3, max_history=512,
                 gate_chi2=25.0):
        self.process_xy = float(process_xy)
        self.process_theta = float(process_theta)
        self.max_history = int(max_history)
        self.gate_chi2 = float(gate_chi2)
        self._hist = [
            {
                "t": float(t0),
                "x": np.array([float(x), float(y), float(theta)], dtype=np.float64),
                "P": np.eye(3) if P0 is None else np.array(P0, dtype=np.float64).copy(),
                "u": None,
            }
        ]

    @property
    def time(self):
        return self._hist[-1]["t"]

    @property
    def state(self):
        return self._hist[-1]["x"].copy()

    @property
    def covariance(self):
        return self._hist[-1]["P"].copy()

    @property
    def history_length(self):
        return len(self._hist)

    def _propagate(self, x, P, dt, u):
        vx, vy, omega = u
        xn = x.copy()
        xn[0] += vx * dt
        xn[1] += vy * dt
        xn[2] = wrap_angle(xn[2] + omega * dt)
        Pn = P + np.diag(
            [self.process_xy * dt, self.process_xy * dt, self.process_theta * dt]
        )
        return xn, Pn

    def predict_to(self, t, vx=0.0, vy=0.0, omega=0.0):
        t = float(t)
        last = self._hist[-1]
        if t <= last["t"]:
            raise ValueError("predict_to must move forward in time")
        u = (float(vx), float(vy), float(omega))
        x, P = self._propagate(last["x"], last["P"], t - last["t"], u)
        self._hist.append({"t": t, "x": x, "P": P, "u": u})
        if len(self._hist) > self.max_history:
            del self._hist[: len(self._hist) - self.max_history]
        return x

    def update(self, t_obs, z, R):
        """Apply a vision observation. Returns {"accepted", "mahalanobis"}."""
        obs = np.asarray(z, dtype=np.float64).reshape(3).copy()
        obs[2] = wrap_angle(obs[2])
        Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
        hist = self._hist

        if t_obs < hist[0]["t"]:
            t_obs = hist[0]["t"]
        if t_obs > hist[-1]["t"]:
            t_obs = hist[-1]["t"]

        i = 0
        for k in range(len(hist)):
            if hist[k]["t"] <= t_obs:
                i = k
            else:
                break

        base = hist[i]
        x = base["x"].copy()
        P = base["P"].copy()
        if t_obs > base["t"]:
            u_next = hist[i + 1]["u"]
            x, P = self._propagate(x, P, t_obs - base["t"], u_next)

        y = obs - x
        y[2] = wrap_angle(y[2])
        S = P + Rm
        maha = float(y @ np.linalg.solve(S, y))
        if maha > self.gate_chi2:
            return {"accepted": False, "mahalanobis": maha}

        K = P @ np.linalg.inv(S)
        x = x + K @ y
        x[2] = wrap_angle(x[2])
        P = P - K @ S @ K.T
        P = 0.5 * (P + P.T)

        # Rebuild the history suffix: snapshot at t_obs, then replay inputs.
        k = i + 1
        while k < len(hist) and hist[k]["t"] <= t_obs:
            k += 1
        suffix = []
        cur_t, cur_x, cur_P = t_obs, x, P
        while k < len(hist):
            tk = hist[k]["t"]
            if tk > cur_t:
                cur_x, cur_P = self._propagate(cur_x, cur_P, tk - cur_t, hist[k]["u"])
                cur_t = tk
                suffix.append({"t": cur_t, "x": cur_x, "P": cur_P, "u": hist[k]["u"]})
            k += 1

        if t_obs > hist[i]["t"]:
            new_hist = hist[: i + 1]
            new_hist.append({"t": t_obs, "x": x, "P": P, "u": hist[i + 1]["u"]})
        else:
            new_hist = hist[:i]
            new_hist.append({"t": t_obs, "x": x, "P": P, "u": hist[i]["u"]})
        new_hist.extend(suffix)
        self._hist = new_hist
        return {"accepted": True, "mahalanobis": maha, "state": x.copy()}
