"""Multi-camera fusion helpers (Phase 3, F0 prototype)."""
import numpy as np

from .filter import PoseFilter, wrap_angle


class MultiCameraFusion:
    """Feeds asynchronous per-camera pose observations into one PoseFilter."""

    def __init__(self, **kwargs):
        self.filter = PoseFilter(**kwargs)
        self.accepted = 0
        self.rejected = 0
        self.residuals = []

    @property
    def state(self):
        return self.filter.state

    @property
    def time(self):
        return self.filter.time

    def motion(self, t, vx=0.0, vy=0.0, omega=0.0):
        return self.filter.predict_to(t, vx, vy, omega)

    def observe(self, camera_id, t, z, R):
        res = self.filter.update(t, z, R)
        if res["accepted"]:
            self.accepted += 1
            # Residual against the post-update estimate is a live sanity check.
            d = np.asarray(z, dtype=np.float64) - self.filter.state
            d[2] = wrap_angle(d[2])
            self.residuals.append((float(t), camera_id, d))
        else:
            self.rejected += 1
        return res


def cross_camera_residual(obs_a, obs_b):
    """Discrepancy between two cameras' robot pose estimates at the same time."""
    d = np.asarray(obs_a, dtype=np.float64) - np.asarray(obs_b, dtype=np.float64)
    d[2] = wrap_angle(d[2])
    return d
