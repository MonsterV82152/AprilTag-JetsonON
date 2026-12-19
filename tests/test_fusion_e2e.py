"""Phase 3 F1: synthetic 4-camera field scene -> detection -> pose -> fusion."""
from fusion.sim import run_fusion_simulation, simulate_dataset


def test_replay_fusion_end_to_end(tmp_path, reference_lib):
    meta = simulate_dataset(tmp_path / "sim", frames=10, seed=0)
    res = run_fusion_simulation(meta, reference_lib, latency_s=0.015)

    assert res["frames"] == 10
    assert res["observations"] >= 30
    assert res["accepted"] >= 30
    assert res["rejected"] <= res["observations"] // 4
    assert res["max_pos_error_m"] < 0.1
    assert res["max_yaw_error_rad"] < 0.05
