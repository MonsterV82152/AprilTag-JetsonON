from harness.eval_matrix import CONDITIONS, run_matrix


def test_custom_detector_eval_smoke(custom_detector_lib):
    rows = run_matrix(
        custom_detector_lib,
        frames=4,
        seeds=(0,),
        conditions={"baseline": CONDITIONS["baseline"], "blur": CONDITIONS["blur"]},
    )
    by_name = {r["condition"]: r for r in rows}
    assert by_name["baseline"]["recall"] >= 0.95
    assert by_name["baseline"]["false_ids"] == 0
    assert by_name["blur"]["recall"] >= 0.85
    assert by_name["blur"]["false_ids"] == 0
    assert by_name["baseline"]["corner_error_mean_px"] < 1.5
