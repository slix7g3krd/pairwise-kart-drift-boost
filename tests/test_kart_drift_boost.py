import pytest
import gameplay.kart_drift_boost as mod

CASES = [
    ("input_normalize", (1,)),
    ("level_by_accum", (1,)),
    ("boost_delayed_step", (1,)),
    ("friction_impulse", (1,)),
    ("state_in_snapshot", (1,)),
    ("fx_follow_state", (1,)),
    ("load_track", (1,)),
    ("start_race", (1,)),
    ("tick_kart", (1,)),
    ("present", (1,)),
    ("validate_drift", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
