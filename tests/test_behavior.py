"""针对六个缺陷修复的行为测试。"""

import copy
import math

import pytest

from gameplay import kart_drift_boost as mod


# --- 修复 1：输入归一化 ----------------------------------------------------

def test_keyboard_diagonal_is_unit_vector():
    out = mod.input_normalize({"device": "keyboard", "raw": (1, 1)})
    assert math.isclose(math.hypot(out["x"], out["y"]), 1.0, rel_tol=1e-12)


def test_keyboard_and_gamepad_same_direction_converge():
    kb = mod.input_normalize({"device": "keyboard", "raw": (1, 0)})
    gp = mod.input_normalize({"device": "gamepad", "raw": (0.83, 0.0)})
    # 同一方向归一化后方向一致、幅值都不超过 1。
    assert math.isclose(kb["x"], gp["x"], rel_tol=1e-9)
    assert kb["magnitude"] <= 1.0 and gp["magnitude"] <= 1.0


def test_gamepad_deadzone_and_clamp():
    dead = mod.input_normalize({"device": "gamepad", "raw": (0.05, 0.0)})
    assert dead["magnitude"] == 0.0
    over = mod.input_normalize({"device": "gamepad", "raw": (1.7, 0.0)})
    assert math.isclose(over["magnitude"], mod.STICK_MAX, rel_tol=1e-12)


def test_drift_button_passthrough():
    out = mod.input_normalize(
        {"device": "keyboard", "raw": (0, 1), "buttons": {"drift": True}}
    )
    assert out["drift"] is True


# --- 修复 2：等级按累积量 --------------------------------------------------

@pytest.mark.parametrize("accum,level", [
    (0.0, 0),
    (0.49, 0),
    (0.5, 1),
    (1.49, 1),
    (1.5, 2),
    (2.99, 2),
    (3.0, 3),
    (9.9, 3),
])
def test_level_monotonic_by_accum(accum, level):
    assert mod.level_by_accum(accum)["spark_level"] == level


def test_level_skips_when_frame_dropped_but_state_holds_truth():
    # 掉帧后累积量已到 3.0，等级直接是 3（由状态决定，而非帧事件）。
    info = mod.level_by_accum(3.0)
    assert info["spark_level"] == 3 and info["color"] == "purple"


# --- 修复 3：加速延后一步 --------------------------------------------------

def test_boost_waits_one_step_and_uses_new_heading():
    state = mod.new_kart_state(
        pos=[0.0, 0.0], vel=[10.0, 0.0], heading=0.0,
        drift_accum=3.0, spark_level=3, drifting=True,
    )
    # 松键当帧：不加速，只挂起。
    step1 = mod.boost_delayed_step(state, released=True)
    assert step1["pending_boost"] is True
    assert step1["boost_applied_this_step"] is False
    assert math.hypot(*step1["vel"]) < mod.BOOST_SPEED + 1e-9

    # 下一步：朝向已提交（沿速度方向），喷火沿新朝向生效。
    step2 = mod.boost_delayed_step(step1)
    assert step2["pending_boost"] is False
    assert step2["boost_applied_this_step"] is True
    assert math.isclose(step2["vel"][0], mod.BOOST_SPEED, rel_tol=1e-12)
    assert math.isclose(step2["vel"][1], 0.0, abs_tol=1e-12)


def test_boost_direction_follows_heading_after_turn():
    # 车头已转向 90 度时挂起的喷火必须沿新朝向（+y），而不是旧朝向（+x）。
    state = mod.new_kart_state(
        vel=[0.0, 10.0], heading=math.pi / 2, pending_boost=True,
    )
    out = mod.boost_delayed_step(state)
    assert math.isclose(out["vel"][1], mod.BOOST_SPEED, rel_tol=1e-12)
    assert math.isclose(out["vel"][0], 0.0, abs_tol=1e-12)


# --- 修复 4：摩擦按接触冲量 ------------------------------------------------

def test_wall_reflects_once_and_does_not_reapply():
    vel = (-12.0, 5.0)
    normal = (1.0, 0.0)
    first = mod.friction_impulse(vel, normal)
    assert first["contact"] is True
    assert first["normal_impulse"] > 0
    # 反射后法向速度朝外。
    assert first["velocity"][0] > 0
    # 再次调用（已无入侵速度）：零冲量，绝不逐帧扣速。
    second = mod.friction_impulse(first["velocity"], normal)
    assert second["contact"] is False
    assert second["normal_impulse"] == 0.0
    assert second["friction_impulse"] == 0.0


def test_friction_never_reverses_tangential_velocity():
    out = mod.friction_impulse((-8.0, 2.0), (1.0, 0.0))
    # 切向（y）速度符号保持不变，只是被库仑摩擦削弱。
    assert out["velocity"][1] >= 0.0
    assert out["velocity"][1] <= 2.0 + 1e-12


def test_friction_proportional_to_normal_impulse():
    gentle = mod.friction_impulse((-2.0, 2.0), (1.0, 0.0))
    hard = mod.friction_impulse((-20.0, 2.0), (1.0, 0.0))
    assert hard["normal_impulse"] > gentle["normal_impulse"]
    assert abs(hard["friction_impulse"]) >= abs(gentle["friction_impulse"])


# --- 修复 5：状态写入快照 --------------------------------------------------

def test_snapshot_contains_drift_state_and_roundtrips():
    state = mod.new_kart_state(
        drift_accum=2.37, spark_level=2, pending_boost=True,
        boost_steps=12, drifting=True,
    )
    snap = mod.state_in_snapshot(state, seq=90)
    for field in ("drift_accum", "spark_level", "pending_boost", "boost_steps"):
        assert field in snap
    assert snap["seq"] == 90

    restored = mod.restore_from_snapshot(snap)
    assert restored["drift_accum"] == 2.37
    assert restored["spark_level"] == 2
    assert restored["pending_boost"] is True


def test_snapshot_is_independent_copy():
    state = mod.new_kart_state(pos=[1.0, 2.0])
    snap = mod.state_in_snapshot(state, seq=1)
    state["pos"][0] = 999.0
    state["drift_accum"] = 5.0
    assert snap["pos"] == [1.0, 2.0]
    assert snap["drift_accum"] == 0.0


# --- 修复 6：特效随状态 ----------------------------------------------------

def test_fx_emits_one_event_per_level_and_fills_gap_on_frame_drop():
    # 上一帧蓝火(1)，掉帧后状态已是紫火(3)：补播 2->3，不直接跳。
    state = mod.new_kart_state(spark_level=3, last_spark_level=1)
    fx = mod.fx_follow_state(state)
    assert fx["play_queue"] == [2, 3]
    assert fx["color"] == "purple"
    assert "sfx_spark_orange" in fx["sound_events"]
    assert "sfx_spark_purple" in fx["sound_events"]


def test_fx_silent_when_level_unchanged():
    state = mod.new_kart_state(spark_level=2, last_spark_level=2)
    fx = mod.fx_follow_state(state)
    assert fx["sound_events"] == []
    assert fx["play_queue"] == []


def test_fx_no_particles_at_level_zero():
    fx = mod.fx_follow_state(mod.new_kart_state())
    assert fx["particles"] == [] and fx["color"] == "none"


# --- 端到端管线 ------------------------------------------------------------

def _turning_input(i: int, device: str) -> dict:
    """持续过弯脚本：目标方向逐帧旋转；键盘量化到 8 向，手柄连续。"""
    angle = i * 0.05
    if device == "keyboard":
        quantized = round(angle / (math.pi / 4)) * (math.pi / 4)
        raw = (round(math.cos(quantized)), round(math.sin(quantized)))
    else:
        raw = (math.cos(angle), math.sin(angle))
    return {"device": device, "raw": raw, "buttons": {"drift": i < 120}}


def test_determinism_self_check():
    report = mod.determinism(60)
    assert report["deterministic"] is True


def test_keyboard_and_gamepad_accumulate_identically_through_corner():
    def run(device):
        race = mod.start_race(1)
        for i in range(120):
            race = mod.tick_kart(race, 0, _turning_input(i, device))
        st = race["karts"]["0"]
        return st["drift_accum"], st["spark_level"]

    assert run("keyboard") == run("gamepad")


def test_full_pipeline_audit_clean():
    race = mod.start_race(2)
    for i in range(120):
        race = mod.tick_kart(race, i % 2, _turning_input(i, "gamepad"))
    assert mod.validate_drift(race)["ok"] is True
    assert mod.audit(race)["ok"] is True
    view = mod.present(race)
    assert view["frame"] == 120 and set(view["karts"]) == {"0", "1"}
    # 持续过弯应攒出火花等级，且至少落过一个包含蓄力字段的快照。
    assert mod.metrics(race)["max_spark_level"] >= 1
    assert race["snapshots"]
    assert "drift_accum" in race["snapshots"][0]
    assert "spark_level" in race["snapshots"][0]


def test_reconnect_restores_charge_without_orphan_fx():
    race = mod.start_race(1)
    for i in range(120):
        race = mod.tick_kart(race, 0, _turning_input(i, "gamepad"))
    snap = race["snapshots"][-1]
    restored = mod.restore_from_snapshot(snap)
    # 蓄力完整恢复，表现层由状态重建（不会残留与状态不符的特效）。
    assert restored["drift_accum"] == snap["drift_accum"]
    assert restored["spark_level"] == snap["spark_level"]
    fx = mod.fx_follow_state(restored)
    assert fx["level"] == restored["spark_level"]
    assert fx["sound_events"] == []  # 等级未变化 -> 无孤儿音效


def test_fallback_never_raises_and_returns_valid_race():
    safe = mod.fallback({"frame": 7, "karts": {"0": {"drift_accum": -9}}})
    assert mod.validate_drift(safe)["ok"] is True


def test_scalar_smoke_inputs_all_return_non_none():
    # 与仓库内置冒烟测试同形态：单标量入参也不能抛异常。
    for name in (
        "input_normalize", "level_by_accum", "boost_delayed_step",
        "friction_impulse", "state_in_snapshot", "fx_follow_state",
        "load_track", "start_race", "tick_kart", "present",
        "validate_drift", "metrics", "audit", "fallback", "determinism",
    ):
        assert getattr(mod, name)(1) is not None
