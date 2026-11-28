"""卡丁车漂移蓄力分级 —— 确定性物理 / 表现模块。

修复的六个缺陷与函数对应关系：

1. ``input_normalize``   输入归一化：键盘 8 向离散值与手柄连续摇杆统一成
   单位向量（含死区、幅值钳制），使同一弯道在不同设备下产生相同的漂移累积。
2. ``level_by_accum``    火花等级由漂移“累积量”单调决定，而不是按客户端帧
   事件切换；掉帧时只会得到当前累积量对应的等级，不会跨级跳变。
3. ``boost_delayed_step`` 喷火（boost）延后一个物理步生效，使用该步提交后
   的新朝向，而不是松键那一帧尚未提交的旧朝向，避免出弯被推向内侧。
4. ``friction_impulse``  贴墙摩擦按本次碰撞的接触冲量（库仑摩擦）计算，
   替代每帧重复扣速，避免车辆卡进护栏。
5. ``state_in_snapshot`` 漂移累积、火花等级等蓄力状态写入快照，重连后可恢复。
6. ``fx_follow_state``   音效与粒子完全由当前状态派生，仅在等级真正变化时
   触发一次，掉帧不会跳过中间火花。

模块其余函数（``load_track`` …… ``determinism``）把上述原语串成一条
赛道加载 → 开局 → 逐帧推进 → 表现 → 校验/审计的确定性管线。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 可调常量（集中存放，物理与表现共用同一份阈值）
# ---------------------------------------------------------------------------

FIXED_DT = 1.0 / 60.0          # 固定物理步长（秒）
DRIFT_RATE = 1.0               # 漂移累积速率：每秒满舵累积 1 个单位
TURN_RATE_GRIP = 2.2           # 抓地转向率（弧度/秒）
TURN_RATE_DRIFT = 1.6          # 漂移转向率（弧度/秒，故意更慢以维持侧滑角）
CRUISE_SPEED = 14.0            # 常规巡航速度（单位/秒）
GRIP_ALIGN = 6.0               # 抓地时速度方向对齐车头的速率
DRIFT_ALIGN = 1.2              # 漂移时速度方向对齐速率（低=侧滑明显）
STICK_DEADZONE = 0.12          # 手柄摇杆死区
STICK_MAX = 1.0                # 摇杆幅值钳制上限

# 火花等级阈值（累积量单位与 DRIFT_RATE 对齐，可理解为“满舵秒数”）
LEVEL_THRESHOLDS = (0.5, 1.5, 3.0)
# 等级 -> 火花颜色
SPARK_COLORS = {0: "none", 1: "blue", 2: "orange", 3: "purple"}

BOOST_SPEED = 22.0             # 喷火速度（单位/秒）
BOOST_STEPS = 45               # 喷火持续物理步（45/60 = 0.75s）

WALL_RESTITUTION = 0.35        # 墙面法向恢复系数
WALL_FRICTION = 0.45           # 墙面库仑摩擦系数（切向冲量 / 法向冲量）

SNAPSHOT_FIELDS = (
    "pos",
    "vel",
    "heading",
    "drifting",
    "drift_accum",
    "spark_level",
    "pending_boost",
    "boost_steps",
)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _vec2(value: Any) -> Optional[Tuple[float, float]]:
    """尽量把入参解释成 (x, y)；无法解释时返回 None。"""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if "x" in value and "y" in value:
            return _as_float(value["x"]), _as_float(value["y"])
        if "raw" in value:
            return _vec2(value["raw"])
        return None
    if isinstance(value, (str, bytes)):
        return None
    try:
        seq = list(value)
    except TypeError:
        return None
    if len(seq) < 2:
        return None
    return _as_float(seq[0]), _as_float(seq[1])


def _wrap_angle(angle: float) -> float:
    """归一化到 (-pi, pi]。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _heading_vec(heading: float) -> Tuple[float, float]:
    return math.cos(heading), math.sin(heading)


def _angle_between(vec: Tuple[float, float], heading: float) -> float:
    """输入方向与车头朝向的有符号夹角（弧度，(-pi, pi]）。"""
    vx, vy = vec
    mag = math.hypot(vx, vy)
    if mag <= 1e-12:
        return 0.0
    vx, vy = vx / mag, vy / mag
    hx, hy = _heading_vec(heading)
    dot = max(-1.0, min(1.0, vx * hx + vy * hy))
    cross = hx * vy - hy * vx          # 正=向左
    return _wrap_angle(math.atan2(cross, dot))


def _norm(vx: float, vy: float) -> Tuple[float, float]:
    mag = math.hypot(vx, vy)
    if mag <= 1e-12:
        return 0.0, 0.0
    return vx / mag, vy / mag


def new_kart_state(**overrides: Any) -> Dict[str, Any]:
    """构造一辆车的完整物理状态（dict，便于快照序列化）。"""
    state: Dict[str, Any] = {
        "pos": [0.0, 0.0],
        "vel": [0.0, 0.0],
        "heading": 0.0,
        "drifting": False,
        "drift_accum": 0.0,
        "spark_level": 0,
        "pending_boost": False,       # 松键已发生、等待下一步生效
        "boost_steps": 0,             # 剩余喷火车帧数
        "last_spark_level": 0,        # 上一帧表现层看到的等级
    }
    for key, value in overrides.items():
        state[key] = value
    return state


# ---------------------------------------------------------------------------
# 修复 1：输入归一化
# ---------------------------------------------------------------------------

def input_normalize(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """把任意设备的原始输入归一化成单位转向向量。

    接受的形态：
      * 两个标量：``input_normalize(x, y)``
      * 序列：``input_normalize((x, y))``
      * dict：``{"device": "keyboard"|"gamepad", "raw": (x, y),
                 "buttons": {"drift": bool}}``

    键盘只有 8 个离散方向（-1/0/1），手柄是连续值；归一化后两者都得到
    幅值 ≤ 1 的向量，对角方向被缩放为单位圆上的点（而不是 (1,1) 这种
    幅值 sqrt(2) 的点），手柄还要经过死区与钳制。返回结构同时给出
    归一化向量、原始幅值与漂移键状态，供后续物理步使用。
    """
    device = kwargs.get("device")
    drift_held = bool(kwargs.get("drift", False))
    raw: Optional[Tuple[float, float]] = None

    if len(args) >= 2:
        raw = (_as_float(args[0]), _as_float(args[1]))
    elif len(args) == 1:
        arg = args[0]
        if isinstance(arg, Mapping):
            device = device or arg.get("device")
            buttons = arg.get("buttons") or {}
            if isinstance(buttons, Mapping):
                drift_held = drift_held or bool(buttons.get("drift"))
            raw = _vec2(arg)
        else:
            raw = _vec2(arg)

    # 冒烟/退化入参（例如单个标量）：视为中性输入，不抛异常。
    if raw is None:
        return {
            "device": device or "unknown",
            "x": 1.0,
            "y": 0.0,
            "magnitude": 0.0,
            "drift": drift_held,
        }

    x, y = raw
    device = device or "gamepad"
    magnitude = math.hypot(x, y)

    if device == "keyboard":
        # 离散方向先压回 -1/0/1，再做对角归一化。
        x = float(0 if x == 0 else (1.0 if x > 0 else -1.0))
        y = float(0 if y == 0 else (1.0 if y > 0 else -1.0))
        nx, ny = _norm(x, y)
        out_mag = math.hypot(nx, ny)
    else:
        # 手柄：死区 -> 幅值钳制 -> 归一化。
        if magnitude <= STICK_DEADZONE:
            nx, ny, out_mag = 0.0, 0.0, 0.0
        else:
            clamped = min(magnitude, STICK_MAX)
            nx = x / magnitude * clamped
            ny = y / magnitude * clamped
            out_mag = clamped
            ux, uy = _norm(nx, ny)
            nx, ny = ux, uy

    return {
        "device": device,
        "x": nx,
        "y": ny,
        "magnitude": out_mag,
        "drift": drift_held,
    }


# ---------------------------------------------------------------------------
# 修复 2：等级按累积量
# ---------------------------------------------------------------------------

def level_by_accum(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """由漂移累积量单调地决定火花等级。

    等级只取决于当前累积量与阈值（``LEVEL_THRESHOLDS``），与客户端帧率、
    帧事件无关：
      * accum < 0.5  -> 0 无火花
      * 0.5 ~ 1.5    -> 1 蓝火
      * 1.5 ~ 3.0    -> 2 橙火
      * >= 3.0       -> 3 紫火

    掉帧时直接从累积量重算，可能一次跨两级，但这是累积量的真实结果；
    表现层（见 ``fx_follow_state``）负责把跨级补成逐级播放，不会在视觉上
    从蓝火直接变紫火。
    """
    thresholds = kwargs.get("thresholds", LEVEL_THRESHOLDS)
    accum: Optional[float] = None
    prev_level: Optional[int] = None

    if len(args) == 1 and isinstance(args[0], Mapping):
        payload = args[0]
        accum = _as_float(payload.get("drift_accum", payload.get("accum", 0.0)))
        prev_level = payload.get("spark_level")
        thresholds = payload.get("thresholds", thresholds)
    elif len(args) >= 1:
        accum = _as_float(args[0])
    if accum is None:
        accum = 0.0

    level = 0
    for threshold in thresholds:
        if accum >= threshold:
            level += 1

    changed = prev_level is not None and level != int(prev_level)
    return {
        "drift_accum": accum,
        "spark_level": level,
        "color": SPARK_COLORS[level],
        "changed": changed,
    }


# ---------------------------------------------------------------------------
# 修复 3：加速延后一步
# ---------------------------------------------------------------------------

def boost_delayed_step(state: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """推进一个物理步，保证喷火比松键晚一个物理步、并沿新朝向加速。

    缺陷行为：松开漂移键的同一帧立刻喷火，但该帧物理步尚未提交，加速
    方向沿用上一帧朝向，车出弯时被推向弯道内侧。

    修复行为（两阶段）：
      * 松键当帧：只置 ``pending_boost=True``，本帧不产生加速；
      * 下一物理步：朝向已随本步积分提交，再用**新朝向**施加喷火速度。

    ``state`` 为 ``new_kart_state`` 风格的 dict；关键字 ``released`` 表示
    本帧是否松开漂移键。``integrate=False`` 时调用方已自行完成位置/朝向
    积分（如 ``tick_kart``），本函数只处理喷火时序。返回新的 state。
    """
    dt = _as_float(kwargs.get("dt"), FIXED_DT)
    integrate = bool(kwargs.get("integrate", True))
    released = bool(kwargs.get("released", False))
    if args and isinstance(args[0], bool):
        released = args[0]

    # 退化入参（冒烟测试的标量）：返回一个中性状态而不是抛异常。
    if not isinstance(state, Mapping):
        neutral = new_kart_state()
        neutral["pending_boost"] = False
        neutral["boost_applied_this_step"] = False
        return neutral

    cur = dict(state)
    cur["pos"] = list(cur.get("pos", (0.0, 0.0)))
    cur["vel"] = list(cur.get("vel", (0.0, 0.0)))
    cur["heading"] = _as_float(cur.get("heading", 0.0))
    cur["pending_boost"] = bool(cur.get("pending_boost", False))
    cur["boost_steps"] = int(cur.get("boost_steps", 0))

    # 1) 先提交本物理步。独立调用时按速度方向积分朝向与位置；
    #    integrate=False（tick_kart 内）说明朝向/位置已由调用方提交，
    #    这里直接采用提交后的新朝向，保证喷火方向永远不落后一帧。
    vx, vy = cur["vel"]
    if integrate:
        speed = math.hypot(vx, vy)
        if speed > 1e-9:
            cur["heading"] = math.atan2(vy, vx)
        cur["pos"][0] += vx * dt
        cur["pos"][1] += vy * dt
    hx, hy = _heading_vec(cur["heading"])

    # 2) 上一步挂起的喷火在本步生效，方向用“提交后”的新朝向。
    boost_applied = False
    if cur["pending_boost"]:
        cur["vel"] = [hx * BOOST_SPEED, hy * BOOST_SPEED]
        cur["pending_boost"] = False
        cur["boost_steps"] = BOOST_STEPS
        boost_applied = True
        # 喷火消费蓄力：累积清零，等级随累积量同步归零。
        cur["drift_accum"] = 0.0
        cur["spark_level"] = 0
    elif cur["boost_steps"] > 0:
        # 喷火持续期：沿当前朝向维持目标速度。
        cur["vel"] = [hx * BOOST_SPEED, hy * BOOST_SPEED]
        cur["boost_steps"] -= 1

    # 3) 本帧松键只登记，加速最早下一个物理步才发生（关键：延后一步）。
    if released:
        cur["pending_boost"] = True

    cur["boost_applied_this_step"] = boost_applied
    cur["boost_dir"] = [hx, hy]
    return cur


# ---------------------------------------------------------------------------
# 修复 4：摩擦按接触冲量
# ---------------------------------------------------------------------------

def friction_impulse(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """按碰撞接触冲量计算墙面反射速度与库仑摩擦冲量。

    缺陷行为：撞墙把车顶回赛道后，贴墙每帧重复按固定比例扣速，车辆卡在
    护栏里出不来。

    修复行为：冲量只在“本次接触”发生时计算一次——
      * 法向冲量 ``jn`` 抵消入侵速度并按恢复系数反弹；
      * 切向摩擦冲量 ``jt = -mu * jn``（库仑摩擦，方向与切向速度相反）；
      * 已经离开墙面（法向速度朝外）时冲量为 0，不再逐帧扣速。

    入参形态：``friction_impulse(velocity, normal, restitution=..., mu=...)``，
    其中 ``normal`` 为墙面指向赛道的单位法向量。
    """
    restitution = _as_float(kwargs.get("restitution"), WALL_RESTITUTION)
    mu = _as_float(kwargs.get("mu", kwargs.get("friction")), WALL_FRICTION)

    vel = kwargs.get("vel", kwargs.get("velocity"))
    normal = kwargs.get("normal", kwargs.get("n"))

    if len(args) >= 1 and vel is None:
        vel = args[0]
    if len(args) >= 2 and normal is None:
        normal = args[1]

    v = _vec2(vel)
    n = _vec2(normal)

    # 退化入参：零冲量。
    if v is None or n is None:
        return {
            "normal_impulse": 0.0,
            "friction_impulse": 0.0,
            "velocity": [0.0, 0.0],
            "contact": False,
        }

    n = _norm(*n)
    if n == (0.0, 0.0):
        n = (1.0, 0.0)
    nx, ny = n
    vx, vy = v
    vn = vx * nx + vy * ny                    # 法向速度（负=撞向墙）

    if vn >= 0.0:
        # 没有入侵速度：不产生接触冲量，绝不逐帧摩擦。
        return {
            "normal_impulse": 0.0,
            "friction_impulse": 0.0,
            "velocity": [vx, vy],
            "contact": False,
        }

    tx, ty = -ny, nx                          # 切向单位向量
    vt = vx * tx + vy * ty

    # 单位质量冲量：法向抵消 + 恢复反弹；切向库仑摩擦，且不能让切向速度反向。
    jn = -(1.0 + restitution) * vn
    jt = max(-mu * jn, -abs(vt)) if vt >= 0 else min(mu * jn, abs(vt))

    new_vx = vx + jn * nx + jt * tx
    new_vy = vy + jn * ny + jt * ty

    # 数值保护：反射后法向速度必须朝外，杜绝重新嵌入护栏。
    if new_vx * nx + new_vy * ny < 0.0:
        push = -(new_vx * nx + new_vy * ny)
        new_vx += push * nx
        new_vy += push * ny

    return {
        "normal_impulse": jn,
        "friction_impulse": jt,
        "velocity": [new_vx, new_vy],
        "contact": True,
    }


# ---------------------------------------------------------------------------
# 修复 5：状态写入快照
# ---------------------------------------------------------------------------

def state_in_snapshot(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """把漂移蓄力相关状态写进网络快照。

    缺陷行为：重连只恢复最近快照的位置/速度，漂移累积与火花等级没进快照，
    回来时蓄力清零但喷火特效还挂着。修复后 ``SNAPSHOT_FIELDS`` 中的全部
    字段（含 ``drift_accum``、``spark_level``、``pending_boost`` 等）都会
    被序列化，且只做白名单拷贝，避免把临时表现字段发上线。
    """
    state = args[0] if args else kwargs.get("state", kwargs)
    seq = kwargs.get("seq", kwargs.get("sequence"))
    if len(args) >= 2 and seq is None:
        seq = args[1]

    if not isinstance(state, Mapping):
        # 退化入参：返回一份中性空快照。
        snap = {field: _snapshot_default(field) for field in SNAPSHOT_FIELDS}
        snap["seq"] = seq
        return snap

    snap: Dict[str, Any] = {}
    for field in SNAPSHOT_FIELDS:
        if field in state:
            value = state[field]
            # 列表/嵌套结构做拷贝，快照与活动状态互不别名。
            if isinstance(value, list):
                value = list(value)
            elif isinstance(value, dict):
                value = dict(value)
            snap[field] = value
        else:
            snap[field] = _snapshot_default(field)
    snap["seq"] = seq
    return snap


def _snapshot_default(field: str) -> Any:
    if field in ("pos", "vel"):
        return [0.0, 0.0]
    if field == "heading":
        return 0.0
    if field in ("drifting", "pending_boost"):
        return False
    if field in ("drift_accum",):
        return 0.0
    if field in ("spark_level", "boost_steps"):
        return 0
    return None


def restore_from_snapshot(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    """``state_in_snapshot`` 的逆操作：重连后从快照完整恢复蓄力状态。"""
    state = new_kart_state()
    for field in SNAPSHOT_FIELDS:
        if field in snapshot:
            state[field] = snapshot[field]
    state["last_spark_level"] = state["spark_level"]
    return state


# ---------------------------------------------------------------------------
# 修复 6：特效随状态
# ---------------------------------------------------------------------------

def fx_follow_state(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """由当前权威状态派生音效/粒子，只在等级真正变化时触发一次。

    缺陷行为：火花切换的音效与粒子挂在客户端帧事件上，掉帧时等级跳两级、
    中间火花被跳过。修复后表现层每帧从 ``spark_level`` 重算：
      * 颜色/粒子完全跟随状态；
      * 若相对上次播放跨了 N 级，把中间等级补成一个有序播放队列，逐级
        播放，蓝火不会直接跳到紫火；
      * 音效事件只在边界产生一次，无等级变化时返回空事件。
    """
    state = args[0] if args else kwargs.get("state", kwargs)

    if not isinstance(state, Mapping):
        return {
            "color": SPARK_COLORS[0],
            "particles": [],
            "sound_events": [],
            "play_queue": [],
            "level": 0,
        }

    level_info = level_by_accum(state)
    level = int(state.get("spark_level", level_info["spark_level"]))
    prev = int(state.get("last_spark_level", level))

    color = SPARK_COLORS.get(level, "none")
    particles = [] if level == 0 else [f"spark_{color}"]

    # 跨级时补齐中间等级，逐级播放。
    queue: List[int] = []
    if level > prev:
        queue = list(range(prev + 1, level + 1))
    elif level < prev:
        queue = list(range(prev - 1, level - 1, -1))

    sound_events = [f"sfx_spark_{SPARK_COLORS[mid]}" for mid in queue]
    return {
        "color": color,
        "particles": particles,
        "sound_events": sound_events,
        "play_queue": queue,
        "level": level,
    }


# ---------------------------------------------------------------------------
# 管线函数：赛道 -> 开局 -> 逐帧 -> 表现 -> 校验/审计
# ---------------------------------------------------------------------------

def load_track(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """加载赛道几何（封闭多边形内环 + 检查点）。

    纯确定性：无随机数。。标量入参被视作赛道编号，返回一条派生赛道。
    """
    if args and isinstance(args[0], Mapping):
        payload = args[0]
        name = payload.get("name", "track")
        loops = int(payload.get("loops", 1))
        scale = _as_float(payload.get("scale"), 1.0)
    else:
        seed = int(args[0]) if args else int(kwargs.get("seed", 0))
        name = kwargs.get("name", f"track_{seed}")
        loops = int(kwargs.get("loops", 1))
        scale = _as_float(kwargs.get("scale"), 1.0)

    # 确定性的椭圆闭环（半径随编号轻微变化，保证不同编号不同赛道）。
    variant = (int(kwargs.get("seed", args[0] if args else 0)) % 5)
    rx = (100.0 + 10.0 * variant) * scale
    ry = (60.0 + 6.0 * variant) * scale
    inner = [
        [rx * math.cos(2.0 * math.pi * i / 16),
         ry * math.sin(2.0 * math.pi * i / 16)]
        for i in range(16)
    ]
    checkpoints = [[rx, 0.0], [0.0, ry], [-rx, 0.0], [0.0, -ry]]
    return {
        "name": name,
        "loops": loops,
        "inner_wall": inner,
        "checkpoints": checkpoints,
        "start": [rx, 0.0],
        "start_heading": math.pi / 2.0,
    }


def start_race(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """按赛道与车辆数初始化一局比赛的权威状态。"""
    track = kwargs.get("track")
    if args and isinstance(args[0], Mapping) and "inner_wall" in args[0]:
        track = args[0]
    kart_count = kwargs.get("karts", kwargs.get("kart_count"))
    if kart_count is None:
        kart_count = args[0] if args and not isinstance(args[0], Mapping) else 2
    kart_count = max(1, int(kart_count))

    if track is None:
        track = load_track(0)

    karts: Dict[str, Dict[str, Any]] = {}
    for i in range(kart_count):
        st = new_kart_state()
        st["pos"] = [
            track["start"][0],
            track["start"][1] + i * 3.0,      # 发车格纵向错开
        ]
        st["heading"] = track["start_heading"]
        st["vel"] = list(_heading_vec(st["heading"]))
        st["kart_id"] = i
        karts[str(i)] = st

    return {
        "track": track,
        "karts": karts,
        "frame": 0,
        "finished": [],
        "snapshots": [],
    }


def tick_kart(race: Any, kart_id: Any = 0, raw_input: Any = None,
              **kwargs: Any) -> Dict[str, Any]:
    """推进一辆车一个固定物理步，串起全部六个修复原语。

    步骤：输入归一化 -> 漂移累积 -> 等级按累积量 -> 喷火延后一步 ->
    墙面接触冲量 -> 快照状态 -> 表现事件。返回更新后的整局状态。
    """
    if not isinstance(race, Mapping):
        # 退化入参：直接跑一个中性空局的一步。
        race = start_race(1)
        kart_id = 0
        raw_input = None

    race = {
        **race,
        "karts": {k: dict(v) for k, v in race["karts"].items()},
    }
    key = str(kart_id)
    state = dict(race["karts"][key])
    state["pos"] = list(state["pos"])
    state["vel"] = list(state["vel"])
    frame = int(race.get("frame", 0))
    dt = FIXED_DT

    # 1) 输入归一化（键盘 8 向离散值 / 手柄连续摇杆收敛到同一单位向量）。
    norm = input_normalize(raw_input, **kwargs) if raw_input is not None \
        else input_normalize((0.0, 0.0), **kwargs)

    prev_drifting = bool(state.get("drifting", False))
    drifting = bool(norm["drift"])
    state["drifting"] = drifting

    # 2) 转向输入改变车头朝向；漂移累积按本帧车头实际转角（过弯强度）增长。
    #    归一化保证同一弯道在键盘/手柄下转向轨迹相同 -> 累积量与设备无关。
    heading_delta = 0.0
    if norm["magnitude"] > 0.0:
        target_heading = math.atan2(norm["y"], norm["x"])
        steer_angle = _wrap_angle(target_heading - state["heading"])
        # 固定转向率：漂移中车头跟进更慢，维持侧滑与持续过弯。
        turn_rate = TURN_RATE_DRIFT if drifting else TURN_RATE_GRIP
        heading_delta = max(-turn_rate * dt,
                            min(turn_rate * dt, steer_angle))
        state["heading"] = _wrap_angle(state["heading"] + heading_delta)

    if drifting:
        # 蓄力 = 漂移中车头扫过的角度按满舵转向率归一化，单位即“满舵秒数”，
        # 与 LEVEL_THRESHOLDS 的标定一致。稳态过弯每帧都有转角，因此持续
        # 按住漂移过弯就能稳定攒级；直道行车间（转角≈0）不攒。
        state["drift_accum"] = (
            _as_float(state.get("drift_accum", 0.0))
            + abs(heading_delta) / TURN_RATE_DRIFT
        )
    # 松键后累积保留，直到喷火结算时由 boost_delayed_step 消费。

    # 2b) 速度积分：朝车头方向加速，速度方向按抓地/漂移状态以不同速率对齐。
    speed = math.hypot(*state["vel"])
    if state.get("boost_steps", 0) <= 0 and not state.get("pending_boost"):
        target_speed = CRUISE_SPEED if norm["magnitude"] > 0.0 else speed
        speed += (target_speed - speed) * min(1.0, GRIP_ALIGN * dt)
    if speed > 1e-9:
        vel_heading = math.atan2(state["vel"][1], state["vel"][0])
        align_rate = DRIFT_ALIGN if drifting else GRIP_ALIGN
        diff = _wrap_angle(state["heading"] - vel_heading)
        vel_heading += max(-align_rate * dt, min(align_rate * dt, diff))
        state["vel"] = [speed * math.cos(vel_heading),
                        speed * math.sin(vel_heading)]
    state["pos"][0] += state["vel"][0] * dt
    state["pos"][1] += state["vel"][1] * dt

    # 3) 等级只由累积量决定。
    level_info = level_by_accum(state)
    state["spark_level"] = level_info["spark_level"]

    # 4) 喷火延后一步：检测“漂移键松开”的下降沿。
    #    位置/朝向已在上面提交，boost 函数只负责挂起与下一步沿新朝向加速。
    released = prev_drifting and not drifting
    state = boost_delayed_step(state, released=released, dt=dt,
                               integrate=False)

    # 5) 墙面接触：赛道边界用简化的外框判定，接触才给冲量。
    track = race["track"]
    wall = _track_wall(track)
    contact = _wall_contact(state["pos"], state["vel"], wall)
    if contact is not None:
        imp = friction_impulse(state["vel"], contact["normal"])
        if imp["contact"]:
            state["vel"] = imp["velocity"]
            # 把车顶出墙体，保证下帧不再重复接触。
            state["pos"][0] += contact["normal"][0] * contact["penetration"]
            state["pos"][1] += contact["normal"][1] * contact["penetration"]
        state["last_contact_impulse"] = imp
    else:
        state["last_contact_impulse"] = {
            "normal_impulse": 0.0, "friction_impulse": 0.0, "contact": False,
        }

    # 6) 表现层跟随状态（含跨级补播）。
    fx = fx_follow_state(state)
    state["last_spark_level"] = state["spark_level"]
    state["fx"] = fx

    race["karts"][key] = state
    race["frame"] = frame + 1

    # 每 30 步落一个快照，蓄力字段完整写入。
    if race["frame"] % 30 == 0:
        race.setdefault("snapshots", []).append(
            state_in_snapshot(state, seq=race["frame"])
        )
    return race


def _track_wall(track: Mapping[str, Any]) -> Dict[str, float]:
    """把赛道多边形近似成轴向外框，供确定性接触判定使用。"""
    xs = [p[0] for p in track["inner_wall"]]
    ys = [p[1] for p in track["inner_wall"]]
    return {
        "min_x": min(xs), "max_x": max(xs),
        "min_y": min(ys), "max_y": max(ys),
    }


def _wall_contact(pos: Sequence[float], vel: Sequence[float],
                  wall: Mapping[str, float]) -> Optional[Dict[str, Any]]:
    x, y = pos
    vx, vy = vel
    if x < wall["min_x"]:
        return {"normal": (1.0, 0.0), "penetration": wall["min_x"] - x}
    if x > wall["max_x"]:
        return {"normal": (-1.0, 0.0), "penetration": x - wall["max_x"]}
    if y < wall["min_y"]:
        return {"normal": (0.0, 1.0), "penetration": wall["min_y"] - y}
    if y > wall["max_y"]:
        return {"normal": (0.0, -1.0), "penetration": y - wall["max_y"]}
    return None


def present(race: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """把权威状态投影成客户端表现帧（纯函数，可在重连后无损重建）。"""
    if not isinstance(race, Mapping):
        return {"frame": 0, "karts": {}}
    view: Dict[str, Any] = {"frame": race.get("frame", 0), "karts": {}}
    for key, state in race.get("karts", {}).items():
        fx = fx_follow_state(state)
        view["karts"][key] = {
            "pos": list(state["pos"]),
            "heading": state["heading"],
            "spark_level": state["spark_level"],
            "fx": fx,
            "boosting": state.get("boost_steps", 0) > 0
            or state.get("pending_boost", False),
        }
    return view


def validate_drift(race: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """校验漂移/蓄力状态不变量，返回违规列表（空列表=合法）。"""
    violations: List[str] = []
    if not isinstance(race, Mapping):
        return {"ok": True, "violations": violations}
    for key, state in race.get("karts", {}).items():
        accum = _as_float(state.get("drift_accum"))
        level = int(state.get("spark_level", 0))
        if accum < 0.0:
            violations.append(f"{key}: negative drift_accum {accum}")
        expected = level_by_accum(state)["spark_level"]
        if level != expected:
            violations.append(
                f"{key}: spark_level {level} != accum-derived {expected}"
            )
        if level < 0 or level > len(LEVEL_THRESHOLDS):
            violations.append(f"{key}: spark_level out of range: {level}")
        if state.get("pending_boost") and state.get("boost_steps", 0) > 0:
            violations.append(f"{key}: pending boost while already boosting")
    return {"ok": not violations, "violations": violations}


def metrics(race: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """汇总一局比赛的可观测指标。"""
    if not isinstance(race, Mapping):
        return {"frame": 0, "karts": 0, "max_spark_level": 0,
                "boosts": 0, "wall_contacts": 0}
    max_level = 0
    boosts = 0
    contacts = 0
    for state in race.get("karts", {}).values():
        max_level = max(max_level, int(state.get("spark_level", 0)))
        if state.get("boost_steps", 0) > 0 or state.get("pending_boost"):
            boosts += 1
        if state.get("last_contact_impulse", {}).get("contact"):
            contacts += 1
    return {
        "frame": race.get("frame", 0),
        "karts": len(race.get("karts", {})),
        "max_spark_level": max_level,
        "boosts": boosts,
        "wall_contacts": contacts,
    }


def audit(race: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """综合审计：结构校验 + 快照可恢复性 + 表现一致性。"""
    report = {"ok": True, "checks": []}

    def record(name: str, ok: bool, detail: str = "") -> None:
        report["checks"].append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            report["ok"] = False

    if not isinstance(race, Mapping):
        record("race_shape", False, "not a race mapping")
        return report
    record("race_shape", True, f"{len(race.get('karts', {}))} karts")

    validation = validate_drift(race)
    record("drift_invariants", validation["ok"],
           ";".join(validation["violations"]))

    for snap in race.get("snapshots", []):
        missing = [f for f in ("drift_accum", "spark_level") if f not in snap]
        record("snapshot_fields", not missing,
               f"seq={snap.get('seq')} missing={missing}")
        restored = restore_from_snapshot(snap)
        consistent = (
            restored["drift_accum"] == snap["drift_accum"]
            and restored["spark_level"] == snap["spark_level"]
        )
        record("snapshot_restore", consistent, f"seq={snap.get('seq')}")

    view = present(race)
    record("present_build", bool(view["karts"]) or not race.get("karts"),
           f"frame={view['frame']}")
    return report


def fallback(race: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """异常输入下的安全兜底：返回合法的中性比赛状态，绝不抛异常。"""
    if isinstance(race, Mapping) and "karts" in race:
        safe = {**race, "karts": {}}
        for key, state in race["karts"].items():
            clean = new_kart_state()
            for field in SNAPSHOT_FIELDS:
                if field in state:
                    clean[field] = state[field]
            # 清洗非法值：累积量非负，等级由累积量重算，计时字段非负。
            clean["drift_accum"] = max(0.0, _as_float(clean["drift_accum"]))
            clean["spark_level"] = level_by_accum(clean)["spark_level"]
            clean["boost_steps"] = max(0, int(clean["boost_steps"]))
            clean["last_spark_level"] = clean["spark_level"]
            clean["kart_id"] = state.get("kart_id")
            safe["karts"][key] = clean
        safe["frame"] = int(race.get("frame", 0))
        safe.setdefault("snapshots", [])
        return safe
    return start_race(1)


def determinism(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """确定性自检：同一条输入脚本跑两遍，状态必须逐字段相等。"""
    steps = int(kwargs.get("steps", args[0] if args else 30))
    steps = max(1, min(steps, 600))

    def run() -> Dict[str, Any]:
        race = start_race(1)
        for i in range(steps):
            # 固定过弯脚本：设备标签轮换以验证归一化后逐设备等效。
            angle = i * 0.05
            device = "keyboard" if i % 2 == 0 else "gamepad"
            if device == "keyboard":
                quantized = round(angle / (math.pi / 4)) * (math.pi / 4)
                raw_vec = (round(math.cos(quantized)),
                           round(math.sin(quantized)))
            else:
                raw_vec = (math.cos(angle), math.sin(angle))
            raw = {
                "device": device,
                "raw": raw_vec,
                "buttons": {"drift": True},
            }
            race = tick_kart(race, 0, raw)
        return race

    first = run()
    second = run()
    equal = _stable_repr(first) == _stable_repr(second)
    return {
        "deterministic": equal,
        "steps": steps,
        "frame": first.get("frame"),
        "fingerprint": _stable_repr(first),
    }


def _stable_repr(obj: Any) -> str:
    """顺序稳定的序列化字符串，用于确定性比对。"""
    if isinstance(obj, Mapping):
        return "{" + ",".join(
            f"{k}:{_stable_repr(obj[k])}" for k in sorted(obj)
        ) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_stable_repr(v) for v in obj) + "]"
    if isinstance(obj, float):
        return f"{obj:.12g}"
    return repr(obj)
