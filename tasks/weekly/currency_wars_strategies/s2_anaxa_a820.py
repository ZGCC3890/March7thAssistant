"""货币战争 · 那刻夏（A820）。"""
from __future__ import annotations

from collections import Counter
from collections.abc import Set
from dataclasses import dataclass, replace
import re

from tasks.weekly import currency_wars_driver as model
from tasks.weekly.currency_wars_strategies import _formation as formation
from tasks.weekly.currency_wars_strategies import _guide_policy as guide
from tasks.weekly.currency_wars_strategies import _shop as shop_rules
from tasks.weekly.currency_wars_strategies._anaxa_serval_policy import (
    AnaxaServalPolicy, _move_plan,
)
from tasks.weekly.currency_wars_strategies._guide_policy import halo_effect_score, lineup_event
from tasks.weekly.currency_wars_strategies._autonomous import RecommendedEquipmentRunner

DISPLAY_NAME = "那刻夏（A820）"
ORDER = 20
VISIBLE = True
VERIFY_SAVED_MODE = True
MODE_AWARE = True
A820_ENVIRONMENT_SCORES = {
    "梦境交织邀请": 78, "连击概念股": 73, "红钻贵族": 70, "火药味": 66,
    "蓝钻贵族": 58, "进化算法": 64, "人身意外险": 62, "增发货币": 57,
    "光环采购": 60, "提前登场": 49, "策略大师": 52,
}
A820_UNSAFE_HALOS = frozenset(("闭关", "意志传承", "替罪羊", "风眼骑士", "共生战衣",
                             "薪火相传", "炼金术", "枯海行者", "乱披风拳法", "救世主"))
A820_GIANTS = frozenset((model.BACK_LEAD, "花火", "藿藿", "符玄", "缇宝"))
A820_GARDEN = frozenset((model.CORE, model.EVERNIGHT, "海瑟音", "万敌", "赛飞儿", "风堇", "阿格莱雅"))
A820_GARDEN_COMPANIONS = {
    "努努斯": model.CORE, "车厘比斯": "风堇", "胶糖卷": model.EVERNIGHT, "咕噜鱼儿": "海瑟音",
    "蜜果羹": "万敌", "猫咪神偷": "赛飞儿", "燕麦粥": "阿格莱雅",
}
A820_LATE_RECRUITS = {"风堇": (True, True), "寒鸦": (False, True),
                      "昔涟": (True, False), "千冶·刃": (True, True)}
A820_ENDGAME = frozenset((model.CORE, model.BACK_LEAD, "花火", "星期日", "知更鸟", *A820_LATE_RECRUITS))
A820_GUIDE_COMBO = frozenset((model.CORE, model.BACK_LEAD, "星期日", "白露", "寒鸦"))
A820_EMBLEMS = {
    "连击星徽": (model.COMBO_MEMBERS, (2, 4, 6, 8)),
    "奇兽花园星徽": (A820_GARDEN, (3,)),
    "小小巨人星徽": (A820_GIANTS, (2, 4, 6)),
}
# 只保留 A820 原有候选和同分时的枚举顺序。材料由统一配方提供。
A820_CRAFT_TARGETS = (*model.S2_RECIPES.values(), model.DREAM_EMBLEM, "奇兽花园星徽", "小小巨人星徽", "连击星徽")
A820_CORE_GEAR = ("火力风暴潮", "反螺旋舞步")
A820_CORE_RECIPES = {item: Counter(parts) for item in A820_CORE_GEAR for parts in model.recipes_for(item)}
A820_GUIDE_LOADOUT = (
    ("那刻夏", model.DREAM_EMBLEM), ("那刻夏", A820_CORE_GEAR[0]), ("那刻夏", A820_CORE_GEAR[1]),
    ("昔涟", "永动机"), ("刻律德菈", "电磁弹射器"), ("花火", "蓄能帆"),
    ("风堇", "痛觉阻断芯片"), ("风堇", "痛觉阻断芯片"),
)
A820_GUIDE_RECIPES = {item: Counter(parts) for _, item in A820_GUIDE_LOADOUT for parts in model.recipes_for(item)}
A820_COMPONENT_ORDER = ("轮滑鞋", "生命之花", "折叠小刀", "光能电池", "量产型装甲", "和平手枪", "幸运星", "以太钻头")
A820_BACKUP_DAMAGE = {"高周波电锯", "冷笑话引擎", "碎星斩舰刀", "战场进化手册", "杀红眼", "光速螺旋桨", "追逐星辰"}
A820_TEMP_OUTPUTS = {"瓦尔特", "景元"}
A820_VANGUARD_GEAR = {"痛觉阻断芯片", "生命之环", "掩体生成枪", "很硬的甲", "光能盾牌", "绝对热量"}
A820_TEAM_STARTUP = {"动能激发剑", "流星飞翼"}
A820_UTILITY = {
    "刻律德菈": ("电磁弹射器", "蓄能帆", "星航履", "反重力皮靴", "胜利之旗"),
    "花火": ("蓄能帆", "反重力皮靴", "星航履", "电磁弹射器", "胜利之旗"),
    "昔涟": ("永动机", "蓄能帆", "星航履", "反重力皮靴"),
    "星期日": ("蓄能帆", "星航履", "反重力皮靴", "胜利之旗"),
    "寒鸦": ("蓄能帆", "反重力皮靴", "星航履", "胜利之旗"),
    "知更鸟": ("蓄能帆", "星航履", "反重力皮靴", "胜利之旗"),
    "知更鸟·晴歌": ("蓄能帆", "星航履", "胜利之旗"),
    "千冶·刃": ("胜利之旗", "蓄能帆", "星航履", "反重力皮靴"),
}

A820_SUPPLY_ITEMS = ("梦境交织星徽", "火力风暴潮", "红钻", "反螺旋舞步", "高周波电锯", "电磁弹射器", "轮滑鞋", "生命之花",
                     "折叠小刀", "痛觉阻断芯片", "蓄能帆", *guide.SUPPLY_ITEMS)
A820_EMBLEM_PREFERENCES = ("梦境交织星徽", "连击星徽", "奇兽花园星徽", "治疗星徽", "小小巨人星徽")

MODE_FRAME_OPTIONS = {"normal": model.FrameOptions(
    review_names=False, verify_gear_icons=True, read_inventory_cells=True, read_card_cost=False, verify_opening_cards=False,
    local_shop_names=A820_ENDGAME | A820_GUIDE_COMBO, environment_titles=frozenset(A820_ENVIRONMENT_SCORES),
    read_bench_cost=True, reuse_detail_roles=True, allow_offset_star=True, read_match_grade=True, read_encounter_icons=True,
)}
LINEUP = model.Lineup((model.CORE,), (model.CORE, "花火", "星期日", "昔涟", "知更鸟", model.BACK_LEAD),
                      (model.BACK_LEAD, "白露", "星期日", "赛飞儿", "万敌", "寒鸦", "风堇", model.EVERNIGHT, "千冶·刃", "知更鸟·晴歌",
                       "符玄", "藿藿"),
                      ((model.CORE, 3), (model.BACK_LEAD, 2), ("白露", 2), ("花火", 2), ("星期日", 2),
                       ("万敌", 2), ("赛飞儿", 2), ("寒鸦", 2), ("风堇", 2), ("昔涟", 2),
                       ("千冶·刃", 2), ("知更鸟", 2)),
                      frozenset((*model.FRONT_SUPPORT, "昔涟")), dancers=(model.CORE, "花火", model.EVERNIGHT))

# 超频模式沿用连击运营。这份配置随 A820 安装，可以单独使用。
OVERCLOCK_LINEUP = model.Lineup((model.CORE,),
                      (model.CORE, "花火", "知更鸟", "昔涟", "星期日", model.BACK_LEAD),
                      (model.BACK_LEAD, "寒鸦", "星期日", "风堇", "千冶·刃", "白露", "缇宝", "不死途"),
                      ((model.CORE, 3), (model.BACK_LEAD, 3), ("星期日", 2), ("寒鸦", 2), ("花火", 2)),
                      frozenset(("花火", "知更鸟", "昔涟", "星期日")),
                      halos=("逐日",), level_from=(1, 4), three_star_level=9, emblems=("梦境交织星徽",),
                      dancers=(model.CORE, "花火"), settle_with=("花火",), combo=frozenset((model.CORE, *model.COMBO_SUPPORT)),
                      combo_goal=4, key_supports=("昔涟", "知更鸟", "寒鸦", "风堇", "千冶·刃"),
                      guide_front=frozenset((model.BACK_LEAD,)), dragon_bond="连击")
MODE_PROFILES = {"overclock": ("连击那刻夏", OVERCLOCK_LINEUP, frozenset((model.CORE, "昔涟", model.BACK_LEAD)))}


A820_LOW_HP = 50
A820_CRITICAL_HP = 35
A820_INTEREST_CAPS = {"利息上调": 100, "开源节流": 90}
A820_COSTS = model.COSTS | {"景元": 1, "万敌": 2, "赛飞儿": 3, "风堇": 4, "昔涟": 4, "千冶·刃": 4}
A820_GARDEN_GAIN = 34
A820_GARDEN_RESERVES = frozenset(("万敌", "赛飞儿"))
A820_LATE_TRANSITIONS = {"风堇": ("万敌", "长夜月"), "寒鸦": ("白露",),
                         "昔涟": ("知更鸟·晴歌", "赛飞儿"), "千冶·刃": ("知更鸟·晴歌", "赛飞儿")}
A820_EARLY_FRONT_DAMAGE = frozenset({
    "火花", "长夜月", model.CORE, "波提欧", "桂乃芬", "景元", "托帕&账账", "瓦尔特",
    "绯英", "海瑟音", "万敌", "大黑塔", "流萤", "云璃", "银狼LV.999", "遐蝶", "飞霄", "椒丘", "镜流",
})
A820_SEATING = (
    ((model.CORE, model.BACK_LEAD, "星期日", "花火"), ("白露",)),
    ((model.CORE, "知更鸟", "花火", "星期日"), (model.BACK_LEAD, "白露", "知更鸟·晴歌")),
    ((model.CORE, "花火", "知更鸟", "昔涟"), (model.BACK_LEAD, "寒鸦", "星期日", "风堇", "千冶·刃")),
)


@dataclass(frozen=True)
class A820Board(model.Board):
    """标准模式私有推算。公共读盘和交易核实始终使用原始棋盘。"""
    interest_bank: int = 0
    recent_damage: int = 0
    interest_cap: int = model.INTEREST_CAP
    transition_interest_floor: int | None = None
    replaced_transitions: frozenset[str] = frozenset()
    cyrene_perpetual_ready: bool = False


def _a820_opening_lead(board: model.Board) -> bool:
    return board.stage.startswith("1-") and board.capacity <= 5


def _a820_guide_rows(board: model.Board) -> tuple[tuple[str, ...], tuple[str, ...]]:
    phase = 2 if board.capacity >= 8 else 0 if _a820_opening_lead(board) else 1
    return A820_SEATING[phase]


def _a820_sunday_to_rear(board: model.Board, front: tuple[model.Slot, ...], rear: tuple[model.Slot, ...],
                         candidates: tuple[model.Slot, ...], spare: model.Slot | None) -> tuple[model.Move, ...]:
    if board.capacity < 7 or not board.core_ready:
        return ()
    if any(not slot.occupied and not slot.blocked for slot in front):
        return ()
    incoming = max((s for s in candidates if s.unit.front and s.unit.name in {"昔涟", "花火", "风堇"}),
                   key=lambda s: formation.slot_priority(board, s.unit, "front"), default=None)
    sunday = next((slot for slot in front if slot.unit and slot.unit.name == "星期日"), None)
    cyrene_ready = incoming is not None and incoming.unit.name == "昔涟" and board.cyrene_perpetual_ready
    if (sunday is None or incoming is None or sunday.unit.has_halo
            or board.capacity < 8 and not cyrene_ready
            or not formation._can_deploy_to(board, sunday.unit, "back")):
        return ()
    target = formation._open_seat(board, sunday.unit, rear)
    if target and formation.can_move(board, sunday, target):
        return ((sunday, target),)
    if board.used < board.capacity or spare is None:
        return ()
    protected = set(board.lineup.preferences) | model.COMBO_MEMBERS | A820_GIANTS | A820_GARDEN | board.sustain | model.SPECIAL
    field = {slot.unit.name for slot in board.field if slot.unit}
    second_healer = (board.healers - (set(board.lineup.preferences) | model.COMBO_MEMBERS | A820_GIANTS | A820_GARDEN)
                     if cyrene_ready and "白露" in field and len(field & model.COMBO_MEMBERS) >= 4
                     and len(field & A820_GIANTS) >= 2 else frozenset())
    disposable = [s for s in rear if s.unit and s.unit.equipment == 0
                  and (s.unit.name not in protected or s.unit.name in second_healer)
                  and formation.can_move(board, s, spare) and formation.can_move(board, sunday, formation._empty(s))]
    victim = min(disposable, key=lambda s: formation.slot_priority(board, s.unit, "back"), default=None)
    return ((victim, spare), (sunday, formation._empty(victim)), (incoming, formation._empty(sunday))) if victim else ()


def _a820_guide_formation_ready(board: model.Board, field: set[str]) -> bool:
    return (board.core_ready and len(field & model.COMBO_MEMBERS) >= 4
            and len(field & A820_GIANTS) >= 2 and bool(field & board.healers))


def _a820_finish_guide_formation(board: model.Board, field: Set[str]) -> tuple[model.Slot, model.Slot] | None:
    if (board.used != 9 or board.capacity < 9 or not board.core_ready
            or field != (A820_ENDGAME - {"千冶·刃"}) | {model.EVERNIGHT}):
        return None
    rear = [slot for slot in board.field if slot.zone == "back" and slot.unit and not slot.blocked]
    healer = next((slot.unit for slot in rear if slot.unit.name == "风堇"), None)
    if healer is None or not (healer.equipment or (healer.stars or 0) >= 2):
        return None
    transition_stars = (1, 2) if board.stage == board.final_node else (1,)
    transition = next((slot for slot in rear if slot.unit.name == model.EVERNIGHT and slot.unit.stars in transition_stars
                       and slot.unit.equipment == 0 and not slot.unit.has_halo), None)
    incoming = next((slot for slot in formation._bench_candidates(board) if slot.unit.name == "千冶·刃"
                     and formation._can_deploy_to(board, slot.unit, "back")), None)
    return (transition, incoming) if transition and incoming else None


def _a820_guide_can_drop_garden(board: model.Board, newcomer: str, after: set[str]) -> bool:
    front, back = _a820_guide_rows(board)
    return newcomer in (*front, *back) and _a820_guide_formation_ready(board, after)


def _a820_can_bench_geared_transition(board: model.Board, newcomer: str, victim: str, after: set[str]) -> bool:
    return (board.capacity >= 8 and newcomer in {"昔涟", "千冶·刃", "风堇"}
            and victim in A820_GARDEN_RESERVES and _a820_guide_formation_ready(board, after))


def _a820_hanya_replaces_bailu(board: model.Board, after: Set[str]) -> bool:
    if (board.capacity < 7 or "风堇" not in after or "寒鸦" not in after
            or not _a820_guide_formation_ready(board, after)):
        return False
    return any(slot.unit and slot.unit.name == "风堇"
               and ((slot.unit.stars or 0) >= 2 or (slot.unit.equipment or 0) > 0
                    or board.hp is not None and board.hp > A820_CRITICAL_HP)
               for slot in board.field)


def _a820_late_replacement(board: model.Board, source: model.Unit, victim: model.Unit, field: set[str], after: set[str]) -> int:
    """Prefer a confirmed handoff from an expendable unit to its endgame role."""
    transitions = A820_LATE_TRANSITIONS.get(source.name, ())
    if (source.name not in A820_ENDGAME
            or (victim.equipment != 0
                and not _a820_can_bench_geared_transition(board, source.name, victim.name, after))
            or not board.core_ready and (board.capacity < 5 or victim.is_output)
            or len(after & model.COMBO_MEMBERS) // 2 < len(field & model.COMBO_MEMBERS) // 2
            or (len(field & A820_GARDEN) >= 3 > len(after & A820_GARDEN)
                and not _a820_guide_can_drop_garden(board, source.name, after))):
        return 0
    if (source.name == "寒鸦" and victim.name == "白露"
            and ("风堇" not in field or len(after & model.COMBO_MEMBERS) < 4)):
        return 0
    if source.name == "千冶·刃" and (board.capacity < 8 or not {"寒鸦", "风堇", "昔涟"} <= field):
        return 0
    if victim.name in transitions:
        return 50 - 22 * transitions.index(victim.name)
    return 20 if board.core_ready else 10


def _a820_deployment(board: model.Board, *, overflow=False) -> tuple[model.Move, ...]:
    """返回逐步执行的移动方案，每一步都须用最新棋盘核验。"""
    front = tuple(sorted((slot for slot in board.slots if slot.zone == "front"), key=lambda slot: slot.index))
    rear = tuple(sorted((slot for slot in board.slots if slot.zone == "back"), key=lambda slot: slot.index))
    spare = next(iter(board.empty_bench), None)
    candidates = formation._bench_candidates(board)
    rows = (("front", front), ("back", rear))
    guide_front, guide_back = _a820_guide_rows(board)
    front_output = board.front_output_count
    def front_damage(unit):
        return unit.front and (unit.is_output or unit.name == board.core)

    bench_outputs = {s for s in candidates if formation._can_deploy_to(board, s.unit, "front") and front_damage(s.unit)}
    need_output = not front_output and bool(bench_outputs)
    field_names = {slot.unit.name for slot in board.field if slot.unit}
    combo_count = len(field_names & model.COMBO_MEMBERS)
    guide_ready = _a820_guide_formation_ready(board, field_names)
    two_giants = len(field_names & A820_GIANTS) == 2
    prevent_competition = not overflow and board.core_ready and bool(
        field_names & {"寒鸦", "星期日", model.BACK_LEAD}
    )

    def is_competitor(unit):
        return (prevent_competition and unit.is_output and unit.name != board.core
                and unit.name not in board.lineup.compatible_front and unit.name not in board.sustain | model.SPECIAL)
    competitors = tuple(s for s in front if s.unit and (
        is_competitor(s.unit) or not overflow and formation._prefers_back(board, s.unit.name)
    ))
    sustain_count = sum(s.unit is not None and s.unit.name in board.sustain for s in board.field)
    heal_count = sum(s.unit is not None and s.unit.name in board.healers for s in board.field)
    has_rear_sustain = any(s.unit and s.unit.name in board.sustain for s in rear)

    if not overflow and spare is not None:
        for deployed in sorted(board.field, key=lambda s: s.unit is not None and s.unit.name == board.core,
                               reverse=True):
            if incoming := formation.stronger_bench_copy(board, deployed):
                if formation.can_move(board, deployed, spare, replacing_same_name=True):
                    return ((deployed, spare), (incoming, formation._empty(deployed)))
    if not overflow and (positioning := formation._front_lead_moves(board, front, spare)):
        return positioning
    if not overflow:
        origin, destination = (rear, front) if _a820_opening_lead(board) else (front, rear)
        lead = next((s for s in origin if s.unit and s.unit.name == model.BACK_LEAD), None)
        if lead and (target := formation._open_seat(board, lead.unit, destination)) and formation.can_move(board, lead, target):
            return ((lead, target),)
    if not overflow and board.used == board.capacity and spare is not None and front:
        main = next((s for s in candidates if s.unit.name == board.core), None)
        first = front[0]
        if (main is not None and main.unit.front and not first.blocked and first.unit
                and first.unit.name not in board.sustain | model.SPECIAL
                and formation.can_move(board, first, spare)
                and (first.unit.equipment == 0 or not board.front_output_count)):
            # 用核心直接替换前台首位，避免先腾后台再转移两个前台角色。
            return ((first, spare), (main, formation._empty(first)))
    for source in competitors:
        target = next((s for s in rear if formation.can_move(board, source, s)), None)
        if target is not None:
            return ((source, target),)
    if not overflow and not has_rear_sustain:
        reserve = next((s for s in front if s.unit and s.unit.name in board.sustain and s.unit.back
                        and s.unit.name != board.core), None)
        if reserve is not None and (target := next((s for s in rear if formation.can_move(board, reserve, s)), None)):
            return ((reserve, target),)
    if not overflow and not front_output and not need_output:
        target = next((slot for slot in front if not slot.occupied and not slot.blocked), None)
        if target is not None:
            source = next((slot for slot in rear if slot.unit and formation._can_deploy_to(board, slot.unit, "front")
                           and front_damage(slot.unit)
                           and formation.can_move(board, slot, target)), None)
            if source is not None:
                return ((source, target),)
    positioning = () if overflow else formation._back_lead_moves(board, rear, spare, candidates)
    if positioning and not need_output:
        return positioning
    if not overflow and (moves := _a820_sunday_to_rear(board, front, rear, candidates, spare)):
        return moves
    fillings = []
    if board.used < board.capacity:
        for source in candidates:
            for zone, row in rows:
                target = formation._open_seat(board, source.unit, row)
                if (target is None or not formation._can_deploy_to(board, source.unit, zone)
                        or zone == "front" and is_competitor(source.unit) and not overflow):
                    continue
                if zone == "back" and not board.front_count and board.used == board.capacity - 1:
                    continue
                score = formation.slot_priority(board, source.unit, zone)
                score += _a820_formation_gain(field_names, field_names | {source.unit.name})
                score += 40 * (source.unit.name in A820_ENDGAME)
                score += 24 * (source.unit.name in (guide_front if zone == "front" else guide_back))
                if combo_count == 3 and source.unit.name in model.COMBO_MEMBERS:
                    score += 42
                    score += 12 * (source.unit.name in A820_GUIDE_COMBO)
                if zone == "front":
                    score += 100 if board.front_count == 0 else 18 if board.front_count == 1 and board.capacity >= 4 else 0
                    if need_output and source in bench_outputs:
                        score += 120
                if not sustain_count and source.unit.name in board.sustain:
                    emergency = board.hp is not None and board.hp <= A820_CRITICAL_HP
                    score += 30 if emergency else 15
                    if emergency and source.unit.name in board.healers:
                        score += 35
                if zone == "back" and source.unit.name in board.sustain:
                    score += 0 if has_rear_sustain else 20
                fillings.append((score, source.unit.stars or 0, source, target))
    if fillings:
        _, _, source, target = max(fillings, key=lambda option: option[:2])
        return ((source, target),)
    if overflow or spare is None:
        return positioning
    if handoff := _a820_finish_guide_formation(board, field_names):
        transition, incoming = handoff
        if formation.can_move(board, transition, spare):
            seat = formation._open_seat(board, incoming.unit, rear) or formation._empty(transition)
            return ((transition, spare), (incoming, seat))

    under_pressure = a820_under_pressure(board)
    minimum_sustain = 2 if under_pressure and board.capacity >= 6 else 1
    preferred = board.lineup.preferences
    replacements = []
    for source in candidates:
        fills_output = need_output and source in bench_outputs
        formation_candidate = _a820_formation_gain(field_names, field_names | {source.unit.name}) > 0
        if not fills_output and not formation_candidate and source.unit.name not in preferred and (
                source.unit.name not in board.sustain or sustain_count >= minimum_sustain):
            continue
        for zone, row in rows:
            if not formation._can_deploy_to(board, source.unit, zone) or zone == "front" and is_competitor(source.unit):
                continue
            adds_output = zone == "front" and front_damage(source.unit)
            incoming = formation.slot_priority(board, source.unit, zone) + (120 if need_output and adds_output else 0)
            if (source.unit.name in {"昔涟", "千冶·刃", "风堇"}
                    and source.unit.name in (guide_front if zone == "front" else guide_back)):
                incoming += 24
            empty = formation._open_seat(board, source.unit, row)
            for victim in board.field:
                unit = victim.unit
                if (unit is None or unit.name in (board.core, model.BACK_LEAD)
                        or not formation.can_move(board, victim, spare)):
                    continue
                next_members = (field_names - {unit.name}) | {source.unit.name}
                cyrene_handoff = (board.cyrene_perpetual_ready and source.unit.name == "昔涟"
                                  and unit.equipment == 0 and "风堇" in field_names
                                  and (board.capacity == 7 and unit.name == "知更鸟"
                                       or board.capacity == 8 and unit.name == "千冶·刃" and unit.stars == 1)
                                  and _a820_guide_formation_ready(board, next_members))
                if source.unit.name != board.core:
                    robin_handoff = unit.name == "知更鸟" and source.unit.name == model.BACK_LEAD and not board.core_ready
                    if (unit.name in A820_ENDGAME and not (robin_handoff or cyrene_handoff or need_output and adds_output)
                            or (source.unit.name in A820_ENDGAME | {"白露"} and unit.equipment != 0
                                and not _a820_can_bench_geared_transition(board, source.unit.name, unit.name,
                                                                          next_members))):
                        continue
                if empty is None and victim.zone != zone:
                    continue
                if board.front_count - (victim.zone == "front") + (zone == "front") == 0:
                    continue
                real_outputs = sum(s.zone == "front" and s.unit and s.unit.is_output for s in board.field)
                if victim.zone == "front" and front_damage(unit) and real_outputs == 1 and not adds_output:
                    continue
                if (source.unit.name == board.core and not board.core_upgraded
                        and victim.zone == "front" and front_damage(unit) and (unit.stars or 0) >= 2
                        and (unit.equipment or 0) > 0):
                    continue
                if unit.name in board.sustain and source.unit.name not in board.sustain and sustain_count <= minimum_sustain:
                    if not (unit.name == "白露" and source.unit.name == "寒鸦"
                            and _a820_hanya_replaces_bailu(board, next_members)):
                        continue
                if unit.name in board.healers and source.unit.name not in board.healers and heal_count <= 1:
                    continue
                if (guide_ready and source.unit.name in A820_GARDEN - A820_ENDGAME and unit.name in board.healers
                        and ((unit.stars or 0) > (source.unit.stars or 0)
                             or (unit.equipment or 0) > (source.unit.equipment or 0))):
                    continue
                if victim.zone == "back" and zone == "front" and unit.name in board.sustain:
                    # 主输出进场前保留不会挨打的后台保护。成型后允许更强辅助替换冗余生存位。
                    minimum_rear = 2 if board.hp is not None and board.hp <= 48 else 1
                    if not board.core_ready or sustain_count <= minimum_rear:
                        continue
                after_combo = combo_count + (source.unit.name in model.COMBO_MEMBERS) - (unit.name in model.COMBO_MEMBERS)
                rescue = (source.unit.name in board.sustain and unit.name not in board.sustain
                          and sustain_count < minimum_sustain and board.hp is not None
                          and board.hp <= A820_CRITICAL_HP)
                if not rescue and after_combo // 2 < combo_count // 2:
                    continue
                if two_giants and not rescue and unit.name in A820_GIANTS and source.unit.name not in A820_GIANTS:
                    continue
                combo_delta = 42 * (after_combo // 2 > combo_count // 2)
                surplus_combo = after_combo >= 4 and combo_count > after_combo
                if unit.name in model.COMBO_MEMBERS and source.unit.name not in model.COMBO_MEMBERS and not surplus_combo:
                    combo_delta -= 30
                if source.unit.name == "寒鸦" and unit.name not in model.COMBO_MEMBERS:
                    combo_delta += 12
                if after_combo >= 4 > combo_count and source.unit.name in A820_GUIDE_COMBO:
                    combo_delta += 24
                garden_lost = len(field_names & A820_GARDEN) >= 3 > len(next_members & A820_GARDEN)
                if garden_lost:
                    if _a820_guide_can_drop_garden(board, source.unit.name, next_members):
                        combo_delta += A820_GARDEN_GAIN
                    elif not rescue and after_combo // 2 <= combo_count // 2:
                        continue
                combo_delta += _a820_formation_gain(field_names, next_members)
                if cyrene_handoff:
                    combo_delta += 60
                if source.unit.name in A820_ENDGAME and unit.name not in A820_ENDGAME:
                    combo_delta += 30
                combo_delta += _a820_late_replacement(board, source.unit, unit, field_names, next_members)
                survival_gain = 28 if source.unit.name in board.sustain and sustain_count < minimum_sustain else 0
                if survival_gain and unit.name not in board.sustain:
                    survival_gain += 30
                equipped_loss = 16 * (unit.equipment or 0)
                gain = (incoming - formation.slot_priority(board, unit, victim.zone) + survival_gain + combo_delta
                        + 35 * (victim in competitors) - equipped_loss)
                if gain > 0:
                    replacements.append((incoming, gain, victim, source, empty or formation._empty(victim)))
    if replacements:
        _, _, victim, source, target = max(replacements, key=lambda option: (option[1], option[0]))
        return ((victim, spare), (source, target))
    return positioning


def _a820_can_unlock_late_shop(board: model.Board) -> bool:
    if (board.level not in (7, 8) or not board.core_ready or board.hp is None
            or board.used != board.capacity or not board.has_bench_space):
        return False
    plane, node, final = model._progress(board)
    if plane < 2 or plane == 2 and (board.level != 7 or node < 4):
        return False
    field = {s.unit.name for s in board.field if s.unit}
    combo = len(field & model.COMBO_MEMBERS)
    closes_combo = combo == 3 and "寒鸦" not in field
    if (combo < 3 or not field & board.healers or plane == 2 and node == 4 and not closes_combo
            or a820_under_pressure(board) and not (closes_combo or board.level == 8 and plane == 3)):
        return False
    held = {unit.name for unit in board.units}
    missing = ({"寒鸦", "风堇", "昔涟"} | ({"千冶·刃"} if board.level == 8 or final else set()))
    missing -= held | board.rejected_recruits
    return any(not s.occupied and not s.blocked and s.zone != "bench"
               and any(A820_LATE_RECRUITS[name][s.zone == "back"] for name in missing) for s in board.slots)


def a820_late_shop_interest_floor(board: model.Board) -> int | None:
    if (board.level not in (7, 8) or not board.core_ready
            or board.used != board.capacity or board.hp is None or board.hp <= A820_CRITICAL_HP):
        return None
    plane, node, final = model._progress(board)
    if final or plane < 2 or plane == 2 and (board.level != 7 or node < 4):
        return None
    field = {s.unit.name for s in board.field if s.unit}
    combo = len(field & model.COMBO_MEMBERS)
    pressure = a820_under_pressure(board)
    if combo >= 3 and field & board.healers:
        if plane == 3 or combo == 3 and (pressure or node == 7):
            return 10 if pressure else 20
    return None


def _a820_opening_expansion_floor(board: model.Board) -> int | None:
    plane, node, _ = model._progress(board)
    if (plane != 1 or node < 6 or not board.front_output_count or board.gold is None
            or not a820_under_pressure(board) and not board.core_ready):
        return None
    field = {s.unit.name for s in board.field if s.unit}
    moves = formation.deployment(replace(board, capacity=board.capacity + 1))
    if not moves or any(target.zone == "bench" for _, target in moves):
        return None
    deployed = field | {source.unit.name for source, _ in moves if source.zone == "bench"}
    combo, next_combo = len(field & model.COMBO_MEMBERS), len(deployed & model.COMBO_MEMBERS)
    if (board.core_ready and max(board.gold, board.interest_bank) >= board.interest_cap
            and combo < next_combo and 3 <= next_combo <= 4 and field & board.healers):
        return 10 if board.hp is not None and board.hp <= 40 or board.recent_damage >= 16 else 30
    if not a820_under_pressure(board):
        return None
    if (next_combo // 2 > combo // 2
            or len(deployed & A820_GARDEN) >= 3 > len(field & A820_GARDEN)
            or len(deployed & board.sustain) >= 2 > len(field & board.sustain)):
        return 10 if board.hp is not None and board.hp <= 40 or board.recent_damage >= 16 else 20
    return None


def _a820_experience_reserve(board: model.Board) -> int:
    plane, node, final = model._progress(board)
    unlock_shop = _a820_can_unlock_late_shop(board) and not formation._open_field_count(board)
    if (floor := a820_late_shop_interest_floor(board)) is not None:
        return min(a820_interest_reserve(board), floor) + 6 * unlock_shop
    if unlock_shop:
        # Keep enough for a basic reroll and the four-cost recruit after leveling.
        return a820_interest_reserve(board) + 6
    if final:
        return 0
    pressure = shop_rules._quality_pressure(board)
    reserve = a820_interest_reserve(board)
    if (opening_floor := _a820_opening_expansion_floor(board)) is not None:
        return min(reserve, opening_floor)
    if (plane == 1 and node < 9 and board.core_ready and not a820_under_pressure(board)
            and board.purchases_to_level > 1):
        field = {s.unit.name for s in board.field if s.unit}
        if len(field & model.COMBO_MEMBERS) >= 4 and field & board.healers:
            moves = formation.deployment(replace(board, capacity=board.capacity + 1))
            after = field | {source.unit.name for source, _ in moves if source.zone == "bench"}
            if (len(after & model.COMBO_MEMBERS) // 2 == len(field & model.COMBO_MEMBERS) // 2
                    and _a820_formation_gain(field, after) <= 0):
                return max(min(reserve, 2 * model.INTEREST_STEP), _a820_spend_for_strength(board, reserve))
    if board.core_ready and board.level is not None and board.level < 9 and shop_rules._valuable_expansion(board):
        if board.hp is not None and board.hp <= A820_CRITICAL_HP:
            return 0
        current = {s.unit.name for s in board.field if s.unit}
        projected = formation.deployment(replace(board, capacity=board.capacity + 1))
        added = {source.unit.name for source, target in projected
                 if source.zone == "bench" and target.zone != "bench"}
        closes_combo = len(current & model.COMBO_MEMBERS) == 3 and bool(added & model.COMBO_MEMBERS)
        first_healer = not current & board.healers and bool(added & board.healers)
        recruit_floor = (6 if closes_combo or first_healer else model.INTEREST_STEP
                         if a820_under_pressure(board) else 2 * model.INTEREST_STEP)
        return min(reserve, recruit_floor)
    if pressure < 3 or shop_rules._valuable_expansion(board):
        return _a820_spend_for_strength(board, reserve)
    return max(2, reserve)


def a820_interest_reserve(board: model.Board) -> int:
    if board.gold is None or board.stage == board.final_node or not board.front_count:
        return 0
    reserve = min(board.interest_cap, max(board.interest_bank, model.interest_tier(board.gold, board.interest_cap)))
    if board.hp is not None and board.hp <= A820_CRITICAL_HP:
        return 0
    if board.transition_interest_floor is not None:
        return min(reserve, board.transition_interest_floor)
    if a820_under_pressure(board):
        return max(_a820_opening_interest_floor(board), reserve - model.INTEREST_STEP)
    return reserve


def _a820_opening_interest_floor(board: model.Board) -> int:
    plane, node, _ = model._progress(board)
    if (plane == 1 and node < 7 and board.hp is not None and board.hp >= 65 and board.recent_damage < 15
            and board.used >= board.capacity and board.gold is not None
            and max(board.gold, board.interest_bank) >= model.INTEREST_STEP
            and any(slot.unit and slot.unit.name in board.healers for slot in board.field)):
        return model.INTEREST_STEP
    return 0


def _a820_spend_for_strength(board: model.Board, reserve: int) -> int:
    # 低血量已按同一节点的最高档位放宽一次，后续消费共用这一档。
    if a820_under_pressure(board) or board.transition_interest_floor is not None:
        return reserve
    return max(_a820_opening_interest_floor(board), reserve - model.INTEREST_STEP)


def a820_under_pressure(board: model.Board) -> bool:
    return board.recent_damage >= 8 or board.hp is not None and board.hp <= A820_LOW_HP


def a820_garden_score(name: str, *, board: model.Board | None, stage: str | None, hp: int | None,
                      gold: int | None, copies: int = 0) -> int | None:
    plane, _, node = (stage or "").partition("-")
    last_node = {"1": 9, "2": 7, "3": 7}.get(plane)
    remaining = last_node - int(node) + 7 * (3 - int(plane)) if last_node and node.isdecimal() else 0
    urgent = hp is not None and hp <= A820_LOW_HP or board is not None and a820_under_pressure(board)
    critical = hp is not None and hp <= A820_CRITICAL_HP
    field = {slot.unit.name for slot in board.field if slot.unit and not slot.blocked} if board else set()
    starts_slow = not field or not {model.CORE, "星期日", "花火"} <= field
    sustain = bool(field & model.HIGH_SUSTAIN)
    partner = A820_GARDEN_COMPANIONS.get(name)
    on_field = partner in field
    if name == "金币":
        crosses_interest = gold is not None and model.interest_tier(gold + 3) > model.interest_tier(gold)
        completes_budget = (gold is not None and board is not None and board.purchases_to_level > 0
                            and gold < board.purchases_to_level * 4 <= gold + 3
                            and formation._open_field_count(board) > 0)
        return 65 if completes_budget else 49 if crosses_interest else 25 if remaining else 7
    if name == "工作狂":
        return min(102, 34 + 4 * remaining) - 33 * urgent if remaining else 4
    if name == "画饼王":
        score = 111 if remaining >= 16 and hp is not None and hp >= 65 and not urgent else 23 if remaining >= 15 else 1
        return score
    if name == "看乐子":
        return (50 if remaining > 3 else 20) + 9 * bool(board and board.recent_damage)
    if name == "说怪话":
        return 12
    if name == "严酷恶魔":
        if critical and gold is not None and gold >= hp + 25:
            return 91
        return -100
    if name == "自由之角":
        return -100
    if name == "急先锋":
        return (87 if starts_slow else 76) + 5 * urgent
    if partner is None:
        return None
    score = {
        "努努斯": 101 + 8 * on_field,
        "车厘比斯": 54 + 40 * on_field + 20 * (urgent and (sustain or on_field)),
        "胶糖卷": 82 + 10 * on_field,
        "咕噜鱼儿": 80 + 12 * starts_slow + 3 * on_field,
        "蜜果羹": 68 + 26 * urgent + 16 * critical + 3 * on_field,
        "猫咪神偷": 67 + 4 * on_field,
        "燕麦粥": 55 + 8 * on_field,
    }[name]
    return score + 18 * (copies in (1, 3))


def a820_reward_recruit_score(board: model.Board | None, name: str, *, front=False) -> int:
    if name in model.SPECIAL:
        return -1
    if board is None:
        return 155 if name == model.CORE else 110 if name in A820_ENDGAME else 45 if front else 20
    field = {slot.unit.name for slot in board.field if slot.unit}
    copies = model._owned(board, name)
    if name == model.CORE:
        missing = _a820_anaxa_missing(board, copies)
        if not copies or missing == 1 or not board.core_upgraded:
            return 155
        return 86 if missing is not None else 4
    if name in A820_ENDGAME:
        if copies:
            return 125 if model._merge_ready(copies) and name in field else 48 if shop_rules._needs_copy(board, name, 2, copies) else 5
        if name in model.COMBO_MEMBERS and len(field & model.COMBO_MEMBERS) == 3:
            return 148
        if name == "风堇" and not field & board.healers:
            return 146
        if (name == "千冶·刃" and board.core_ready and board.stage.startswith(("2-", "3-"))
                and len(field & model.COMBO_MEMBERS) >= 4 and field & board.healers):
            return 139
        return 115 + A820_COSTS[name] * 3
    if (name in board.healers and not field & board.healers) or front and not board.front_count:
        return 105
    if name == "白露" and name not in field and len(field & model.COMBO_MEMBERS) == 3:
        return 131
    return 28 if model._merge_ready(copies) and name in field else 12


def a820_investment_score(name: str, board: model.Board | None, stage: str, inventory: tuple[str, ...],
                          taken: set[str]) -> int | None:
    name = name.replace("•", "·")
    opening = stage.startswith("1-")
    late = stage.startswith("3-")
    urgent = board is not None and a820_under_pressure(board)
    critical = board is not None and board.hp is not None and board.hp <= A820_CRITICAL_HP
    field = {s.unit.name for s in board.field if s.unit} if board else set()
    ready = bool(board and board.core_ready)
    equipment = max((s.unit.equipment or 0 for s in board.field if s.unit and s.unit.name == model.CORE), default=0) if board else 0
    has_dream = "梦境交织星徽" in inventory or bool(taken & {"梦境交织星徽", "梦境交织星徽套组"})
    has_red = "红钻" in inventory or has_dream
    dream_partner = "花火" in field
    projector_grants = {"人才激励": 1, "人才激励+": 1, "星星相印": 1, "小复制": 2, "小复制+": 2,
                        "临时工合约": 8, "实习生培养计划": 1}
    if board is None and opening and name in A820_ENVIRONMENT_SCORES:
        return A820_ENVIRONMENT_SCORES[name]
    if name.startswith("公司军火更新"):
        protected = {"轮滑鞋", "折叠小刀", "生命之花", "光能电池", "和平手枪", "量产型装甲", "红钻",
                     "反螺旋舞步", "火力风暴潮", "梦境交织星徽", "蓄能帆", "电磁弹射器", "永动机", "痛觉阻断芯片"}
        return 9 if protected.intersection(inventory) else 55 if "金" in name and not late else 31
    if name in {"固定理财", "固定理财+", "成长的快乐"}:
        if board and board.level is not None and board.level >= 9:
            return 8 if name == "成长的快乐" else 20
        return (53 if opening else 44 if not late else 25) + 7 * name.endswith("+") - 8 * critical
    if name == "特战资金":
        return 46 if opening else 29 if not late else 16
    if name == "攻防一体":
        return 85 if urgent or late else 71
    if name in projector_grants:
        ceiling = 1 if name == "实习生培养计划" else 3
        upgrade = a820_projector_target(board, projector_grants[name], max_cost=ceiling) if board else None
        if upgrade:
            return 62 + 7 * urgent + 5 * name.endswith("+")
        if name == "临时工合约":
            return 10
        return (38 if opening else 29 if not late else 14) + (7 if name == "小复制+" else 3 if name == "小复制" else 0)
    if name in {"本金充裕", "本金充裕+"}:
        grant = 45 if name.endswith("+") else 26
        bank = (board.gold or 0) if board else 0
        free = max(0, min(3, (bank + grant - 50) // model.INTEREST_STEP))
        return (64 if grant == 45 else 48) + free * (1 if late or urgent else 5) - 8 * critical
    if name in {"榜样的力量·银", "榜样的力量·金", "榜样的力量·彩"}:
        base = {"榜样的力量·银": 42, "榜样的力量·金": 60, "榜样的力量·彩": 76}[name]
        return base + 8 * ready + 6 * urgent
    if name in {"经验到账", "免战牌"}:
        xp = 30 if name == "免战牌" else 10
        levels_now = board and board.exp and 0 < board.exp[1] - board.exp[0] <= xp
        adds_unit = levels_now and formation._open_field_count(board) > 0
        if name == "免战牌":
            return 81 if urgent and not late else 69 if adds_unit else 49 if not late else 30
        return 57 if adds_unit else 44 if not late else 35 if board and board.level == 8 else 19
    if name in A820_INTEREST_CAPS:
        current_cap = max(board.interest_cap if board else model.INTEREST_CAP,
                          max((A820_INTEREST_CAPS.get(effect, model.INTEREST_CAP) for effect in taken),
                              default=model.INTEREST_CAP))
        new_cap = A820_INTEREST_CAPS[name]
        grant = 25 if name == "利息上调" else 10
        funded = (board.gold or 0) + grant if board else grant
        extra_tiers = max(0, model.interest_tier(funded, new_cap) - current_cap) // model.INTEREST_STEP
        return ((33 if opening else 28 if not late else 17) + 15 * (grant == 25)
                + extra_tiers * (1 if late else 4) - 7 * (new_cap <= current_cap) - 10 * urgent)
    if name in {"梦境交织星徽", "梦境交织星徽套组"}:
        return (52 if dream_partner else 42 if not late else 23) + 10 * (name.endswith("套组")) - 30 * has_dream
    if name in {"跨界礼包", "钻石恒永久", "红钻闪耀"}:
        complete = "生命之花" in inventory and (dream_partner or opening) and equipment < 3
        return (42 if complete else 22 if not late else 8) + (10 if name == "跨界礼包" else 0) - 25 * has_red
    if name in {"连击星徽", "连击星徽套组"}:
        return (52 if not ready or len(field & model.COMBO_MEMBERS) == 3 else 26) + 8 * name.endswith("套组")
    if name in {"奇兽花园星徽", "奇兽花园星徽套组"}:
        return (46 if not ready or len(field & A820_GARDEN) == 2 else 23) + 8 * name.endswith("套组")
    if name == "小小巨人星徽":
        return 41 if model.BACK_LEAD not in field or len(field & A820_GIANTS) == 1 else 19
    if name == "治疗星徽":
        return 45 if urgent or not field & model.HEALERS else 22
    hp = board.hp if board else None
    if name == "星际和平保险":
        can_win_rounds = ready and len(field & model.COMBO_MEMBERS) >= 4 and bool(field & model.HEALERS)
        if late and hp is not None and hp <= 80 and can_win_rounds:
            # 现金能即时补阵，后续每轮的恢复直接改善结算生命值。
            return 94
        return 72 if urgent or late and hp is not None and hp < 90 else 40
    if name == "健康充值":
        if critical:
            return 85
        return 77 if urgent or late and hp is not None and hp < 80 else 31
    return {
        "连击概念股": 55, "火药味": 43, "红钻贵族": 39, "蓝钻贵族": 36, "人身意外险": 38, "增发货币": 42,
        "人才下沉": 31, "青梅牛马": 28, "梦境交织邀请": 59, "进化算法": 51, "策略大师": 44,
        "成功经验": 53 if not late else 25, "长线利好": 12,
        "白银时代": 40, "光环采购": 38,
        "加油站": 48 if opening and not urgent else 32 if not late else 16,
        "定期福利": 47 if opening and not urgent else 32 if not late else 15,
        "及时雨": 91 if urgent or late or not ready else 73,
        "装备变现": (45 if equipment < 2 else 34) if not late else (33 if equipment < 2 else 19),
        "存款回报": 17 if ready and not urgent and not late else 5,
        "简单模式": 55 if urgent or late else 39, "成本控制": 63 if urgent else 34,
        "藏一手": 83 if critical else 59 if urgent else 31,
        "难度修改器": 62 if urgent or late else 42, "退化": 70 if urgent or late else 49,
        "奇美成长记": 50 if opening else 32 if not late else 14,
        "无伤通关": 48 if has_red and not has_dream and "生命之花" not in inventory else 23,
        "中产阶级": 50 if ready or late else 34, "羁绊的力量": 45 if ready or late else 29,
        "军火贸易": 40 if equipment == 0 else 22, "自由市场": 35 if opening else 17,
        "升级锅炉": (44 if equipment < 2 else 27) if not late else (31 if equipment < 2 else 13),
        "新人报到": 46 if not ready and opening else 29 if opening else 8,
        "市场活力": 38 if not ready or opening else 24 if not late else 11,
        "正能量": 38 if ready else 27, "全队的希望": 34 if ready else 22,
        "刷新连锁": 29 if opening else 9, "刷新连锁+": 36 if opening else 12,
    }.get(name)


def a820_halo_score(name: str | None, target: model.Unit | None, board: model.Board | None, gold: int | None) -> int | None:
    if name in A820_UNSAFE_HALOS:
        return 0
    if target is None:
        return None
    core = target.name == model.CORE
    support = target.name in {"花火", "星期日", model.BACK_LEAD, "知更鸟", "昔涟"}
    advance = target.name in {"花火", "星期日", "知更鸟"}
    carry = core or target.is_output
    urgent = board is not None and a820_under_pressure(board)
    opening = board is None or board.stage.startswith("1-")
    field = tuple(s.unit for s in board.field if s.unit) if board else ()
    one_cost = sum(2 if unit.stars == 3 else 1 for unit in field if (unit.cost or A820_COSTS.get(unit.name)) == 1)
    combo = sum(unit.name in model.COMBO_MEMBERS for unit in field)
    cost = target.cost or A820_COSTS.get(target.name)
    gears = target.equipment or 0
    field_names = {unit.name for unit in field}
    active_traits = sum((combo >= 2, len(field_names & A820_GIANTS) >= 2,
                         len(field_names & A820_GARDEN) >= 3, {"昔涟", "风堇"} <= field_names))
    level = board.level if board and board.level is not None else 3
    return {
        "一瞬提拔": (88 if target.stars in (1, 2) else 75) if cost == 1 and (target.stars or 0) < 4 else 0,
        "灵魂打击者": 91 if core else 73 if carry else 12,
        "战技精英": 85 if core else 68 if carry else 10,
        "弑君王储": 74 if core else 62 if carry else 0,
        "前台专家": 74 if carry else 29, "后台专家": 0,
        "蚁群效应": min(88, 30 + 16 * one_cost) if carry else 15,
        "集气勇者": min(80, 28 + 11 * combo) if core else 35,
        "逐日": (84 if combo >= 4 else 72) if core else 55 if carry else 34,
        "毒药专家": 89 if target.name == "千冶·刃" else 16,
        "战技点奖池": 0,
        "虚弱猎手": min(90, 42 + 8 * (cost or 0) + 16 * urgent),
        "天可汗": min(90, 51 + 6 * active_traits + 7 * core),
        "遇强则强": 79 if core else 62 if carry else 24,
        "邀请函": 70 if core and combo == 3 else 52 if core or target.name in A820_ENDGAME else 24,
        "终结精英": 58 if carry else 19, "幸运勇者": 60 if carry else 15,
        "终结火铳": 57 if carry else 33,
        "天选幸运儿": 68 if core else 55 if carry else 18, "五冕之王": 52 if carry else 12,
        "涡轮增压": 65 if carry else 44, "如履添翼": (61 + min(12, gears * 4)) if carry else 46,
        "靴履收藏家": 73 if (support or target.name == "寒鸦") and target.equipment is not None and gears < 3 else 0,
        "信心激励": 92 if support and urgent else 81 if support else 0,
        "强化激素": 83 if advance else 0, "心灵激励师": 76 if support else 54 if carry else 38,
        "天才医师": (86 if urgent else 67) if target.name in model.HEALERS else 34,
        "重甲护卫": 77 if urgent else 44, "仰卧起坐": 78 if carry and urgent else 50,
        "黑洞引力": 56 if support else 27, "飞速进场": 69 if support else 54,
        "追忆回唤者": 75 if target.name == "昔涟" else 32,
        "纳米改件": 72 if carry and gears >= 2 else 28 if gears else 0,
        "自我拷贝": 70 if core and opening and not urgent and target.stars != 3 else 21,
        "自我拷贝·过载": 76 if core and opening and not urgent and target.stars != 3 else 24,
        "未来增援": 58 if core and opening and target.stars != 3 and not urgent else 19,
        "富翁的梦泡": (73 if core and opening and (gold or 0) >= 45 and not urgent else 34)
        - 16 * bool(board and board.interest_cap >= 80),
        "囤金勇者": 75 if carry and (gold or 0) >= 50 and not urgent else 33,
        "战场学者": 74 if opening and not urgent else 51, "战场学者·精英": max(81 if opening and not urgent else 58, 49 + 4 * level),
        "刷新视界": 67 if opening and not urgent else 43, "刷新视界·进阶": 72 if opening and not urgent else 48,
        "高傲巨人": 72 if core else 25,
    }.get(name)


def _a820_formation_gain(before: set[str], after: set[str]) -> int:
    return (A820_GARDEN_GAIN * ((len(after & A820_GARDEN) >= 3) - (len(before & A820_GARDEN) >= 3))
            + 12 * ((len(after & A820_GIANTS) >= 2) - (len(before & A820_GIANTS) >= 2)))


def _a820_anaxa_missing(board: model.Board, copies: tuple[model.Slot, ...]) -> int | None:
    """Return the number of one-star copies needed for a confirmed three-star upgrade."""
    stars = tuple(slot.unit.stars for slot in copies)
    if 2 not in stars or any(star not in (1, 2) for star in stars):
        return None
    if any(slot.blocked and slot.unit and slot.unit.name == board.core for slot in board.slots):
        return None
    missing = 9 - stars.count(1) - 3 * stars.count(2)
    return missing if missing > 0 else None


def a820_projector_target(board: model.Board, charges: int | None, *, max_cost: int | None = 1) -> model.Slot | None:
    if not (charges and board.empty_bench):
        return None
    final = board.stage == board.final_node
    candidates = []
    for slot in board.field:
        unit = slot.unit
        if (slot.blocked or not unit or unit.name not in A820_ENDGAME | {"白露"} or unit.stars not in (1, 2)
                or max_cost is not None and A820_COSTS[unit.name] > max_cost
                or unit.name == board.core and slot.zone != "front"):
            continue
        if any(s.blocked and s.unit and s.unit.name == unit.name for s in board.slots):
            continue
        copies = model._owned(board, unit.name)
        stars = tuple(s.unit.stars for s in copies)
        if any(star not in (1, 2) for star in stars) or unit.stars == 1 and 2 in stars:
            continue
        if (unit.stars == 1 and unit.name != board.core and max_cost is None
                and not (final or a820_under_pressure(board))):
            continue
        missing = (3 if unit.stars == 1 else 9) - stars.count(1) - 3 * stars.count(2)
        if unit.name != board.core and missing > 1:
            continue
        if 0 < missing <= charges:
            initial_core = unit.name == board.core and unit.stars == 1
            candidates.append((initial_core, unit.stars, unit.name == board.core, -missing, A820_COSTS[unit.name], slot))
    return max(candidates, key=lambda option: option[:-1])[-1] if candidates else None


def _a820_anaxa_two_star_pair(board: model.Board, copies: tuple[model.Slot, ...]) -> bool:
    return (_a820_anaxa_missing(board, copies) is not None
            and sum(slot.unit.stars == 2 for slot in copies) == 2)


def _a820_immediate_synergy(board: model.Board, unit: model.Unit, field: set[str]) -> bool:
    name = unit.name
    unlocks = (name in model.COMBO_MEMBERS and len(field & model.COMBO_MEMBERS) in (1, 3)
               or _a820_formation_gain(field, field | {name}) > 0
               or name == "花火" and board.core_ready)
    if not unlocks:
        return False
    if _a820_needs_field_unit(board) and any(
            s.zone != "bench" and not s.occupied and not s.blocked and formation._can_deploy_to(board, unit, s.zone)
            for s in board.slots):
        return True
    moves = _a820_recruit_plan(board, unit)
    if not moves or any(target.zone == "bench" and source.unit.equipment != 0 for source, target in moves):
        return False
    withdrawn = {source.unit.name for source, target in moves if target.zone == "bench"}
    after = (field - withdrawn) | {name}
    return (len(after & model.COMBO_MEMBERS) // 2 > len(field & model.COMBO_MEMBERS) // 2
            or _a820_formation_gain(field, after) > 0 or name == "花火" and board.core_ready)


def _a820_needs_field_unit(board: model.Board) -> bool:
    return (board.used < board.capacity and formation._open_field_count(board) < board.capacity - board.used
            and any(s.zone != "bench" and not s.occupied and not s.blocked for s in board.slots))


def _a820_defer_garden_recruit(board: model.Board, unit: model.Unit, field: set[str], expansion_ready: bool) -> bool:
    return (unit.name in A820_GARDEN_RESERVES and unit.name not in field
            and board.hp is not None and board.hp <= A820_CRITICAL_HP and board.used >= board.capacity
            and not expansion_ready and not _a820_immediate_synergy(board, unit, field))


def _a820_recruit_plan(board: model.Board, unit: model.Unit) -> tuple[model.Move, ...]:
    if not board.empty_bench or any(s.unit is None and not s.blocked for s in board.field):
        return ()
    bench = board.empty_bench[0]
    recruit = replace(bench, occupied=True, unit=unit)
    prospective = replace(board, slots=tuple(recruit if s == bench else s for s in board.slots))
    seen = {prospective.slots}
    plan = []
    # A820 may need to settle other reserves or move Sunday to the rear before the recruit can enter.
    for _ in range(5):
        moves = formation.deployment(prospective)
        if not moves:
            break
        if any(source == recruit for source, _ in moves):
            return (*plan, *moves)
        if unit.name not in A820_LATE_RECRUITS and any(
                source.zone == "bench" or target.zone == "bench" for source, target in moves):
            break
        for source, target in moves:
            prospective = replace(prospective, used=prospective.used + (source.zone == "bench") - (target.zone == "bench"),
                                  slots=tuple(formation._empty(s) if s == source else replace(s, occupied=True, unit=source.unit)
                                              if s == target else s for s in prospective.slots))
        if prospective.slots in seen:
            break
        seen.add(prospective.slots)
        plan.extend(moves)
    return ()


def _a820_late_recruit_value(board: model.Board, unit: model.Unit, field: set[str]) -> int:
    name = unit.name
    plane, node, final = model._progress(board)
    need_sustain = (name == "风堇" and (not field & board.healers or a820_under_pressure(board)
                                      and len(field & board.sustain) < 2))
    closes_combo = name == "寒鸦" and len(field & model.COMBO_MEMBERS) == 3
    market_ready = plane >= 2 and board.level is not None and board.level >= 7
    natural_hyacine = (name == "风堇" and board.level is not None and board.level >= 5
                       and (plane >= 3 or plane == 2 and node >= 4))
    if not (need_sustain or closes_combo or board.core_ready and (market_ready or natural_hyacine or final)):
        return 0
    if not (plan := _a820_recruit_plan(board, unit)):
        return 0
    if need_sustain:
        return 122
    if closes_combo:
        return 113
    if name == "风堇":
        return 114 if any(target.zone == "bench" and source.unit.name in A820_LATE_TRANSITIONS[name]
                          for source, target in plan) or _a820_needs_field_unit(board) else 106
    if name == "昔涟" and "风堇" in field:
        return 113
    if name == "寒鸦" or name == "昔涟" and "风堇" in field:
        return 102
    return 99 if name == "昔涟" else 91


def _a820_retired_transition(board: model.Board, name: str, field: set[str]) -> bool:
    if name in board.replaced_transitions and name not in field and name not in A820_ENDGAME:
        if _a820_needs_field_unit(board):
            return False
        if name in model.COMBO_MEMBERS and len(field & model.COMBO_MEMBERS) < 4:
            return False
        if name in A820_GARDEN and len(field & A820_GARDEN) < 3:
            if not _a820_guide_formation_ready(board, field):
                return False
        if name in A820_GIANTS and len(field & A820_GIANTS) < 2:
            return False
        if name in board.sustain and (not field & board.healers
                                      or a820_under_pressure(board) and len(field & board.sustain) < 2
                                      and not (name == "白露" and _a820_hanya_replaces_bailu(board, field))):
            return False
        return True
    if board.capacity < 7 or name in field or "风堇" not in field:
        return False
    if name == "万敌":
        return len(field & A820_GARDEN) >= 3
    if name == model.EVERNIGHT:
        return (len(field & A820_GARDEN) >= 3 and len(field & board.sustain) >= 2
                or board.used == board.capacity and _a820_hanya_replaces_bailu(board, field))
    if name == "知更鸟·晴歌":
        return (board.capacity >= 8 and {"昔涟", "花火", "星期日"} <= set(field)
                and len(field & model.COMBO_MEMBERS) >= 4)
    return (name == "白露" and "寒鸦" in field and len(field & model.COMBO_MEMBERS) >= 4
            and (not a820_under_pressure(board) or len(field & board.sustain) >= 2
                 or _a820_hanya_replaces_bailu(board, field)))


def _a820_redundant_shielder(board: model.Board, name: str, field: set[str]) -> bool:
    return (name in board.sustain - board.healers and name not in field and board.used >= board.capacity
            and len(field & board.sustain) >= 2 and bool(field & board.healers)
            and not (name in A820_GIANTS and len(field & A820_GIANTS) in (1, 3, 5)))


def _a820_purchase(board: model.Board, offers: tuple[model.Offer, ...], experience_price: int | None,
                   skipped: dict[model.Offer, str] | None) -> model.Offer | None:
    def skip(offer: model.Offer, reason: str):
        if skipped is not None:
            skipped[offer] = reason

    lineup = board.lineup
    plane, _, final = model._progress(board)
    field = {slot.unit.name for slot in board.field if slot.unit}
    sustain = len(field & board.sustain)
    deployed_healer = bool(field & board.healers)
    urgent = a820_under_pressure(board)
    critical = board.hp is not None and board.hp <= A820_CRITICAL_HP
    open_bench = len(board.empty_bench)
    can_deploy = board.used < board.capacity or open_bench >= 2
    targets = dict(lineup.stars)
    opening_front_cost = 0
    if (not board.front_count
            and not any(formation._can_deploy_to(board, s.unit, "front") for s in formation._bench_candidates(board))):
        opening_front_cost = min((o.cost for o in offers if o.front and o.name not in model.SPECIAL
                                  and o.name != model.BACK_LEAD and o.cost > 0), default=1)
    preferences = lineup.preferences
    level_budget = shop_rules._upgrade_budget(board, experience_price)
    expand = level_budget is not None and board.gold >= level_budget
    economy = a820_interest_reserve(board)
    interest_and_exp = economy
    if expand and (shop_rules._valuable_expansion(board) or shop_rules._quality_pressure(board) < 3):
        interest_and_exp = max(level_budget, economy + level_budget - shop_rules._experience_reserve(board))
        economy = max(economy, level_budget)

    def can_field(unit, cost):
        return _a820_recruit_plan(board, unit) or (expand and board.gold - cost >= level_budget
                                                 and _a820_recruit_plan(replace(board, capacity=board.capacity + 1), unit))

    holds = sum(slot.zone == "bench" and slot.unit is not None and not slot.blocked for slot in board.slots)
    choices = []
    fill_now = _a820_needs_field_unit(board)
    for offer in offers:
        name = offer.name
        base_cost = A820_COSTS.get(name)
        expected = base_cost * 3 if base_cost is not None and offer.stars == 2 else base_cost
        if name in model.SPECIAL:
            skip(offer, "特殊角色")
            continue
        if expected is not None and offer.cost != expected or offer.cost <= 0:
            skip(offer, "报价不符合购买规则")
            continue
        if offer.cost > board.gold:
            skip(offer, "金币不足")
            continue
        copies = model._owned(board, name)
        merging = (offer.stars == 1 and model._merge_ready(copies)
                   or offer.stars == 2 and name == board.core and _a820_anaxa_two_star_pair(board, copies))
        if name in board.rejected_recruits:
            skip(offer, "本节点暂缓同名角色上阵")
            continue
        best_star = max((slot.unit.stars or 0 for slot in copies), default=0)
        if not open_bench and not merging:
            skip(offer, "备战席已满且买入无法立即合成")
            continue
        if name == board.core and best_star >= 2:
            missing = _a820_anaxa_missing(board, copies)
            finishes = missing is not None and merging and (offer.stars == 2 or missing == 1)
            if finishes:
                choices.append((130, -offer.cost, -offer.column, offer))
            elif (missing is not None and not final and (open_bench >= 2 or merging)
                  and board.gold - offer.cost >= interest_and_exp):
                choices.append((92, -offer.cost, -offer.column, offer))
            else:
                skip(offer, "追三星暂缓，需核对缺张、空格、利息及人口预算")
            continue
        preferred = name in preferences
        if name == "知更鸟·晴歌" and _a820_summeretto_redundant(board, field):
            skip(offer, "已有成型阵容，晴歌不再占用预算")
            continue
        if _a820_retired_transition(board, name, field):
            skip(offer, "终阵已接替该过渡位")
            continue
        unit = shop_rules._potential_offer(board, offer)
        fits_field = fill_now and any(s.zone != "bench" and not s.occupied and not s.blocked
                                      and formation._can_deploy_to(board, unit, s.zone) for s in board.slots)
        if name in A820_ENDGAME and name != board.core and not copies and not final:
            # A natural first copy has value across nodes, even if this board has no spare field seat.
            if opening_front_cost and not formation._can_deploy_to(board, unit, "front"):
                if offer.cost > board.gold - opening_front_cost:
                    skip(offer, f"首张终阵牌，先保留 {opening_front_cost} 金币购买可出战前台")
                    continue
                value = 105
            else:
                if not fits_field and not _a820_recruit_plan(board, unit):
                    value = 105
                else:
                    value = {"风堇": 117, "寒鸦": 115, "昔涟": 114, "千冶·刃": 104, "知更鸟": 106}.get(name, 112)
                    if (name in model.COMBO_MEMBERS and len(field & model.COMBO_MEMBERS) == 3
                            and _a820_immediate_synergy(board, unit, field)):
                        value = 125
                    elif name in board.healers and not deployed_healer:
                        value = 123
            choices.append((value, -offer.cost, -offer.column, offer))
            continue
        if (name == "白露" and not copies and not final and board.front_count
                and len(field & model.COMBO_MEMBERS) < 4):
            almost_four = len(field & model.COMBO_MEMBERS) == 3
            if almost_four and not critical or fits_field or _a820_recruit_plan(board, unit):
                # 四连击的白露在拥有寒鸦之前仍是核心拼图。站位暂满时可以先收首张。
                value = 112 if not almost_four else 126 if board.capacity < 8 else 119
                choices.append((value, -offer.cost, -offer.column, offer))
                continue
        if ((plane >= 2 or board.used >= board.capacity)
                and name not in A820_ENDGAME and not copies
                and not fits_field
                and not can_field(unit, offer.cost)):
            skip(offer, "过渡牌无法上场，当前格位和金币留给有效补位")
            continue
        if (plane == 1 and not copies and _a820_redundant_shielder(board, name, field)
                and not can_field(unit, offer.cost)):
            skip(offer, "已有两位生存角色，可用站位不足以接入额外护盾")
            continue
        if _a820_defer_garden_recruit(board, unit, field,
                                                    expand and board.gold - offer.cost >= level_budget):
            skip(offer, "残血满编，奇兽候补当前无法上场")
            continue
        late_recruit = name in A820_LATE_RECRUITS and not copies
        late_expansion = False
        if late_recruit:
            value = _a820_late_recruit_value(board, unit, field)
            if not value and expand and board.gold - offer.cost >= level_budget:
                expanded = replace(board, capacity=board.capacity + 1, level=board.level + 1)
                late_expansion = bool(_a820_late_recruit_value(expanded, unit, field))
                if late_expansion:
                    value = 105
            if not value:
                skip(offer, "未找到保住装备、治疗与羁绊的上场或本轮升人口方案")
                continue
        elif offer.stars > 1 and offer.stars > best_star and can_deploy and (name == board.core or preferred):
            if (name not in field and not can_field(unit, offer.cost)):
                skip(offer, "预升星角色本节点无法上场，保留金币")
                continue
            value = 139 if name == board.core else 105
        elif copies:
            low_cost_carry = (not board.core_ready and offer.cost <= 2 and any(
                slot.zone == "front" and slot.unit.name == name and slot.unit.is_output for slot in copies
            ))
            target = targets.get(name, 2 if name in field and (preferred or name in board.sustain or low_cost_carry) else 1)
            if reason := shop_rules._copy_block_reason(board, name, target, copies):
                skip(offer, reason)
                continue
            if (name in A820_GARDEN_RESERVES and not merging
                    and _a820_guide_formation_ready(board, field)):
                skip(offer, "攻略羁绊已齐，过渡奇兽只考虑立即升星")
                continue
            core_two = name == board.core and not board.core_upgraded
            if (name in A820_ENDGAME and name != board.core
                    and name not in field and not merging):
                skip(offer, "已留首张终阵牌，上阵前暂缓买入无法立即合星的副本")
                continue
            if critical and not merging and name != board.core and name not in field:
                skip(offer, "残血时延后无法立即合成的备战席同名牌")
                continue
            if (not board.core_upgraded and name != board.core and name not in field
                    and not merging and board.used >= board.capacity):
                skip(offer, "主力未到二星且上阵已满，暂缓给未上场角色留同名牌")
                continue
            if not merging and open_bench < 2 and not (core_two and shop_rules._spare_to_sell(board)):
                skip(offer, "保留最后一格供调位，买入无法立即合成")
                continue
            blade_pair = (name == "千冶·刃" and name in field and best_star == 1
                          and open_bench >= 2 and (not final or board.gold >= 2 * offer.cost + 2))
            if final and not merging and not (core_two or blade_pair):
                skip(offer, "终局暂缓购入不能立即合成的同名卡")
                continue
            if offer.cost >= 4 and not merging and (plane == 1 or name not in field and not board.core_ready):
                skip(offer, "当前阶段暂缓购入不能立即合成的高费同名卡")
                continue
            # 最优先核对能立即到账的升星。高费辅助的对子和单张仍留出人口预算。
            if merging:
                value = 118 if core_two or name == board.core else 100 if name in field else 83
                value += 12 if name in board.healers and urgent else 0
                if urgent and name in field & model.COMBO_MEMBERS:
                    value += 12
            else:
                value = 94 if core_two else 80 if name == board.core else 75 if low_cost_carry else 82 if blade_pair else 58 if name in field else 43
        else:
            if not can_deploy:
                skip(offer, "已满编，留一格供调位")
                continue
            first_output = (not board.front_output_count and formation._can_deploy_to(board, unit, "front")
                            and (offer.front or name == board.core))
            if first_output and board.front_count:
                first_output = (unit.is_output
                                and not any(s.unit.is_output and formation._can_deploy_to(board, s.unit, "front")
                                            for s in formation._bench_candidates(board)))
            if name == board.core or first_output:
                value = 145 if name == board.core else 111
                if name == "希露瓦" and plane == 1 and deployed_healer and board.front_output_count:
                    value = 89
            elif name in board.healers and not deployed_healer:
                value = 122 if (fits_field or _a820_recruit_plan(board, unit)) else 109
            elif name in board.sustain and sustain <= int(urgent and board.capacity >= 6):
                value = 97
            elif not board.front_count and formation._can_deploy_to(board, unit, "front"):
                value = 96
            elif _a820_immediate_synergy(board, unit, field):
                value = 101 + _a820_formation_gain(field, field | {name}) // 5
            elif fits_field and (preferred or offer.cost <= 3 or urgent or final):
                value = 90 + min(6, offer.stars * 2 + int(preferred) * 4)
            elif preferred:
                if (plane == 1 and name in A820_GARDEN_RESERVES
                        and (not board.core_ready or len(field & model.COMBO_MEMBERS) < 4)):
                    skip(offer, "开局连击未成型，暂缓买入不能即时凑羁绊的奇兽候补")
                    continue
                needs_deployment_plan = (name == "知更鸟·晴歌" or critical or board.stage == "1-9"
                                         or plane >= 2 and board.capacity >= 6 and board.core_ready)
                if needs_deployment_plan and not can_field(unit, offer.cost):
                    skip(offer, "晴歌本节点无法登场，保留金币" if name == "知更鸟·晴歌"
                         else "本节点仅购买能立即上场的候补")
                    continue
                if holds >= 5 and board.used == board.capacity and name not in targets:
                    skip(offer, "已满编且候补较多，暂缓未设追星目标的角色")
                    continue
                if offer.cost >= 4 and not board.core_ready and board.level is not None and board.level < 5:
                    skip(offer, "主力未成型且人口等级较低，暂缓高费角色")
                    continue
                value = 78 - preferences.index(name)
                if name in model.COMBO_SUPPORT and len(field & set(model.COMBO_SUPPORT)) < 4:
                    value += 12
            elif board.used + formation._open_field_count(board) < board.capacity and offer.cost <= 3:
                # 优先用可上场的过渡位补人数，避免反复占用已满的一侧。
                if not any(not slot.occupied and not slot.blocked and formation._can_deploy_to(board, unit, slot.zone)
                           for slot in board.slots if slot.zone != "bench"):
                    skip(offer, "过渡角色没有可部署的空位")
                    continue
                value = 91 if plane == 1 else 52 if name in board.sustain else 34
            else:
                skip(offer, "本轮无需该角色补阵")
                continue
        reserve = 0 if value >= 90 else economy
        if value >= 90:
            reserve = (interest_and_exp if late_recruit and value < 113 and not fill_now else
                       _a820_spend_for_strength(board, a820_interest_reserve(board)))
            if late_expansion:
                reserve = max(reserve, level_budget)
            if name == board.core and not board.core_upgraded and offer.stars == 1:
                core_singles = sum(slot.unit.stars == 1 for slot in copies)
                visible_copies = {card.column for card in offers
                                  if card.name == name and card.stars == 1 and card.cost == offer.cost}
                if merging or (plane == 1 and core_singles == 1 and open_bench
                               and len(visible_copies) >= 2 and board.gold >= 2 * offer.cost):
                    # Two visible copies complete the opening upgrade without paying to refresh.
                    choices.append((128, -offer.cost, -offer.column, offer))
                    continue
            if name == board.core and merging and reserve == _a820_opening_interest_floor(board) == model.INTEREST_STEP:
                reserve = 0
        elif plane == 1 and not merging and name != board.core:
            # 暂无即时战力的候补不动用本轮保命、升人口或主力升星的预算。
            reserve = max(reserve, min(board.interest_bank, board.interest_cap),
                          model.interest_tier(board.gold, board.interest_cap))
        if offer.cost <= board.gold - reserve:
            choices.append((value, -offer.cost, -offer.column, offer))
        else:
            skip(offer, f"需预留 {reserve} 金币")
    chosen = max(choices, key=lambda option: option[:3], default=(0, 0, 0, None))[3]
    if skipped is not None:
        skipped.update((offer, "本轮优先购买另一张牌") for _, _, _, offer in choices if offer != chosen)
    return chosen


def _a820_refresh(board: model.Board, price: int, refreshes: int, experience_price: int | None) -> bool:
    if board.gold is None or price < 0 or (not board.has_bench_space and not shop_rules.has_merge_pair(board)):
        return False
    plane, node, final = model._progress(board)
    critical = board.hp is not None and board.hp <= A820_CRITICAL_HP
    pressure = shop_rules._quality_pressure(board)
    targets = board.lineup.stars
    field = {slot.unit.name for slot in board.field if slot.unit}
    expansion_ready = shop_rules.should_buy_exp(board, experience_price)
    immediate_expansion = a820_under_pressure(board) and board.purchases_to_level == 1
    expansion_first = (price > 0 and (_a820_opening_expansion_floor(board) is not None
                                       or (board.core_ready or immediate_expansion) and shop_rules._valuable_expansion(board))
                       or _a820_can_unlock_late_shop(board))
    if expansion_first and expansion_ready:
        return False
    open_bench = len(board.empty_bench)
    banking_for_eight = (price > 0 and plane == 2 and board.level is not None and board.level < 8
                         and board.used == board.capacity and board.core_ready and board.hp is not None
                         and not a820_under_pressure(board) and bool(field & board.healers)
                         and len(field & model.COMBO_MEMBERS) >= 4)
    needed = []
    for name, stars in targets:
        if name in board.rejected_recruits or _a820_retired_transition(board, name, field):
            continue
        copies = model._owned(board, name)
        if banking_for_eight and name != board.core and (name not in field or not model._merge_ready(copies)):
            continue
        if (name in A820_GARDEN_RESERVES
                and _a820_defer_garden_recruit(board, model.Unit(name, name == "万敌", True), field, expansion_ready)):
            continue
        if (price > 0 and plane == 1 and name in A820_GARDEN_RESERVES and not copies
                and board.used >= board.capacity and (not board.core_ready or len(field & model.COMBO_MEMBERS) < 4)
                and not _a820_immediate_synergy(board, model.Unit(name, False, True, stars=1, equipment=0), field)):
            continue
        if (price > 0 and critical and board.used >= board.capacity and not copies
                and name != board.core and name not in A820_LATE_RECRUITS):
            unit = model.Unit(name, name in board.lineup.front, name in board.lineup.back, stars=1, equipment=0)
            if not _a820_recruit_plan(board, unit):
                continue
        if (price > 0 and board.level is not None and board.level < 4
                and A820_COSTS.get(name) in (2, 3)):
            continue
        if (price > 0 and name == "知更鸟" and not copies
                and not _a820_recruit_plan(board, model.Unit(name, True, False, stars=1, equipment=0))):
            continue
        if name in A820_LATE_RECRUITS:
            if price > 0 and (board.level is None or board.level < (
                    7 if final or a820_under_pressure(board) else 8)):
                continue
            if copies:
                if not model._merge_ready(copies) or name not in field:
                    continue
            else:
                unit = model.Unit(name, *A820_LATE_RECRUITS[name], stars=1, equipment=0)
                if not _a820_late_recruit_value(board, unit, field):
                    continue
        can_buy = (open_bench >= 2 or model._merge_ready(copies) or not copies and board.used < board.capacity
                   or name == board.core and not board.core_upgraded and shop_rules._spare_to_sell(board))
        if can_buy and shop_rules._needs_copy(board, name, stars, copies):
            needed.append((name, copies))
    fill_now = _a820_needs_field_unit(board) and board.has_bench_space
    actionable = any(not final or model._merge_ready(copies) or not copies or (
        name == board.core and not board.core_upgraded) for name, copies in needed)
    wallet = replace(board, gold=board.gold - price)
    candidates = {name for name, _ in needed}
    if fill_now:
        candidates.update(A820_ENDGAME)
    affordable = []
    for name in sorted(candidates):
        cost = A820_COSTS.get(name)
        if cost is None or cost > wallet.gold:
            continue
        if price and board.level is not None and ((cost >= 4 and board.level < 7)
                                        or (cost in (2, 3) and board.level < 4)):
            continue
        if (price and name == model.CORE and board.core_upgraded
                and _a820_anaxa_missing(board, model._owned(board, model.CORE)) != 1):
            continue
        offer = model.Offer(name, cost, (0, 0), 0, name in board.lineup.front, name in board.lineup.back)
        if _a820_purchase(wallet, (offer,), experience_price, None) == offer:
            affordable.append(name)
    if not affordable:
        return False
    needed = [(name, copies) for name, copies in needed if name in affordable]
    if price == 0:
        return refreshes < 8 and (fill_now or actionable)
    combo_refresh_limit = 5 if plane >= 2 and a820_under_pressure(board) else 3
    if ((board.stage == "1-9" or plane >= 2) and board.core_ready and len(field & model.COMBO_MEMBERS) == 3
            and refreshes < combo_refresh_limit):
        # 首领前和中后期都为能立即补齐四连击的牌保留一笔有上限的搜索预算。
        spendable = board.gold - price - _a820_spend_for_strength(board, a820_interest_reserve(board))
        for name, copies in needed:
            if name not in model.COMBO_MEMBERS or copies or A820_COSTS.get(name, board.gold) > spendable:
                continue
            unit = model.Unit(name, name in board.lineup.front, name in board.lineup.back, stars=1, equipment=0)
            if _a820_immediate_synergy(board, unit, field):
                return True
    if not (fill_now or actionable):
        return False
    missing_front = not board.front_count
    urgent = a820_under_pressure(board)
    if plane == 1 and node < 4 and not (urgent or missing_front or fill_now and node >= 2):
        return False
    need_core = (any(name == board.core for name, _ in needed) and not board.core_upgraded and (plane > 1 or node >= 4)
                 and not any(s.zone == "front" and s.unit and s.unit.is_output and (s.unit.stars or 0) >= 2
                             for s in board.field))
    limit = 12 if (final or critical) and fill_now else 8 if final or critical else 5 if urgent or need_core else 3 if fill_now else 2
    if refreshes >= limit:
        return False
    purchase_budget = min(A820_COSTS[name] for name in affordable)
    if fill_now:
        purchase_budget = max(purchase_budget, 2)
    elif not (need_core or urgent) and any(name in A820_LATE_RECRUITS for name, _ in needed):
        purchase_budget = max(4, purchase_budget)
    reserve = a820_interest_reserve(board)
    if need_core or fill_now:
        reserve = _a820_spend_for_strength(board, reserve)
    expand = shop_rules._upgrade_budget(board, experience_price)
    if expand is not None and board.core_ready and (pressure < 3 or shop_rules._valuable_expansion(board)) and not critical:
        reserve = max(reserve, expand)
    return board.gold >= price + purchase_budget + reserve


def a820_preparation_sales(board: model.Board, *, experience_price: int | None = None) -> tuple[tuple[model.Slot, str], ...]:
    if (board.gold is None or not board.front_output_count
            or any(slot.unit is None and not slot.blocked for slot in board.field)):
        return ()
    field = {slot.unit.name: slot.unit for slot in board.field if slot.unit is not None}
    protected = set(board.lineup.preferences) | model.SPECIAL | {"砂金·戏浪"}
    final = board.stage == board.final_node
    healers = field.keys() & board.healers
    full_with_healing = board.used == board.capacity and bool(healers)
    stable = board.core_ready and full_with_healing
    tight_bench = len(board.empty_bench) < 2 and (board.used >= board.capacity or not formation._open_field_count(board))
    combo_count = len(field.keys() & model.COMBO_MEMBERS)
    giants_count = len(field.keys() & A820_GIANTS)
    mature_roster = stable and board.capacity >= 6 and not board.stage.startswith("1-")
    can_replace_reserve_healers = mature_roster and len(field.keys() & board.sustain) >= 2
    ready_reserves = set()
    funded_expansion = shop_rules.should_buy_exp(board, experience_price)
    if board.used < board.capacity:
        ready_reserves.update(source for source, _ in formation.deployment(board) if source.zone == "bench")
    elif (full_with_healing and not final and (funded_expansion or board.purchases_to_level == 1)
          and formation._open_field_count(board)):
        expanded = replace(board, capacity=board.capacity + 1)
        ready_reserves.update(source for source, _ in formation.deployment(expanded) if source.zone == "bench"
                              and (funded_expansion or not _a820_retired_transition(
                                  board, source.unit.name, field.keys())))
    if full_with_healing and not board.core_ready:
        # 主力未二星时仍保留一个独立的前台替补，优先留下已经能打或可以交接装备的角色。
        outputs = (s for s in formation._bench_candidates(board) if s.unit.name != board.core
                   and s.unit.is_output and formation._zone_allowed(board, s.unit, "front"))
        backup = max(outputs, key=lambda s: (formation.slot_priority(board, s.unit, "front"), s.unit.cost or 0), default=None)
        if backup is not None:
            ready_reserves.add(backup)
    replaced_healer = (stable and "风堇" in healers and len(healers) >= 2
                       and any((field[name].stars or 0) >= 2 for name in healers))
    guide_handoff = not board.empty_bench and _a820_finish_guide_formation(board, field.keys())
    candidates = []
    interest_candidates = []
    for slot in board.slots:
        unit = slot.unit
        if (slot.zone != "bench" or not slot.occupied or slot.blocked or unit is None or unit.stars not in (1, 2)
                or unit.equipment != 0 or unit.has_halo or slot in ready_reserves
                or unit.name in model.SPECIAL | {"砂金·戏浪"}):
            continue
        active = field.get(unit.name)
        if unit.name == board.core and active and (active.stars or 0) >= 2:
            if active.stars == 3:
                candidates.append((slot, "主力已三星，回收多余副本"))
            continue
        if not active and unit.name in A820_ENDGAME:
            continue
        if guide_handoff and unit.name == model.EVERNIGHT and unit.stars == 1:
            candidates.append((slot, "出售长夜月的闲置副本，为终阵换位腾格"))
            continue
        if unit.name == model.EVERNIGHT and (unit.stars == 1 or final) and A820_ENDGAME <= field.keys():
            candidates.append((slot, "终阵已齐，回收退场的长夜月"))
            continue
        if not active and unit.name == "万敌" and stable and _a820_guide_formation_ready(board, field.keys()):
            candidates.append((slot, "攻略羁绊已齐，收回旧花园候补"))
            continue
        obsolete = (not active and unit.name not in protected and unit.name not in board.sustain
                    and not (unit.name in model.COMBO_MEMBERS and combo_count < 4)
                    and not (unit.name in A820_GIANTS and giants_count < 2)
                    and not (unit.name in A820_GARDEN and len(field.keys() & A820_GARDEN) < 3)
                    and (final or not _a820_rail_transition(board, unit.name, field.keys())))
        if _a820_retired_transition(board, unit.name, field.keys()) and (unit.stars == 1 or stable):
            candidates.append((slot, "终阵已接替该过渡位"))
            continue
        surplus_sustain = (can_replace_reserve_healers and unit.name in board.sustain
                           and (unit.name not in protected or unit.name in {"符玄", "藿藿"} and giants_count >= 2))
        surplus_advance = unit.name == "知更鸟·晴歌" and {"花火", "星期日"} <= field.keys()
        if mature_roster and not active and (surplus_sustain or surplus_advance or obsolete):
            candidates.append((slot, "主力和保护已就位，回收无补位用途的候补"))
            continue
        if (mature_roster and active and unit.stars == 2 and unit.name != board.core
                and (active.stars or 0) >= 2):
            candidates.append((slot, "场上辅助已二星，回收多余二星同名牌"))
            continue
        if replaced_healer and not active and unit.name in board.healers and unit.name not in protected:
            interest_candidates.append((slot, "治疗位已接替，出售可抬升本轮利息"))
        if (unit.stars == 2 and obsolete and stable and board.stage.startswith(("2-", "3-"))
                and board.hp is not None and not a820_under_pressure(board) and (unit.cost or unit.name in A820_COSTS)):
            interest_candidates.append((slot, "确认无终阵用途的二星过渡牌，出售可抬升本轮利息"))
        if unit.stars != 1:
            continue
        if (_a820_redundant_shielder(board, unit.name, field.keys())
                and not any(source == slot for source, _ in formation.deployment(board))):
            candidates.append((slot, "已有两位生存角色，当前护盾候补无法补位"))
        elif active and (active.stars or 0) >= 2:
            candidates.append((slot, "已达到上场角色的目标星级"))
        elif obsolete:
            if full_with_healing or tight_bench and not unit.is_output:
                reason = "已有输出和治疗，回收无部署用途的过渡牌" if full_with_healing else "保留补主力和治疗的候补格"
                candidates.append((slot, reason))
        elif unit.name == "知更鸟·晴歌" and _a820_summeretto_redundant(board, field.keys()):
            candidates.append((slot, "已凑齐过渡阵容，晴歌暂无上场位置"))
    def proceeds(entry):
        unit = entry[0].unit
        return unit.cost or A820_COSTS.get(unit.name, 1)

    # 仅出售足以跨档的最少额外候补。实际每笔仍按游戏报价和余额回执核对。
    projected_gold = board.gold + sum(map(proceeds, candidates))
    next_tier = model.interest_tier(projected_gold, board.interest_cap) + model.INTEREST_STEP
    if not final and next_tier <= board.interest_cap and projected_gold + sum(map(proceeds, interest_candidates)) >= next_tier:
        for entry in sorted(interest_candidates, key=proceeds, reverse=True):
            candidates.append(entry)
            projected_gold += proceeds(entry)
            if projected_gold >= next_tier:
                break

    def priority(entry):
        quote = proceeds(entry)
        crosses_tier = (not final and model.interest_tier(board.gold + quote, board.interest_cap)
                        > model.interest_tier(board.gold, board.interest_cap))
        return crosses_tier, quote, -entry[0].index

    return tuple(sorted(candidates, key=priority, reverse=True))


def _a820_rail_transition(board: model.Board, name: str, deployed) -> bool:
    return (board.capacity < 6 and (board.stage or "").startswith("1-")
            and name in {"瓦尔特", "三月七"} and "星期日" in deployed)


def _a820_summeretto_redundant(board: model.Board, deployed) -> bool:
    return (board.core_ready and board.used == board.capacity and board.capacity >= 7 and "知更鸟" in deployed
            and len(model.COMBO_MEMBERS.intersection(deployed)) >= 4 and bool(board.healers.intersection(deployed)))


def _a820_emblem_members(board: model.Board, options, item, members) -> set[str]:
    return ({slot.unit.name for slot in board.field if slot.unit and slot.unit.name in members}
            | {o.slot.unit.name for o in options if o.slot.zone != "bench" and item in o.worn})


def _a820_unfinished_guide_loadout(board: model.Board, options, stock: Counter):
    loadouts = {o.slot.unit.name: o.worn for o in options if o.slot.zone != "bench"}
    full_cards = {s.unit.name for s in board.field if s.unit and s.unit.equipment == 3 and s.unit.name not in loadouts}
    worn = {role: Counter(items) for role, items in loadouts.items()}
    remaining = stock.copy()
    finished = board.stage == board.final_node
    for role, item in A820_GUIDE_LOADOUT:
        loadout = worn.get(role, Counter())
        if loadout[item]:
            loadout[item] -= 1
            continue
        if role in full_cards or len(loadouts.get(role, ())) >= 3 or finished and role not in worn:
            continue
        if item == model.DREAM_EMBLEM and not (stock[model.RED_DIAMOND] or stock[model.DREAM_EMBLEM]):
            continue
        if remaining[item]:
            remaining[item] -= 1
            yield role, item, Counter({item: 1})
        elif not finished or not A820_GUIDE_RECIPES[item] - stock:
            yield role, item, A820_GUIDE_RECIPES[item]


def a820_equipment_score(board: model.Board, option: model.EquipmentOption, *, emblem_counts=None) -> int:
    name, zone = option.slot.unit.name, option.slot.zone
    item, parts = option.action.name, option.action.ingredients
    worn = set(option.worn)
    final = board.stage == board.final_node
    pressure = a820_under_pressure(board) or final
    critical = board.hp is not None and board.hp <= A820_CRITICAL_HP
    main = name == board.core and zone == "front"
    if item is None or len(option.worn) >= 3:
        return 0
    if parts and (option.action.recipe_conflict or item not in A820_CRAFT_TARGETS
                  or model.recipe_result(parts) != item):
        return 0
    if zone == "bench":
        return 151 if name == "昔涟" and item == "永动机" and parts and item not in worn else 0
    if item == model.DREAM_EMBLEM:
        return 200 if main and item not in worn else 0
    if item == model.ROASTED_SWEET_POTATO:
        support = ("花火", "星期日", "刻律德菈", "风堇")
        if name in support and item not in worn and (name != "刻律德菈" or zone == "back"):
            return 148 - 4 * support.index(name) - 12 * len(option.worn)
        return 0
    if item in A820_EMBLEMS or item == "治疗星徽":
        members, thresholds = (board.healers, (2, 4, 6)) if item == "治疗星徽" else A820_EMBLEMS[item]
        count = (emblem_counts[item] if emblem_counts is not None else
                 len({s.unit.name for s in board.field if s.unit and s.unit.name in members}))
        if main or item in worn or name in members or (name == "刻律德菈" and zone != "back"):
            return 0
        if count + 1 in thresholds or item == "治疗星徽" and pressure and count == 0:
            stable_support = name in A820_UTILITY and name != "昔涟"
            if item == "奇兽花园星徽" and name == "千冶·刃" and zone == "back":
                return 159 - 7 * len(option.worn)
            return (175 if item == "连击星徽" else 151) + (6 if stable_support else 0) - 9 * len(option.worn)
        return 0
    if item in model.BASIC:
        if main and not worn and (pressure or final) and item in {"折叠小刀", "幸运星", "量产型装甲"}:
            return 43
        return 0
    if item == model.PRIVILEGED_PROPELLER:
        if item in worn:
            return 0
        if main:
            damage = worn.intersection((*A820_CORE_GEAR, *A820_BACKUP_DAMAGE))
            return 151 if critical or final or len(option.worn) <= 1 and not damage else 0
        if name in ("刻律德菈", "寒鸦", "花火") and (name != "刻律德菈" or zone == "back"):
            return 123 - 18 * len(option.worn)
        return 0
    if main:
        if item in A820_CORE_GEAR and item not in worn:
            return 164 - 8 * A820_CORE_GEAR.index(item)
        if (item == "火力风暴潮" and worn.issuperset(A820_CORE_GEAR) and model.DREAM_EMBLEM not in worn
                and (critical or final or board.stage.startswith("3-"))):
            return 134
        if item not in worn and item in A820_BACKUP_DAMAGE:
            if len(option.worn) >= 2 and not (critical or final):
                return 0
            if not worn.intersection((*A820_CORE_GEAR, *A820_BACKUP_DAMAGE)):
                return 136 if pressure or final else 121
            if final:
                return 104
        return 0
    if name == "昔涟" and item == "永动机" and item not in worn:
        return 151
    if name in A820_TEMP_OUTPUTS and zone == "front" and item in (*A820_CORE_GEAR, *A820_BACKUP_DAMAGE):
        main_available = any(u.name == board.core for u in board.units)
        return 110 if not worn and not main_available and (pressure or option.slot.unit.stars in (2, 3)) else 0
    if (zone == "front" and option.slot.unit.is_output and not worn and not parts and item in A820_BACKUP_DAMAGE
            and not any(u.name == board.core for u in board.units) and (critical or option.slot.unit.stars in (2, 3))):
        return 105
    repeat_wind_chip = name == "风堇" and item == "痛觉阻断芯片" and option.worn.count(item) < 2
    if name in board.sustain and item in A820_VANGUARD_GEAR and (item not in worn or repeat_wind_chip):
        if name == "真珠" and (parts or not (final or critical and not any(
                s.unit and s.unit.name in board.sustain - {name} for s in board.field))):
            return 0
        if (name != "风堇" and not (pressure or final)
                and any(s.unit and s.unit.name == "风堇" for s in board.field)):
            return 0
        preferred = {"痛觉阻断芯片": 12, "绝对热量": 11, "很硬的甲": 10, "光能盾牌": 7}.get(item, 0)
        return (103 if pressure else 88) + preferred + (8 if name == "风堇" else 0) - 18 * len(option.worn)
    utility = A820_UTILITY.get(name, ())
    if item == "动能激发剑" and item not in worn and name == "花火" and zone == "front":
        return 139 - 25 * len(option.worn)
    if utility and item in A820_TEAM_STARTUP and item not in worn and (name != "刻律德菈" or zone == "back"):
        return 110 - 25 * len(option.worn)
    if name == "刻律德菈" and zone != "back" or item not in utility or item in worn:
        return 0
    if name == "昔涟" and len(option.worn) >= 2 and "永动机" not in worn and not final:
        return 0
    return 129 - 8 * utility.index(item) - 25 * len(option.worn)


def a820_reforge_target(board: model.Board, inventory, options, *, upgraded=False):
    """只熔炼可核对的背包散件或闲置进阶装。"""
    counts = Counter(name for _, name in inventory)
    if not options:
        return None
    core_options = [o for o in options if o.slot.unit.name == board.core and o.slot.zone == "front"]
    worn = core_options[0].worn if core_options else None
    core_full = any(s.zone == "front" and s.unit and s.unit.name == board.core and s.unit.equipment == 3
                    for s in board.field)
    if worn is None and not core_full:
        return None
    unknown_worn = worn is not None and None in worn
    combo_count = len(_a820_emblem_members(board, options, "连击星徽", model.COMBO_MEMBERS))
    if (worn is not None and not unknown_worn and len(worn) < 3 and None not in counts
            and model.DREAM_EMBLEM not in worn and not counts[model.DREAM_EMBLEM] and not counts[model.RED_DIAMOND]
            and counts["生命之花"] and counts[model.BLUE_DIAMOND] > (combo_count < 4)
            and any(slot.zone == "front" and slot.unit and slot.unit.name == "花火" for slot in board.field)):
        return next(entry for entry in inventory if entry[1] == model.BLUE_DIAMOND)
    needs_damage = worn is not None and not unknown_worn and len(worn) < 3 and not set(worn).issuperset(A820_CORE_GEAR)
    needs_support = any(not o.worn and o.slot.unit.name in (board.sustain | A820_UTILITY.keys()) for o in options)
    if not (needs_damage or needs_support):
        return None
    protect = {model.RED_DIAMOND, model.DREAM_EMBLEM, model.PRIVILEGED_PROPELLER, *A820_CORE_GEAR, *A820_BACKUP_DAMAGE,
               "永动机", "电磁弹射器"}
    protect |= A820_VANGUARD_GEAR | A820_TEAM_STARTUP | A820_EMBLEMS.keys() | {"治疗星徽"}
    advanced = set(A820_CRAFT_TARGETS) - {model.DREAM_EMBLEM}
    keep = Counter({"轮滑鞋": 1, "折叠小刀": 1, "生命之花": 1, "光能电池": 2})
    if needs_damage:
        keep |= sum((recipe for name, recipe in A820_CORE_RECIPES.items() if name not in worn and not counts[name]),
                    Counter())
    keep |= sum((parts for _, _, parts in _a820_unfinished_guide_loadout(board, options, counts)), Counter())
    if needs_damage and "反螺旋舞步" not in worn and counts[model.RED_DIAMOND] and model.DREAM_EMBLEM not in worn:
        keep["生命之花"] += 1
    urgent = a820_under_pressure(board) or board.stage == board.final_node or upgraded
    if not urgent and board.stage.startswith("1-"):
        return None
    if (not upgraded and needs_damage and counts["永动机"] and any(
            o.slot.zone == "front" and o.slot.unit.name == "昔涟" and "永动机" in o.worn for o in options)):
        # 昔涟详情已确认穿戴，背包里的同名成品可用普通冶金炉换进阶装。
        return next(entry for entry in inventory if entry[1] == "永动机")
    if not urgent:
        keep["量产型装甲"] = max(1, keep["量产型装甲"])
        nearly_ready = needs_damage and bool(set(worn) & {model.DREAM_EMBLEM, *A820_CORE_GEAR}) and any(
            name not in worn and not counts[name] and sum((recipe - counts).values()) == 1
            for name, recipe in A820_CORE_RECIPES.items()
        )
        if not nearly_ready:
            keep["以太钻头"] = max(1, keep["以太钻头"])
    for option in equipment_order(board, options, inventory=counts):
        if option.action.ingredients:
            keep |= Counter(option.action.ingredients)
        elif option.action.name in model.BASIC:
            keep |= Counter({option.action.name: 1})
        else:
            protect.add(option.action.name)
    spare = [(point, item) for point, item in inventory if item not in protect and counts[item] > keep[item]
             and (item in model.BASIC or item in advanced and (not upgraded or not counts.keys() & model.BASIC))]
    opening_core_repair = (bool(board.stage and board.stage.startswith("1-")) and a820_under_pressure(board)
                           and needs_damage and worn == ()
                           and any(sum((recipe - counts).values()) == 1 for recipe in A820_CORE_RECIPES.values()))
    if None in counts or unknown_worn:
        # 装备读不全时，只动确认有重复的散件，并保留已知配方所需数量。
        # 第一位面承压且主力空装时，允许熔掉一件明确未被任何攻略配方保留的散件。
        spare = [(point, item) for point, item in spare
                 if item in model.BASIC and (counts[item] > 1 or opening_core_repair)]
    return max(spare, key=lambda entry: (entry[1] in model.BASIC if upgraded else entry[1] not in model.BASIC,
                                        counts[entry[1]] - keep[entry[1]]), default=None)


def a820_inventory_options(inventory, loadouts):
    """从实际在背包里的装备和已核对的配方生成选择。"""
    counts = Counter(inventory)
    actions = [model.Equipment(name) for name in counts if name]
    for parts, name in model.craftable_recipes(counts, A820_CRAFT_TARGETS):
        actions.append(model.Equipment(name, tuple(sorted(parts))))
    return tuple(model.EquipmentOption(slot, action, worn) for slot, worn in loadouts.items() for action in actions)


def a820_reward_score(name, inventory, loadout):
    """按全队装备计划预留的配方给奖励评分。"""
    stock = Counter(inventory)
    has_dream = model.DREAM_EMBLEM in loadout or stock[model.DREAM_EMBLEM]
    if not has_dream and (name == model.DREAM_EMBLEM or name == "生命之花" and stock[model.RED_DIAMOND] and not stock[name]):
        return 170
    if name == model.RED_DIAMOND and stock["生命之花"] and not (has_dream or stock[name]):
        return 155
    if name in A820_CORE_GEAR and name not in loadout and not stock[name]:
        return 145
    if name in {"永动机", "电磁弹射器", "蓄能帆", "痛觉阻断芯片"}:
        required = 2 if name == "痛觉阻断芯片" else 1
        return 120 - 15 * stock[name] if stock[name] < required else 0
    if name == model.PRIVILEGED_PROPELLER and not stock[name] and name not in loadout:
        return 18
    if name not in model.BASIC:
        return 0

    missing = [recipe for item, recipe in A820_CORE_RECIPES.items() if item not in loadout and not stock[item]]
    recipe_stock = stock.copy()
    if not has_dream and stock[model.RED_DIAMOND] and stock["生命之花"]:
        recipe_stock["生命之花"] -= 1
    together = sum(missing, Counter())
    after = recipe_stock + Counter({name: 1})
    if len(missing) == 2 and together - recipe_stock and not (together - after):
        return 137
    if not any(not (recipe - recipe_stock) for recipe in missing) and any(not (recipe - after) for recipe in missing):
        return 130
    if name == "轮滑鞋" and missing and not stock[name]:
        return 112
    if name == "光能电池" and stock[name] < 2 and not stock["永动机"]:
        return 102 if stock[name] else 83
    return max(1, 50 - A820_COMPONENT_ORDER.index(name) - 9 * recipe_stock[name])


def equipment_order(board: model.Board, options: tuple[model.EquipmentOption, ...], *, inventory=None,
                    dream_reforge=False) -> tuple[model.EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    emblem_counts = {item: len(_a820_emblem_members(board, options, item, members))
                     for item, (members, _) in {**A820_EMBLEMS, "治疗星徽": (board.healers, ())}.items()}
    ranks = [(a820_equipment_score(board, option, emblem_counts=emblem_counts), option,
              Counter(part for part in option.action.ingredients if part)) for option in options]
    counts = Counter(inventory) if inventory is not None else None
    use_dream = counts is not None
    if use_dream:
        verified = {o.slot.unit.name: Counter(o.worn) for o in options if o.slot.zone != "bench"}
        targets = Counter(A820_GUIDE_LOADOUT)
        guide_complete = all(verified.get(role, Counter())[item] >= count
                             for (role, item), count in targets.items())
        guide_plan = tuple(_a820_unfinished_guide_loadout(board, options, counts))
        main_worn = next((o.worn for o in options if o.slot.unit.name == board.core and o.slot.zone == "front"), ())
        has_emblem = model.DREAM_EMBLEM in main_worn
        hold_flower = len(main_worn) < 3 and not has_emblem and counts[model.RED_DIAMOND] > 0 and not counts[model.DREAM_EMBLEM]
        dream_recipe = A820_GUIDE_RECIPES[model.DREAM_EMBLEM]
        preserve_slot = not has_emblem and (counts[model.DREAM_EMBLEM] > 0 or hold_flower and (
            counts["生命之花"] > 0 or board.stage != board.final_node))
        final = board.stage == board.final_node
        equipped_damage = bool(set(main_worn).intersection((*A820_CORE_GEAR, *A820_BACKUP_DAMAGE, model.PRIVILEGED_PROPELLER)))
        core_pending = len(main_worn) < 3 and not set(A820_CORE_GEAR) <= set(main_worn)
        core_materials = sum((recipe for item, recipe in A820_CORE_RECIPES.items()
                              if core_pending and item not in main_worn and not counts[item]), Counter())
        cyrene_worn = next((o.worn for o in options if o.slot.unit.name == "昔涟"), ())
        cyrene_owned = any(unit.name == "昔涟" for unit in board.units)
        early_sail = (board.stage.startswith("1-") and a820_under_pressure(board) and not cyrene_owned
                      and not any(option.slot.unit.name == "昔涟" for option in options))
        opening_late_shop = (board.level is not None and board.level >= 7
                             and (board.stage == "2-7" or board.stage.startswith("3-")))
        battery_reserve = 0
        if len(cyrene_worn) < 3 and not (counts["永动机"] or "永动机" in cyrene_worn or final):
            if counts["光能电池"] >= 2:
                battery_reserve = 2
            elif not a820_under_pressure(board) and (cyrene_owned or opening_late_shop):
                battery_reserve = 1
    choices = []
    for score, option, materials in ranks:
        if not score:
            continue
        if use_dream:
            pair = option.slot.unit.name, option.action.name
            if not guide_complete and pair in targets and option.worn.count(option.action.name) >= targets[pair]:
                continue
            spending = materials or Counter((option.action.name,))
            if spending - counts:
                continue
            if materials and option.action.name == "永动机" and counts["永动机"]:
                continue
            reserve = Counter()
            guide_choice = False
            for role, item, parts in guide_plan:
                if early_sail and pair == ("花火", "蓄能帆") and item == "永动机":
                    continue
                if (role, item) == (option.slot.unit.name, option.action.name):
                    guide_choice = True
                    break
                if (role == option.slot.unit.name == board.core and item in A820_CORE_GEAR
                        and option.action.name in A820_CORE_GEAR and parts - counts):
                    continue
                reserve += parts
            if any(counts[part] < spending[part] + reserve[part] for part in spending.keys() & reserve.keys()):
                continue
            if option.action.name == model.DREAM_EMBLEM:
                if option.action.ingredients:
                    if counts[model.DREAM_EMBLEM] or materials != dream_recipe:
                        continue
                elif not counts[model.DREAM_EMBLEM]:
                    continue
            else:
                flower_cost = spending["生命之花"]
                if hold_flower and flower_cost >= counts["生命之花"] > 0:
                    continue
                if hold_flower and spending[model.RED_DIAMOND] >= counts[model.RED_DIAMOND]:
                    continue
                if (dream_reforge and flower_cost >= counts["生命之花"] > 0
                        and (equipped_damage or option.slot.unit.name != board.core)):
                    continue
                if preserve_slot and option.slot.unit.name == board.core and len(option.worn) >= 2:
                    continue
                if dream_reforge and equipped_damage and option.slot.unit.name == board.core and len(option.worn) >= 2:
                    continue
                if (core_pending and not final and option.action.name in model.BASIC
                        and counts[option.action.name] <= core_materials[option.action.name]):
                    continue
                if option.slot.unit.name != board.core and core_pending:
                    if any(counts[part] - spending[part] < core_materials[part]
                           for part in core_materials.keys() & spending.keys()):
                        continue
                if (spending["光能电池"] and option.action.name != "永动机"
                        and counts["光能电池"] - spending["光能电池"] < battery_reserve
                        and not (early_sail and pair == ("花火", "蓄能帆"))):
                    continue
        conflict = max(
            (other_score for other_score, other, other_parts in ranks if other.slot != option.slot
             and any(counts is None or materials[part] + other_parts[part] > counts[part]
                     for part in materials.keys() & other_parts.keys())), default=0,
        )
        # 有冲突时给缺少功能的角色优先。收益相近时优先穿现成装备，保留材料组合。
        marginal = score - max(0, conflict - score + 8) // 2
        core_first = (use_dream and core_pending and option.slot.unit.name == board.core
                      and option.action.name in (*A820_CORE_GEAR, *A820_BACKUP_DAMAGE, model.PRIVILEGED_PROPELLER, model.DREAM_EMBLEM))
        choices.append((core_first, use_dream and guide_choice, marginal, score, option))
    choices.sort(key=lambda item: item[:4], reverse=True)
    return tuple(option for _, _, _, _, option in choices)


def slot_priority(board: model.Board, unit: model.Unit, zone: model.Zone) -> int:
    lineup = board.lineup
    if lineup is None:
        return 10 + 5 * (unit.stars if unit.stars is not None else 0)
    if unit.name in lineup.cores and zone == 'front':
        return 124 if unit.name == '希露瓦' and (unit.stars or 0) < 2 else 155
    preferred = lineup.front if zone == 'front' else lineup.back
    quality = 16 * ((unit.stars or 1) - 1)
    if unit.name in preferred:
        base = 96 - 5 * preferred.index(unit.name)
    elif unit.name in board.sustain:
        base = 62
    elif zone == 'front' and unit.front and (unit.name in lineup.front + lineup.back):
        base = 60
    else:
        base = 26 if zone == 'front' and unit.is_output else 20
    if zone == 'back' and unit.name in lineup.dot and (unit.name in preferred):
        base += 12
    if zone == 'back' and unit.name == '星期日' and (lineup.core == model.CORE):
        base += 8
    if unit.name == '风堇' and board.capacity >= 7 and board.core_ready:
        base += 20
    if zone == 'back' and board.capacity >= 8 and (unit.name == '白露') and any((s.unit and s.unit.name == '风堇' for s in board.field)):
        base -= 24
    return base + quality + 4 * (unit.equipment or 0)


def _zone_allowed(board: model.Board, unit: model.Unit, zone: model.Zone) -> bool:
    """卡面标记是游戏推荐的站位，多数角色照推荐站；攻略有特殊要求的角色（lineup.guide_front）也能站前台。"""
    if unit.name == model.BACK_LEAD:
        return zone == ('front' if _a820_opening_lead(board) else 'back')
    if formation._can_use_zone(unit, zone):
        return True
    return zone == 'front' and board.lineup is not None and (unit.name in board.lineup.guide_front)


def _open_seat(board: model.Board, unit: model.Unit, row: tuple[model.Slot, ...]) -> model.Slot | None:
    open_slots = tuple((slot for slot in row if not slot.occupied and (not slot.blocked)))
    if not open_slots:
        return None
    zone = open_slots[0].zone
    (front_order, back_order) = _a820_guide_rows(board)
    order = front_order if zone == 'front' else back_order
    if zone == 'front' and (not board.front_output_count) and unit.is_output:
        position = 0
    else:
        position = order.index(unit.name) if unit.name in order else -1
    return min(open_slots, key=lambda slot: (slot.index != position, slot.index))


def _can_expand(board: model.Board, price: int | None) -> bool:
    if board.stage in ('1-1', '1-2', '1-3') and (board.hp is None or board.hp > A820_CRITICAL_HP):
        return False
    return price == 4 and board.level is not None and (board.level < 10) and (board.front_count > 0) and (board.used == board.capacity) and (formation._open_field_count(replace(board, capacity=board.capacity + 1)) > 0 or _a820_can_unlock_late_shop(board))


def should_probe_exp(board: model.Board, price: int | None) -> bool:
    return board.exp is None and _can_expand(board, price) and (board.gold is not None) and (formation._open_field_count(replace(board, capacity=board.capacity + 1)) > 0) and (board.gold >= price + _a820_experience_reserve(board))


def merge_purchase(board: model.Board, offer: model.Offer) -> bool:
    if board.lineup is None:
        return False
    copies = model._owned(board, offer.name)
    return model._merge_ready(copies) if offer.stars == 1 else offer.stars == 2 and offer.name == board.core and _a820_anaxa_two_star_pair(board, copies)


def has_merge_pair(board: model.Board) -> bool:
    lineup = board.lineup
    if lineup is None:
        return False
    names = lineup.preferences if lineup.combo_goal else tuple((name for (name, _) in lineup.stars))
    if _a820_anaxa_two_star_pair(board, model._owned(board, board.core)):
        return True
    return any((model._merge_ready(model._owned(board, name)) for name in names))


def _high_target(board: model.Board, name: str, stars: int, copies: tuple[model.Slot, ...]) -> int:
    (plane, node, _) = model._progress(board)
    lineup = board.lineup
    urgent = board.hp is not None and board.hp <= 55
    if name == board.core:
        return 3
    if stars >= 3 and lineup is not None and (lineup.three_star_level is not None) and (not urgent):
        return 3 if (board.level or 0) >= lineup.three_star_level else 2
    if stars >= 3 and (plane > 1 or (board.is_core(name) and (node >= 5 or model._merge_ready(copies)))):
        return 3
    return min(stars, 2)


def _quality_pressure(board: model.Board) -> int:
    if not board.core_ready:
        return 3
    field = {slot.unit.name: slot.unit for slot in board.field if slot.unit}
    if not field.keys() & board.healers:
        return 3
    if board.hp is not None and board.hp <= A820_LOW_HP and (board.capacity >= 6):
        if len(field.keys() & board.sustain) < 2:
            return 3
    if any((unit.name in {'白露', model.BACK_LEAD, '寒鸦', '星期日'} and unit.stars == 1 and model._merge_ready(model._owned(board, unit.name)) for unit in field.values())):
        return 2
    if any((shop_rules._needs_copy(board, name, stars, model._owned(board, name)) for (name, stars) in board.lineup.stars)):
        return 1
    return 0


def _potential_offer(board: model.Board, offer: model.Offer) -> model.Unit:
    lineup = board.lineup
    return model.Unit(offer.name, offer.front or offer.name in lineup.front, offer.back if offer.back is not None else offer.name in lineup.back or not offer.front, offer.stars, output=board.stage.startswith('1-') and offer.name in A820_EARLY_FRONT_DAMAGE, equipment=0)


def should_make_shop_space(board: model.Board, *, kept: dict[model.Slot, str] | None=None) -> bool:
    if not board.lineup or not board.front_count or board.gold is None:
        return False
    empty = len(board.empty_bench)
    if empty >= 2:
        return False
    candidates = shop_rules.disposable_bench(board, kept=kept)
    if kept is not None:
        kept.update(((slot, '装备未确认为空') for slot in candidates if slot.unit.equipment != 0))
    spare = next((slot for slot in candidates if slot.unit.equipment == 0), None)
    if spare is None:
        return False
    if not board.core_ready and empty == 0:
        return board.gold >= model.COSTS.get(board.core, 1)
    (plane, _, final) = model._progress(board)
    rescue = board.hp is not None and board.hp <= A820_LOW_HP and (_quality_pressure(board) >= 3)
    if plane < 2 and (not rescue) or board.gold < (2 if final or rescue else 7):
        return False
    for (name, target) in board.lineup.stars:
        copies = model._owned(board, name)
        if shop_rules._needs_copy(board, name, target, copies) and (not final or not copies or model._merge_ready(copies)):
            return True
    if empty == 0:
        freed = replace(board, slots=tuple((formation._empty(slot) if slot == spare else slot for slot in board.slots)))
        return bool(_a820_deployment(freed))
    return False


# 只给标准模式注入这套规则。超频、局内攻略和其他阵容沿用各自的声明。
LINEUP = replace(LINEUP, rules=model.LineupRules.bind(
    A820Board, deployment=_a820_deployment, slot_priority=slot_priority, zone_allowed=_zone_allowed,
    open_seat=_open_seat, can_expand=_can_expand, experience_reserve=_a820_experience_reserve,
    should_probe_exp=should_probe_exp, merge_purchase=merge_purchase, has_merge_pair=has_merge_pair,
    high_target=_high_target, quality_pressure=_quality_pressure, potential_offer=_potential_offer,
    high_purchase=_a820_purchase, high_refresh=_a820_refresh, should_make_shop_space=should_make_shop_space,
    equipment_score=a820_equipment_score, equipment_order=equipment_order,
))


class AnaxaA820Strategy(model.StrategyNotifications):
    """标准博弈的单局运营。所有预算和历史都只接受快照或已核实的回执。"""
    display_name = DISPLAY_NAME
    track_battle_health = track_supply = sync_bench_equipment = True
    allow_partial_shop = require_free_supply_button = True
    allow_dual_output = True
    restore_halo_preview_first = True
    acquired_basic_counts = ()
    reforgeable_items = frozenset()
    equipment_focus = None

    def __init__(self, strategy_id="s2_anaxa_a820"):
        self.strategy_id = strategy_id
        self.lineup = LINEUP
        self.cores = LINEUP.cores
        self.reset_match()

    def reset_match(self):
        self.paid_refreshes = Counter()
        self.free_refreshes = Counter()
        self.refresh_batches = set()
        self.interest_banks = {}
        self.transition_interest_floors = {}
        self.exp_per_plane = {}
        self.rejected_recruits = {}
        self.replaced_transitions = set()
        self.investments = set()
        self.interest_halo = None
        self.last_health = None
        self.closed_shop = None
        self.garden_recruits = Counter()
        self.inventory = ()
        self.applied_events = set()
        self.reforged = set()
        self.tokens_used = set()
        self.paid_halo_refreshes = Counter()
        self.lower_difficulty_tried = set()

    def record_dialog(self, receipt: model.DialogReceipt):
        if (not receipt.departed or not receipt.confirmation_sent or not receipt.selected
                or receipt.event_id in self.applied_events):
            return
        if receipt.page == model.Page.CHOICE and receipt.title in ("请选择投资策略", "投资策略"):
            self.investments.update(name for name in receipt.selected if name)
        elif receipt.page == model.Page.GARDEN and len(receipt.selected) == 1:
            name = receipt.selected[0]
            if name == "自由之角" and receipt.released:
                self.garden_recruits.clear()
            elif name in A820_GARDEN_COMPANIONS and receipt.recruited == (name,):
                self.garden_recruits[name] += 1
            else:
                return
        else:
            return
        self.applied_events.add(receipt.event_id)

    def event_board(self, board, stage, hp):
        current = self.decision_board(board)
        if current is None or not stage:
            return current
        health = self.last_health
        damage = 0
        if health and health.next_stage == stage and board.stage in (health.source_stage, stage):
            damage = max(0, health.hp_before - health.hp_after)
        return replace(current, hp=hp if hp is not None else board.hp, recent_damage=damage)

    def record_battle_health(self, health):
        if (health.source_stage and health.next_stage and health.source_stage != health.next_stage
                and health.hp_before is not None and health.hp_after is not None):
            self.last_health = health

    def record_refresh(self, receipt: model.RefreshReceipt):
        if receipt.automatic and receipt.changed:
            if self.closed_shop and self.closed_shop[0] == receipt.stage:
                self.closed_shop = None
            return
        key = receipt.stage, receipt.original_batch
        if not receipt.confirmed or key in self.refresh_batches:
            return
        self.refresh_batches.add(key)
        counts = self.free_refreshes if receipt.free else self.paid_refreshes
        counts[receipt.stage] += 1

    def record_experience(self, receipt: model.ExperienceReceipt):
        before = receipt.before
        if (not before or before.stage != receipt.stage or not receipt.dispatched
                or before.gold is None or receipt.gold_after is None or not receipt.actual_cost
                or receipt.actual_cost < 0 or receipt.gold_after < 0
                or before.gold - receipt.gold_after != receipt.actual_cost):
            return
        if receipt.gain is not None and 4 <= receipt.gain <= 8:
            self.exp_per_plane[before.stage.partition("-")[0]] = receipt.gain
        if (receipt.page != model.Page.BOARD or before.level is None or receipt.level != before.level + 1
                or receipt.capacity is None or receipt.capacity <= before.capacity):
            return
        board = self.decision_board(before)
        floor = a820_late_shop_interest_floor(board)
        if floor is not None:
            remaining = model.interest_tier(max(0, receipt.gold_after - 6), board.interest_cap)
            self.transition_interest_floors[board.stage] = min(a820_interest_reserve(board), max(floor, remaining))

    def record_deployment(self, stage, move, withdrawn, *, rejected):
        source, target = move
        if source.zone != "bench" or target.zone == "bench" or not source.unit:
            return
        name = source.unit.name
        if rejected:
            self.rejected_recruits.setdefault(stage, set()).add(name)
        elif (withdrawn and withdrawn.unit and name in A820_ENDGAME
              and withdrawn.unit.name not in A820_ENDGAME):
            self.replaced_transitions.add(withdrawn.unit.name)

    def observe_inventory(self, inventory, worn_gear):
        self.inventory = tuple(inventory)

    def decision_board(self, board):
        if board is None:
            return None
        stage = board.stage
        hp = self.last_health
        damage = max(0, hp.hp_before - hp.hp_after) if hp and hp.next_stage == stage else 0
        cap = max((A820_INTEREST_CAPS.get(name, model.INTEREST_CAP)
                   for name in self.investments), default=model.INTEREST_CAP)
        if any(s.unit and s.unit.has_halo and s.unit.name == self.interest_halo for s in board.field):
            cap = max(cap, 80)
        bank = self.interest_banks.get(stage, 0)
        if board.gold is not None:
            bank = self.interest_banks[stage] = max(bank, model.interest_tier(board.gold, cap))
        raw = board if isinstance(board, A820Board) else A820Board(**vars(board))
        return replace(raw, lineup=self.lineup, interest_cap=cap, interest_bank=bank,
                       recent_damage=damage, transition_interest_floor=self.transition_interest_floors.get(stage),
                       exp_per_purchase=self.exp_per_plane.get(stage.partition("-")[0], board.exp_per_purchase),
                       replaced_transitions=frozenset(self.replaced_transitions),
                       rejected_recruits=frozenset(self.rejected_recruits.get(stage, ())),
                       cyrene_perpetual_ready="永动机" in self.inventory)

    def prioritize_minerals(self, board):
        return False

    def open_box_for_space(self, board):
        return True

    def equipment_restrictions(self):
        return {}

    def consume_decision_trace(self):
        return None

    def is_inherited_equipment(self, name, item):
        return False

    def decide_blade_restore(self, slot, item, remaining, before, after):
        return None

    def should_read_equipment(self, slot, inventory):
        if not slot.unit or slot.unit.name in model.SPECIAL or slot.fixed_partner or slot.blocked:
            return False
        return slot.zone != "bench" or (slot.unit.name == "昔涟" and inventory.count("光能电池") >= 2
                                        and "永动机" not in inventory)

    @staticmethod
    def _loadouts(board, worn_gear):
        # 原格、身份和星级由公共层核实。件数缺读不能当作空装。
        worn = dict(worn_gear)
        return {slot: worn.get(slot.point, ()) for slot in board.slots
                if slot.occupied and slot.unit and slot.unit.stars in (1, 2, 3)
                and not slot.blocked and not slot.fixed_partner and slot.unit.name not in model.SPECIAL
                and slot.unit.equipment == len(worn.get(slot.point, ())) and all(worn.get(slot.point, ()))}

    def record_equipment_progress(self, receipt: model.EquipmentReceipt):
        if isinstance(receipt.action, model.ReforgeItemAction):
            self.reforged.add(receipt.stage)
        elif isinstance(receipt.action, model.UseConsumableAction) and receipt.action.item == model.FORTUNE_TOKEN:
            self.tokens_used.add(receipt.stage)

    @staticmethod
    def _token_rewards(loadouts, stock, role=None):
        targets = Counter(A820_GUIDE_LOADOUT)
        slots = {s.unit.name: s for s in loadouts if s.zone != "bench"}

        def missing(owner, item):
            worn = loadouts.get(slots.get(owner), ())
            return len(worn) < 3 and worn.count(item) + stock[item] < targets[owner, item]

        compatible = (("那刻夏", "火力风暴潮"), ("昔涟", "永动机"), ("花火", "蓄能帆"), ("风堇", "痛觉阻断芯片"))
        for owner, item in compatible:
            if owner in slots and (role is None or role == owner) and missing(owner, item):
                return slots[owner], (item, *(other for name, other in targets if other != item and missing(name, other)))
        return None, ()

    def decide_inventory_equip(self, state: model.InventoryEquipSnapshot) -> model.InventoryEquipAction:
        stop = model.SkipEquipAction()
        if not state.mode_confirmed or state.mode != "normal":
            return stop
        board = self.decision_board(state.board)
        layout = tuple((c.point, c.item) for c in state.inventory_cells if c.occupied)
        stock = Counter(name for _, name in layout)
        if (any(not point for point, _ in layout) or len(dict(layout)) != len(layout)
                or Counter(state.inventory) != Counter(n for _, n in layout if n)):
            return stop
        tokens = tuple(t.point for t in state.consumables if t.name == model.FORTUNE_TOKEN and t.charges != 0)
        furnace = (state.furnace and not state.reforge_deferred and board.stage not in self.reforged
                   and (state.reforge_charges or 0) > 0)
        if (board.stage != board.final_node and len(layout) == 1 and layout[0][1] in model.BASIC
                and not (furnace or tokens or a820_under_pressure(board))):
            return stop
        known = self._loadouts(board, state.worn_gear)
        field = sorted((s for s in known if s.zone != "bench"),
                       key=lambda s: slot_priority(board, s.unit, s.zone), reverse=True)
        if not any(s.unit.name == "昔涟" for s in field):
            field.extend(s for s in known if s.zone == "bench" and self.should_read_equipment(s, state.inventory))
        loadouts = {s: known[s] for s in field}
        options = a820_inventory_options(state.inventory, loadouts)
        reforge = (a820_reforge_target(board, layout, options, upgraded="升级锅炉" in self.investments)
                   if furnace else None)
        reserved = Counter()
        for choice in equipment_order(board, options, inventory=state.inventory,
                                      dream_reforge=bool(reforge and reforge[1] == model.BLUE_DIAMOND)):
            item, parts = choice.action.name, choice.action.ingredients
            spending = Counter(parts or (item,))
            if spending + reserved - stock:
                continue
            needed = spending.copy()
            points = []
            for point, name in layout:
                if needed[name]:
                    points.append(point)
                    needed[name] -= 1
            if parts:
                if item not in A820_CRAFT_TARGETS or model.recipe_result(parts) != item:
                    continue
                action = model.CraftEquipmentAction(parts, item, tuple(points),
                    allow_reverse_once=points[0][0] != points[1][0] or any(p[0] > points[0][0] for p, _ in layout),
                    require_exact_product=True)
            else:
                action = model.EquipInventoryItemAction(choice.slot, item, points[0], expected_worn=choice.worn,
                    allow_retry_once=False, emblem=item.endswith("星徽"), verify_detail=True)
            if action.key not in state.unavailable_actions:
                return action
            if (choice.slot.unit.name == board.core and item in (*A820_CORE_GEAR, model.DREAM_EMBLEM)
                    or choice.slot.unit.name == "昔涟" and item == "永动机"):
                reserved += spending
        if tokens and model.FORTUNE_TOKEN not in state.deferred_ops and state.stage not in self.tokens_used:
            target, _ = self._token_rewards(loadouts, stock)
            if target:
                return model.UseConsumableAction(model.FORTUNE_TOKEN, target, tokens[0], token_points=tokens)
        if reforge:
            point, name = reforge
            action = model.ReforgeItemAction(name, source_cell=point, furnace=state.furnace,
                                             expected_charges=state.reforge_charges)
            if action.key not in state.unavailable_actions and stock[name] > reserved[name]:
                return action
        return stop

    def halo_review(self, stage):
        return None

    def allow_halo_skip(self, stage):
        return True

    def allow_halo_replacement(self, stage, target, previous=None):
        return False

    def decide_halo_target(self, state: model.HaloTargetSnapshot):
        board = state.board
        excluded = state.assigned_points | state.unknown_assignment_points | state.excluded

        def available(s):
            return (s.zone == "front" and s.occupied and not s.blocked and not s.fixed_partner
                    and s.point not in excluded and (not s.unit or not s.unit.has_halo))

        named = tuple(s for s in state.candidates if s.unit and available(s))
        if named:
            target = max(named, key=lambda s: (
                board.core_ready and board.is_core(s.unit.name),
                board.core_ready and s.unit.name in {"花火", "星期日", "知更鸟", "昔涟"},
                s.unit.is_output and ((s.unit.stars or 0) >= 2 or board.is_core(s.unit.name)),
                slot_priority(board, s.unit, "front")))
            return model.SelectHaloTargetAction(target, target_first=True,
                position_candidates=(target, *(s for s in named if s != target)))
        anonymous = tuple(s for s in state.fallback_unidentified if not s.unit and available(s))
        if anonymous:
            return model.SelectHaloTargetAction(anonymous[0], target_first=True, allow_anonymous=True,
                                                position_candidates=anonymous)

    def record_halo_selection(self, stage, target, title):
        if title == "富翁的梦泡" and target.unit:
            self.interest_halo = target.unit.name

    def record_halo_refresh(self, state, action):
        if state.refresh_price:
            self.paid_halo_refreshes[state.stage] += 1
            if action.reduce_difficulty:
                self.lower_difficulty_tried.add(state.stage)

    def probe_halo_option(self, state):
        return self.decide_halo_option(state)

    def decide_halo_option(self, state: model.HaloSnapshot):
        target, stage, gold = state.target, state.stage, state.gold
        if (not state.target_verified or not target or target.zone != "front" or state.target_assigned is not False
                or target.point in state.assigned_points | state.excluded or target.unit and target.unit.has_halo):
            return model.SkipHaloAction()
        board = self.decision_board(state.board) if state.board and state.board.stage == stage else None
        hp = board.hp if board else None
        critical = hp is not None and hp <= A820_CRITICAL_HP
        strong = (hp is not None and hp >= 65 and board.core_ready and target.unit and target.unit.name == board.core)
        safe, ordinary, harder = [], [], []
        for card in state.options:
            text, difficulty, extra = card.effect_text, card.difficulty, card.extra_capacity
            if (not card.title or not text or card.unknown or difficulty is None or extra is None
                    or card.uses_extra_capacity and not extra or extra and (not board or board.used + extra > board.capacity)
                    or any(risk in text for risk in model.HALO_RISKS)):
                continue
            priority = a820_halo_score(card.title, target.unit, board, gold)
            if priority == 0:
                continue
            score = priority * 10 - difficulty if priority is not None else (
                halo_effect_score(card, support=True, limit=5) or 0)
            if not difficulty:
                safe.append(card)
                if score:
                    ordinary.append((score, card))
            elif (difficulty <= (1 if critical or hp is None else 3)
                  or strong and difficulty <= 5 and (priority or 0) >= 80
                  or critical and not state.can_skip and difficulty <= 3 and card.title == "靴履收藏家"
                  and "反重力皮靴改件" in text):
                if score >= 200:
                    harder.append((difficulty, -score, card))
        best = max(ordinary, key=lambda x: x[0], default=None)
        backup = best[1] if best else min(harder, key=lambda x: x[:2])[2] if harder else None
        forced = not safe and not backup and not state.can_skip
        index = 1 - backup.index if backup else state.attempt_round % 2
        cost, remaining = state.refresh_price, state.refresh_remaining
        if (state.attempt_round < min(8, state.refresh_limit) and (not best or best[0] < 720)
                and cost in (0, 1, 2) and gold is not None and gold >= cost
                and ((remaining or 0) > 0 or cost == 2 and remaining is None)
                and any(c.index == index and c.title for c in state.options)):
            if not cost:
                return model.RefreshHaloAction(index)
            paid = self.paid_halo_refreshes[stage] or state.refresh_spent
            cap = board.interest_cap if board else model.INTEREST_CAP
            lower = bool(stage == "1-9" and paid and stage not in self.lower_difficulty_tried
                         and not best and backup and cost == 1 and gold >= 20
                         and model.interest_tier(gold, cap) == model.interest_tier(gold - cost, cap))
            weak = best and (critical and best[0] <= 200 or best[0] < 450 and target.unit
                             and target.unit.name == model.CORE and board and board.core_ready)
            reserve = 4 if board and board.core_ready else 7
            if board:
                reserve = max(reserve, a820_interest_reserve(replace(board, gold=gold)))
            if cost == 1 and (forced or critical and not best and not state.can_skip):
                reserve = 0
            if ((state.attempt_round < 3 or forced) and (not best or weak)
                    and (not paid or forced or lower) and (lower or gold - cost >= reserve)):
                return model.RefreshHaloAction(index, reduce_difficulty=lower)
        if not best and state.can_skip:
            return model.SkipHaloAction()
        chosen = best[1] if best else safe[0] if safe else backup
        return model.SelectHaloOptionAction(chosen.index, target) if chosen else model.SkipHaloAction()

    def _investment(self, state, board, inventory):
        environment = state.title == "投资环境"
        excluded = (*guide.INVESTMENT_BLACKLIST, "买断制", "好运来", "分解万物", *guide.INVESTMENT_RESTRICTIONS)
        cards = {c.index: c for c in state.cards}
        groups = state.groups or tuple((i,) for i in cards)
        allowed, scores, ranked, catalog = [], {}, [], []
        for group in groups:
            if not group or any(i not in cards for i in group):
                continue
            entries = tuple(cards[i] for i in group)
            if any(word in re.sub(r"\s+", "", c.title + c.effect_text).replace("!", "！")
                   for c in entries for word in excluded):
                continue
            allowed.append(group)
            effects, costs, known = [], [], 0
            for c in entries:
                value = a820_investment_score(c.title, None if environment else board,
                                              state.stage or "1-1", inventory, self.investments)
                if value is not None:
                    known += value
                    continue
                effects.append(c.effect_text)
                if environment or c.title not in guide.INVESTMENT_WHITELIST:
                    costs.append(c.effect_text)
            effect = "。".join(effects)
            cost_text = re.sub(r"敌人难度(?:降低|[-－−])[1-9]\d*", "", "。".join(costs).replace("已损失小队生命值", ""))
            result = guide.investment_score(effect, cost_text, known_score=known, lineup=self.lineup,
                                            stage=state.stage, board=board, priorities=self.lineup.preferences)
            if result is None:
                continue
            score, restricted = result
            scores[group] = score
            if score > 0 or not environment and all(c.title in guide.INVESTMENT_WHITELIST for c in entries):
                ranked.append((score, group))
            if (state.catalog_first and not restricted and any(c.uncollected and c.title for c in entries)
                    and not re.search(r"从商店中移除|交换[^。；]{0,24}(?:生命值|金币)|移除[^。；]{0,24}角色", effect)):
                catalog.append((score, group))
        chosen = max(catalog or ranked, key=lambda row: row[0], default=(0, None))[1]
        if not environment and state.refresh_available and cards and all(c.title for c in cards.values()):
            counts = dict(state.investment_refresh_counts)
            for group in state.refreshable_groups:
                if (counts.get(group) == 1 and group != chosen and (not chosen or
                        max(scores.values(), default=0) < 65 and scores.get(group, 0) < 45)):
                    return model.RefreshDialogAction((group,))
        chosen = chosen or next((g for i in (1, 0, 2) for g in allowed if i in g), None)
        return model.SelectDialogIndicesAction(chosen) if chosen else model.SkipDialogAction()

    def _garden(self, state, board, cards):
        hp = state.hp if state.hp is not None else board.hp if board else None
        gold = state.gold if state.gold is not None else board.gold if board else None
        benefits = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升", "幸运一击伤害提升",
                    *guide.SAFE_BENEFITS, "获得更多", "获得额外")
        ranked = []
        for card in cards:
            text = card.effect_text
            if not text and re.fullmatch(r"第\d+项", card.title):
                continue
            score = a820_garden_score(card.title, board=board, stage=state.stage, hp=hp, gold=gold,
                                      copies=self.garden_recruits[card.title])
            if score is None:
                default = len(benefits) if re.search(r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", text) else 24
                score = 26 - next((i for i, word in enumerate(benefits) if word in text), default)
            risky = (score < 0 or any(word in text for word in guide.EVENT_RISKS) or bool(re.search(
                r"(?:敌人|敌方(?:小队|全体|目标)?)(?:获得|提高|提升|增加)|交换.{0,12}(?:生命|金币)|花园里的奇美拉们都获得了自由", text)))
            if card.title == "严酷恶魔" and score > 0:
                risky = False
            ranked.append((risky, -score, card.index, card))
        return min(ranked, default=(None, None, None, None), key=lambda row: row[:3])[3]

    @staticmethod
    def _reward_assets(state, loadouts):
        # 待到账只参与本批连续选奖，不写入实物库存。穿戴仅抵扣对应角色目标。
        stock = (*state.inventory_items, *state.pending_reward_items)
        equipped = Counter((s.unit.name, item) for s, worn in loadouts.items() if s.zone != "bench" for item in worn)
        covered = (equipped & Counter(A820_GUIDE_LOADOUT)).elements()
        others = tuple(item for owner, item in covered if owner != model.CORE)
        core = next((worn for s, worn in loadouts.items() if s.zone == "front" and s.unit.name == model.CORE), ())
        return (*stock, *others), core

    @staticmethod
    def allows_reward_resume(title, stage, mode):
        return title == model.FORTUNE_TOKEN and mode == "normal" and stage == model.BOSS_STAGES["normal"][-1]

    def decide_dialog(self, state: model.DialogSnapshot) -> model.DialogAction:
        title = state.title
        cards = tuple(c for c in state.cards if c.index not in state.attempted_indices)
        board = self.event_board(state.board, state.stage, state.hp)
        loadouts = self._loadouts(board, state.worn_gear) if board else {}
        inventory, core = self._reward_assets(state, loadouts)

        def reward(item):
            return a820_reward_score(item, inventory, core)

        if title in ("投资环境", "请选择投资策略", "投资策略"):
            return self._investment(state, board, (*inventory, *core))
        if state.page == model.Page.GARDEN:
            chosen = self._garden(state, board, cards)
        elif title == "补给阶段":
            ranked = []
            for card in cards:
                if card.selected:
                    continue
                score = a820_reward_recruit_score(board, card.title, front=card.supply_front)
                if score < 0:
                    continue
                if not card.title or card.title in ("补给卡片", "角色未辨认"):
                    score = 0
                if card.supply_item:
                    score += reward(card.supply_item) // 3
                ranked.append((score, card))
            if (state.refresh_available and state.refresh_remaining != 0 and ranked and len(ranked) == len(state.cards)
                    and all(0 < score < 90 and card.title and card.title != "角色未辨认" for score, card in ranked)):
                return model.RefreshDialogAction()
            chosen = max(ranked, key=lambda row: (row[0], -row[1].index), default=(0, None))[1]
        elif title == "遭遇节点":
            levels = []
            for card in cards:
                match = re.fullmatch(r"遭遇其([一二三四五六七八九1-9])(?:（难度标记）)?", card.title)
                if match:
                    level = int(match[1]) if match[1].isdecimal() else "一二三四五六七八九".index(match[1]) + 1
                    levels.append((level, card.index, card))
            if (len(levels) == 2 and min(levels)[0] > 1 and state.stage and state.refresh_available
                    and not state.refreshes_used and (state.refresh_remaining or 0) > 0):
                return model.RefreshEncounterAction(state.stage, state.cards, state.refresh_remaining)
            if levels and (len(levels) == 2 or min(levels)[0] == 1):
                chosen = min(levels)[2]
            else:
                chosen = next((c for c in cards if c.title in ("普通遭遇", "普通挑战", "稳妥迎战")), None)
        elif title in ("员工招募书", "员工聘用书", "专家邀请函"):
            chosen = max((c for c in cards if c.title and c.title not in model.SPECIAL),
                         key=lambda c: (a820_reward_recruit_score(board, c.title), -c.index), default=None)
        elif title == model.FORTUNE_TOKEN or state.consumable_item == model.FORTUNE_TOKEN:
            final = state.stage == model.BOSS_STAGES["normal"][-1] and state.mode == "normal"
            if state.resuming and not self.allows_reward_resume(title, state.stage, state.mode):
                return model.SkipDialogAction()
            priorities = ()
            if state.consumable_item == model.FORTUNE_TOKEN:
                slot, priorities = self._token_rewards(loadouts, Counter(state.inventory_items), state.consumable_target)
                if not slot or slot != state.consumable_slot:
                    return model.SkipDialogAction()
            if title == model.FORTUNE_TOKEN and (not state.consumable_item or final):
                priorities += tuple(item for _, item in A820_GUIDE_LOADOUT if reward(item) > 0)
                if final:
                    priorities += ("信心注入器", "流星飞翼", "胜利之旗", "武器大师")
            chosen = next((c for name in priorities for c in cards if c.title == name), None)
            if chosen:
                return model.SelectDialogIndicesAction((chosen.index,), verify_inventory_gain=True)
        elif title == "星徽秘典":
            order = A820_EMBLEM_PREFERENCES
            chosen = min((c for c in cards if c.title.endswith("星徽")),
                         key=lambda c: (order.index(c.title) if c.title in order else len(order), c.index), default=None)
        elif title in model.ITEM_CHOICES:
            order = (*self.lineup.preferences, *A820_SUPPLY_ITEMS)
            chosen = min((c for c in cards if c.title), key=lambda c: (
                -reward(c.title), order.index(c.title) if c.title in order else len(order), c.index), default=None)
        elif state.page == model.Page.TREASURY and state.claim_point:
            return model.ClickDialogPointAction(state.claim_point, "领取宝库")
        elif re.fullmatch(r"[1-5]费聘用书", title):
            order = self.lineup.preferences
            chosen = min(cards, key=lambda c: (c.title in model.SPECIAL,
                         order.index(c.title) if c.title in order else len(order),
                         c.title not in model.SUSTAIN, c.index), default=None)
        else:
            return lineup_event(state, self.lineup)
        return model.SelectDialogIndicesAction((chosen.index,)) if chosen else model.SkipDialogAction()

    def battle_roster(self, board, worn_gear):
        return tuple(s.unit.name for s in board.field if s.unit)

    def decide_battle(self, board, failed_moves, *, can_retry, returned_to_prep=False):
        blocked = "" if board.front_count and board.used <= board.capacity else "出战前未确认前台或部署人数不符"
        return model.BattlePlan(self.lineup, blocked=blocked, summary=f"{board.stage} A820 已核对出战阵容")

    @staticmethod
    def _experience(board, price, deferred, *, overflow=False):
        if "经验" in deferred or not price or board.experience_price(price) != price:
            return None
        probe = board.exp is None
        if probe:
            if "经验探买" in deferred or not should_probe_exp(board, price):
                return None
        elif not shop_rules.should_buy_exp(board, price):
            return None
        count = 1 if probe else board.purchases_to_level
        action = model.OverflowBuyExpAction if overflow else model.BuyExpAction
        return action(count, probe, quoted_price=price, budget=count * price, max_gain=8)

    @staticmethod
    def _shop_key(board, refreshes):
        return board.stage, board.slots, board.level, board.capacity, board.gold, refreshes

    def decide_shop(self, state: model.ShopSnapshot) -> model.ShopAction:
        board = self.decision_board(state.board)
        key = self._shop_key(board, state.refreshes_used)
        if board.gold is None or state.rail_catalog is not None:
            self.closed_shop = key
            return model.CloseShopAction()
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns)
        if offer := _a820_purchase(board, offers, state.experience_cost, None):
            return model.BuyShopOfferAction(offer, merge_purchase(board, offer))
        # 缺栏时先复读。即使重读次数耗尽，也不刷新掉未确认的首张终阵牌。
        if state.unknown_columns and not state.allow_partial:
            return model.CloseShopAction()
        protect = any(o.name in A820_ENDGAME and o.cost > board.gold
                      and not model._owned(board, o.name) for o in state.offers)
        price = state.refresh_price
        counts = self.paid_refreshes if price else self.free_refreshes
        if (not protect and not state.unknown_columns and price is not None and price <= board.gold
                and _a820_refresh(board, price, counts[board.stage], state.experience_cost)):
            return model.RefreshShopAction()
        self.closed_shop = key
        return model.CloseShopAction()

    def decide_overflow(self, state: model.OverflowSnapshot) -> model.OverflowAction:
        board = self.decision_board(state.board)
        moves = _a820_deployment(board, overflow=True)
        if moves and _move_plan(moves, state.failed_moves):
            return model.OverflowMoveAction(*moves[0])
        if not state.optional and (exp := self._experience(board, state.experience_cost, state.deferred_ops, overflow=True)):
            return exp
        choices = shop_rules.disposable_bench(board)
        deployed = {s.unit.name for s in board.field if s.unit}
        protected = model.SPECIAL | set(board.cores) | {"昔涟", "砂金·戏浪"} | (A820_ENDGAME - deployed)
        if board.stage == board.final_node and board.front_count and board.used == board.capacity:
            choices += tuple(s for s in board.slots if s.zone == "bench" and s.unit and s.unit.stars == 1)
        if state.visual_slots:
            choices += shop_rules.overflow_reserves(board)
        for slot in choices:
            if (slot.zone == "bench" and slot.occupied and slot.unit and not slot.blocked and not slot.fixed_partner
                    and slot.point not in state.blocked_points and slot.unit.stars in (1, 2)
                    and slot.unit.name not in protected and not slot.unit.has_halo and slot.unit.equipment == 0
                    and board.gold is not None):
                return model.OverflowSellAction(slot, minimum_price=1)
        return model.OverflowAbortAction("未确认可上场、扩容或安全出售的候补，保留棋盘")

    def decide_prep(self, state: model.PrepSnapshot) -> model.PrepAction:
        if not state.mode_confirmed or state.mode != "normal":
            return model.BlockPrepAction("标准博弈模式未确认，保留当前对局")
        if state.halo_preview:
            return model.EnterHaloAction()
        if (state.rewards.can_open_box or state.has_uncollected_rewards) and "武装箱" not in state.deferred_ops:
            return model.CollectRewardsAction("box")
        if state.rewards.can_collect_minerals and "晶矿" not in state.deferred_ops:
            return model.CollectRewardsAction("minerals")
        self.observe_inventory(state.inventory_items, state.worn_gear)
        board = self.decision_board(state.board)
        stage, deferred = board.stage, state.deferred_ops
        if "部署" not in deferred and (plan := _move_plan(_a820_deployment(board), state.failed_moves)):
            return plan
        if board.gold is not None and "投影仪" not in deferred:
            for name, ceiling in zip(model.PROJECTORS, (1, 3, None)):
                tools = tuple(t for t in state.consumables if t.name == name)
                if name in deferred or len(tools) != 1:
                    continue
                if target := a820_projector_target(board, tools[0].charges, max_cost=ceiling):
                    return model.UseConsumableAction(name, target, tools[0].point, expected_charges=tools[0].charges)
        if (board.has_bench_space and state.disassembly_tool_ready and state.wrench_point and state.wrench_charges
                and "拆装" not in deferred):
            for source in board.field:
                if (not source.unit or not source.unit.removable_equipment
                        or f"拆装:{source.point}" in deferred or f"已拆装:{source.unit.name}" in deferred):
                    continue
                target = formation.stronger_bench_copy(board, source, preserve_gear=False)
                if target and target.unit.equipment is not None and target.unit.equipment < source.unit.equipment:
                    return model.DisassembleAction(source, target, purpose="upgrade", tool_point=state.wrench_point)
        price = state.experience_cost
        if "备战腾位" not in deferred:
            for slot, _ in a820_preparation_sales(board, experience_price=price):
                if slot.point not in state.blocked_sales and not slot.fixed_partner:
                    return model.SellUnitAction(slot, minimum_price=1, as_three_star_spare=board.is_core(slot.unit.name))
        if ("商店" not in deferred and board.gold is not None and (board.has_bench_space or has_merge_pair(board))
                and self.closed_shop != self._shop_key(board, state.refreshes_used)):
            return model.OpenShopAction()
        if exp := self._experience(board, price, deferred):
            return exp
        if "部署" not in deferred and (move := formation.anaxa_front_fallback(board)):
            if move[0].unit.name not in board.rejected_recruits and (plan := _move_plan((move,), state.failed_moves)):
                return plan
        if not state.equip_done and "配装" not in deferred and (not state.fast_mode or stage in model.BOSS_STAGES["normal"]):
            return model.RunEquipAction()
        if state.advance_text == "选择主角":
            return model.EnterHaloAction()
        return model.AdvanceBoardAction()


def create_strategy(binding: model.StrategyBinding):
    if binding.mode == "overclock":
        title, lineup, focus = MODE_PROFILES["overclock"]
        return AnaxaServalPolicy(binding.strategy_id, title, lineup, focus)
    if binding.mode == "normal":
        return AnaxaA820Strategy(binding.strategy_id)
    raise ValueError("未识别的博弈模式")


class AnaxaA820Runner(RecommendedEquipmentRunner):
    three_star_spare_only = frozenset((model.CORE,))


RUNNER = AnaxaA820Runner
AUTONOMOUS_STRATEGY = create_strategy
