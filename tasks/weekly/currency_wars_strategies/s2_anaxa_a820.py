"""货币战争 · 那刻夏（A820）。"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tasks.weekly.currency_wars_strategies._equipment import EquipmentOption

from collections import Counter
from collections.abc import Set
from dataclasses import replace

from tasks.weekly import currency_wars_driver as model
from tasks.weekly.currency_wars_strategies import _formation as formation
from tasks.weekly.currency_wars_strategies import _shop as shop_rules
from tasks.weekly.currency_wars_strategies._workflow import StrategyRunner

DISPLAY_NAME = "那刻夏（A820）"
ORDER = 20
VISIBLE = True
LINEUP = model.Lineup((model.CORE,), (model.CORE, "花火", "星期日", "昔涟", "知更鸟", model.BACK_LEAD),
                      (model.BACK_LEAD, "白露", "星期日", "赛飞儿", "万敌", "寒鸦", "风堇", model.EVERNIGHT, "千冶·刃", "知更鸟·晴歌",
                       "符玄", "藿藿"),
                      ((model.CORE, 3), (model.BACK_LEAD, 2), ("白露", 2), ("花火", 2), ("星期日", 2),
                       ("万敌", 2), ("赛飞儿", 2), ("寒鸦", 2), ("风堇", 2), ("昔涟", 2),
                       ("千冶·刃", 2), ("知更鸟", 2)),
                      frozenset((*model.FRONT_SUPPORT, "昔涟")), a820=True)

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



def _a820_opening_lead(board: model.Board) -> bool:
    return board.stage.startswith("1-") and board.capacity <= 5


def _a820_guide_rows(board: model.Board) -> tuple[tuple[str, ...], tuple[str, ...]]:
    phase = 2 if board.capacity >= 8 else 0 if _a820_opening_lead(board) else 1
    return model.A820_SEATING[phase]


def _a820_sunday_to_rear(board: model.Board, front: tuple[model.Slot, ...], rear: tuple[model.Slot, ...],
                         candidates: tuple[model.Slot, ...], spare: model.Slot | None) -> tuple[model.Move, ...]:
    if not board.a820 or board.capacity < 7 or not board.core_ready:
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
    protected = set(board.lineup.preferences) | model.COMBO_MEMBERS | model.A820_GIANTS | model.A820_GARDEN | board.sustain | model.SPECIAL
    field = {slot.unit.name for slot in board.field if slot.unit}
    second_healer = (board.healers - (set(board.lineup.preferences) | model.COMBO_MEMBERS | model.A820_GIANTS | model.A820_GARDEN)
                     if cyrene_ready and "白露" in field and len(field & model.COMBO_MEMBERS) >= 4
                     and len(field & model.A820_GIANTS) >= 2 else frozenset())
    disposable = [s for s in rear if s.unit and s.unit.equipment == 0
                  and (s.unit.name not in protected or s.unit.name in second_healer)
                  and formation.can_move(board, s, spare) and formation.can_move(board, sunday, formation._empty(s))]
    victim = min(disposable, key=lambda s: formation.slot_priority(board, s.unit, "back"), default=None)
    return ((victim, spare), (sunday, formation._empty(victim)), (incoming, formation._empty(sunday))) if victim else ()


def _a820_guide_formation_ready(board: model.Board, field: set[str]) -> bool:
    return (board.core_ready and len(field & model.COMBO_MEMBERS) >= 4
            and len(field & model.A820_GIANTS) >= 2 and bool(field & board.healers))


def _a820_finish_guide_formation(board: model.Board, field: Set[str]) -> tuple[model.Slot, model.Slot] | None:
    if (not board.a820 or board.used != 9 or board.capacity < 9 or not board.core_ready
            or field != (model.A820_ENDGAME - {"千冶·刃"}) | {model.EVERNIGHT}):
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
            and victim in model.A820_GARDEN_RESERVES and _a820_guide_formation_ready(board, after))


def _a820_hanya_replaces_bailu(board: model.Board, after: Set[str]) -> bool:
    if (not board.a820 or board.capacity < 7 or "风堇" not in after or "寒鸦" not in after
            or not _a820_guide_formation_ready(board, after)):
        return False
    return any(slot.unit and slot.unit.name == "风堇"
               and ((slot.unit.stars or 0) >= 2 or (slot.unit.equipment or 0) > 0
                    or board.hp is not None and board.hp > model.A820_CRITICAL_HP)
               for slot in board.field)


def _a820_late_replacement(board: model.Board, source: model.Unit, victim: model.Unit, field: set[str], after: set[str]) -> int:
    """Prefer a confirmed handoff from an expendable unit to its endgame role."""
    transitions = model.A820_LATE_TRANSITIONS.get(source.name, ())
    if (source.name not in model.A820_ENDGAME
            or (victim.equipment != 0
                and not _a820_can_bench_geared_transition(board, source.name, victim.name, after))
            or not board.core_ready and (board.capacity < 5 or victim.is_output)
            or len(after & model.COMBO_MEMBERS) // 2 < len(field & model.COMBO_MEMBERS) // 2
            or (len(field & model.A820_GARDEN) >= 3 > len(after & model.A820_GARDEN)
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
    two_giants = len(field_names & model.A820_GIANTS) == 2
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
                score += 40 * (source.unit.name in model.A820_ENDGAME)
                score += 24 * (source.unit.name in (guide_front if zone == "front" else guide_back))
                if combo_count == 3 and source.unit.name in model.COMBO_MEMBERS:
                    score += 42
                    score += 12 * (source.unit.name in model.A820_GUIDE_COMBO)
                if zone == "front":
                    score += 100 if board.front_count == 0 else 18 if board.front_count == 1 and board.capacity >= 4 else 0
                    if need_output and source in bench_outputs:
                        score += 120
                if not sustain_count and source.unit.name in board.sustain:
                    emergency = board.hp is not None and board.hp <= model.A820_CRITICAL_HP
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
                    if (unit.name in model.A820_ENDGAME and not (robin_handoff or cyrene_handoff or need_output and adds_output)
                            or (source.unit.name in model.A820_ENDGAME | {"白露"} and unit.equipment != 0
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
                if (guide_ready and source.unit.name in model.A820_GARDEN - model.A820_ENDGAME and unit.name in board.healers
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
                          and board.hp <= model.A820_CRITICAL_HP)
                if not rescue and after_combo // 2 < combo_count // 2:
                    continue
                if two_giants and not rescue and unit.name in model.A820_GIANTS and source.unit.name not in model.A820_GIANTS:
                    continue
                combo_delta = 42 * (after_combo // 2 > combo_count // 2)
                surplus_combo = after_combo >= 4 and combo_count > after_combo
                if unit.name in model.COMBO_MEMBERS and source.unit.name not in model.COMBO_MEMBERS and not surplus_combo:
                    combo_delta -= 30
                if source.unit.name == "寒鸦" and unit.name not in model.COMBO_MEMBERS:
                    combo_delta += 12
                if after_combo >= 4 > combo_count and source.unit.name in model.A820_GUIDE_COMBO:
                    combo_delta += 24
                garden_lost = len(field_names & model.A820_GARDEN) >= 3 > len(next_members & model.A820_GARDEN)
                if garden_lost:
                    if _a820_guide_can_drop_garden(board, source.unit.name, next_members):
                        combo_delta += model.A820_GARDEN_GAIN
                    elif not rescue and after_combo // 2 <= combo_count // 2:
                        continue
                combo_delta += _a820_formation_gain(field_names, next_members)
                if cyrene_handoff:
                    combo_delta += 60
                if source.unit.name in model.A820_ENDGAME and unit.name not in model.A820_ENDGAME:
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
    if (not board.a820 or board.level not in (7, 8) or not board.core_ready or board.hp is None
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
               and any(model.A820_LATE_RECRUITS[name][s.zone == "back"] for name in missing) for s in board.slots)


def a820_late_shop_interest_floor(board: model.Board) -> int | None:
    if (not board.a820 or board.level not in (7, 8) or not board.core_ready
            or board.used != board.capacity or board.hp is None or board.hp <= model.A820_CRITICAL_HP):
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
            or len(deployed & model.A820_GARDEN) >= 3 > len(field & model.A820_GARDEN)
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
        if board.hp is not None and board.hp <= model.A820_CRITICAL_HP:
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
    if board.hp is not None and board.hp <= model.A820_CRITICAL_HP:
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
    return board.recent_damage >= 8 or board.hp is not None and board.hp <= model.A820_LOW_HP


def a820_garden_score(name: str, *, board: model.Board | None, stage: str | None, hp: int | None,
                      gold: int | None, copies: int = 0) -> int | None:
    plane, _, node = (stage or "").partition("-")
    last_node = {"1": 9, "2": 7, "3": 7}.get(plane)
    remaining = last_node - int(node) + 7 * (3 - int(plane)) if last_node and node.isdecimal() else 0
    urgent = hp is not None and hp <= model.A820_LOW_HP or board is not None and a820_under_pressure(board)
    critical = hp is not None and hp <= model.A820_CRITICAL_HP
    field = {slot.unit.name for slot in board.field if slot.unit and not slot.blocked} if board else set()
    starts_slow = not field or not {model.CORE, "星期日", "花火"} <= field
    sustain = bool(field & model.HIGH_SUSTAIN)
    partner = model.A820_GARDEN_COMPANIONS.get(name)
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
        return 155 if name == model.CORE else 110 if name in model.A820_ENDGAME else 45 if front else 20
    field = {slot.unit.name for slot in board.field if slot.unit}
    copies = model._owned(board, name)
    if name == model.CORE:
        missing = _a820_anaxa_missing(board, copies)
        if not copies or missing == 1 or not board.core_upgraded:
            return 155
        return 86 if missing is not None else 4
    if name in model.A820_ENDGAME:
        if copies:
            return 125 if model._merge_ready(copies) and name in field else 48 if shop_rules._needs_copy(board, name, 2, copies) else 5
        if name in model.COMBO_MEMBERS and len(field & model.COMBO_MEMBERS) == 3:
            return 148
        if name == "风堇" and not field & board.healers:
            return 146
        if (name == "千冶·刃" and board.core_ready and board.stage.startswith(("2-", "3-"))
                and len(field & model.COMBO_MEMBERS) >= 4 and field & board.healers):
            return 139
        return 115 + model.A820_COSTS[name] * 3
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
    critical = board is not None and board.hp is not None and board.hp <= model.A820_CRITICAL_HP
    field = {s.unit.name for s in board.field if s.unit} if board else set()
    ready = bool(board and board.core_ready)
    equipment = max((s.unit.equipment or 0 for s in board.field if s.unit and s.unit.name == model.CORE), default=0) if board else 0
    has_dream = "梦境交织星徽" in inventory or bool(taken & {"梦境交织星徽", "梦境交织星徽套组"})
    has_red = "红钻" in inventory or has_dream
    dream_partner = "花火" in field
    projector_grants = {"人才激励": 1, "人才激励+": 1, "星星相印": 1, "小复制": 2, "小复制+": 2,
                        "临时工合约": 8, "实习生培养计划": 1}
    if board is None and opening and name in model.A820_ENVIRONMENT_SCORES:
        return model.A820_ENVIRONMENT_SCORES[name]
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
    if name in model.A820_INTEREST_CAPS:
        current_cap = max(board.interest_cap if board else model.INTEREST_CAP,
                          max((model.A820_INTEREST_CAPS.get(effect, model.INTEREST_CAP) for effect in taken),
                              default=model.INTEREST_CAP))
        new_cap = model.A820_INTEREST_CAPS[name]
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
        return (46 if not ready or len(field & model.A820_GARDEN) == 2 else 23) + 8 * name.endswith("套组")
    if name == "小小巨人星徽":
        return 41 if model.BACK_LEAD not in field or len(field & model.A820_GIANTS) == 1 else 19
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
    if name in model.A820_UNSAFE_HALOS:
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
    one_cost = sum(2 if unit.stars == 3 else 1 for unit in field if (unit.cost or model.A820_COSTS.get(unit.name)) == 1)
    combo = sum(unit.name in model.COMBO_MEMBERS for unit in field)
    cost = target.cost or model.A820_COSTS.get(target.name)
    gears = target.equipment or 0
    field_names = {unit.name for unit in field}
    active_traits = sum((combo >= 2, len(field_names & model.A820_GIANTS) >= 2,
                         len(field_names & model.A820_GARDEN) >= 3, {"昔涟", "风堇"} <= field_names))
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
        "邀请函": 70 if core and combo == 3 else 52 if core or target.name in model.A820_ENDGAME else 24,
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
    return (model.A820_GARDEN_GAIN * ((len(after & model.A820_GARDEN) >= 3) - (len(before & model.A820_GARDEN) >= 3))
            + 12 * ((len(after & model.A820_GIANTS) >= 2) - (len(before & model.A820_GIANTS) >= 2)))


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
    if not (board.a820 and charges and board.empty_bench):
        return None
    final = board.stage == board.final_node
    candidates = []
    for slot in board.field:
        unit = slot.unit
        if (slot.blocked or not unit or unit.name not in model.A820_ENDGAME | {"白露"} or unit.stars not in (1, 2)
                or max_cost is not None and model.A820_COSTS[unit.name] > max_cost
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
            candidates.append((initial_core, unit.stars, unit.name == board.core, -missing, model.A820_COSTS[unit.name], slot))
    return max(candidates, key=lambda option: option[:-1])[-1] if candidates else None


def _a820_anaxa_two_star_pair(board: model.Board, copies: tuple[model.Slot, ...]) -> bool:
    return (board.a820 and _a820_anaxa_missing(board, copies) is not None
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
    return (board.a820 and board.used < board.capacity and formation._open_field_count(board) < board.capacity - board.used
            and any(s.zone != "bench" and not s.occupied and not s.blocked for s in board.slots))


def _a820_defer_garden_recruit(board: model.Board, unit: model.Unit, field: set[str], expansion_ready: bool) -> bool:
    return (unit.name in model.A820_GARDEN_RESERVES and unit.name not in field
            and board.hp is not None and board.hp <= model.A820_CRITICAL_HP and board.used >= board.capacity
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
        if unit.name not in model.A820_LATE_RECRUITS and any(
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
        return 114 if any(target.zone == "bench" and source.unit.name in model.A820_LATE_TRANSITIONS[name]
                          for source, target in plan) or _a820_needs_field_unit(board) else 106
    if name == "昔涟" and "风堇" in field:
        return 113
    if name == "寒鸦" or name == "昔涟" and "风堇" in field:
        return 102
    return 99 if name == "昔涟" else 91


def _a820_retired_transition(board: model.Board, name: str, field: set[str]) -> bool:
    if name in board.replaced_transitions and name not in field and name not in model.A820_ENDGAME:
        if _a820_needs_field_unit(board):
            return False
        if name in model.COMBO_MEMBERS and len(field & model.COMBO_MEMBERS) < 4:
            return False
        if name in model.A820_GARDEN and len(field & model.A820_GARDEN) < 3:
            if not _a820_guide_formation_ready(board, field):
                return False
        if name in model.A820_GIANTS and len(field & model.A820_GIANTS) < 2:
            return False
        if name in board.sustain and (not field & board.healers
                                      or a820_under_pressure(board) and len(field & board.sustain) < 2
                                      and not (name == "白露" and _a820_hanya_replaces_bailu(board, field))):
            return False
        return True
    if board.capacity < 7 or name in field or "风堇" not in field:
        return False
    if name == "万敌":
        return len(field & model.A820_GARDEN) >= 3
    if name == model.EVERNIGHT:
        return (len(field & model.A820_GARDEN) >= 3 and len(field & board.sustain) >= 2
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
            and not (name in model.A820_GIANTS and len(field & model.A820_GIANTS) in (1, 3, 5)))


def _a820_purchase(board: model.Board, offers: tuple[model.Offer, ...], experience_price: int | None,
                   skipped: dict[model.Offer, str] | None) -> model.Offer | None:
    def skip(offer: model.Offer, reason: str):
        if skipped is not None:
            skipped[offer] = reason

    lineup = board.lineup
    plane, node, final = model._progress(board)
    field = {slot.unit.name for slot in board.field if slot.unit}
    sustain = len(field & board.sustain)
    deployed_healer = bool(field & board.healers)
    urgent = a820_under_pressure(board)
    critical = board.hp is not None and board.hp <= model.A820_CRITICAL_HP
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
        base_cost = model.A820_COSTS.get(name)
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
        if name in model.A820_ENDGAME and name != board.core and not copies and not final:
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
                and name not in model.A820_ENDGAME and not copies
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
        late_recruit = name in model.A820_LATE_RECRUITS and not copies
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
            if (name in model.A820_GARDEN_RESERVES and not merging
                    and _a820_guide_formation_ready(board, field)):
                skip(offer, "攻略羁绊已齐，过渡奇兽只考虑立即升星")
                continue
            core_two = name == board.core and not board.core_upgraded
            if (name in model.A820_ENDGAME and name != board.core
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
                if (plane == 1 and name in model.A820_GARDEN_RESERVES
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
    critical = board.hp is not None and board.hp <= model.A820_CRITICAL_HP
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
        if (name in model.A820_GARDEN_RESERVES
                and _a820_defer_garden_recruit(board, model.Unit(name, name == "万敌", True), field, expansion_ready)):
            continue
        if (price > 0 and plane == 1 and name in model.A820_GARDEN_RESERVES and not copies
                and board.used >= board.capacity and (not board.core_ready or len(field & model.COMBO_MEMBERS) < 4)
                and not _a820_immediate_synergy(board, model.Unit(name, False, True, stars=1, equipment=0), field)):
            continue
        if (price > 0 and critical and board.used >= board.capacity and not copies
                and name != board.core and name not in model.A820_LATE_RECRUITS):
            unit = model.Unit(name, name in board.lineup.front, name in board.lineup.back, stars=1, equipment=0)
            if not _a820_recruit_plan(board, unit):
                continue
        if (price > 0 and board.level is not None and board.level < 4
                and model.A820_COSTS.get(name) in (2, 3)):
            continue
        if (price > 0 and name == "知更鸟" and not copies
                and not _a820_recruit_plan(board, model.Unit(name, True, False, stars=1, equipment=0))):
            continue
        if name in model.A820_LATE_RECRUITS:
            if price > 0 and (board.level is None or board.level < (
                    7 if final or a820_under_pressure(board) else 8)):
                continue
            if copies:
                if not model._merge_ready(copies) or name not in field:
                    continue
            else:
                unit = model.Unit(name, *model.A820_LATE_RECRUITS[name], stars=1, equipment=0)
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
        candidates.update(model.A820_ENDGAME)
    affordable = []
    for name in sorted(candidates):
        cost = model.A820_COSTS.get(name)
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
            if name not in model.COMBO_MEMBERS or copies or model.A820_COSTS.get(name, board.gold) > spendable:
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
    purchase_budget = min(model.A820_COSTS[name] for name in affordable)
    if fill_now:
        purchase_budget = max(purchase_budget, 2)
    elif not (need_core or urgent) and any(name in model.A820_LATE_RECRUITS for name, _ in needed):
        purchase_budget = max(4, purchase_budget)
    reserve = a820_interest_reserve(board)
    if need_core or fill_now:
        reserve = _a820_spend_for_strength(board, reserve)
    expand = shop_rules._upgrade_budget(board, experience_price)
    if expand is not None and board.core_ready and (pressure < 3 or shop_rules._valuable_expansion(board)) and not critical:
        reserve = max(reserve, expand)
    return board.gold >= price + purchase_budget + reserve


def a820_preparation_sales(board: model.Board, *, experience_price: int | None = None) -> tuple[tuple[model.Slot, str], ...]:
    if (not board.a820 or board.gold is None or not board.front_output_count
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
    giants_count = len(field.keys() & model.A820_GIANTS)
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
        if not active and unit.name in model.A820_ENDGAME:
            continue
        if guide_handoff and unit.name == model.EVERNIGHT and unit.stars == 1:
            candidates.append((slot, "出售长夜月的闲置副本，为终阵换位腾格"))
            continue
        if unit.name == model.EVERNIGHT and (unit.stars == 1 or final) and model.A820_ENDGAME <= field.keys():
            candidates.append((slot, "终阵已齐，回收退场的长夜月"))
            continue
        if not active and unit.name == "万敌" and stable and _a820_guide_formation_ready(board, field.keys()):
            candidates.append((slot, "攻略羁绊已齐，收回旧花园候补"))
            continue
        obsolete = (not active and unit.name not in protected and unit.name not in board.sustain
                    and not (unit.name in model.COMBO_MEMBERS and combo_count < 4)
                    and not (unit.name in model.A820_GIANTS and giants_count < 2)
                    and not (unit.name in model.A820_GARDEN and len(field.keys() & model.A820_GARDEN) < 3)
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
                and board.hp is not None and not a820_under_pressure(board) and (unit.cost or unit.name in model.A820_COSTS)):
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
        return unit.cost or model.A820_COSTS.get(unit.name, 1)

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
    from tasks.weekly.currency_wars_strategies import _equipment as gear
    return ({slot.unit.name for slot in board.field if slot.unit and slot.unit.name in members}
            | {o.slot.unit.name for o in options if o.slot.zone != "bench" and item in o.worn})


def _a820_unfinished_guide_loadout(board: model.Board, options, stock: Counter):
    from tasks.weekly.currency_wars_strategies import _equipment as gear
    loadouts = {o.slot.unit.name: o.worn for o in options if o.slot.zone != "bench"}
    full_cards = {s.unit.name for s in board.field if s.unit and s.unit.equipment == 3 and s.unit.name not in loadouts}
    worn = {role: Counter(items) for role, items in loadouts.items()}
    remaining = stock.copy()
    finished = board.stage == board.final_node
    for role, item in gear.A820_GUIDE_LOADOUT:
        loadout = worn.get(role, Counter())
        if loadout[item]:
            loadout[item] -= 1
            continue
        if role in full_cards or len(loadouts.get(role, ())) >= 3 or finished and role not in worn:
            continue
        if item == gear.DREAM_EMBLEM and not (stock[gear.RED_DIAMOND] or stock[gear.DREAM_EMBLEM]):
            continue
        if remaining[item]:
            remaining[item] -= 1
            yield role, item, Counter({item: 1})
        elif not finished or not gear.A820_GUIDE_RECIPES[item] - stock:
            yield role, item, gear.A820_GUIDE_RECIPES[item]


def a820_equipment_score(board: model.Board, option: EquipmentOption, *, emblem_counts=None) -> int:
    from tasks.weekly.currency_wars_strategies import _equipment as gear
    name, zone = option.slot.unit.name, option.slot.zone
    item, parts = option.action.name, option.action.ingredients
    worn = set(option.worn)
    final = board.stage == board.final_node
    pressure = a820_under_pressure(board) or final
    critical = board.hp is not None and board.hp <= gear.A820_CRITICAL_HP
    main = name == board.core and zone == "front"
    if item is None or len(option.worn) >= 3:
        return 0
    if parts and (len(parts) != 2 or gear.A820_RECIPES.get(frozenset(parts)) != item):
        return 0
    if zone == "bench":
        return 151 if name == "昔涟" and item == "永动机" and parts and item not in worn else 0
    if item == gear.DREAM_EMBLEM:
        return 200 if main and item not in worn else 0
    if item == gear.ROASTED_SWEET_POTATO:
        support = ("花火", "星期日", "刻律德菈", "风堇")
        if name in support and item not in worn and (name != "刻律德菈" or zone == "back"):
            return 148 - 4 * support.index(name) - 12 * len(option.worn)
        return 0
    if item in gear.A820_EMBLEMS or item == "治疗星徽":
        members, thresholds = (board.healers, (2, 4, 6)) if item == "治疗星徽" else gear.A820_EMBLEMS[item]
        count = (emblem_counts[item] if emblem_counts is not None else
                 len({s.unit.name for s in board.field if s.unit and s.unit.name in members}))
        if main or item in worn or name in members or (name == "刻律德菈" and zone != "back"):
            return 0
        if count + 1 in thresholds or item == "治疗星徽" and pressure and count == 0:
            stable_support = name in gear.A820_UTILITY and name != "昔涟"
            if item == "奇兽花园星徽" and name == "千冶·刃" and zone == "back":
                return 159 - 7 * len(option.worn)
            return (175 if item == "连击星徽" else 151) + (6 if stable_support else 0) - 9 * len(option.worn)
        return 0
    if item in gear.BASIC:
        if main and not worn and (pressure or final) and item in {"折叠小刀", "幸运星", "量产型装甲"}:
            return 43
        return 0
    if item == gear.PRIVILEGED_PROPELLER:
        if item in worn:
            return 0
        if main:
            damage = worn.intersection((*gear.A820_CORE_GEAR, *gear.A820_BACKUP_DAMAGE))
            return 151 if critical or final or len(option.worn) <= 1 and not damage else 0
        if name in ("刻律德菈", "寒鸦", "花火") and (name != "刻律德菈" or zone == "back"):
            return 123 - 18 * len(option.worn)
        return 0
    if main:
        if item in gear.A820_CORE_GEAR and item not in worn:
            return 164 - 8 * gear.A820_CORE_GEAR.index(item)
        if (item == "火力风暴潮" and worn.issuperset(gear.A820_CORE_GEAR) and gear.DREAM_EMBLEM not in worn
                and (critical or final or board.stage.startswith("3-"))):
            return 134
        if item not in worn and item in gear.A820_BACKUP_DAMAGE:
            if len(option.worn) >= 2 and not (critical or final):
                return 0
            if not worn.intersection((*gear.A820_CORE_GEAR, *gear.A820_BACKUP_DAMAGE)):
                return 136 if pressure or final else 121
            if final:
                return 104
        return 0
    if name == "昔涟" and item == "永动机" and item not in worn:
        return 151
    if name in gear.A820_TEMP_OUTPUTS and zone == "front" and item in (*gear.A820_CORE_GEAR, *gear.A820_BACKUP_DAMAGE):
        main_available = any(u.name == board.core for u in board.units)
        return 110 if not worn and not main_available and (pressure or option.slot.unit.stars in (2, 3)) else 0
    if (zone == "front" and option.slot.unit.is_output and not worn and not parts and item in gear.A820_BACKUP_DAMAGE
            and not any(u.name == board.core for u in board.units) and (critical or option.slot.unit.stars in (2, 3))):
        return 105
    repeat_wind_chip = name == "风堇" and item == "痛觉阻断芯片" and option.worn.count(item) < 2
    if name in board.sustain and item in gear.A820_VANGUARD_GEAR and (item not in worn or repeat_wind_chip):
        if name == "真珠" and (parts or not (final or critical and not any(
                s.unit and s.unit.name in board.sustain - {name} for s in board.field))):
            return 0
        if (name != "风堇" and not (pressure or final)
                and any(s.unit and s.unit.name == "风堇" for s in board.field)):
            return 0
        preferred = {"痛觉阻断芯片": 12, "绝对热量": 11, "很硬的甲": 10, "光能盾牌": 7}.get(item, 0)
        return (103 if pressure else 88) + preferred + (8 if name == "风堇" else 0) - 18 * len(option.worn)
    utility = gear.A820_UTILITY.get(name, ())
    if item == "动能激发剑" and item not in worn and name == "花火" and zone == "front":
        return 139 - 25 * len(option.worn)
    if utility and item in gear.A820_TEAM_STARTUP and item not in worn and (name != "刻律德菈" or zone == "back"):
        return 110 - 25 * len(option.worn)
    if name == "刻律德菈" and zone != "back" or item not in utility or item in worn:
        return 0
    if name == "昔涟" and len(option.worn) >= 2 and "永动机" not in worn and not final:
        return 0
    return 129 - 8 * utility.index(item) - 25 * len(option.worn)


def a820_reforge_target(board: model.Board, inventory, options, *, upgraded=False):
    """只熔炼可核对的背包散件或闲置进阶装。"""
    from tasks.weekly.currency_wars_strategies import _equipment as gear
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
    combo_count = len(_a820_emblem_members(board, options, "连击星徽", gear.COMBO_MEMBERS))
    if (worn is not None and not unknown_worn and len(worn) < 3 and None not in counts
            and gear.DREAM_EMBLEM not in worn and not counts[gear.DREAM_EMBLEM] and not counts[gear.RED_DIAMOND]
            and counts["生命之花"] and counts[gear.BLUE_DIAMOND] > (combo_count < 4)
            and any(slot.zone == "front" and slot.unit and slot.unit.name == "花火" for slot in board.field)):
        return next(entry for entry in inventory if entry[1] == gear.BLUE_DIAMOND)
    needs_damage = worn is not None and not unknown_worn and len(worn) < 3 and not set(worn).issuperset(gear.A820_CORE_GEAR)
    needs_support = any(not o.worn and o.slot.unit.name in (board.sustain | gear.A820_UTILITY.keys()) for o in options)
    if not (needs_damage or needs_support):
        return None
    protect = {gear.RED_DIAMOND, gear.DREAM_EMBLEM, gear.PRIVILEGED_PROPELLER, *gear.A820_CORE_GEAR, *gear.A820_BACKUP_DAMAGE,
               "永动机", "电磁弹射器"}
    protect |= gear.A820_VANGUARD_GEAR | gear.A820_TEAM_STARTUP | gear.A820_EMBLEMS.keys() | {"治疗星徽"}
    advanced = set(gear.A820_RECIPES.values()) - {gear.DREAM_EMBLEM}
    keep = Counter({"轮滑鞋": 1, "折叠小刀": 1, "生命之花": 1, "光能电池": 2})
    if needs_damage:
        keep |= sum((recipe for name, recipe in gear.A820_CORE_RECIPES.items() if name not in worn and not counts[name]),
                    Counter())
    keep |= sum((parts for _, _, parts in _a820_unfinished_guide_loadout(board, options, counts)), Counter())
    if needs_damage and "反螺旋舞步" not in worn and counts[gear.RED_DIAMOND] and gear.DREAM_EMBLEM not in worn:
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
        nearly_ready = needs_damage and bool(set(worn) & {gear.DREAM_EMBLEM, *gear.A820_CORE_GEAR}) and any(
            name not in worn and not counts[name] and sum((recipe - counts).values()) == 1
            for name, recipe in gear.A820_CORE_RECIPES.items()
        )
        if not nearly_ready:
            keep["以太钻头"] = max(1, keep["以太钻头"])
    for option in gear.equipment_order(board, options, inventory=counts):
        if option.action.ingredients:
            keep |= Counter(option.action.ingredients)
        elif option.action.name in gear.BASIC:
            keep |= Counter({option.action.name: 1})
        else:
            protect.add(option.action.name)
    spare = [(point, item) for point, item in inventory if item not in protect and counts[item] > keep[item]
             and (item in gear.BASIC or item in advanced and (not upgraded or not counts.keys() & gear.BASIC))]
    opening_core_repair = (bool(board.stage and board.stage.startswith("1-")) and a820_under_pressure(board)
                           and needs_damage and worn == ()
                           and any(sum((recipe - counts).values()) == 1 for recipe in gear.A820_CORE_RECIPES.values()))
    if None in counts or unknown_worn:
        # 装备读不全时，只动确认有重复的散件，并保留已知配方所需数量。
        # 第一位面承压且主力空装时，允许熔掉一件明确未被任何攻略配方保留的散件。
        spare = [(point, item) for point, item in spare
                 if item in gear.BASIC and (counts[item] > 1 or opening_core_repair)]
    return max(spare, key=lambda entry: (entry[1] in gear.BASIC if upgraded else entry[1] not in gear.BASIC,
                                        counts[entry[1]] - keep[entry[1]]), default=None)


def a820_inventory_options(inventory, loadouts):
    """从实际在背包里的装备和已核对的配方生成选择。"""
    from tasks.weekly.currency_wars_strategies import _equipment as gear
    counts = Counter(inventory)
    actions = [gear.Equipment(name) for name in counts if name]
    for parts, name in gear.A820_RECIPES.items():
        pair = tuple(sorted(parts)) if len(parts) == 2 else tuple(parts) * 2
        if not Counter(pair) - counts:
            actions.append(gear.Equipment(name, pair))
    return tuple(gear.EquipmentOption(slot, action, worn) for slot, worn in loadouts.items() for action in actions)


def a820_reward_score(name, inventory, loadout):
    """Compare a reward against the same recipes reserved during equipment planning."""
    from tasks.weekly.currency_wars_strategies import _equipment as gear
    stock = Counter(inventory)
    has_dream = gear.DREAM_EMBLEM in loadout or stock[gear.DREAM_EMBLEM]
    if not has_dream and (name == gear.DREAM_EMBLEM or name == "生命之花" and stock[gear.RED_DIAMOND] and not stock[name]):
        return 170
    if name == gear.RED_DIAMOND and stock["生命之花"] and not (has_dream or stock[name]):
        return 155
    if name in gear.A820_CORE_GEAR and name not in loadout and not stock[name]:
        return 145
    if name in {"永动机", "电磁弹射器", "蓄能帆", "痛觉阻断芯片"}:
        required = 2 if name == "痛觉阻断芯片" else 1
        return 120 - 15 * stock[name] if stock[name] < required else 0
    if name == gear.PRIVILEGED_PROPELLER and not stock[name] and name not in loadout:
        return 18
    if name not in gear.BASIC:
        return 0

    missing = [recipe for item, recipe in gear.A820_CORE_RECIPES.items() if item not in loadout and not stock[item]]
    recipe_stock = stock.copy()
    if not has_dream and stock[gear.RED_DIAMOND] and stock["生命之花"]:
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
    return max(1, 50 - gear.A820_COMPONENT_ORDER.index(name) - 9 * recipe_stock[name])


class AnaxaA820Runner(StrategyRunner):
    def _a820_resume_from_live_board(self, frame):
        # 关闭已确认的预览，再从游戏的存档入口重新核对模式。
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        if self._a820_node_result_ready(frame):
            engine.log.info("A820 已确认节点结算，继续核对原货币战争存档")
            frame = self._result_page(frame)
        saved_stage = frame.stage
        for _ in range(4):
            if saved_stage and frame.stage != saved_stage:
                break
            if frame.page == engine.Page.INVENTORY_CRAFT:
                frame = self._close_inventory_craft(frame)
            elif frame.page == engine.Page.HALO:
                frame = self._return_halo_board(frame)
            elif self._a820_final_fortune_reward(frame):
                frame = self._choose_a820_fortune_reward(frame)
            elif self._a820_saved_reveal_ready(frame):
                frame = self._play_step(frame)
            elif frame.page == engine.Page.SHOP and frame.stage:
                engine.log.info(f"{frame.stage} A820 续局前收起商店")
                frame = self._close_shop(frame)
            elif self._a820_choice_board_return(frame) is not None:
                frame = self._click_to(
                    frame, self._a820_choice_board_return,
                    lambda f: f.page in (engine.Page.BOARD, engine.Page.PREP_COLLAPSED) and f.stage
                    and saved_stage in (None, f.stage) and f.capacity,
                    "未确认从节点选择返回当前备战界面", seconds=8, attempts=1,
                )
            elif self._a820_garden_board_return(frame) is not None:
                frame = self._click_to(
                    frame, self._a820_garden_board_return,
                    lambda f: f.page in (engine.Page.BOARD, engine.Page.PREP_COLLAPSED) and f.stage == saved_stage and f.capacity,
                    "未确认收起奇兽花园，保留当前招募选项", seconds=8, attempts=1,
                )
            elif frame.page == engine.Page.PREP_COLLAPSED:
                frame = self._click_to(
                    frame, lambda f: (55, 65) if f.page == engine.Page.PREP_COLLAPSED and f.stage == saved_stage else None,
                    self._native_exit_prompt, "未确认收起弹层后的保存进度提示，保留当前对局",
                    seconds=8, attempts=1,
                )
            elif frame.page == engine.Page.BOARD and frame.stage and frame.capacity:
                stage, capacity = frame.stage, frame.capacity
                frame = self._action(
                    frame, lambda f: () if f.page == engine.Page.BOARD and f.stage == stage and f.capacity == capacity else None,
                    self._send_recovery_escape,
                    lambda f: self._native_exit_prompt(f) or f.page == engine.Page.SHOP and f.stage == stage,
                    "未确认货币战争保存进度提示", seconds=6, attempts=1,
                )
            else:
                break
        if not self._native_exit_prompt(frame):
            raise engine.CurrencyWarsUnavailable("未确认暂时离开按钮所在的局内提示，保留当前现场")

        def temporary_leave(f):
            if self._native_exit_prompt(f):
                button = f.find("暂时离开", area=(977, 696, 1364, 790))
                return engine.ui.point(f.enabled_button(button))
            return None

        def returned(f):
            return f.page in (engine.Page.HOME, engine.Page.MODES) or self._at_world_entry(f)

        frame = self._click_to(frame, temporary_leave, returned, "未确认暂时离开后的货币战争存档入口",
                               seconds=20, attempts=1)
        if frame.page != engine.Page.MODES:
            frame = self._mode_menu(self._homepage(frame), resume_match=True)
        return self._resume_saved_match(frame)

    @staticmethod
    def _a820_final_fortune_reward(frame):
        # 3-7 只出现在标准博弈，超频博弈最后一关为 3-5。
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        return frame.page == engine.Page.CHOICE and frame.choice == engine.ui.FORTUNE_REWARD and frame.stage == engine.BOSS_STAGES["normal"][-1]

    @staticmethod
    def _a820_saved_reveal_ready(frame):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        return (frame.page == engine.Page.REVEAL and
                (frame.stage and frame.reveal_kind == "奇遇说明"
                 or frame.reveal_button() and frame.has("强敌来袭", area=(845, 330, 1350, 500))))

    @staticmethod
    def _a820_choice_board_return(frame):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        if frame.page == engine.Page.CHOICE and frame.choice in ("补给阶段", "遭遇节点"):
            return engine.ui.point(frame.find("返回备战界面", area=(1620, 30, 1920, 104)))
        return None

    @staticmethod
    def _a820_garden_board_return(frame):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        if frame.page == engine.Page.GARDEN and frame.stage:
            area = (377, 509, 610, 570)
            if fold := frame.find("收起", area=area, contains=True):
                return engine.ui.point(fold)
            if frame.read_local(area) == "收起":
                return 498, 536
        return None

    @staticmethod
    def _a820_node_result_ready(frame):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        return (frame.page == engine.Page.NODE_RESULT and frame.has("小队生命值", area=(550, 460, 1000, 620), contains=True)
                and frame.find("继续挑战", area=engine.ui.RESULT_BUTTON) is not None)

    def _a820_equip_team(self, frame, board):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        attempted_reforge = False
        unavailable_inventory_actions = set()
        candidates = sorted((slot for slot in board.field if slot.unit and slot.unit.name not in model.SPECIAL),
                            key=lambda slot: formation.slot_priority(board, slot.unit, slot.zone), reverse=True)
        reserve_cyrene = None
        if not any(slot.unit.name == "昔涟" for slot in candidates):
            reserve_cyrene = next((slot for slot in board.slots if slot.zone == "bench" and not slot.blocked
                                   and slot.unit and slot.unit.name == "昔涟"), None)
        for _ in range(12):
            inventory_frame = frame
            inventory = frame.inventory_equipment()
            if not inventory and not frame.good_fortune_tokens:
                break
            available = tuple(name for _, name in inventory)
            prepare_cyrene = (reserve_cyrene is not None and available.count("光能电池") >= 2
                              and "永动机" not in available)
            furnace = None if attempted_reforge else frame.reforge_tool()
            # 单独的简易材料留给后续奖励配对。
            if (board.stage != board.final_node and len(available) == 1 and available[0] in engine.BASIC
                    and furnace is None and not (frame.good_fortune_tokens or a820_under_pressure(board))):
                break

            loadouts = {}
            for slot in (*candidates, reserve_cyrene) if prepare_cyrene else candidates:
                if not frame.slot_occupied(slot.point):
                    continue
                stage = frame.stage
                frame = self._open_equipment(frame, slot, keep_full_detail=True)
                if frame.page not in (engine.Page.EQUIPMENT, engine.Page.DETAIL):
                    if frame.page != engine.Page.BOARD:
                        return frame
                    continue
                worn = frame.equipped_names()
                loadouts[slot] = worn
                if slot.zone == "front" and slot.unit.name == board.core:
                    self.a820_core_loadout = worn
                    if engine.DREAM_EMBLEM in worn:
                        self.a820_dream_equipped = True
                frame = self._return_from_equipment(frame)
                if frame.page != engine.Page.BOARD or frame.stage != stage:
                    return frame

            self.a820_worn_gear.update((slot.unit.name, worn) for slot, worn in loadouts.items() if slot.zone != "bench")
            planned = a820_inventory_options(available, loadouts)
            reforge = (a820_reforge_target(board, inventory, planned, upgraded="升级锅炉" in self.a820_investments)
                       if furnace is not None and inventory_frame.reforge_charges else None)
            choices = self._a820_visible_equipment(board, available, planned,
                                                  inventory_skips=unavailable_inventory_actions,
                                                  dream_reforge=bool(reforge and reforge[1] == engine.BLUE_DIAMOND))
            if not choices and frame.good_fortune_tokens:
                exchanged = self._a820_use_good_fortune_token(frame, board, available, loadouts)
                if exchanged is not None:
                    frame = exchanged
                    if frame.page != engine.Page.BOARD or frame.stage != board.stage:
                        return frame
                    continue

            applied = False
            inventory_changed = False
            for choice in choices:
                key = self._a820_inventory_action_key(choice)
                if key in unavailable_inventory_actions:
                    continue
                parts = "＋".join(choice.action.ingredients or ())
                plan = f"{parts} → {choice.action.name}" if parts else choice.action.name
                engine.log.info(f"{board.stage} A820 攻略配装，{choice.slot.unit.name}，{plan}")
                frame, applied = self._a820_inventory_action(frame, board, choice)
                if not applied:
                    unavailable_inventory_actions.add(key)
                elif not choice.action.ingredients and choice.slot.zone != "bench":
                    self.a820_worn_gear[choice.slot.unit.name] = (*choice.worn, choice.action.name)
                if frame.page != engine.Page.BOARD or self.equipment_deferred_stage == board.stage:
                    return frame
                if applied:
                    break
                if frame.inventory_equipment() != inventory:
                    inventory_changed = True
                    break
            if inventory_changed:
                continue
            if not applied and reforge is not None and frame.inventory_equipment() == inventory:
                attempted_reforge = True
                frame, applied = self._a820_reforge(frame, board, reforge)
                if frame.page != engine.Page.BOARD or self.equipment_deferred_stage == board.stage:
                    return frame
            if not applied:
                break
        return frame

    def _a820_use_good_fortune_token(self, frame, board, inventory, loadouts):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        key = board.stage, "好运令牌"
        tokens = frame.good_fortune_tokens
        if not tokens or key in self.deferred_operations:
            return None
        # These pairs were observed in the character-specific reward pools.
        compatible = (("那刻夏", "火力风暴潮"), ("昔涟", "永动机"),
                      ("花火", "蓄能帆"), ("风堇", "痛觉阻断芯片"))
        desired = engine.Counter(engine.A820_GUIDE_LOADOUT)
        stock = engine.Counter(inventory)
        slots = {slot.unit.name: slot for slot in loadouts if slot.zone != "bench"}

        def missing(role, item):
            slot = slots.get(role)
            worn = loadouts.get(slot, ())
            return (slot is None or len(worn) < 3) and worn.count(item) + stock[item] < desired[role, item]

        for role, item in compatible:
            target = slots.get(role)
            if target is not None and missing(role, item):
                break
        else:
            return None
        portrait = frame.slot_mark(target.point)

        def positions(f):
            if (f.page == engine.Page.BOARD and f.stage == board.stage and f.good_fortune_tokens == tokens
                    and f.slot_portrait_matches(target.point, portrait)):
                return tokens[0], target.point
            return None

        def reward(f):
            return (f.page == engine.Page.CHOICE and f.choice in (engine.ui.FORTUNE_REWARD, engine.ui.EQUIPMENT_REWARD)
                    and f.stage in (None, board.stage))

        self.deferred_operations.add(key)
        frame = self._drag_to(frame, positions, reward, "未确认好运令牌的装备选择", seconds=8, attempts=1)

        planned = ((role, item), *(pair for pair in desired if pair != (role, item) and missing(*pair)))
        for recipient, equipment in planned:
            if frame.find(equipment, area=engine.ui.ITEM_CARD_NAMES):
                break
        else:
            if frame.choice == engine.ui.FORTUNE_REWARD and board.stage == board.final_node:
                return self._choose_a820_fortune_reward(frame, previous_count=len(tokens))
            raise engine.CurrencyWarsPageBlocked(frame, f"{role}的好运令牌候选未识别到仍缺的攻略装备，保留装备选择")

        def reward_choice(f, _):
            option = f.find(equipment, area=engine.ui.ITEM_CARD_NAMES) if reward(f) else None
            if option and f.choice == engine.ui.FORTUNE_REWARD:
                return engine.ui.Label(equipment, (option.point[0], 220))
            return option

        def received(f):
            return (f.page == engine.Page.BOARD and f.stage == board.stage and len(f.good_fortune_tokens) < len(tokens)
                    and engine.Counter(name for _, name in f.inventory_equipment())[equipment] > stock[equipment])

        frame = self._choose_single(frame, reward_choice, lambda f: engine.ui.point(f.choice_confirm()), received,
                                    f"未确认好运令牌扣除和{equipment}入包", seconds=10)
        engine.log.info(f"{board.stage} A820 好运令牌 {len(tokens)} → {len(frame.good_fortune_tokens)}，"
                 f"对{role}使用，获得{recipient}用{equipment}")
        return frame

    @staticmethod
    def _a820_inventory_action_key(option):
        # 配方先在背包生成，换穿戴目标不会改变合成预览。
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        return (None if option.action.ingredients else option.slot), option.action

    @staticmethod
    def _a820_visible_equipment(board, available, planned, *, inventory_skips, dream_reforge=False):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        stock = engine.Counter(available)
        choices = []
        reserved = engine.Counter()
        for option in engine.equipment_order(board, planned, inventory=available, dream_reforge=dream_reforge):
            spending = engine.Counter(option.action.ingredients or (option.action.name,))
            if spending + reserved - stock:
                continue
            if AnaxaA820Runner._a820_inventory_action_key(option) not in inventory_skips:
                choices.append(option)
            elif (option.slot.unit.name == board.core and option.action.name in (*engine.A820_CORE_GEAR, engine.DREAM_EMBLEM)
                  or option.slot.unit.name == "昔涟" and option.action.name == "永动机"):
                reserved += spending
        return choices

    def _a820_inventory_action(self, frame, board, option, *, reverse_recipe=False):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        slot, action = option.slot, option.action
        stock = frame.inventory_equipment()
        before = engine.Counter(name for _, name in stock)
        worn_count = frame.card_equipment(slot)
        portrait = frame.slot_mark(slot.point)
        spending = engine.Counter(action.ingredients or (action.name,))
        if spending - before or (not action.ingredients and (
                len(option.worn) >= 3 or action.name in engine.BASIC and (option.worn or worn_count != 0))):
            engine.log.debug(f"{board.stage} A820 当前装备位或材料有变化，重读前跳过{slot.unit.name}的{action.name}")
            return frame, False
        verify_details = not action.ingredients

        points = []
        needed = spending.copy()
        for point, name in stock:
            if needed[name]:
                points.append(point)
                needed[name] -= 1
        if action.ingredients:
            source, destination = points
            if source[0] != destination[0]:
                # 拖动右列材料时，游戏可能把目标吸附到右列同一行。跨列先从左列取材料。
                source, destination = sorted(points, reverse=reverse_recipe)
            elif reverse_recipe:
                source, destination = destination, source
        else:
            source, destination = points[0], slot.point
        expected_stock = before - spending
        if action.ingredients:
            expected_stock[action.name] += 1
        full_craft = bool(action.ingredients) and len(stock) == 12 and None not in before
        previous = None

        def same_board(f):
            return (f.page == engine.Page.BOARD and f.stage == board.stage and f.capacity == (board.used, board.capacity)
                    and f.slot_occupied(slot.point) and f.slot_portrait_matches(slot.point, portrait))

        def locate(f):
            if (same_board(f) and f.inventory_equipment() == stock
                    and (action.ingredients or f.card_equipment(slot) == worn_count)):
                return source, destination
            return None

        def matches_stock(state):
            if state == expected_stock:
                return True
            if not full_craft or state is None or state.total() != len(stock) or expected_stock - state:
                return False
            # 合成消耗两个可见格并产出一个格，满包时可能补入原来被挤出显示区域的装备。
            revealed = state - expected_stock
            return revealed.total() == 1 and not revealed.keys() & (spending.keys() | {None, action.name})

        def receipt(f):
            nonlocal previous
            if f.page in engine.PREP_OVERLAYS:
                return True
            state = engine.Counter(name for _, name in f.inventory_equipment()) if same_board(f) else None
            confirmed = state == previous and matches_stock(state)
            previous = state
            return confirmed

        try:
            frame = self._drag_to(
                frame, locate, lambda f: (action.ingredients and f.page == engine.Page.INVENTORY_CRAFT
                                           and f.stage == board.stage) or receipt(f),
                f"未确认背包操作 {action.name}", seconds=4, attempts=1,
            )
            if frame.page == engine.Page.INVENTORY_CRAFT:
                def confirmed_recipe(f):
                    if f.page != engine.Page.INVENTORY_CRAFT or f.stage != board.stage or not f.inventory_craft_prompt:
                        return None
                    _, point, recipe = f.inventory_craft_prompt
                    # 鼠标可能遮住一格。成品加任一材料，或完整配方，均可复核已验证的拖放。
                    visible_parts = engine.Counter(part for part in recipe.ingredients if part)
                    result = recipe.name or engine.ui.A820_RECIPES.get(frozenset(recipe.ingredients))
                    if result == action.name and not (visible_parts - spending) and (
                            visible_parts == spending or recipe.name == result and visible_parts):
                        return point
                    return None

                if confirmed_recipe(frame) is None and frame.inventory_craft_prompt:
                    _, _, recipe = frame.inventory_craft_prompt
                    frame = self._close_inventory_craft(frame)
                    observed = "、".join(part or "待识别" for part in recipe.ingredients)
                    engine.log.warning(f"{board.stage} A820 已取消{action.name}合成，预览 {observed} → {recipe.name or '待识别'}")
                    if ((source[0] != destination[0] or source[0] == 1767) and not reverse_recipe and same_board(frame)
                            and frame.inventory_equipment() == stock):
                        return self._a820_inventory_action(frame, board, option, reverse_recipe=True)
                    return frame, False
                if confirmed_recipe(frame) is None:
                    return self._close_inventory_craft(frame), False
                frame = self._click_to(frame, confirmed_recipe, receipt, f"未确认背包合成{action.name}扣料",
                                       seconds=5, attempts=1)
        except engine.CurrencyWarsActionUnready:
            return self._recover_equipment_menu(board.stage), False
        except engine.CurrencyWarsReceiptTimeout:
            frame = self._recover_equipment_menu(board.stage)
            recovered_stock = engine.Counter(name for _, name in frame.inventory_equipment()) if same_board(frame) else None
            if action.ingredients and recovered_stock == before - spending + engine.Counter({None: 1}):
                engine.log.warning(f"{board.stage} A820 {action.name}材料已经扣除，成品待识别，继续核对其他配装")
                return frame, False
            if action.ingredients and matches_stock(recovered_stock) and not receipt(frame):
                settled = self._wait(receipt, 3)
                if settled is None:
                    recovered_stock = None
                else:
                    frame = settled
            if not matches_stock(recovered_stock):
                if (not same_board(frame) or frame.inventory_equipment() != stock
                        or not action.ingredients and frame.card_equipment(slot) != worn_count):
                    self.equipment_deferred_stage = board.stage
                    engine.log.warning(f"{board.stage} A820 背包装备 {action.name} 回执待确认，本节点暂停装备操作")
                return frame, False
        if frame.page != engine.Page.BOARD:
            self.equipment_deferred_stage = board.stage
            return frame, False
        if action.ingredients:
            engine.log.info(f"{board.stage} A820 已在背包合成{action.name}")
        else:
            if verify_details:
                expected = engine.Counter(name for name in option.worn if name)
                expected[action.name] += 1

                def confirmed(f):
                    if f.page != engine.Page.DETAIL or f.stage != board.stage or f.employee_name(local=True) != slot.unit.name:
                        return False
                    equipped = f.equipped_names()
                    return len(equipped) == len(option.worn) + 1 and not expected - engine.Counter(equipped)

                verified = False
                try:
                    detail = self._open_detail(frame, slot, check_portrait=True)
                    if detail.page == engine.Page.DETAIL:
                        if not confirmed(detail):
                            fresh = self._wait(lambda f: confirmed(f) or f.page in engine.PREP_OVERLAYS, 3)
                            if fresh is not None:
                                detail = fresh
                        verified = confirmed(detail)
                    frame = self._close_detail(detail) if detail.page == engine.Page.DETAIL else detail
                except engine.CurrencyWarsRecoverable:
                    frame = self._recover_equipment_menu(board.stage)
                if not verified:
                    self.equipment_deferred_stage = board.stage
                    engine.log.warning(f"{board.stage} A820 {slot.unit.name}的{action.name}已离开背包，详情未确认穿戴")
                    return frame, False
            if slot.unit.name == board.core and action.name == engine.DREAM_EMBLEM:
                self.a820_dream_equipped = True
            engine.log.info(f"{slot.unit.name}的装备已更新（{action.name}）")
        return frame, True

    def _a820_apply_projector(self, frame, board):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        plan = next(((name, charges, target) for name, ceiling, _, charges in frame.employee_projectors
                     if (target := a820_projector_target(board, charges, max_cost=ceiling)) is not None), None)
        if plan is None or board.gold is None:
            return None
        name, charges, target = plan
        portrait = frame.slot_mark(target.point)
        previous = False

        def tool_state(f):
            return next(((point, count) for tool, _, point, count in f.employee_projectors if tool == name), (None, 0))

        def same_board(f):
            return (f.page == engine.Page.BOARD and f.stage == board.stage and f.capacity == (board.used, board.capacity)
                    and f.gold == board.gold and f.slot_portrait_matches(target.point, portrait))

        def positions(f):
            point, count = tool_state(f)
            if (same_board(f) and point and count == charges
                    and self._card_stars(f, target) == target.unit.stars
                    and any(not f.slot_occupied(slot.point) for slot in board.empty_bench)):
                return point, target.point
            return None

        def receipt(f):
            nonlocal previous
            if f.page in engine.PREP_OVERLAYS:
                return True
            copied = (same_board(f) and tool_state(f)[1] == charges - 1 and (
                (self._card_stars(f, target) or 0) > target.unit.stars
                or any(f.slot_occupied(slot.point) and f.deployed_copy(slot, (target,)) == target
                       for slot in board.empty_bench)))
            confirmed = previous and copied
            previous = copied
            return confirmed

        updated = self._drag_to(frame, positions, receipt, f"未确认{name}复制{target.unit.name}", seconds=8, attempts=1)
        if updated.page == engine.Page.BOARD:
            self.slot_cache.clear()
            engine.log.info(f"{board.stage} A820 {name} {charges} → {tool_state(updated)[1]} 次，已确认{target.unit.name}到账")
        else:
            self.deferred_operations.add((board.stage, "投影仪"))
        return updated

    def _a820_reforge(self, frame, board, target):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        point, item = target
        inventory = frame.inventory_equipment()
        original = engine.Counter(name for _, name in inventory)
        charges = frame.reforge_charges
        if charges is None or charges < 1:
            engine.log.info(f"{board.stage} A820 冶金炉次数待核对，保留{item}")
            return frame, False
        previous = None

        def locate(f):
            tool = f.reforge_tool()
            if (tool and f.stage == board.stage and f.capacity == (board.used, board.capacity)
                    and f.reforge_charges == charges and f.inventory_equipment() == inventory
                    and target in inventory and max(abs(a - b) for a, b in zip(tool, point)) > 55):
                return tool, point
            return None

        def receipt(f):
            nonlocal previous
            if f.page in engine.PREP_OVERLAYS:
                return True
            if f.page != engine.Page.BOARD or f.stage != board.stage or f.capacity != (board.used, board.capacity):
                previous = None
                return False
            current = engine.Counter(name for _, name in f.inventory_equipment())
            state = current, f.reforge_charges
            stable = state == previous
            previous = state
            return (stable and state[1] == charges - 1 and original - current == engine.Counter({item: 1})
                    and sum((current - original).values()) == 1)

        try:
            frame = self._drag_to(frame, locate, receipt, f"未确认冶金炉重铸{item}", seconds=5, attempts=1)
        except engine.CurrencyWarsActionUnready:
            return self._recover_equipment_menu(board.stage), False
        except engine.CurrencyWarsReceiptTimeout:
            self.equipment_deferred_stage = board.stage
            frame = self._recover_equipment_menu(board.stage)
            if frame.page == engine.Page.BOARD and frame.stage == board.stage and frame.capacity == (board.used, board.capacity):
                current = engine.Counter(name for _, name in frame.inventory_equipment())
                if frame.reforge_charges == charges - 1 and original - current == engine.Counter({item: 1}):
                    engine.log.warning(f"{board.stage} A820 冶金炉已扣次 {charges} → {frame.reforge_charges}，"
                                f"已收走{item}，新装备待核对")
                else:
                    engine.log.warning(f"{board.stage} A820 冶金炉重铸{item}回执待确认，本节点暂停装备操作")
            return frame, False
        if frame.page != engine.Page.BOARD:
            self.equipment_deferred_stage = board.stage
            return frame, False
        result = next(iter(engine.Counter(name for _, name in frame.inventory_equipment()) - original))
        engine.log.info(f"{board.stage} A820 冶金炉 {charges} → {frame.reforge_charges} 次，{item} → {result or '待识别装备'}")
        return frame, True

    def _a820_equipment_reward_score(self, item):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        deployed = {slot.unit.name for slot in self.last_board.field if slot.unit} if self.last_board else set()
        worn = engine.Counter((role, name) for role in deployed for name in self.a820_worn_gear.get(role, ()))
        covered = tuple(name for (role, name), required in engine.Counter(engine.A820_GUIDE_LOADOUT).items()
                        if role != model.CORE for _ in range(min(worn[role, name], required)))
        return a820_reward_score(item, (*self.a820_inventory, *covered), self.a820_core_loadout)

    def _a820_supply_order(self, frame, layout):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        ranked = []
        cards = frame.supply_cards(layout)
        # Preserve selectable cards whose OCR missed the name, after the ranked cards.
        by_column = {card[0].point[0]: card for card in cards}
        for x in layout:
            if x in self.supply_attempted or frame.supply_card_selected(x):
                continue
            label, item, front = by_column.get(x, (engine.ui.Label("补给卡片", (x, 566)), "", False))
            score = a820_reward_recruit_score(self.last_board, label.text, front=front)
            if score < 0:
                continue
            if label.text == "补给卡片":
                score = 0
            if item:
                score += self._a820_equipment_reward_score(item) // 3
            ranked.append((score, label, item))
        return sorted(ranked, key=lambda entry: (-entry[0], entry[1].point[0]))

    def _a820_halo(self, frame):
        from tasks.weekly.currency_wars_strategies import _workflow as engine
        if self.halo_candidate is None:
            return self._return_halo_board(frame)
        frame = self._select_halo_target(frame)
        if frame.page != engine.Page.HALO:
            if frame.page not in (engine.Page.HALO_DETAIL, engine.Page.HALO_REPLACE):
                self.halo_candidate = None
            return frame
        selection = self.halo_candidate
        target, _ = selection.cards[0]

        if not any(frame.halo_effect_texts()):
            frame = self._wait(lambda f: f.page == engine.Page.HALO and any(f.halo_effect_texts()), 3) or frame
        stage = selection.stage
        board = self.last_board
        if (board is None or board.stage != stage) and selection.board is not None:
            # 从存档返回光环预览时，只读过前台。沿用预览棋盘已核对的血量和人口。
            board = selection.board
            engine.log.info(f"{stage} A820 主角光环续局核对，生命 {board.hp}，金币 {frame.halo_gold}，"
                     f"部署 {board.used}/{board.capacity}")
        full = board is not None and board.stage == stage and board.used >= board.capacity
        critical_health = (board is not None and board.stage == stage and board.hp is not None
                           and board.hp <= model.A820_CRITICAL_HP)

        def allowed_effects(f, *, allow_difficulty=False):
            return tuple(index for index, lines in enumerate(f.halo_effect_texts()) if lines
                         and (not f.halo_uses_extra_capacity(index) or board is not None
                              and board.stage == stage and not full)
                         and not any(risk in "".join(lines) for risk in engine.ui.HALO_RISKS)
                         and (allow_difficulty or "敌人难度" not in "".join(lines))
                         and a820_halo_score(f.halo_title(index), target.unit, board, f.halo_gold) != 0)

        def choose_effect(f, indices, *, difficulty=0):
            return f.halo_effect(allow_support=True, allowed=indices, max_difficulty=difficulty,
                                 effect_priority=lambda name: a820_halo_score(
                                     name, target.unit, board, f.halo_gold))

        def strong_difficulty_cards(f):
            if (board is None or board.stage != stage or board.hp is None or board.hp < 65
                    or not board.core_ready or target.unit is None or target.unit.name != board.core):
                return ()
            return tuple(index for index in allowed_effects(f, allow_difficulty=True) if (
                a820_halo_score(f.halo_title(index), target.unit, board, f.halo_gold) or 0) >= 80)

        def difficulty_fallback(f):
            candidates = allowed_effects(f, allow_difficulty=True)
            healthy = (board is not None and board.stage == stage and board.hp is not None
                       and board.hp > model.A820_CRITICAL_HP)
            strong = strong_difficulty_cards(f)
            for limit in range(1, 6 if strong else 4 if healthy else 2):
                choice = choose_effect(f, candidates if limit <= 3 else strong, difficulty=limit)
                if choice is not None and choice[0] >= 200:
                    return choice, limit
            if critical_health and not f.halo_skip():
                boots = tuple(i for i in candidates if f.halo_title(i) == "靴履收藏家"
                              and "反重力皮靴改件" in "".join(f.halo_effect_texts()[i]))
                for limit in (2, 3):
                    if choice := choose_effect(f, boots, difficulty=limit):
                        return choice, limit
            return None

        allowed = allowed_effects(frame)
        retry_refresh = (stage, "光环刷新") not in self.deferred_operations
        effect = choose_effect(frame, allowed)
        paid_key = stage, "光环付费刷新"
        tried_lower_difficulty = False
        paid_refresh_verified = False
        for attempt in range(8):
            if not retry_refresh or effect and effect[0] >= 720:
                break
            refresh = frame.halo_refresh_status()
            backup_effect = effect
            if backup_effect is None and (fallback := difficulty_fallback(frame)):
                backup_effect = fallback[0]
            must_find_halo = not allowed and backup_effect is None and not frame.halo_skip()
            index = 1 - backup_effect[1] if backup_effect else attempt % 2
            if refresh is None or not frame.halo_title(index):
                break
            cost, remaining = refresh
            if attempt >= 3 and not must_find_halo and cost > 0:
                break
            gold = frame.halo_gold
            reserve = 0
            if cost > 0 and gold is not None:
                lower_difficulty = (
                    stage == "1-9" and paid_refresh_verified and not tried_lower_difficulty
                    and effect is None and backup_effect is not None
                    and cost == 1 and gold >= 20
                    and model.interest_tier(gold, board.interest_cap if board else model.INTEREST_CAP)
                    == model.interest_tier(gold - cost, board.interest_cap if board else model.INTEREST_CAP)
                )
                reserve = 4 if board is not None and board.core_ready else 7
                if board is not None:
                    reserve = max(reserve, a820_interest_reserve(engine.replace(board, gold=gold)))
                critical_backup = effect is not None and effect[0] <= 200 and critical_health
                weak_core = (effect is not None and effect[0] < 450 and target.unit is not None
                             and target.unit.name == model.CORE and board is not None and board.core_ready)
                if (effect and not (critical_backup or weak_core)
                        or paid_key in self.deferred_operations and not (must_find_halo or lower_difficulty)):
                    break
                if cost == 1 and (must_find_halo or critical_health and effect is None and not frame.halo_skip()):
                    reserve = 0
                if lower_difficulty:
                    reserve = min(reserve, gold - cost)
                    tried_lower_difficulty = True
                    engine.log.info(f"{stage} A820 保留升难度备选，预计 {gold} → {gold - cost} 金，刷新另一张")
            if remaining == 0 or gold is None or cost > 0 and gold - cost < reserve:
                break
            try:
                frame = self._refresh_halo(frame, refresh, index)
            except engine.CurrencyWarsRecoverable as error:
                if isinstance(error, engine.CurrencyWarsReceiptTimeout):
                    self.deferred_operations.add((stage, "光环刷新"))
                    if cost > 0:
                        self.deferred_operations.add(paid_key)
                frame = self._expect(
                    lambda f: f.page in engine.PLAY_PAGES - {engine.Page.HALO_DETAIL},
                    7, "光环刷新后未确认当前页面",
                )
                engine.log.warning(f"暂停光环刷新，读取实际卡片和现有前台：{error}")
                if frame.page != engine.Page.HALO:
                    self.halo_candidate = None
                    return frame
                allowed = allowed_effects(frame)
                effect = choose_effect(frame, allowed)
                break
            if cost > 0:
                self.deferred_operations.add(paid_key)
                paid_refresh_verified = frame.halo_gold == gold - cost
            allowed = allowed_effects(frame)
            effect = choose_effect(frame, allowed)

        def advanced(f):
            return f.page in engine.PLAY_PAGES - {engine.Page.HALO} and (f.page != engine.Page.BOARD or not f.halo_preview())

        if effect is None and frame.halo_skip():
            try:
                frame = self._click_to(frame, lambda f: engine.ui.point(f.halo_skip()), advanced,
                                       "跳过主角光环后未确认转场", seconds=8, attempts=1)
            except engine.CurrencyWarsRecoverable as error:
                frame = self._expect(lambda f: f.page == engine.Page.HALO or advanced(f),
                                     5, "跳过光环后未识别当前界面")
                if frame.page == engine.Page.HALO:
                    engine.log.warning(f"跳过光环未推进，尝试选择光环：{error}")
            if frame.page != engine.Page.HALO:
                if frame.page != engine.Page.HALO_REPLACE:
                    self.halo_candidate = None
                return frame
        if not allowed:
            fallback = difficulty_fallback(frame)
            if fallback is None:
                names = "、".join(frame.halo_title(i) or "待识别" for i in (0, 1))
                raise engine.CurrencyWarsPageBlocked(frame, f"两张主角光环仍无法安全选择（{names}）")
            effect, limit = fallback
            allowed = (effect[1],)
            engine.log.info(f"{stage} A820 无常规光环，采用可确认的难度 +{limit} 备选")

        def option(f, attempt):
            if not selection.same_face(f):
                return None
            if effect is not None:
                _, index, title = effect
                current = f.halo_title_label(index)
                return current if current is not None and current.text == title.text else None
            choices = tuple(label for label in f.halo_fallbacks() if label.point[0] < 960 and 0 in allowed
                            or label.point[0] > 960 and 1 in allowed)
            return choices[attempt % len(choices)] if choices else None

        def confirm(f):
            return engine.ui.point(f.find("确认", area=engine.ui.HALO_CONFIRM)) or (969, 954)

        updated = self._choose_single(
            frame, option, confirm, advanced, "主角光环点选并确认后未转场",
            can_confirm=lambda f, _: (selection.same_face(f) and (
                effect is None or f.halo_title(effect[1]) == effect[2].text)),
        )
        if (effect is not None and target.unit is not None and updated.page != engine.Page.HALO_REPLACE
                and advanced(updated)):
            title = effect[2].text
            engine.log.info(f"{stage} A820 主角光环已确认：{target.unit.name}获得「{title}」")
            if title == "富翁的梦泡":
                self.a820_interest_halo = target.unit.name
        return self._settle_halo_confirmation(updated)


def equipment_order(board: model.Board, options: tuple[EquipmentOption, ...], *, inventory=None,
                    dream_reforge=False) -> tuple[EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    from tasks.weekly.currency_wars_strategies import _equipment as gear
    emblem_counts = ({item: len(_a820_emblem_members(board, options, item, members))
                      for item, (members, _) in {**gear.A820_EMBLEMS, "治疗星徽": (board.healers, ())}.items()}
                     if board.a820 else {})
    ranks = [(a820_equipment_score(board, option, emblem_counts=emblem_counts) if board.a820 else
              gear.equipment_score(board, option), option, Counter(part for part in option.action.ingredients if part))
             for option in options]
    counts = Counter(inventory) if board.a820 and inventory is not None else None
    use_dream = counts is not None
    if use_dream:
        verified = {o.slot.unit.name: Counter(o.worn) for o in options if o.slot.zone != "bench"}
        targets = Counter(gear.A820_GUIDE_LOADOUT)
        guide_complete = all(verified.get(role, Counter())[item] >= count
                             for (role, item), count in targets.items())
        guide_plan = tuple(_a820_unfinished_guide_loadout(board, options, counts))
        main_worn = next((o.worn for o in options if o.slot.unit.name == board.core and o.slot.zone == "front"), ())
        has_emblem = gear.DREAM_EMBLEM in main_worn
        hold_flower = len(main_worn) < 3 and not has_emblem and counts[gear.RED_DIAMOND] > 0 and not counts[gear.DREAM_EMBLEM]
        dream_recipe = Counter((gear.RED_DIAMOND, "生命之花"))
        preserve_slot = not has_emblem and (counts[gear.DREAM_EMBLEM] > 0 or hold_flower and (
            counts["生命之花"] > 0 or board.stage != board.final_node))
        final = board.stage == board.final_node
        equipped_damage = bool(set(main_worn).intersection((*gear.A820_CORE_GEAR, *gear.A820_BACKUP_DAMAGE, gear.PRIVILEGED_PROPELLER)))
        core_pending = len(main_worn) < 3 and not set(gear.A820_CORE_GEAR) <= set(main_worn)
        core_materials = sum((recipe for item, recipe in gear.A820_CORE_RECIPES.items()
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
                if (role == option.slot.unit.name == board.core and item in gear.A820_CORE_GEAR
                        and option.action.name in gear.A820_CORE_GEAR and parts - counts):
                    continue
                reserve += parts
            if any(counts[part] < spending[part] + reserve[part] for part in spending.keys() & reserve.keys()):
                continue
            if option.action.name == gear.DREAM_EMBLEM:
                if option.action.ingredients:
                    if counts[gear.DREAM_EMBLEM] or materials != dream_recipe:
                        continue
                elif not counts[gear.DREAM_EMBLEM]:
                    continue
            else:
                flower_cost = spending["生命之花"]
                if hold_flower and flower_cost >= counts["生命之花"] > 0:
                    continue
                if hold_flower and spending[gear.RED_DIAMOND] >= counts[gear.RED_DIAMOND]:
                    continue
                if (dream_reforge and flower_cost >= counts["生命之花"] > 0
                        and (equipped_damage or option.slot.unit.name != board.core)):
                    continue
                if preserve_slot and option.slot.unit.name == board.core and len(option.worn) >= 2:
                    continue
                if dream_reforge and equipped_damage and option.slot.unit.name == board.core and len(option.worn) >= 2:
                    continue
                if (core_pending and not final and option.action.name in gear.BASIC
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
                      and option.action.name in (*gear.A820_CORE_GEAR, *gear.A820_BACKUP_DAMAGE, gear.PRIVILEGED_PROPELLER, gear.DREAM_EMBLEM))
        choices.append((core_first, use_dream and guide_choice, marginal, score, option))
    choices.sort(key=lambda item: item[:4], reverse=True)
    return tuple(option for _, _, _, _, option in choices)


deployment = _a820_deployment
equipment_score = a820_equipment_score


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
        return next(iter(open_slots), None)
    zone = open_slots[0].zone
    (front_order, back_order) = _a820_guide_rows(board)
    order = front_order if zone == 'front' else back_order
    if zone == 'front' and (not board.front_output_count) and unit.is_output:
        position = 0
    else:
        position = order.index(unit.name) if unit.name in order else -1
    return min(open_slots, key=lambda slot: (slot.index != position, slot.index))


def _can_expand(board: model.Board, price: int | None) -> bool:
    if board.stage in ('1-1', '1-2', '1-3') and (board.hp is None or board.hp > model.A820_CRITICAL_HP):
        return False
    return price == 4 and board.level is not None and (board.level < 10) and (board.front_count > 0) and (board.used == board.capacity) and (formation._open_field_count(replace(board, capacity=board.capacity + 1)) > 0 or _a820_can_unlock_late_shop(board))


_experience_reserve = _a820_experience_reserve


def should_probe_exp(board: model.Board, price: int | None) -> bool:
    return board.exp is None and _can_expand(board, price) and (board.gold is not None) and (formation._open_field_count(replace(board, capacity=board.capacity + 1)) > 0) and (board.gold >= price + _experience_reserve(board))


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
    (plane, node, _) = model._progress(board)
    core = field.get(board.core)
    if not field.keys() & board.healers:
        return 3
    if board.hp is not None and board.hp <= model.A820_LOW_HP and (board.capacity >= 6):
        if len(field.keys() & board.sustain) < 2:
            return 3
    if any((unit.name in {'白露', model.BACK_LEAD, '寒鸦', '星期日'} and unit.stars == 1 and model._merge_ready(model._owned(board, unit.name)) for unit in field.values())):
        return 2
    if any((shop_rules._needs_copy(board, name, stars, model._owned(board, name)) for (name, stars) in board.lineup.stars)):
        return 1
    return 0


def _potential_offer(board: model.Board, offer: model.Offer) -> model.Unit:
    lineup = board.lineup
    return model.Unit(offer.name, offer.front or offer.name in lineup.front, offer.back if offer.back is not None else offer.name in lineup.back or not offer.front, offer.stars, output=board.stage.startswith('1-') and offer.name in model.A820_EARLY_FRONT_DAMAGE, equipment=0)


_high_purchase = _a820_purchase


_high_refresh = _a820_refresh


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
    rescue = board.hp is not None and board.hp <= model.A820_LOW_HP and (_quality_pressure(board) >= 3)
    if plane < 2 and (not rescue) or board.gold < (2 if final or rescue else 7):
        return False
    for (name, target) in board.lineup.stars:
        copies = model._owned(board, name)
        if shop_rules._needs_copy(board, name, target, copies) and (not final or not copies or model._merge_ready(copies)):
            return True
    if empty == 0:
        freed = replace(board, slots=tuple((formation._empty(slot) if slot == spare else slot for slot in board.slots)))
        return bool(deployment(freed))
    return False


def on_experience_credit(runner, board, updated):
    from module.logger import log
    from tasks.weekly.currency_wars_ui import Page

    floor = a820_late_shop_interest_floor(board)
    if (floor is not None and updated.page == Page.BOARD and updated.stage == board.stage
            and updated.level == board.level + 1 and updated.capacity is not None
            and updated.capacity[1] > board.capacity):
        remaining = model.interest_tier(max(0, updated.gold - 6), board.interest_cap)
        reserve = min(a820_interest_reserve(board), max(floor, remaining))
        runner.a820_transition_interest_floors[board.stage] = reserve
        log.info(f"{board.stage} A820 已确认升 {updated.level}，留 {reserve} 金恢复利息，其余用于填格和终阵")


RUNNER = AnaxaA820Runner
