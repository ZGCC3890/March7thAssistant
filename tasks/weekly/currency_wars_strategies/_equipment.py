"""根据全队职责和可见配方分配货币战争装备。"""

from collections import Counter

from tasks.weekly.currency_wars_driver import (
    DAMAGE, DEFENSE, ITEMS, OPENING, SPEED, SUPPORT, Board, EquipmentOption,
)
from tasks.weekly.currency_wars_strategies._formation import _zone_allowed


def equipment_score(board: Board, option: EquipmentOption) -> int:
    handler = board.rules.equipment_score
    if handler is not None:
        return handler(board, option)
    unit = option.slot.unit
    # 站位不匹配的不配装；但攻略 guide_front 明确放行的角色（如刻律德菈前期站前台）仍可配装。
    if not _zone_allowed(board, unit, option.slot.zone):
        return 0
    item = option.action.name
    worn = set(option.worn)
    if item in worn and item == "蓄能帆":
        return 0
    imminent = board.hp is not None and board.hp <= 60 or board.stage == board.final_node
    # 多核心：任一 C 标志的真输出核心都走核心配装优先级（board.core 只返回第一个）。辅助 C（output=False）走辅助评分。
    # 不限制 zone：核心也可以是后台输出，站后台时同样要优先拿关键装备。
    core = unit.name in board.cores and unit.is_output
    main_support = unit.name in {"寒鸦", "白露", "星期日", "刻律德菈", "雪衣"}
    sustain = unit.name in board.sustain
    score = 8
    if core:
        if item in DAMAGE:
            score = max(score, 115 if not worn & DAMAGE else 72)
        if unit.name == "那刻夏" and item in {"火力风暴潮", "反螺旋舞步"}:
            score = max(score, 126 if item not in worn else 91)
        if item in SPEED | OPENING:
            score = max(score, 106 if not worn & (SPEED | OPENING) else 67)
        if item in DEFENSE:
            score = max(score, 109 if imminent and not worn & DEFENSE else 69)
        if unit.name == "流萤" and item in {"光速螺旋桨", "反重力皮靴", "星航履"}:
            score = max(score, 124 if not worn & SPEED else 86)
        if unit.name == "希露瓦" and item in {"火力风暴潮", "反螺旋舞步", "蓄能帆", "星航履", "光速螺旋桨"}:
            score = max(score, 120 if item not in worn else 70)
        if item is None:
            score = 42
    elif unit.name == "寒鸦" and item in SPEED | OPENING:
        score = 120 if not worn & (SPEED | OPENING) and unit.stars and unit.stars >= 2 else 94
        if worn & (SPEED | OPENING):
            score -= 29
    elif sustain and item in DEFENSE | OPENING:
        score = 118 if imminent and not worn & DEFENSE else 100 if not worn & DEFENSE else 65
        if item in {"掩体生成枪", "痛觉阻断芯片", "生命之环"} and not worn & DEFENSE:
            score += 8
    elif main_support and item in SPEED | OPENING | SUPPORT:
        score = 102 if not worn & (SPEED | OPENING | SUPPORT) else 63
        if unit.name == "刻律德菈" and item == "电磁弹射器":
            score = max(score, 117 if not worn & {"电磁弹射器", "蓄能帆"} else 70)
    elif unit.is_output and item in SPEED | DAMAGE:
        score = 64 if not worn & (SPEED | DAMAGE) else 43
    elif item in SUPPORT | DEFENSE:
        score = 58 if item not in worn else 32
    if item in ITEMS[:8]:
        score = min(score, 35)
    if item in worn and item in {"生命之环", "掩体生成枪", "反重力皮靴"}:
        score //= 2
    if not option.action.ingredients:
        score += 8
    return score


def equipment_order(board: Board, options: tuple[EquipmentOption, ...], *, inventory=None) -> tuple[EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    handler = board.rules.equipment_order
    if handler is not None:
        return handler(board, options, inventory=inventory)
    ranks = [(equipment_score(board, option), option, Counter(part for part in option.action.ingredients if part))
             for option in options]
    choices = []
    for score, option, materials in ranks:
        if not score:
            continue
        conflict = max((other_score for other_score, other, other_materials in ranks
                        if other.slot != option.slot and materials.keys() & other_materials.keys()), default=0)
        marginal = score - max(0, conflict - score + 8) // 2
        choices.append((marginal, score, option))
    choices.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(option for _, _, option in choices)
