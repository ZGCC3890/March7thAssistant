"""根据全队职责和可见配方分配货币战争装备。"""

from collections import Counter
from tasks.weekly.currency_wars_catalog import load_strategy
from dataclasses import dataclass

from tasks.weekly.currency_wars_strategy import (
    A820_CRITICAL_HP, A820_GARDEN, A820_GIANTS, COMBO_MEMBERS, Board, Slot, _zone_allowed, decision,
)


# 顺序对应正式服图鉴和推荐面板的图标模板。
ITEMS = (
    "轮滑鞋", "折叠小刀", "和平手枪", "幸运星", "生命之花", "量产型装甲", "以太钻头", "光能电池",
    "追逐星辰", "光速螺旋桨", "武器大师", "高周波电锯", "信心注入器", "反卫星狙击枪",
    "掩体生成枪", "蓄能帆", "随便骰子", "热血沸腾拳", "胜利之旗", "生命之环", "痛觉阻断芯片",
    "反重力皮靴", "火力风暴潮", "电磁弹射器", "反螺旋舞步", "流星飞翼", "星航履",
)
RED_DIAMOND = "红钻"
BLUE_DIAMOND = "蓝钻"
DREAM_EMBLEM = "梦境交织星徽"
PRIVILEGED_PROPELLER = "光速螺旋桨·特权"
ROASTED_SWEET_POTATO = "迷境烤红薯"
A820_EMBLEMS = {
    "连击星徽": (COMBO_MEMBERS, (2, 4, 6, 8)),
    "奇兽花园星徽": (A820_GARDEN, (3,)),
    "小小巨人星徽": (A820_GIANTS, (2, 4, 6)),
}
RECIPES = {frozenset(parts): name for parts, name in {
    ("轮滑鞋", "轮滑鞋"): "反重力皮靴",
    ("折叠小刀", "轮滑鞋"): "火力风暴潮",
    ("和平手枪", "轮滑鞋"): "电磁弹射器",
    ("生命之花", "轮滑鞋"): "反螺旋舞步",
    ("以太钻头", "轮滑鞋"): "光速螺旋桨",
    ("光能电池", "轮滑鞋"): "星航履",
    ("幸运星", "轮滑鞋"): "追逐星辰",
    ("量产型装甲", "轮滑鞋"): "流星飞翼",
    ("光能电池", "和平手枪"): "蓄能帆",
    ("和平手枪", "生命之花"): "掩体生成枪",
    ("生命之花", "生命之花"): "生命之环",
    ("生命之花", "量产型装甲"): "痛觉阻断芯片",
    ("折叠小刀", "量产型装甲"): "信心注入器",
    ("幸运星", "折叠小刀"): "高周波电锯",
    ("和平手枪", "折叠小刀"): "武器大师",
}.items()}
A820_RECIPES = RECIPES | {frozenset(parts): name for parts, name in {
    ("幸运星", "光能电池"): "冷笑话引擎",
    ("光能电池", "光能电池"): "永动机",
    ("以太钻头", "以太钻头"): "虫洞掘进钻头",
    ("以太钻头", "光能电池"): "行星钻地弹",
    ("以太钻头", "和平手枪"): "斩首行动",
    ("以太钻头", "幸运星"): "胜利之旗",
    ("以太钻头", "折叠小刀"): "动能激发剑",
    ("以太钻头", "生命之花"): "物质分解液",
    ("以太钻头", "量产型装甲"): "闪光手榴弹",
    ("光能电池", "折叠小刀"): "战场进化手册",
    ("光能电池", "生命之花"): "绝对热量",
    ("光能电池", "量产型装甲"): "光能盾牌",
    ("和平手枪", "和平手枪"): "天基轨道炮",
    ("和平手枪", "幸运星"): "反卫星狙击枪",
    ("和平手枪", "量产型装甲"): "未唱名面具",
    ("幸运星", "幸运星"): "随便骰子",
    ("幸运星", "生命之花"): "热血沸腾拳",
    ("幸运星", "量产型装甲"): "幻造巨铠",
    ("折叠小刀", "折叠小刀"): "碎星斩舰刀",
    ("折叠小刀", "生命之花"): "杀红眼",
    ("量产型装甲", "量产型装甲"): "很硬的甲",
    (RED_DIAMOND, "生命之花"): DREAM_EMBLEM,
    (RED_DIAMOND, "轮滑鞋"): "奇兽花园星徽",
    (RED_DIAMOND, "幸运星"): "小小巨人星徽",
    (BLUE_DIAMOND, "折叠小刀"): "连击星徽",
}.items()}
EXTRA_EQUIPMENT = tuple(sorted((set(A820_RECIPES.values()) - {*ITEMS, DREAM_EMBLEM, "永动机", "冷笑话引擎"})
                               | {*A820_EMBLEMS, "治疗星徽"}))
SPEED = {"轮滑鞋", "反重力皮靴", "星航履", "光速螺旋桨", "追逐星辰", "胜利之旗"}
OPENING = {"蓄能帆", "光能电池", "星航履", "反螺旋舞步"}
DEFENSE = {"掩体生成枪", "生命之环", "痛觉阻断芯片", "反螺旋舞步", "流星飞翼", "量产型装甲", "生命之花"}
DAMAGE = {"高周波电锯", "火力风暴潮", "光速螺旋桨", "追逐星辰", "反卫星狙击枪", "折叠小刀"}
SUPPORT = {"信心注入器", "武器大师", "胜利之旗", "掩体生成枪", "电磁弹射器"}
BASIC = frozenset(ITEMS[:8])
A820_CORE_GEAR = ("火力风暴潮", "反螺旋舞步")
A820_CORE_RECIPES = {item: Counter(parts) for parts, item in A820_RECIPES.items() if item in A820_CORE_GEAR}
A820_GUIDE_LOADOUT = (
    ("那刻夏", DREAM_EMBLEM), ("那刻夏", A820_CORE_GEAR[0]), ("那刻夏", A820_CORE_GEAR[1]),
    ("昔涟", "永动机"), ("刻律德菈", "电磁弹射器"), ("花火", "蓄能帆"),
    ("风堇", "痛觉阻断芯片"), ("风堇", "痛觉阻断芯片"),
)
A820_GUIDE_RECIPES = {name: Counter(tuple(parts) if len(parts) == 2 else tuple(parts) * 2)
                      for parts, name in A820_RECIPES.items() if any(name == item for _, item in A820_GUIDE_LOADOUT)}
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


@dataclass(frozen=True)
class Equipment:
    name: str | None
    ingredients: tuple[str | None, ...] = ()
    cell: tuple[int, int] | None = None


@dataclass(frozen=True)
class EquipmentOption:
    slot: Slot
    action: Equipment
    worn: tuple[str | None, ...]


def equipment_score(board: Board, option: EquipmentOption) -> int:
    handler = decision(board, "equipment_score")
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


def equipment_order(board: Board, options: tuple[EquipmentOption, ...], *, inventory=None,
                    dream_reforge=False) -> tuple[EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    handler = decision(board, "equipment_order")
    if handler is not None:
        return handler(board, options, inventory=inventory, dream_reforge=dream_reforge)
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



def __getattr__(name):
    if name.lstrip("_").startswith("a820_"):
        return getattr(load_strategy("s2_anaxa_a820"), name)
    raise AttributeError(name)
