"""货币战争的共享实体、识别快照和原子操作接口。"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol


CORE = "那刻夏"
BACK_LEAD = "刻律德菈"
EVERNIGHT = "长夜月"
HEALERS = frozenset(("白露", "藿藿", "风堇", "罗刹", "灵砂", "加拉赫", "娜塔莎", "玲可", EVERNIGHT))
SUSTAIN = HEALERS | {"符玄", "砂金", "杰帕德"}
HIGH_HEALERS = HEALERS | {"真珠"}
HIGH_SUSTAIN = SUSTAIN | HIGH_HEALERS | {"丹恒·腾荒"}
SPECIAL = frozenset(("白厄", "丹恒·饮月", "星神★阿哈", "星神☆阿哈", "佩佩", "姵姵", "叽米"))
NON_CHARACTERS = frozenset(("佩佩", "姵姵", "叽米"))
S2_EMPLOYEE_ALIASES = {
    "瓦尔特杨": "瓦尔特",
    "千冶刃": "千冶·刃",
    "干冶·刃": "千冶·刃",
    "丹恒饮月": "丹恒·饮月",
}
EVENT_RISKS = ("失去", "消耗", "出售", "替换", "变为", "无法上场", "随机移除", "敌人难度", "扣除", "损失")
HALO_RISKS = ("熄火", "只能造成1", "变为", "无法", "献祭", "离场", "乱披风拳法", "优先施放普攻",
              "自伤", "退回备战席", "同名角色不可上阵")
WEAPON_BOXES = ("武装箱", "简易武装箱", "完整武装箱", "进阶武装箱", "特权武装箱")
EQUIPMENT_REWARD = "选择装备"
AHA_EQUIPMENT_REWARD = "为阿哈选择1件简易装备"
ITEM_CHOICES = (*WEAPON_BOXES, *(f"阿哈·{box}" for box in WEAPON_BOXES),
                "星徽秘典", "阿哈", EQUIPMENT_REWARD, AHA_EQUIPMENT_REWARD)

Zone = Literal["front", "back", "bench"]
Point = tuple[int, int]
INTEREST_CAP = 50
BOSS_STAGES = {"normal": ("1-9", "2-7", "3-7"), "overclock": ("1-6", "2-5", "3-5")}
NON_COMBAT_ADVANCE = ("开启宝库", "幕后茶歇", "开始茶歇", "前往茶歇", "前往补给")


@dataclass(frozen=True)
class LineupRules:
    """阵容可覆盖的纯决策。未声明的项使用共享算法，不按策略 ID 加载代码。"""
    slot_priority: Callable | None = None
    zone_allowed: Callable | None = None
    open_seat: Callable | None = None
    deployment: Callable | None = None
    shop_purchase: Callable | None = None
    should_refresh: Callable | None = None
    can_expand: Callable | None = None
    experience_reserve: Callable | None = None
    should_buy_exp: Callable | None = None
    should_probe_exp: Callable | None = None
    merge_purchase: Callable | None = None
    has_merge_pair: Callable | None = None
    high_target: Callable | None = None
    quality_pressure: Callable | None = None
    potential_offer: Callable | None = None
    high_purchase: Callable | None = None
    high_refresh: Callable | None = None
    should_make_shop_space: Callable | None = None
    equipment_score: Callable | None = None
    equipment_order: Callable | None = None

    @classmethod
    def bind(cls, board_type=None, **rules):
        """仅在需要时将原始快照转换成策略自己的棋盘，保留已有的局内推算。"""
        def bind_one(handler):
            def apply(board, *args, **kwargs):
                if not isinstance(board, board_type):
                    board = board_type(**vars(board))
                return handler(board, *args, **kwargs)

            return apply

        if board_type is not None:
            rules = {name: bind_one(handler) for name, handler in rules.items()}
        return cls(**rules)


_SHARED_RULES = LineupRules()


@dataclass(frozen=True)
class Lineup:
    # 核心角色（可能多个）：主C用 C 标志检测，辅助核心用「主角光环推荐」区块检测。
    # core 属性返回第一个作为主核心，兼容旧调用；多核心判断用 Board.is_core()。
    cores: tuple[str, ...]
    front: tuple[str, ...]
    back: tuple[str, ...]
    stars: tuple[tuple[str, int], ...]
    compatible_front: frozenset[str]
    dot: frozenset[str] = frozenset()
    # 遇到就选的主角光环，不为找它额外刷新。
    halos: tuple[str, ...] = ()
    # 最早开始买经验的节点（位面, 节点）。
    level_from: tuple[int, int] = (1, 1)
    # 人口等级到这里才为三星目标继续收同名卡。None 时按位面判断。
    three_star_level: int | None = None
    # 停搜条件：核心二星在场、settle_with 的角色都在场、combo 里至少 combo_goal 人在场。
    # combo_goal 为 0 时不按停搜判断，刷新照旧按星级目标找牌。
    settle_with: tuple[str, ...] = ()
    combo: frozenset[str] = frozenset()
    combo_goal: int = 0
    # 关键辅助：还没有时见到就买，满编也不因候补多而暂缓；停搜后只为找它们刷新。
    key_supports: tuple[str, ...] = ()
    # 星徽秘典里先于通用顺序挑选的星徽。
    emblems: tuple[str, ...] = ()
    # 梦境交织共舞优先指定的角色。
    dancers: tuple[str, ...] = ()
    # 卡面的前后台标记是游戏推荐，多数角色照推荐站位；这里列出攻略要求不按推荐、也能站前台的角色。
    guide_front: frozenset[str] = frozenset()
    # 丹恒·饮月上阵时，「双龙吟」要加入的羁绊。
    dragon_bond: str | None = None
    strategy_id: str | None = field(default=None, compare=False)
    rules: LineupRules = field(default=_SHARED_RULES, compare=False, repr=False)

    @property
    def core(self) -> str:
        """主核心（第一个），兼容旧调用。"""
        return self.cores[0] if self.cores else ""

    @property
    def preferences(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.cores, *(name for name, _ in self.stars), *self.front, *self.back)))


@dataclass(frozen=True)
class GuideInput:
    """同一张推荐攻略详情解析出的站位、追星、搜牌和装备要求。"""
    lineup: Lineup
    title: str
    operation: str
    bonds: tuple[tuple[str, int, tuple[int, ...]], ...]
    source: str
    complete: bool

    @property
    def confirmed(self) -> bool:
        lineup = self.lineup
        members = (*lineup.front, *lineup.back)
        return (self.complete and bool(self.title.strip()) and self.source == "局内推荐攻略第一条"
                and 2 <= len(lineup.front) <= 4 and len(lineup.back) <= 5 and len(members) >= 4
                and all(name.strip() for name in members) and len(set(members)) == len(members)
                and bool(lineup.cores) and set(lineup.cores) <= set(members)
                and not lineup.strategy_id)


@dataclass(frozen=True)
class SlotEvidence:
    """原格证据随 Slot 传递。肖像编号仅在本局有效，图像保留在感知层。"""
    stage: str
    zone: Zone
    index: int
    point: Point
    occupied: bool
    cost: int | None
    stars: int | None
    portrait_id: int
    portrait_matches: bool
    copies_checked: bool = False
    deployed_copy: Point | None = None

    def matches(self, stage: str, slot: "Slot") -> bool:
        return (self.stage == stage and self.portrait_matches and self.portrait_id > 0
                and (self.zone, self.index, self.point) == (slot.zone, slot.index, slot.point)
                and self.occupied and slot.occupied and not slot.blocked and not slot.fixed_partner
                and slot.unit is not None and (self.cost, self.stars) == (slot.unit.cost, slot.unit.stars))


@dataclass(frozen=True)
class Unit:
    name: str
    front: bool
    back: bool
    stars: int | None = None
    output: bool = False
    equipment: int | None = None
    has_halo: bool = False
    cost: int | None = None
    # 读盘不全时，单卡复核只供调位使用，不能据此计算持牌、出售或投影。
    local_stars: int | None = None

    @property
    def move_stars(self) -> int | None:
        return self.stars if self.stars is not None else self.local_stars

    @property
    def removable_equipment(self) -> int | None:
        if self.equipment is None:
            return None
        # 赛飞儿的翻飞之币占一个装备格，扳手无法把它拆回背包。
        return max(0, self.equipment - (self.name == "赛飞儿"))

    @property
    def is_output(self) -> bool:
        return self.name == CORE or self.output


@dataclass(frozen=True)
class Slot:
    zone: Zone
    index: int
    point: Point
    occupied: bool
    unit: Unit | None = None
    blocked: bool = False
    fixed_partner: bool = False
    evidence: SlotEvidence | None = None


Move = tuple[Slot, Slot]


@dataclass(frozen=True)
class Offer:
    name: str
    cost: int
    point: Point
    column: int
    front: bool = False
    back: bool | None = None
    stars: int = 1


@dataclass(frozen=True)
class Board:
    stage: str
    gold: int | None
    hp: int | None
    used: int
    capacity: int
    level: int | None
    exp: tuple[int, int] | None
    slots: tuple[Slot, ...]
    lineup: Lineup | None = None
    final_node: str | None = None
    rejected_recruits: frozenset[str] = frozenset()
    exp_per_purchase: int = 4
    # 本节点已核实的经验费用与游戏效果，供各策略独立计算可用预算。
    experience_surcharge: bool = False
    experience_paid: tuple[int, int] | None = None

    @property
    def rules(self) -> LineupRules:
        return self.lineup.rules if self.lineup else _SHARED_RULES

    def experience_price(self, quote: int) -> int:
        if self.experience_paid and self.experience_paid[0] == quote:
            return self.experience_paid[1]
        return quote + int(self.experience_surcharge and quote < 5)

    @property
    def core(self) -> str:
        """主核心（第一个），兼容旧调用。"""
        return self.lineup.core if self.lineup else CORE

    @property
    def cores(self) -> tuple[str, ...]:
        """全部核心角色。"""
        return self.lineup.cores if self.lineup else (CORE,)

    def is_core(self, name: str | None) -> bool:
        """多核心判断：名字命中任一核心即为真。"""
        return name is not None and name in self.cores

    @property
    def healers(self):
        return HIGH_HEALERS if self.lineup else HEALERS

    @property
    def sustain(self):
        return HIGH_SUSTAIN if self.lineup else SUSTAIN

    @property
    def units(self) -> tuple[Unit, ...]:
        return tuple(slot.unit for slot in self.slots if slot.unit is not None)

    @property
    def field(self) -> tuple[Slot, ...]:
        return tuple(slot for slot in self.slots if slot.zone != "bench" and slot.occupied)

    @property
    def core_ready(self) -> bool:
        # 核心可站后台（动态攻略的后台 C 核心），成型判断也要算上它们。
        return any(slot.unit and self.is_core(slot.unit.name)
                   and (slot.unit.stars or 0) >= 2 for slot in self.field)

    @property
    def core_upgraded(self) -> bool:
        return any(slot.unit and not slot.blocked and self.is_core(slot.unit.name)
                   and (slot.unit.stars or 0) >= 2 for slot in self.slots)

    def core_upgraded_for(self, name: str | None) -> bool:
        """指定核心是否已升星。多核心时不能用全局 core_upgraded：
        一个核心二星不代表另一个也二星。"""
        return any(slot.unit and not slot.blocked and slot.unit.name == name
                   and (slot.unit.stars or 0) >= 2 for slot in self.slots)

    @property
    def front_count(self) -> int:
        return sum(slot.occupied for slot in self.slots if slot.zone == "front")

    @property
    def front_output_count(self) -> int:
        return sum(slot.zone == "front" and slot.unit is not None and (slot.unit.is_output or self.is_core(slot.unit.name))
                   for slot in self.field)

    @property
    def empty_bench(self) -> tuple[Slot, ...]:
        return tuple(slot for slot in self.slots if slot.zone == "bench" and not slot.occupied and not slot.blocked)

    @property
    def has_bench_space(self) -> bool:
        return bool(self.empty_bench)

    @property
    def purchases_to_level(self) -> int:
        return experience_purchases(self.exp, self.exp_per_purchase)


def experience_purchases(experience: tuple[int, int] | None, per_purchase: int = 4) -> int:
    if experience is None:
        return 0
    current, required = experience
    if not 0 <= current < required:
        return 0
    return (required - current + per_purchase - 1) // per_purchase


ITEMS = (
    "轮滑鞋", "折叠小刀", "和平手枪", "幸运星", "生命之花", "量产型装甲", "以太钻头", "光能电池",
    "追逐星辰", "光速螺旋桨", "武器大师", "高周波电锯", "信心注入器", "反卫星狙击枪",
    "掩体生成枪", "蓄能帆", "随便骰子", "热血沸腾拳", "胜利之旗", "生命之环", "痛觉阻断芯片",
    "反重力皮靴", "火力风暴潮", "电磁弹射器", "反螺旋舞步", "流星飞翼", "星航履",
)


RED_DIAMOND = "红钻"


BLUE_DIAMOND = "蓝钻"


DREAM_EMBLEM = "梦境交织星徽"
COMBO_EMBLEM = "连击星徽"
FLEET_EMBLEM = "仙舟舰队星徽"
SUMMON_EMBLEM = "召唤星徽"
FOLLOW_UP_EMBLEM = "追击星徽"
# 入画奇航「合成配方」 https://wiki.biligame.com/sr/红钻 (107319)、蓝钻 (107320)。
# 两种钻石各有八种简易装备配方，另各有一条垃圾袋配方。双钻产物为财富宝钻，不是星徽。
# 这里只记录游戏事实。策略按目标选择配方，不能从收录范围推断允许消耗的材料。
S2_EMBLEM_RECIPES = {
    (BLUE_DIAMOND, "折叠小刀"): COMBO_EMBLEM,
    (RED_DIAMOND, "折叠小刀"): FLEET_EMBLEM,
    (BLUE_DIAMOND, "生命之花"): SUMMON_EMBLEM,
    (BLUE_DIAMOND, "轮滑鞋"): FOLLOW_UP_EMBLEM,
    (RED_DIAMOND, "幸运星"): "小小巨人星徽",
    (RED_DIAMOND, "生命之花"): DREAM_EMBLEM,
    (RED_DIAMOND, "轮滑鞋"): "奇兽花园星徽",
    (RED_DIAMOND, "和平手枪"): "幻月游戏星徽",
    (RED_DIAMOND, "量产型装甲"): "星核猎手星徽",
    (RED_DIAMOND, "以太钻头"): "星间旅人星徽",
    (RED_DIAMOND, "光能电池"): "开拓银轨星徽",
    (BLUE_DIAMOND, "和平手枪"): "反击星徽",
    (BLUE_DIAMOND, "幸运星"): "群攻星徽",
    (BLUE_DIAMOND, "量产型装甲"): "持续伤害星徽",
    (BLUE_DIAMOND, "以太钻头"): "击破星徽",
    (BLUE_DIAMOND, "光能电池"): "能量星徽",
    (RED_DIAMOND, "垃圾袋"): "欢愉星徽",
    (BLUE_DIAMOND, "垃圾袋"): "欢愉星徽",
}


PRIVILEGED_PROPELLER = "光速螺旋桨·特权"
FORTUNE_TOKEN = "好运令牌"
PRIVILEGE_CARD = "特权赋予卡"
PROJECTORS = ("实习生投影仪", "员工投影仪", "完美投影仪")


ROASTED_SWEET_POTATO = "迷境烤红薯"


SPEED = {"轮滑鞋", "反重力皮靴", "星航履", "光速螺旋桨", "追逐星辰", "胜利之旗"}


OPENING = {"蓄能帆", "光能电池", "星航履", "反螺旋舞步"}


DEFENSE = {"掩体生成枪", "生命之环", "痛觉阻断芯片", "反螺旋舞步", "流星飞翼", "量产型装甲", "生命之花"}


DAMAGE = {"高周波电锯", "火力风暴潮", "光速螺旋桨", "追逐星辰", "反卫星狙击枪", "折叠小刀"}


SUPPORT = {"信心注入器", "武器大师", "胜利之旗", "掩体生成枪", "电磁弹射器"}


BASIC = frozenset(ITEMS[:8])


# 保留两个材料的位置，同种散件也需要消耗两件。
S2_RECIPES = {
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
}


_BASIC_PARTS = {product: parts for parts, product in S2_RECIPES.items()}


class RecipeConflict(ValueError):
    """同一对材料有多个产物，不能据此选择或执行合成。"""


def recipe_result(parts: tuple[str | None, ...]) -> str | None:
    """仅接受两个完整读数。同种材料也必须出现两次，保留钻石颜色。"""
    if len(parts) != 2 or not all(parts):
        return None
    a, b = parts
    results = {product for table in (S2_RECIPES, S2_EMBLEM_RECIPES)
               for pair in ((a, b), (b, a)) if (product := table.get(pair))}
    if len(results) > 1:
        raise RecipeConflict(f"合成配方冲突，{a}＋{b} 对应{'、'.join(sorted(results))}，停止该配方")
    return next(iter(results), None)


def recipes_for(product: str) -> tuple[tuple[str, str], ...]:
    """按原表顺序返回全部材料组合，不将同名材料去重。"""
    pairs = []
    for table in (S2_RECIPES, S2_EMBLEM_RECIPES):
        for pair, name in table.items():
            if name == product and recipe_result(pair) == product and pair[::-1] not in pairs and pair not in pairs:
                pairs.append(pair)
    return tuple(pairs)


def craftable_recipes(inventory: Iterable[str | None], targets: Iterable[str]):
    """只枚举策略指定的目标，不自行选用替代配方或安排材料预算。"""
    stock = Counter(inventory)
    for name in targets:
        for parts in recipes_for(name):
            if Counter(parts) <= stock:
                yield parts, name


def base_equipment_name(item: str) -> str:
    name = item.removesuffix("·特权")
    return "星航履" if name == "电光履" else name


def basic_equipment_counts(items: Iterable[str | None]) -> Counter[str]:
    """将简易装备与 S2 成品换算为简易装备件数。"""
    return Counter(part for item in items if item
                   for part in ((item,) if item in BASIC else _BASIC_PARTS.get(base_equipment_name(item), ())))


@dataclass(frozen=True)
class Equipment:
    name: str | None
    ingredients: tuple[str | None, ...] = ()
    cell: tuple[int, int] | None = None
    recipe_conflict: bool = False

    @classmethod
    def from_recipe(cls, name, parts, cell=None, *, ambiguous=False):
        """预览和推荐共用。图标与材料相悖或文字有歧义时禁止按缺图补全。"""
        result = recipe_result(parts)
        if ambiguous or (all(parts) and (not result or name and name != result)):
            return cls(None, parts, cell, recipe_conflict=True)
        return cls(name or result, parts, cell)

    @property
    def needs_recipe_review(self) -> bool:
        """旧推荐页仍可读普通装备，涉及钻石或星徽时要能核实双方材料。"""
        emblem = (self.name or "").endswith("星徽") or any(
            item in (RED_DIAMOND, BLUE_DIAMOND) for item in self.ingredients)
        return self.recipe_conflict or bool(self.ingredients and emblem and (
            not self.name or recipe_result(self.ingredients) != self.name))

    def confirms_recipe(self, parts: tuple[str, str], target: str) -> bool:
        """拖动已核对两实物格后，遮挡一件时还需成品和可唯一确定配方的可见材料。"""
        if (self.recipe_conflict or not target or recipe_result(parts) != target
                or self.name not in (None, target) or len(self.ingredients) != 2):
            return False
        visible = Counter(item for item in self.ingredients if item)
        if visible == Counter(parts):
            return True
        return (self.name == target and visible.total() == 1 and visible <= Counter(parts)
                and sum(visible <= Counter(pair) for pair in recipes_for(target)) == 1)


@dataclass(frozen=True)
class EquipmentOption:
    slot: Slot
    action: Equipment
    worn: tuple[str | None, ...]
    executable: bool = True
    source: str = "推荐页"


@dataclass(frozen=True)
class RecommendedEquipmentSnapshot:
    """同一次全队扫描。slot 绑定姓名、区域、索引、位置和星级，action.cell 绑定推荐格。"""
    board: Board
    inventory: tuple[tuple[Point, str | None], ...]
    options: tuple[EquipmentOption, ...]
    skipped: tuple[tuple[Slot, str], ...] = ()


@dataclass(frozen=True)
class EquipRecommendationAction:
    option: EquipmentOption
    expected_item: str


@dataclass(frozen=True)
class RecommendationReceipt:
    stage: str
    action: EquipRecommendationAction
    result: Literal["未派发", "已穿戴", "已拒绝", "待核实"]
    worn_after: tuple[str | None, ...] = ()


class Page(Enum):
    UNKNOWN = "未知页面"
    CONFLICT = "识别冲突"
    HOME = "入画奇航首页"
    MODES = "模式选择"
    RANK = "职级选择"
    END_MATCH_CONFIRM = "结束旧对局确认"
    WEEKLY = "积分奖励"
    REWARD_RECEIPT = "奖励展示"
    REWARD_LIMIT = "助燃券容量提示"
    BOARD = "备战"
    EMPTY_FRONT = "前台未部署提示"
    BENCH_FULL = "备战席溢出"
    SHOP = "商店"
    TIMED_SHOP = "限时商店"
    RAIL_SHOP = "开拓商店"
    BLACK_MARKET = "黑市商店"
    DETAIL = "角色详情"
    PARTNER_DETAIL = "奇遇伙伴详情"
    EQUIPMENT = "装备推荐"
    INVENTORY_CRAFT = "背包装备合成确认"
    CHOICE = "节点选择"
    TREASURY = "珠珠鱼宝库"
    DANCE = "梦境交织共舞"
    RANGER = "巡海游侠任命"
    SVAROG_MODIFICATION = "机心巧匠改装"
    DRAGON_CLEANSE = "苍龙濯世"
    DRAGON_BOND = "双龙吟"
    GARDEN = "奇兽花园"
    PREP_COLLAPSED = "待选择弹层已收起"
    HACK = "骇入效果"
    HALO = "主角光环"
    HALO_DETAIL = "主角光环角色详情"
    HALO_REPLACE = "替换已有光环提示"
    HALO_MENTOR = "从师"
    HALO_TIP = "重选光环提示"
    HALO_INFO = "主角光环与奇遇详情"
    TEA = "幕后茶歇"
    CONFIRM_FIGHT = "出战确认"
    REVEAL = "节点说明"
    BATTLE = "战斗"
    NODE_RESULT = "节点结算"
    MATCH_RESULT = "对局结算"
    DISCONNECTED = "云游戏中断"



@dataclass(frozen=True)
class StrategyBinding:
    """配置意图与入口实读分开。本局编号只在当前 Runner 内有效。"""
    strategy_id: str
    requested_mode: str
    actual_mode: str | None
    confirmed: bool
    match_id: int

    @property
    def mode(self) -> str:
        return self.actual_mode if self.confirmed else self.requested_mode


@dataclass(frozen=True)
class FrameOptions:
    """Runner 声明的感知范围。None 继承该入口的读盘默认值，不授予任何操作或消费许可。"""
    preserve_fullwidth_parentheses: bool = False
    strict_card_cost: bool = False
    # 保留既有构造参数，允许旧接入声明已知子集，不能再据此改写或屏蔽公共配方。
    equipment_option_recipes: Mapping[frozenset[str], str] | None = None
    anonymous_slots: bool = False
    review_names: bool | None = None
    read_card_cost: bool | None = None
    read_equipment: bool = True
    verify_gear_icons: bool | None = None
    read_inventory_cells: bool | None = None
    verify_opening_cards: bool | None = None
    local_shop_names: frozenset[str] = frozenset()
    environment_titles: frozenset[str] = frozenset()
    allow_offset_star: bool = False
    read_bench_cost: bool = False
    reuse_detail_roles: bool = False
    read_match_grade: bool = False
    read_encounter_icons: bool = False

    def __post_init__(self):
        for parts, target in (self.equipment_option_recipes or {}).items():
            pair = tuple(parts) * 2 if len(parts) == 1 else tuple(parts)
            if recipe_result(pair) != target:
                raise RecipeConflict(f"识别选项中的配方 {pair} → {target} 与公共配方不符")


@dataclass(frozen=True)
class ShopCatalog:
    stage: str
    offers: tuple[Offer, ...]
    refresh_price: int | None
    refreshes: int
    unknown_columns: frozenset[int] = frozenset()


@dataclass(frozen=True)
class RailOffer:
    column: int | None = None
    name: str | None = None
    price: int | None = None
    point: Point | None = None


@dataclass(frozen=True)
class RailCatalog:
    currency: Literal["开拓力"] | None = None
    balance: int | None = None
    offers: tuple[RailOffer, ...] = ()


@dataclass(frozen=True)
class InventoryCell:
    """装备格的占用独立于名称。图像留在感知层，不随快照传递。"""
    point: Point | None = None
    occupied: bool = False
    item: str | None = None
    advanced: bool = False
    comparable: bool = False


@dataclass(frozen=True)
class Consumable:
    name: str
    point: Point
    charges: int | None


@dataclass(frozen=True)
class RewardSnapshot:
    """同一帧可见的奖励与备战席。坐标均为原画面位置，未读到画面时保留未知。"""
    mineral_points: tuple[Point, ...] | None = None
    blocked_minerals: tuple[Point, ...] = ()
    minerals_blocked: bool = False
    can_collect_minerals: bool = False
    box_slots: tuple[Point, ...] = ()
    can_open_box: bool = False
    free_bench_points: tuple[Point, ...] = ()


@dataclass(frozen=True)
class PrepSnapshot:
    board: Board
    mode: str = "normal"
    experience_cost: int | None = None
    refreshes_used: int = 0
    advance_text: str | None = None
    halo_preview: bool = False
    inventory_items: tuple[str, ...] = ()
    cached_shop: ShopCatalog | None = None
    deferred_ops: frozenset[str] = frozenset()
    has_uncollected_rewards: bool = False
    disassembly_tool_ready: bool = False
    equip_done: bool = False
    fast_mode: bool = False
    failed_moves: frozenset[tuple[Point, Point]] = frozenset()
    blocked_sales: frozenset[Point] = frozenset()
    returned_to_prep: bool = False
    mode_confirmed: bool = True
    worn_gear: tuple[tuple[Point, tuple[str, ...]], ...] = ()
    reforge_charges: int | None = None
    equip_sync_needed: bool = False
    unavailable_equip_actions: frozenset[tuple[str, ...]] = frozenset()
    consumables: tuple[Consumable, ...] = ()
    acquired_basic_counts: tuple[tuple[str, int], ...] = ()
    star_conflict: bool = False
    offer_contradicts_stars: bool = False
    is_reward_node: bool = False
    rail_entry: Point | None = None
    inventory_cells: tuple[InventoryCell, ...] = ()
    furnace: Point | None = None
    wrench_charges: int | float | None = None
    wrench_point: Point | None = None
    reforge_deferred: bool = False
    # 步数变化不能让同一棋盘的空配装、重复决策被误判为有进展。
    steps_used: int = field(default=0, compare=False)
    steps_remaining: int | None = field(default=None, compare=False)
    rewards: RewardSnapshot = RewardSnapshot()
    inventory_layout: tuple[tuple[Point, str | None], ...] = ()

    def can_finish(self, move: "MoveUnitAction") -> bool:
        return self.steps_remaining is not None and move.required_steps <= self.steps_remaining

    def consumable_charges(self, name: str) -> int | None:
        """同名实物只要有一格次数不明，就不能用部分合计授权。"""
        total = 0
        for item in self.consumables:
            if item.name == name:
                if item.charges is None:
                    return None
                total += item.charges
        return total

    @property
    def stage(self) -> str:
        return self.board.stage


@dataclass(frozen=True)
class ShopSnapshot:
    board: Board
    refresh_price: int | None
    offers: tuple[Offer, ...]
    refreshes_used: int = 0
    experience_cost: int | None = None
    unavailable_columns: frozenset[int] = frozenset()
    empty_columns: frozenset[int] = frozenset()
    special_columns: tuple[tuple[int, str], ...] = ()
    inventory_items: tuple[str, ...] = ()
    worn_gear: tuple[tuple[Point, tuple[str, ...]], ...] = ()
    failed_moves: frozenset[tuple[Point, Point]] = frozenset()
    allow_partial: bool = False
    offer_contradicts_stars: bool = False
    unknown_columns: frozenset[int] = frozenset()
    rail_catalog: RailCatalog | None = None
    free_refresh_visible: bool = False

    @property
    def stage(self) -> str:
        return self.board.stage

    @property
    def gold(self) -> int | None:
        return self.board.gold


@dataclass(frozen=True)
class InventoryEquipSnapshot:
    board: Board
    inventory: tuple[str, ...]
    worn_gear: tuple[tuple[Point, tuple[str, ...]], ...] = ()
    mode: str = "normal"
    fast_mode: bool = False
    is_boss_stage: bool = False
    unavailable_actions: frozenset[tuple[str, ...]] = frozenset()
    reforge_charges: int | None = None
    mode_confirmed: bool = True
    acquired_basic_counts: tuple[tuple[str, int], ...] = ()
    before_battle: bool = False
    inventory_columns: tuple[tuple[str, ...], ...] = ()
    disassembly_tool_ready: bool = False
    deferred_disassembly: frozenset[Point] = frozenset()
    inventory_cells: tuple[InventoryCell, ...] = ()
    furnace: Point | None = None
    wrench_charges: int | float | None = None
    wrench_point: Point | None = None
    reforge_deferred: bool = False
    active_bonds: tuple[tuple[str, int | None], ...] = ()
    consumables: tuple[Consumable, ...] = ()
    deferred_ops: frozenset[str] = frozenset()

    @property
    def stage(self) -> str:
        return self.board.stage


@dataclass(frozen=True)
class DialogCard:
    index: int
    title: str = ""
    effect_text: str = ""
    point: Point | None = None
    group_id: int | None = None
    uncollected: bool = False
    supply_item: str = ""
    supply_front: bool = False
    selected: bool = False
    price: int | None = None
    active_bond: bool = False


@dataclass(frozen=True)
class DialogSnapshot:
    page: Page
    title: str
    stage: str
    board: Board | None = None
    cards: tuple[DialogCard, ...] = ()
    groups: tuple[tuple[int, ...], ...] = ()
    mode: str = "normal"
    catalog_first: bool = False
    refresh_available: bool = False
    selection_count: int = 1
    attempted_indices: frozenset[int] = frozenset()
    claim_point: Point | None = None
    confirm_point: Point | None = None
    can_skip: bool = False
    gold: int | None = None
    fallback_point: Point | None = None
    detail_points: tuple[Point, ...] = ()
    inventory_items: tuple[str, ...] = ()
    worn_gear: tuple[tuple[Point, tuple[str, ...]], ...] = ()
    consumable_item: str | None = None
    consumable_target: str | None = None
    refreshable_groups: tuple[tuple[int, ...], ...] = ()
    acquired_basic_counts: tuple[tuple[str, int], ...] = ()
    pending_recruits: tuple[str, ...] = ()
    refresh_remaining: int | None = None
    mentor_candidates: tuple[DialogCard, ...] = ()
    learner: str | None = None
    box_source: Point | None = None
    consumable_slot: Slot | None = None
    pending_reward_items: tuple[str, ...] = ()
    investment_refresh_counts: tuple[tuple[tuple[int, ...], int | None], ...] = ()
    hp: int | None = None
    refreshes_used: int = 0
    resuming: bool = False


@dataclass(frozen=True)
class DialogReceipt:
    """同局同一事件沿用编号。转场、确认和实际到手分别提供证据。"""
    event_id: int
    stage: str
    page: Page
    title: str
    selected: tuple[str, ...] = ()
    confirmation_sent: bool = False
    departed: bool = False
    recruited: tuple[str, ...] = ()
    received: tuple[str, ...] = ()
    released: bool = False


@dataclass(frozen=True)
class HaloTargetSnapshot:
    stage: str
    board: Board
    candidates: tuple[Slot, ...]
    fallback_unidentified: tuple[Slot, ...] = ()
    excluded: frozenset[Point] = frozenset()
    target_first: bool = False
    strict_targets: frozenset[Point] = frozenset()
    assigned_points: frozenset[Point] = frozenset()
    unknown_assignment_points: frozenset[Point] = frozenset()


@dataclass(frozen=True)
class HaloOptionCard:
    index: int
    title: str = ""
    effect_text: str = ""
    uses_extra_capacity: bool = False
    point: Point | None = None
    # 效果缺读时不能把未知当成零难度、零额外人口。
    difficulty: int | None = None
    extra_capacity: int | None = None
    unknown: frozenset[str] = frozenset()


@dataclass(frozen=True)
class HaloSnapshot:
    stage: str
    board: Board | None
    gold: int | None
    target: Slot | None = None
    refresh_price: int | None = None
    refresh_remaining: int | None = None
    options: tuple[HaloOptionCard, ...] = ()
    can_skip: bool = False
    attempt_round: int = 0
    refresh_limit: int = 10
    candidates: tuple[Slot, ...] = ()
    probe_only: bool = False
    target_first: bool = False
    target_verified: bool = False
    strict_identity: bool = False
    excluded: frozenset[Point] = frozenset()
    refresh_spent: int | None = None
    assigned_points: frozenset[Point] = frozenset()
    target_assigned: bool | None = None
    unknown: frozenset[str] = frozenset()
    lowest_difficulty: bool = False


@dataclass(frozen=True)
class OverflowSnapshot:
    stage: str
    board: Board
    visual_slots: tuple[Slot, ...] = ()
    experience_cost: int | None = None
    blocked_points: frozenset[Point] = frozenset()
    optional: bool = False
    deferred_ops: frozenset[str] = frozenset()
    failed_moves: frozenset[tuple[Point, Point]] = frozenset()
    inventory_items: tuple[str, ...] = ()
    worn_gear: tuple[tuple[Point, tuple[str, ...]], ...] = ()
    star_conflict: bool = False
    steps_used: int = 0
    steps_remaining: int | None = None
    rewards: RewardSnapshot = RewardSnapshot()


@dataclass(frozen=True)
class CollectRewardsAction:
    target: Literal["box", "minerals"] = "box"


@dataclass(frozen=True)
class HaloWithdrawal:
    """仅供本次换阵首步复核，原格、空席和剩余移动由 MoveUnitAction 指定。"""
    stage: str | None = None
    layout: tuple[Slot, ...] = ()
    successor: Slot | None = None


@dataclass(frozen=True)
class MoveUnitAction:
    source: Slot
    target: Slot
    replacing_same_name: bool = False
    hold_step: bool = False
    remaining: tuple[Move, ...] = ()
    allow_core_withdrawal: bool = False
    allow_same_star_equipped: bool = False
    halo_withdrawal: HaloWithdrawal | None = None

    @property
    def required_steps(self) -> int:
        """首步、连续动作及暂存到备战席后可能需要的立即补位。"""
        return 1 + len(self.remaining) + int(self.hold_step and self.target.zone == "bench")


@dataclass(frozen=True)
class SellUnitAction:
    slot: Slot
    identified: bool = True
    minimum_price: int | None = None
    allow_equipped: bool = False
    inherit_to: str | None = None
    as_three_star_spare: bool = False
    exact_price: int | None = None
    # 一次性特殊出售仅绑定本动作的原格、节点、身份和精确售价。溢出出售无此许可。
    special_name_once: str | None = None
    stage: str | None = None
    anonymous: SlotEvidence | None = None


@dataclass(frozen=True)
class DisassembleAction:
    slot: Slot
    replacement: Slot | None = None
    inherit_to: str | None = None
    same_owner_refit: bool = False
    expected_worn: tuple[str, ...] = ()
    purpose: Literal["upgrade", "reclaim", "refit", "transfer"] | None = None
    retained: tuple[str, ...] = ()
    min_charges: int = 1
    tool_point: Point | None = None


@dataclass(frozen=True)
class UseConsumableAction:
    item: str
    slot: Slot
    source_point: Point | None = None
    expected_charges: int | None = None
    token_points: tuple[Point, ...] = ()


@dataclass(frozen=True)
class BuyExpAction:
    times: int = 1
    probe: bool = False
    quoted_price: int | None = None
    budget: int | None = None
    allow_single_extra_gold: bool = False
    allow_retry_once: bool = False
    max_gain: int = 5


@dataclass(frozen=True)
class ExperienceReceipt:
    stage: str | None = None
    quoted_price: int | None = None
    actual_cost: int | None = None
    dispatched: int | None = None
    level: int | None = None
    used: int | None = None
    capacity: int | None = None
    exp: tuple[int, int] | None = None
    retried: bool = False
    before: Board | None = None
    gold_after: int | None = None
    gain: int | None = None
    page: Page | None = None


@dataclass(frozen=True)
class RefreshReceipt:
    stage: str
    original_batch: int
    quoted_price: int | None
    gold_before: int | None
    gold_after: int | None
    changed: bool
    dispatched: bool
    automatic: bool = False

    @property
    def free(self) -> bool | None:
        return None if self.automatic or self.quoted_price is None else self.quoted_price == 0

    @property
    def actual_cost(self) -> int | None:
        if self.gold_before is not None and self.gold_after is not None:
            return self.gold_before - self.gold_after
        return None

    @property
    def confirmed(self) -> bool:
        return (self.dispatched and not self.automatic and self.changed
                and self.quoted_price is not None and self.quoted_price >= 0
                and self.actual_cost is not None and self.actual_cost <= self.quoted_price)


@dataclass(frozen=True)
class OpenShopAction:
    pass


@dataclass(frozen=True)
class OpenRailShopAction:
    stage: str | None = None
    point: Point | None = None


@dataclass(frozen=True)
class RunEquipAction:
    sync_slot: Slot | None = None
    before_battle: bool = False


@dataclass(frozen=True)
class ScanRecommendationsAction:
    slots: tuple[Slot, ...]


@dataclass(frozen=True)
class EnterHaloAction:
    pass


@dataclass(frozen=True)
class AdvanceBoardAction:
    pass


@dataclass(frozen=True)
class BlockPrepAction:
    reason: str
    opening_blocked: bool = False


PrepAction = (
    CollectRewardsAction | MoveUnitAction | SellUnitAction | DisassembleAction | BuyExpAction
    | OpenShopAction | RunEquipAction | EnterHaloAction | AdvanceBoardAction | UseConsumableAction | BlockPrepAction
    | OpenRailShopAction | ScanRecommendationsAction
)


@dataclass(frozen=True)
class BuyShopOfferAction:
    offer: Offer
    merges: bool = False


@dataclass(frozen=True)
class ShopPurchaseReceipt:
    """与计时日志分离。补货时记录实收卡位，不推断该栏售空。"""
    stage: str | None = None
    offer: Offer | None = None
    actual_cost: int | None = None
    received_slot: Slot | None = None
    same_column_restock: bool = False


@dataclass(frozen=True)
class ExchangeRailOfferAction:
    stage: str | None = None
    offer: RailOffer | None = None
    currency: Literal["开拓力"] | None = None
    balance: int | None = None


@dataclass(frozen=True)
class RefreshShopAction:
    pass


@dataclass(frozen=True)
class CloseShopAction:
    pass


ShopAction = BuyShopOfferAction | RefreshShopAction | CloseShopAction | ExchangeRailOfferAction


@dataclass(frozen=True)
class CraftEquipmentAction:
    ingredients: tuple[str, str]
    result: str
    source_cells: tuple[Point, ...] = ()
    allow_reverse_once: bool = True
    require_exact_product: bool = False

    @property
    def key(self) -> tuple[str, ...]:
        return "craft", self.result


class EquipAcceptance(Enum):
    CHIP = "独立芯片槽"
    DICE = "空装变三件"
    LAST_BASIC = "限定格末件散件"


@dataclass(frozen=True)
class EquipInventoryItemAction:
    slot: Slot
    item: str
    source_cell: Point | None = None
    acceptance: EquipAcceptance | None = None
    expected_worn: tuple[str, ...] = ()
    same_owner_refit: bool = False
    allow_retry_once: bool = True
    emblem: bool = False
    allow_basic_transfer: bool = False
    verify_detail: bool = False
    # 仅授权同人回穿在明确未派发时重新核验，不增加已派发动作的重试。
    unsent_reviews: int = 0

    @property
    def key(self) -> tuple[str, ...]:
        return "equip", str(self.slot.point), self.slot.unit.name, str(self.slot.unit.stars), self.item


@dataclass(frozen=True)
class ReforgeItemAction:
    item: str
    min_charges: int = 1
    source_cell: Point | None = None
    furnace: Point | None = None
    allow_icon_only: bool = False
    expected_charges: int | None = None

    @property
    def key(self) -> tuple[str, ...]:
        return "reforge", self.item


@dataclass(frozen=True)
class SkipEquipAction:
    pass


InventoryEquipAction = (CraftEquipmentAction | EquipInventoryItemAction | ReforgeItemAction
                        | DisassembleAction | UseConsumableAction | SkipEquipAction)


@dataclass(frozen=True)
class EquipmentReceipt:
    """仅记录已核实的单次实物变化，实际新增与计划产物分开。"""
    stage: str | None = None
    action: InventoryEquipAction | EquipRecommendationAction | UseConsumableAction | CollectRewardsAction | None = None
    consumed: tuple[str | None, ...] = ()
    gained: tuple[str, ...] = ()
    new_box: bool = False


class EmblemResult(Enum):
    APPLIED = "已穿戴"
    REFUSED = "明确拒绝"
    UNCHANGED = "确认未变化"
    UNKNOWN = "结果未知"


@dataclass(frozen=True)
class EmblemReceipt:
    # 未填回执为 None，已派发却无法核实须显式报告 UNKNOWN。
    result: EmblemResult | None = None
    target: Slot | None = None
    item: str | None = None
    stage: str | None = None
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class SelectDialogIndicesAction:
    indices: tuple[int, ...]
    learner: str | None = None
    fixed_columns: tuple[int, ...] = ()
    verify_inventory_gain: bool = False


@dataclass(frozen=True)
class RefreshDialogAction:
    groups: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class RefreshEncounterAction:
    stage: str | None = None
    cards: tuple[DialogCard, ...] = ()
    refresh_remaining: int | None = None


@dataclass(frozen=True)
class SkipDialogAction:
    pass


@dataclass(frozen=True)
class ClickDialogPointAction:
    point: Point
    description: str
    allow_menu_change: bool | None = None


DialogAction = (SelectDialogIndicesAction | RefreshDialogAction | SkipDialogAction | ClickDialogPointAction
                | RefreshEncounterAction)


@dataclass(frozen=True)
class SelectHaloTargetAction:
    slot: Slot
    strict_identity: bool = False
    target_first: bool = False
    allow_anonymous: bool = False
    # 仅在肖像复核耗尽后，按授权顺序尝试未获光环的前台原格。空元组不授权。
    position_candidates: tuple[Slot, ...] = ()


HaloTargetAction = SelectHaloTargetAction | None


@dataclass(frozen=True)
class SelectHaloOptionAction:
    index: int
    target: Slot | None = None
    replaces: str = ""
    strict_identity: bool = False


@dataclass(frozen=True)
class RefreshHaloAction:
    index: int = 0
    reduce_difficulty: bool = False


@dataclass(frozen=True)
class SkipHaloAction:
    pass


@dataclass(frozen=True)
class ReselectHaloTargetAction:
    """退回改选时排除原格，沿用本节点已消费的刷新额度。"""
    previous: Slot | None = None


HaloOptionAction = SelectHaloOptionAction | RefreshHaloAction | SkipHaloAction | ReselectHaloTargetAction


@dataclass(frozen=True)
class OverflowMoveAction:
    source: Slot
    target: Slot


@dataclass(frozen=True)
class OverflowBuyExpAction(BuyExpAction):
    pass


@dataclass(frozen=True)
class OverflowSellAction:
    slot: Slot
    identified: bool = True
    allow_equipped: bool = False
    inherit_to: str | None = None
    as_three_star_spare: bool = False
    minimum_price: int | None = None
    anonymous: SlotEvidence | None = None


@dataclass(frozen=True)
class OverflowAbortAction:
    reason: str


OverflowAction = (OverflowMoveAction | OverflowBuyExpAction | OverflowSellAction | OverflowAbortAction
                  | CollectRewardsAction)


@dataclass(frozen=True)
class NodeResult:
    stage: str | None
    heading: str | None
    stages: frozenset[str] = frozenset()
    kind: str | None = None
    labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class BattleHealth:
    """局内战斗序号由调度层分配，确认框沿用同一序号。缺读的生命保留为 None。"""
    battle_id: int | None = None
    source_stage: str | None = None
    next_stage: str | None = None
    hp_before: int | None = None
    hp_after: int | None = None


@dataclass(frozen=True)
class BladeAuthorization:
    """只允许补穿已核实从原角色退回的装备。红框超时许可不覆盖回场或装备缺失。"""
    restore_returned: bool
    allow_unconfirmed: bool
    # None 沿用 restore_returned，空集合禁止任何补穿。
    allowed_restore_items: frozenset[str] | None = None


@dataclass(frozen=True)
class BattlePlan:
    """战前决策只提出要求。流程仍须核实人口、回场及所有未决输入。"""
    lineup: Lineup | None
    retry_deployment: bool = False
    blocked: str = ""
    warning: str = ""
    summary: str = ""
    blade: BladeAuthorization | None = None
    # 每节点仅可申请一次。返回后由策略重新评估并明确给出是否出战。
    return_to_prep_once: bool = False


@dataclass(frozen=True)
class HaloReview:
    owner: str
    expected: str | None = None


@dataclass(frozen=True)
class DecisionTrace:
    info: tuple[str, ...] = ()
    debug: tuple[str, ...] = ()
    stage: str = ""
    # 仅这些行按节点、显式事件名和内容去重，日志文本不参与状态判断。
    once: tuple[tuple[int, str, str], ...] = ()
    milestones: tuple[str, ...] = ()


class StrategyNotifications(Protocol):
    """对局通知可按需处理。需要新许可的动作默认拒绝。"""

    def mark_battle(self, stage: str | None) -> None:
        return None

    def mark_reward_node(self, stage: str | None) -> str | None:
        return None

    def record_node_result(self, result: NodeResult) -> str | None:
        return None

    def record_worn_halo(self, owner: str, title: str | None) -> None:
        return None

    def observe_merge(self, board: Board, name: str, stars: int | None) -> None:
        return None

    def record_consumable(self, action: UseConsumableAction) -> None:
        return None

    def record_loadout_sync(self, slot: Slot) -> None:
        return None

    def record_sale(self, name: str, successor: str | None, gear: tuple[str, ...]) -> None:
        return None

    def record_disassembly(self, successor: str, items: tuple[str, ...]) -> str | None:
        return None

    def record_equipped(self, name: str, item: str) -> None:
        return None

    def record_emblem_conflict(self, name: str, item: str) -> None:
        return None

    def observe_inventory(self, inventory, worn_gear) -> None:
        return None

    def record_equipment_reward(self, items: Iterable[str]) -> None:
        return None

    def record_reforge(self, item: str) -> None:
        return None

    def record_halo_selection(self, stage: str, target: Slot, title: str) -> None:
        return None

    def record_halo_replacement(self, stage: str, owner: Slot, before: str | None, title: str) -> None:
        return None

    def record_halo_refresh(self, state: HaloSnapshot, action: RefreshHaloAction) -> None:
        return None

    def record_battle_health(self, health: BattleHealth) -> None:
        return None

    def record_shop_purchase(self, receipt: ShopPurchaseReceipt) -> None:
        return None

    def record_refresh(self, receipt: RefreshReceipt) -> None:
        return None

    def record_deployment(self, stage: str, move: Move, withdrawn: Slot | None, *, rejected: bool) -> None:
        return None

    def record_experience(self, receipt: ExperienceReceipt) -> None:
        return None

    def record_supply_board(self, state: DialogSnapshot, card: DialogCard, board: Board) -> None:
        return None

    def record_dialog(self, receipt: DialogReceipt) -> None:
        return None

    def record_investment(self, state: DialogSnapshot, group: tuple[int, ...]) -> None:
        return None

    def decide_recommendation(self, state: RecommendedEquipmentSnapshot) -> EquipRecommendationAction | None:
        return None

    def record_recommendation(self, receipt: RecommendationReceipt) -> None:
        return None

    def record_equipment_progress(self, receipt: EquipmentReceipt) -> None:
        return None

    def record_emblem_receipt(self, receipt: EmblemReceipt) -> None:
        return None

    def authorize_experience_retry(self, board: Board, action: BuyExpAction) -> bool:
        return False


class AutonomousStrategy(StrategyNotifications, Protocol):
    # 返回 False 时交给完整快照排序，只有显式返回 CollectRewardsAction 才执行相应操作。
    def prioritize_minerals(self, board: Board) -> bool: ...
    def open_box_for_space(self, board: Board) -> bool: ...
    strategy_id: str
    display_name: str
    cores: tuple[str, ...]
    allow_dual_output: bool
    reforgeable_items: frozenset[str]

    def decide_blade_restore(
        self, slot: Slot, item: str, remaining: tuple[str, ...], before: tuple[tuple[Point, str | None], ...],
        after: tuple[tuple[Point, str | None], ...],
    ) -> EquipInventoryItemAction | None: ...

    def decide_battle(self, board: Board, failed_moves: frozenset[tuple[Point, Point]], *,
                      can_retry: bool, returned_to_prep: bool = False) -> BattlePlan: ...
    def halo_review(self, stage: str) -> HaloReview | None: ...
    def allow_halo_skip(self, stage: str) -> bool: ...
    def allow_halo_replacement(self, stage: str, target: Slot, previous: str | None = None) -> bool: ...
    def is_inherited_equipment(self, name: str, item: str) -> bool: ...
    def equipment_restrictions(self) -> dict[str, str]: ...
    def battle_roster(self, board: Board, worn_gear: dict[Point, tuple[str, ...]]) -> tuple[str, ...]: ...

    @property
    def acquired_basic_counts(self) -> tuple[tuple[str, int], ...]: ...

    def reset_match(self) -> None: ...
    def should_read_equipment(self, slot: Slot, inventory: tuple[str, ...]) -> bool: ...
    def consume_decision_trace(self) -> DecisionTrace | None: ...
    def decide_prep(self, state: PrepSnapshot) -> PrepAction: ...
    def decide_shop(self, state: ShopSnapshot) -> ShopAction: ...
    def decide_inventory_equip(self, state: InventoryEquipSnapshot) -> InventoryEquipAction: ...
    def decide_dialog(self, state: DialogSnapshot) -> DialogAction: ...
    def decide_halo_target(self, state: HaloTargetSnapshot) -> HaloTargetAction: ...
    def decide_halo_option(self, state: HaloSnapshot) -> HaloOptionAction: ...
    def decide_overflow(self, state: OverflowSnapshot) -> OverflowAction: ...


INTEREST_STEP = 10
# 入画奇航补给的基础费阶。商店报价从当前画面读取。
S2_SUPPLY_COSTS = {name: fee for fee, group in enumerate((
    "桂乃芬 真珠 三月七·巡猎 火花 灵砂 那刻夏 瓦尔特 波提欧 托帕&账账 刻律德菈 景元 忘归人 长夜月 黑天鹅",
    "知更鸟·晴歌 白露 绯英 万敌 知更鸟 星期日 云璃 娜塔莎 大黑塔 花火 流萤 海瑟音",
    "银狼LV.999 开拓者·欢愉 爻光 大丽花 乱破 镜流 椒丘 飞霄 赛飞儿 罗刹 遐蝶 符玄",
    "星神★阿哈 寒鸦 砂金·戏浪 希露瓦 姬子·启行 千冶·刃 昔涟 藿藿 风堇 砂金 黄泉 刃 缇宝",
    "雪衣 帕姆王 克拉拉 不死途 丹恒·饮月 阿格莱雅 丹恒·腾荒 卡芙卡 白厄 翡翠",
), 1) for name in group.split()}

# 图鉴与商店保留原费阶。棋盘上同名的星神阿哈可能是不同费阶，必须读当前卡片。
S2_DISPLAY_COSTS = {
    **S2_SUPPLY_COSTS,
    "三月七": S2_SUPPLY_COSTS["三月七·巡猎"],
    "开拓者": S2_SUPPLY_COSTS["开拓者·欢愉"],
    "无名氏": S2_SUPPLY_COSTS["开拓者·欢愉"],
    "星神☆阿哈": S2_SUPPLY_COSTS["星神★阿哈"],
}


VARIABLE_COST_EMPLOYEES = frozenset(("星神★阿哈", "星神☆阿哈"))


def s2_board_cost(name: str) -> int | None:
    name = S2_EMPLOYEE_ALIASES.get(name, name)
    return None if name in VARIABLE_COST_EMPLOYEES else S2_DISPLAY_COSTS.get(name)


COSTS = {CORE: 1, "刻律德菈": 1, "火花": 1, "瓦尔特": 1, "灵砂": 1,
         "花火": 2, "星期日": 2, "白露": 2, "知更鸟": 2, "飞霄": 3,
         "寒鸦": 4, "流萤": 2, "希露瓦": 4}
COMBO_SUPPORT = ("刻律德菈", "白露", "寒鸦", "星期日")
COMBO_MEMBERS = frozenset((*COMBO_SUPPORT, "镜流", "阿格莱雅", CORE))
FRONT_SUPPORT = ("星期日", "花火", "知更鸟")
EQUIPMENT_SPREAD_HP = 80


def progress(board: Board) -> tuple[int, int]:
    plane, _, node = (board.stage or "").partition("-")
    return (int(plane), int(node)) if plane.isdecimal() and node.isdecimal() else (0, 0)


def _progress(board: Board) -> tuple[int, int, bool]:
    plane, node = progress(board)
    return plane, node, bool(plane and node and board.stage == board.final_node)


def employee_name(name: str) -> str:
    return S2_EMPLOYEE_ALIASES.get(name, name)


def interest_tier(gold: int, cap: int = INTEREST_CAP) -> int:
    return min(gold // INTEREST_STEP * INTEREST_STEP, cap)


def _owned(board: Board, name: str) -> tuple[Slot, ...]:
    target = employee_name(name)
    return tuple(slot for slot in board.slots if slot.occupied and not slot.blocked
                 and slot.unit and employee_name(slot.unit.name) == target)


def _merge_ready(copies: tuple[Slot, ...]) -> bool:
    # 游戏在收到第三张一星牌时自动合成，也会连锁合成已有的二星牌。
    return sum(slot.unit.stars == 1 for slot in copies) >= 2


def _copies_short(board: Board, name: str, stars: int) -> int:
    """离目标星级还差几张一星卡：二星要三张，三星要九张。"""
    owned = sum(3 ** ((slot.unit.stars or 1) - 1) for slot in _owned(board, name))
    return max(0, 3 ** (stars - 1) - owned)
