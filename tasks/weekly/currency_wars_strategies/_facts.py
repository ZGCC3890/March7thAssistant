"""L2 只读游戏事实、单批补给及独立三星证据。取新帧和改变游戏状态由调用方负责。"""

from collections import Counter
from dataclasses import dataclass, field, replace
import re

from tasks.weekly.currency_wars_driver import (
    Board, DialogCard, HaloOptionCard, NodeResult, Offer, Point, S2_EMPLOYEE_ALIASES, S2_SUPPLY_COSTS, Slot,
    experience_purchases as experience_purchases,
)
from tasks.weekly.currency_wars_s2_card_catalog import resolve_halo


def observed_shop_level(level: int | None, stage: str, capacity: int, exp: tuple[int, int] | None,
                        previous: Board | None) -> int | None:
    """只在本节点同容量、经验连续时补全本次缺读，不改写原始盘。"""
    if (level is None and stage and previous is not None and previous.stage == stage
            and previous.capacity == capacity and exp is not None and previous.exp is not None
            and exp[1] == previous.exp[1] and exp[0] >= previous.exp[0]):
        return previous.level
    return level


def recipe_matches(ingredients: tuple[str, str], observed: tuple[str | None, ...]) -> bool:
    """预览必须恰好读出两件材料，同名时也不能只验一件。"""
    return len(ingredients) == len(observed) == 2 and all(observed) and Counter(observed) == Counter(ingredients)


def employee_name(name: str) -> str:
    return S2_EMPLOYEE_ALIASES.get(name, name)


def progress(board: Board) -> tuple[int, int]:
    plane, _, node = (board.stage or "").partition("-")
    return (int(plane), int(node)) if plane.isdecimal() and node.isdecimal() else (0, 0)


def identified(slots: tuple[Slot, ...]) -> tuple[Slot, ...]:
    return tuple(s for s in slots if s.occupied and not s.blocked and s.unit is not None)


def field_names(slots: tuple[Slot, ...]) -> set[str]:
    return {employee_name(s.unit.name) for s in identified(slots)}


def owned(board: Board, name: str) -> tuple[Slot, ...]:
    return tuple(s for s in identified(board.slots) if employee_name(s.unit.name) == name)


def owned_by_name(board: Board) -> dict[str, list[Slot]]:
    owned = {}
    for slot in identified(board.slots):
        owned.setdefault(employee_name(slot.unit.name), []).append(slot)
    return owned


def empty_slot(slot: Slot) -> Slot:
    return replace(slot, occupied=False, unit=None)


def after_move(board: Board, source: Slot, target: Slot) -> Board:
    moved = replace(target, occupied=True, unit=source.unit)
    return replace(board, used=board.used + int(source.zone == "bench") - int(target.zone == "bench"),
                   slots=tuple(empty_slot(s) if s.point == source.point else moved if s.point == target.point else s
                               for s in board.slots))


def known_worn(slot: Slot, gear: dict[Point, tuple[str, ...]]) -> tuple[str, ...] | None:
    if slot.unit.equipment == 0:
        return ()
    worn = gear.get(slot.point)
    return worn if worn is not None and all(worn) and len(worn) == slot.unit.equipment else None


HALO_CAPACITY = r"占用([2-9二两三四五六七八九])(?:个)?(?:团队规模|人口|上阵位置)"


def halo_capacity_available(card: HaloOptionCard, board: Board | None, text: str) -> bool:
    match = re.search(HALO_CAPACITY, text)
    if not card.uses_extra_capacity and match is None:
        return True
    total = 2
    if match:
        number = match[1].replace("两", "二")
        total = int(number) if number.isdecimal() else "一二三四五六七八九".index(number) + 1
    return board is not None and board.capacity - board.used >= total - 1


def halo_owner(frame, board, request):
    owners = (s for s in identified(board.field) if employee_name(s.unit.name) == request.owner)
    if request.expected:
        owner = next(owners, None)
        return owner if owner and (owner.unit.has_halo or frame.assigned_halo(owner.point)) else None
    return next((s for s in owners if s.unit.has_halo or frame.assigned_halo(s.point)), None)


def halo_options(frame, points, *, include_effects=False):
    options = []
    effects = frame.halo_effect_texts() if include_effects else None
    for i in (0, 1):
        title = frame.halo_title(i) or ""
        entry = resolve_halo(title)
        text = "".join(effects[i]) if effects is not None else ""
        extra = bool(entry and entry.name == "高傲巨人" or text and re.search(HALO_CAPACITY, text))
        options.append(HaloOptionCard(i, entry.name if entry else title, text, extra, points[i]))
    return tuple(options)


def node_result(stage: str | None, heading: str | None, labels=()) -> NodeResult:
    """结算副标题可能连写节点与类型。保留所有节点号，供策略排除矛盾信息。"""
    text = tuple(label.text for label in labels)
    stages = {n for value in text for n in re.findall(r"(?<!\d)[1-3]-[1-9]\d?(?!\d)", value)}
    if stage:
        stages.add(stage)
    kind = next((k for k in ("奖励", "补给", "首领", "遭遇", "战斗") if any(k in t for t in text)), None)
    raw = tuple(label.raw_text or label.text for label in labels)
    return NodeResult(stage, heading, frozenset(stages), kind, raw)


@dataclass
class SupplyBatch:
    """只在同一批补给中补全被选中标记挡住的已读装备。"""

    items: dict[int, str] = field(default_factory=dict)
    selected: set[int] = field(default_factory=set)

    def prepare(self, cards, attempted):
        if not attempted and not self.selected and not any(c.selected for c in cards):
            self.items.clear()

    def restore(self, cards: tuple[DialogCard, ...]) -> tuple[DialogCard, ...]:
        return tuple(replace(c, supply_item=self.items[c.index])
                     if not c.supply_item and c.index in self.items else c for c in cards)

    def remember(self, cards):
        self.items.update((c.index, c.supply_item) for c in cards if c.supply_item)

    def rewards(self):
        return tuple(item for x in self.selected for item in self.items.get(x, "").split("、"))


def copy_count(values):
    if all(star in (1, 2, 3) for star in values):
        return sum(3 ** (star - 1) for star in values)
    return None


@dataclass(frozen=True)
class StarCheck:
    stage: str
    prior_count: int | None
    layout: tuple[tuple[Point, int | None], ...]
    offered: bool
    required: bool
    paused: bool


@dataclass
class StarReview:
    """跨帧证据按角色和对局隔离。同一持牌结构只额外取证三轮。"""

    name: str
    limit: int = 3
    confirmed: bool = False
    conflict: bool = False
    offer_stage: str | None = None
    key: tuple | None = None
    rounds: int = 0
    low_streak: int = 0

    def reset_attempts(self, key=None):
        self.key = key
        self.rounds = self.low_streak = 0

    def matches(self, offer: Offer) -> bool:
        return (employee_name(offer.name) == self.name and offer.stars in (1, 2)
                and offer.cost == S2_SUPPLY_COSTS[self.name] * (3 if offer.stars == 2 else 1))

    def observe_offers(self, board, offers):
        if any(self.matches(o) for o in offers):
            self.offer_stage = board.stage
            if self.confirmed or any(s.unit.stars == 3 for s in owned(board, self.name)):
                self.confirmed = False
                self.conflict = True
                return True
        return False

    def purchased(self, stage, remaining):
        self.offer_stage = stage if any(self.matches(o) for o in remaining) else None
        self.conflict = False
        self.reset_attempts()

    def begin(self, board: Board, prior_count: int | None) -> StarCheck:
        initial = owned(board, self.name)
        has_three = any(s.unit.stars == 3 for s in initial)
        offered = self.offer_stage == board.stage
        required = bool(initial and (self.conflict or has_three != self.confirmed or offered and has_three))
        layout = tuple((s.point, s.unit.stars) for s in initial)
        key = (board.stage, prior_count, layout, offered)
        if key != self.key:
            self.reset_attempts(key)
        paused = required and self.rounds >= self.limit
        if required and not paused:
            self.rounds += 1
        return StarCheck(*key, required, paused)

    def resolve(self, check: StarCheck, board: Board, history, *, blade_board=None, held=None, returned=False):
        """返回需要屏蔽星级的卡位，None 表示无需独立复核。两次低星恢复必须来自两次读盘。"""
        cores = owned(board, self.name)
        three = {s.point for s in cores if s.unit.stars == 3}
        if not check.required and not (three and not self.confirmed):
            return None
        stars = tuple(s.unit.stars for s in cores)
        layout, prior_count = check.layout, check.prior_count
        stable_low = (not check.paused and not check.offered and self.conflict and prior_count is not None
                      and all(n in (1, 2) for n in stars) and copy_count(stars) == prior_count
                      and tuple((s.point, s.unit.stars) for s in cores) == layout and history == dict(layout))
        self.low_streak = self.low_streak + 1 if stable_low else 0
        # 暂存往返特效可遮住首帧。只接受原三星在计划落点恢复，其他副本与总数必须完全相符。
        restored_three = False
        if (blade_board and blade_board.stage == board.stage and held and self.confirmed and not self.conflict
                and check.required and not check.paused and not check.offered and prior_count is not None
                and held[0].unit.name == self.name and held[0].unit.stars == 3):
            point = held[0].point if returned else held[1].point
            copies = {s.point: s.unit.stars for s in owned(blade_board, self.name) if s.point != held[0].point}
            restored_three = (three == {point} and copy_count(stars) == prior_count
                              and dict(layout) == {**copies, point: None}
                              and {s.point: s.unit.stars for s in cores} == {**copies, point: 3})
        if restored_three or (not check.paused and not check.offered and any(
                star == 3 and point in three for point, star in layout)):
            self.confirmed, self.conflict = True, False
        elif self.low_streak >= 2 or (
                not check.paused and check.offered and cores and all(s.unit.stars in (1, 2) for s in cores)):
            self.confirmed, self.conflict = False, False
        else:
            self.confirmed, self.conflict = False, True
            # 保留已核实的低星副本，满席时仍能买入合星。
            low = {point for point, star in layout if star in (1, 2)} if (
                not check.paused and any(star == 3 for _, star in layout)) else set()
            return frozenset(s.point for s in cores if not (s.point in low and s.unit.stars in (1, 2)))
        return frozenset()
