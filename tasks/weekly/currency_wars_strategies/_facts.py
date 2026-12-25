"""L2 只读游戏事实及独立三星证据。取新帧和改变游戏状态由调用方负责。"""

from collections import Counter
from dataclasses import dataclass, replace
import re

from tasks.weekly.currency_wars_driver import (
    Board, Equipment, HaloOptionCard, NodeResult, Offer, Point, S2_SUPPLY_COSTS, Slot, SlotEvidence, recipe_result,
    _owned as owned, employee_name as employee_name, progress as progress,
    experience_purchases as experience_purchases,
)
from tasks.weekly.currency_wars_s2_card_catalog import resolve_halo


class VisualCards:
    """本局卡位肖像。只把匹配结果和局内编号交给策略，不用格位描述冒充姓名。"""

    def __init__(self):
        self._marks = {}
        self._sequence = 0

    @staticmethod
    def landed(frame, source, target, mark):
        if frame.slot_portrait_matches(target.point, mark):
            return True
        if source.zone == "bench" and target.zone != "bench":
            return frame.match_deployed_portrait(mark[2:50], (target,)) == target
        if source.zone != "bench" and target.zone == "bench":
            # 备战席头像比场上略小，按不同倍率对照原场上卡面。
            return frame.bench_portrait_matches(target.point, mark)
        return False

    def transfer(self, frame, source, target, *, identity=None):
        evidence = (identity or source).evidence
        if evidence and evidence.portrait_matches:
            self._marks[target.point] = evidence.portrait_id, frame.slot_mark(target.point).copy()
            self._marks.pop(source.point, None)

    def observe(self, frame, board, *, bench_only):
        if not hasattr(frame, "slot_mark"):
            return board
        slots = []
        deployed = tuple(s for s in board.field if s.unit and not s.blocked and not s.fixed_partner)
        # _board_layout 已核对人数。固定伙伴占格，双人口光环另占一个名额，均不参与同副本比对。
        complete = not bench_only and all(s.unit or s.blocked or s.fixed_partner for s in board.field)
        for slot in board.slots:
            if not slot.unit or slot.blocked or slot.fixed_partner:
                self._marks.pop(slot.point, None)
                slots.append(slot)
                continue
            point, unit = slot.point, slot.unit
            mark = frame.slot_mark(point)
            visible = bool(mark.size and mark.std(axis=(0, 1)).max() >= 12
                           and frame.slot_portrait_matches(point, mark))
            previous = self._marks.get(point)
            if not visible or not previous or not frame.slot_portrait_matches(point, previous[1]):
                self._sequence += 1
                self._marks[point] = self._sequence, mark.copy()
            token = self._marks[point][0]
            checked = visible and slot.zone == "bench" and complete
            copy = frame.deployed_copy(slot, deployed) if checked and deployed else None
            evidence = SlotEvidence(board.stage, slot.zone, slot.index, point, slot.occupied, unit.cost,
                                    unit.stars, token, visible, checked, copy.point if copy else None)
            slots.append(replace(slot, evidence=evidence))
        return replace(board, slots=tuple(slots))

    def matches(self, frame, board, slot, *, copies=False):
        evidence = slot.evidence
        previous = self._marks.get(slot.point)
        if (not evidence or not evidence.matches(board.stage, slot) or not previous
                or previous[0] != evidence.portrait_id or slot not in board.slots
                or frame.stage != board.stage or frame.capacity != (board.used, board.capacity)
                or not frame.slot_occupied(slot.point) or frame.fixed_partner(slot.point)
                or slot.point in frame.locked_bench_slots | frame.black_hole_slots
                or not frame.slot_portrait_matches(slot.point, previous[1])
                or frame.card_cost(slot) != evidence.cost
                or frame.card_stars(slot, separate_glow=True) != evidence.stars
                or frame.card_equipment(slot) != slot.unit.equipment):
            return False
        if not copies:
            return True
        if not evidence.copies_checked or any(not frame.slot_occupied(s.point) for s in board.field):
            return False
        deployed = tuple(s for s in board.field if s.unit and not s.blocked and not s.fixed_partner)
        copy = frame.deployed_copy(slot, deployed) if deployed else None
        return (copy.point if copy else None) == evidence.deployed_copy


def recommendation_matches(item: Equipment, inventory) -> bool:
    """只授权确定的推荐格。合成须核对两份实物，不能把同一格算两次。"""
    if not item.cell or not item.name or item.needs_recipe_review:
        return False
    if not item.ingredients:
        return True
    stock = Counter(name for _, name in inventory if name)
    return (len(dict(inventory)) == len(inventory) and recipe_result(item.ingredients) == item.name
            and Counter(item.ingredients) <= stock)


def recipe_matches(ingredients: tuple[str, str], observed: tuple[str | None, ...]) -> bool:
    """预览必须恰好读出两件材料，同名时也不能只验一件。"""
    return len(ingredients) == len(observed) == 2 and all(observed) and Counter(observed) == Counter(ingredients)


def recipe_cells_match(ingredients, points, layout) -> bool:
    """两件实物必须在两个独立格。重复位置的背包读数不能按最后一条覆盖。"""
    cells = dict(layout)
    return (len(points) == 2 and None not in points and points[0] != points[1]
            and len(cells) == len(layout)
            and recipe_matches(ingredients, tuple(cells.get(p) for p in points)))


def identified(slots: tuple[Slot, ...]) -> tuple[Slot, ...]:
    return tuple(s for s in slots if s.occupied and not s.blocked and s.unit is not None)


def field_names(slots: tuple[Slot, ...]) -> set[str]:
    return {employee_name(s.unit.name) for s in identified(slots)}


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


def after_moves(board: Board, moves: tuple[tuple[Slot, Slot], ...]) -> Board:
    """按顺序推算，后一步可能移动前一步刚暂存的角色。"""
    for source, target in moves:
        cells = {s.point: s for s in board.slots}
        board = after_move(board, cells[source.point], cells[target.point])
    return board


def known_worn(slot: Slot, gear: dict[Point, tuple[str, ...]]) -> tuple[str, ...] | None:
    if not slot.unit or slot.unit.equipment is None:
        return None
    worn = gear.get(slot.point, ())
    return worn if all(worn) and len(worn) == slot.unit.equipment else None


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
        capacity = re.search(HALO_CAPACITY, text)
        amount = None
        if capacity:
            number = capacity[1].replace("两", "二")
            amount = int(number) - 1 if number.isdecimal() else "一二三四五六七八九".index(number)
        elif entry and entry.name == "高傲巨人":
            amount = 1
        elif text and "占用" not in text:
            amount = 0
        increase = re.search(r"敌人难度\s*[+＋]\s*([1-9]\d?)", text)
        difficulty = int(increase[1]) if increase else (0 if text and "敌人难度" not in text else None)
        unknown = frozenset(name for name, missing in (("标题", not title), ("效果", not text),
                            ("难度", difficulty is None), ("额外人口", amount is None)) if missing)
        options.append(HaloOptionCard(i, entry.name if entry else title, text, bool(amount), points[i],
                                      difficulty, amount, unknown))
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
