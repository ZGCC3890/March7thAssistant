from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from logging import DEBUG
import re
import time
from time import perf_counter
from typing import Callable, NamedTuple

import cv2
import numpy as np

from tasks.weekly import currency_wars_io as io
from module.automation.automation import screenshot_retry_timeout
from module.automation.background_input import input_wait_limit
from module.config import cfg
from module.config.platform import get_ui_profile
from module.logger import log
from module.screen import screen
from module.notification.notification import NotificationLevel
from tasks.base.base import Base
from tasks.base.task_steps import FATAL_GAME_ERRORS
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_catalog as registry
from tasks.weekly.currency_wars_strategies import _formation as formation
from tasks.weekly.currency_wars_strategies import _default_policy as visual_policy
from tasks.weekly.currency_wars_strategies import _guide_policy as guide
from tasks.weekly.currency_wars_strategies import _selection as dialog_cards
from tasks.weekly.currency_wars_strategies._facts import (
    StarReview, copy_count, employee_name, field_names, recommendation_matches,
)
from tasks.weekly.currency_wars_strategies._run_log import RunLog, ShopReceipt, measured
from tasks.weekly.currency_wars_strategies import _shop as shop_rules
from tasks.weekly.currency_wars_catalog import catalog, load_strategy
from tasks.weekly.currency_wars_affixes import selected_affixes
from tasks.weekly.currency_wars_s2_card_catalog import (
    normalize_catalog_name, resolve_environment, resolve_halo, resolve_investment,
)
from tasks.weekly.currency_wars_strategies._equipment import EquipmentOption, equipment_order
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_io import (
    CLICK_HOLD, CurrencyWarsActionUnready, CurrencyWarsBudgetExceeded as CurrencyWarsBudgetExceeded, CurrencyWarsError,
    CurrencyWarsReadTimeout, CurrencyWarsRecoverable, CurrencyWarsTerminalError,
)
from tasks.weekly.currency_wars_ui import Page
from tasks.weekly.weekly_reward import claim_weekly_reward
from utils.date import Date
from utils.game_options import game_option_enabled
from utils.pause import RunStopRequested, pause_ctl as pause_ctl
from utils.screenshot_util import save_error_screenshot


RED_EXCLAMATION_MARK = "./assets/images/share/base/RedExclamationMark.png"
HOME_REWARD_CROP = (28.0 / 1920, 880.0 / 1080, 435.0 / 1920, 175.0 / 1080)
HOME_SCORE_CROP = (180.0 / 1920, 975.0 / 1080, 250.0 / 1920, 46.0 / 1080)


class CurrencyWarsUnavailable(CurrencyWarsTerminalError):
    """游戏画面或连接持续不可用。"""

    reason = "currencywars_unavailable"


class CurrencyWarsPageBlocked(CurrencyWarsUnavailable):
    """局内页面的专用恢复已用完，可以尝试一次 ESC。"""

    def __init__(self, frame, message):
        super().__init__(message)
        self.frame = frame


class SlotReadUnready(CurrencyWarsActionUnready):
    """读盘异常已定位到单格，恢复时无需丢弃无关角色。"""

    def __init__(self, slot, message, *, gear_only=False):
        super().__init__(message)
        self.slot = slot
        self.gear_only = gear_only


class CurrencyWarsEquipmentReplan(CurrencyWarsActionUnready):
    """装备回执期间棋盘已变化，先重新读取阵容。"""


class _SelectionChanged(CurrencyWarsError):
    """首次派发前候选已变，交回当前弹窗重新决策。"""


class _InvestmentEnvironmentReplan(CurrencyWarsError):
    def __init__(self, frame, reading):
        super().__init__("投资环境点击前的卡名或剩余刷新次数需要重新核对")
        self.frame = frame
        self.reading = reading


class CurrencyWarsDuplicateUnit(CurrencyWarsRecoverable):
    """游戏已明确拒绝同名角色上阵。"""


class CurrencyWarsMoveUnconfirmed(CurrencyWarsRecoverable):
    """只允许重读落点，不代表允许再次拖动。"""


class CurrencyWarsReceiptInterrupted(CurrencyWarsRecoverable):
    """已派发后丢失观察，不能按全程无变化补点。"""


class CurrencyWarsReceiptTimeout(CurrencyWarsRecoverable):
    """发送过操作，但没有在时限内看到回执。"""


class CurrencyWarsBenchBlocked(CurrencyWarsRecoverable):
    """晶矿需要空备战位，已无法在保留可用阵容的前提下腾位。"""


class CurrencyWarsRestartRequested(CurrencyWarsError):
    """已确认可尝试退出，交回整局流程结算和重开。"""

    def __init__(self, frame, reason, *, owns_exit_prompt=False):
        super().__init__(reason)
        self.frame = frame
        self.owns_exit_prompt = owns_exit_prompt


class CurrencyWarsLayoutStalled(CurrencyWarsRestartRequested):
    """备战界面可信，但同一节点的布局在多轮观察中始终无法核对。"""

    def __init__(self, frame, board_key):
        super().__init__(frame, "棋盘卡位与部署人数持续冲突")
        self.board_key = board_key


class CurrencyWarsOpeningBlocked(CurrencyWarsRestartRequested):
    """开局已确认缺少可用前台。"""


class DangerousOpening(CurrencyWarsRestartRequested):
    """已在新局预览中确认命中危险词条，首次稳定备战时执行重开。"""


POINTER_REST = (12, 12)
TASK_SECONDS = 4 * 60 * 60
MAX_WEEKLY_MATCHES = 3
MAX_ENTRY_ESCAPES = 3
MAX_ENTRY_ATTEMPTS = 4
MAX_SETTLEMENT_PAGES = 6
MAX_CAPTURE_ATTEMPTS = 5
CAPTURE_SECONDS = 3
MATCH_UNIDENTIFIED_SECONDS = 60
STALLED_LAYOUT_SECONDS = 18
BATTLE_SECONDS = 10 * 60
MAX_AUTO_ATTEMPTS = 2
AUTO_RETRY_SECONDS = 12
MAX_PREPARATION_FALLBACKS = 3
MAX_PAGE_FAILURES = 6
MAX_MATCH_RESTARTS = 2  # 仅限制异常重开，危险词条重开不占用次数。
MAX_AUTONOMOUS_STEPS = 128
# 开局词缀、投资环境、投资策略、补给和主角光环共用首读复核上限。刷新到账后重新计时。
MAX_DIALOG_REREADS = 5
DIALOG_REVIEW_SECONDS = 60
# 下一步先出现，词缀约两秒内从左向右陆续入场。
INTRO_AFFIX_SETTLE_SECONDS = 2
INTRO_AFFIX_INTERVAL = 0.5
DEFAULT_OPENING_RECRUITMENT = "开局招募"
MAX_HALO_IDENTITY_RETRIES = 2
HALO_FOLLOWUP_SECONDS = 3
# 姓名缓存的肖像复核：卡面抬起、亮度或转场遮挡只影响缩略图时，归一化匹配仍能认出同一张卡。
IDENTITY_PORTRAIT_SCORE = 0.80
IDENTITY_SETTLE_SECONDS = 1.2
IDENTITY_STABLE_DIFF = 3
# 每次购买经验加 4 点。少到账的按键没有扣费时，再等这么久确认不是迟到的回执。
EXPERIENCE_PER_PURCHASE = 4
EXPERIENCE_LATE_SECONDS = 1.5
# 配装记录按物品栏图像逐件比对：同一件物品的图标对位后高度相似。
INVENTORY_ICON_SCORE = 0.90
# 拖动后、每个节点开始备战前把指针移到角落，避免停在卡片上使卡面抬起。
# 指针移开后，被抬起的卡片落回原位所需的时间。
POINTER_SETTLE_SECONDS = 0.3
ACTION_POLL = 0.22
AUTONOMOUS_DEPLOY_SECONDS = 8
AUTONOMOUS_DETAIL_SECONDS = 12
# 合成弹层需重新截图复核，整屏 OCR 偶尔超过普通的 6 秒控件时限。
AUTONOMOUS_CRAFT_SECONDS = 24
BOX_HOLD = 0.20
# 慢 OCR 下也要为卡位稳定、输入和回执各留出观察时间。整次共舞共用一个上限。
DANCE_CARD_SECONDS = 10
DANCE_CARD_ATTEMPTS = 3
DANCE_CONFIRM_SECONDS = 12
DANCE_SECONDS = 36
# 晶矿刚扫出的武装箱有落位动画。等连续两帧的开启按钮和箱面一致，再作为开启基准。
BOX_SETTLE_SECONDS = 4
# 本节点刚拖入一格的卡可能还在落位动画中。再拖动它之前，等卡面连续两帧一致再取作拖动基准。
LANDING_SETTLE_SECONDS = 3
# 奇遇「菇菇兔」在第三位面首领节点前的奖励节点触发一次：每 4 秒强制刷新商店、共 7 次，约 28 秒刷完。
SHOP_FORCED_REFRESH_SECONDS = 36
SHOP_CATALOG_RETRIES = 2
RANK_CLICK_BATCH = 80
LOWEST_RANK_CLICK_BATCH = 6
RANK_CLICK_HOLD = 0.03
PROMOTION_CAP_ENEMY_RANK = 28  # 入画奇航超频博弈 A4 冰钛 6
PREP_OVERLAYS = frozenset((Page.SHOP, Page.TIMED_SHOP, Page.RAIL_SHOP, Page.BLACK_MARKET, Page.REVEAL, Page.CHOICE,
                           Page.DANCE, Page.RANGER, Page.SVAROG_MODIFICATION, Page.DRAGON_CLEANSE, Page.DRAGON_BOND,
                           Page.GARDEN, Page.PREP_COLLAPSED, Page.HACK, Page.TREASURY,
                           Page.BENCH_FULL, Page.HALO_TIP, Page.HALO_INFO, Page.HALO_MENTOR, Page.EMPTY_FRONT))
PLAY_PAGES = PREP_OVERLAYS | {Page.BOARD, Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT,
                             Page.HALO, Page.HALO_DETAIL, Page.HALO_REPLACE, Page.TEA}
ACTIVE_PAGES = PLAY_PAGES | {Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT, Page.INVENTORY_CRAFT, Page.CONFIRM_FIGHT}
BATTLE_RESULT_PAGES = {Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT}
ESC_RECOVERY_PAGES = (ACTIVE_PAGES - BATTLE_RESULT_PAGES
                      - {Page.BLACK_MARKET, Page.HALO_REPLACE, Page.HALO_MENTOR, Page.DANCE, Page.DRAGON_CLEANSE, Page.DRAGON_BOND,
                         Page.TREASURY}
                      | {Page.UNKNOWN, Page.CONFLICT})
HALO_EXIT_PAGES = (ACTIVE_PAGES | {Page.HOME, Page.WEEKLY}) - {Page.HALO}
REWARD_PAGES = {Page.HOME, Page.WEEKLY, Page.REWARD_RECEIPT, Page.REWARD_LIMIT}
BOARD_PAGES = {Page.BOARD, Page.BENCH_FULL}
MOVE_INTERRUPTS = (ACTIVE_PAGES - {Page.BOARD}) | {Page.END_MATCH_CONFIRM, Page.DISCONNECTED}
AUTONOMOUS_DIALOGS = {
    Page.CHOICE, Page.TREASURY, Page.DANCE, Page.RANGER, Page.SVAROG_MODIFICATION,
    Page.DRAGON_BOND, Page.DRAGON_CLEANSE, Page.GARDEN, Page.HACK,
}
AUTONOMOUS_RECEIPT_PAGES = AUTONOMOUS_DIALOGS | {Page.TEA, Page.HALO_MENTOR, Page.HALO}
BOSS_STAGES = cw.BOSS_STAGES
RESULT_ACTIONS = ("下一页", "下一步", "前往结算", "返回货币战争")
REWARD_CHOICES = (*ui.ITEM_CHOICES, *ui.RECRUIT_CHOICES)


def investment_text(text):
    return ui.normalized(text).replace(",", "，").replace(":", "：").replace("!", "！")


def task_limit_seconds(minutes) -> int | None:
    """把货币战争总时限的分钟数换算成秒；0 或负数表示不限制，缺省/非法值沿用 TASK_SECONDS。"""
    if minutes is None:
        return TASK_SECONDS
    try:
        value = int(minutes)
    except (TypeError, ValueError, OverflowError):
        return TASK_SECONDS
    return value * 60 if value > 0 else None


@dataclass(frozen=True)
class ReserveSaleAttempt:
    unit: str
    gold: int | None
    capacity: tuple[int, int] | None
    portrait: np.ndarray
    count: int
    inheritance: tuple[str | None, tuple[str, ...]] | None = None
    expected_balance: int | None = None
    forced: bool = False
    copies_after_sale: int | None = None
    sold_copies: int | None = None
    operation: str = ""

    def unchanged(self, frame, slot):
        return (self.count == 1 and slot.unit.name == self.unit
                and self.gold is not None and frame.gold == self.gold
                and self.capacity is not None and frame.capacity == self.capacity
                and frame.slot_occupied(slot.point)
                and cv2.absdiff(frame.slot_mark(slot.point), self.portrait).mean() <= 16)

    def confirms_forced_sale(self, frame, stage, point):
        return (self.forced and frame.page in BOARD_PAGES and frame.stage == stage and not frame.shop_open
                and (self.expected_balance is None or frame.gold == self.expected_balance)
                and (not frame.slot_occupied(point)
                     or cv2.absdiff(frame.slot_mark(point), self.portrait).mean() > 27))


class SlotIdentity(NamedTuple):
    """卡位上已读过详情的角色。姓名读不出时为 None，持牌冲突时可定向复核。"""
    portrait: np.ndarray
    name: str | None
    output: bool
    mark: np.ndarray | None = None
    stars: int | None = None


class EquipmentCheck(NamedTuple):
    """角色在当时的物品栏下没有可执行的穿戴或合成。物品（含向左扩出的列）按图像记录，不依赖装备名识别。"""
    worn: int | None
    icons: tuple[np.ndarray, ...]


ShopCatalog = cw.ShopCatalog


@dataclass(frozen=True)
class PurchasedCard:
    """刚从商店买下、还没在棋盘上认过的卡。它落在买前空着的备战格里。"""
    stage: str
    name: str
    empty_bench: frozenset[int]


@dataclass(frozen=True)
class EnemyAffixes:
    """opening 仅记本帧匹配的名称。active 为已核实的生效清单，无法核实时为 None。"""
    expected: int | None = None
    opening: tuple[str, ...] | None = None
    active: tuple[str, ...] | None = None

    @property
    def complete(self):
        """仅表示原始名称读全。吸星魔王左侧漏读时仍可能核实生效清单。"""
        return self.opening is not None and len(self.opening) == self.expected


@dataclass
class PendingMove:
    board: cw.Board
    move: tuple[cw.Slot, cw.Slot]
    remaining: tuple
    face: np.ndarray | None = None
    checks: int = 0
    interrupted: bool = False
    overflow: bool = False


def _same_moving_card(slot, original, *, allow_upgrade=False):
    if not slot or slot.blocked or not slot.occupied or not slot.unit or not original.unit:
        return False
    old, new = original.unit, slot.unit
    if original.evidence or slot.evidence:
        a, b = original.evidence, slot.evidence
        return bool(a and b and a.portrait_matches and b.portrait_matches
                    and a.stage == b.stage and a.portrait_id == b.portrait_id
                    and old.stars == new.stars and old.equipment == new.equipment
                    and (original.point != slot.point or old.cost == new.cost))
    return (employee_name(new.name) == employee_name(old.name) and new.move_stars is not None
            and (old.move_stars in (None, new.move_stars)
                 or allow_upgrade and old.stars is not None and new.stars is not None and new.stars > old.stars)
            and (old.equipment is None or old.equipment == new.equipment)
            and (slot.zone == "bench" or not old.has_halo or new.has_halo))


def next_deployment_move(board, moves, failed=frozenset()):
    """核对策略已授权的后续步骤。允许后一步占用前一步腾出的格，不推测新目标。"""
    slots = {s.point: s for s in board.slots}
    expected = {}
    completed = 0
    for i, (start, end) in enumerate(moves, 1):
        expected[start.point] = None
        expected[end.point] = start
        if all(point in slots and not slots[point].blocked and (
                _same_moving_card(slots[point], card) if card else not slots[point].occupied)
               for point, card in expected.items()):
            completed = i
    if completed == len(moves):
        return None
    start, end = moves[completed]
    source, target = slots.get(start.point), slots.get(end.point)
    if (not _same_moving_card(source, start) or source.fixed_partner or not target or target.blocked
            or target.occupied or target.fixed_partner or target.zone == "bench"
            or start.zone != source.zone or end.zone != target.zone
            or source.zone == "bench" and (
                board.used >= board.capacity or employee_name(source.unit.name) in field_names(board.field))
            or (start.point, end.point) in failed):
        return cw.BlockPrepAction(f"{board.stage} 连续调位 {start.point} → {end.point} 的来源或目标不符")
    return cw.MoveUnitAction(source, target, remaining=moves[completed + 1:])


@dataclass(frozen=True)
class HaloSelection:
    stage: str
    cards: tuple[tuple[cw.Slot, np.ndarray], ...]
    selected_face: np.ndarray | None = None
    board: cw.Board | None = None
    rear_points: tuple[tuple[int, int], ...] = ()
    target: cw.Slot | None = None
    strict_identity: bool = False
    assigned_points: frozenset[cw.Point] = frozenset()
    position_candidates: tuple[cw.Slot, ...] = ()
    unknown_assignment_points: frozenset[cw.Point] = frozenset()

    def same_face(self, frame):
        return (self.selected_face is not None
                and cv2.absdiff(frame.crop(ui.HALO_TARGET_FACE), self.selected_face).mean() <= 20)


@dataclass(frozen=True)
class _ConsumableReward:
    item: str
    target: str
    stage: str
    charges: int | None
    inventory: Counter[str]
    action: cw.UseConsumableAction | None = None
    worn: tuple = ()

    def matches(self, frame):
        return (frame.page == Page.CHOICE and frame.choice in (self.item, ui.EQUIPMENT_REWARD)
                and frame.stage in (None, self.stage))


@dataclass
class _PendingEquipment:
    board: cw.Board
    action: cw.InventoryEquipAction
    verify: Callable
    transfer: tuple[str, ...] = ()
    receipt: cw.EquipmentReceipt | None = None
    operation: str = ""

    def check(self, frame):
        self.receipt = self.verify(frame)
        return self.receipt is not None


@dataclass
class _LoadoutTransfer:
    """当前节点已拆下的物品和后续回执，仅用于核对和报告。"""
    source: cw.Slot
    recipient: str
    removed: tuple[str, ...]
    returned: tuple[str, ...]
    equipped: tuple[str, ...] = ()
    interruption: str = ""


@dataclass
class _CraftRound:
    drags: int = 0
    confirmed: bool = False


@dataclass
class _RecipeAttempts:
    """同一节点、同一成品的已拖动与未派发失败分别计数。"""
    rounds: int = 0
    unsent: int = 0
    pending_receipt: bool = False

    @property
    def exhausted(self):
        return self.rounds >= 2 or self.unsent >= 2

    def blocked(self):
        return self.pending_receipt or self.exhausted

    def reason(self):
        if self.pending_receipt:
            return "已提交确认，到账未核实，本节点禁止重发"
        return f"拖动{self.rounds}/2轮，未派发{self.unsent}/2轮"


def synthesis_drop_point(point):
    """按住材料时，右列不动，左侧各列横向展开。"""
    x, y = point
    columns = ui.EXPANDED_INVENTORY_COLUMNS
    for index, column in enumerate(columns):
        if abs(column - x) <= 1:
            return (columns[0] - index * 121, y)
    return point


class StrategyRunner(io.CurrencyWarsIO):
    """共用生命周期、操作和失败恢复。未声明自主工厂的旧插件按阵容回调决策。"""

    requires_autonomous_strategy = False
    formation = formation
    shop_rules = shop_rules
    include_large_reward_orbs = False
    expanded_inventory = False
    craft_confirmation_attempts = 2
    allow_partial_shop = False
    free_refresh_only = False
    independent_three_star = None
    catalog_halos = False
    review_names = False
    frame_options: cw.FrameOptions | None = None
    track_reward_nodes = False
    enable_rail_shop = False
    regular_sale_exclusions = cw.NON_CHARACTERS | cw.SPECIAL
    verify_gear_icons = False
    read_inventory_cells = False
    tracked_bonds = ()
    track_supply = False
    track_battle_health = False
    halo_target_first = False
    front_only_halo = False
    # 由弹窗自己的点选流程核对两次共舞选中、改装的免费报价和旧版单选布局。
    inline_dialog_review = False
    allow_tea_menu_change = True
    decide_tea_menu = False
    same_star_equipped_names: frozenset[str] = frozenset()
    verify_opening_cards = False
    tracked_employees = registry.LEGACY_TRACKED_EMPLOYEES
    supply_equipment_icons = ()
    track_enemy_affixes = False

    @property
    def anonymous_slots(self):
        return bool(self.frame_options and self.frame_options.anonymous_slots)

    @property
    def autonomous_dialogs(self):
        return self.autonomous_strategy is not None

    def _inventory_equipment(self, frame):
        if self.read_inventory_cells:
            return tuple((c.point, c.item) for c in frame.inventory_cells if c.occupied)
        if self.expanded_inventory:
            return frame.visible_inventory_equipment()
        return frame.inventory_equipment()

    def __init__(self):
        # 声明只覆盖感知项。交易、重试、特殊出售及道具许可仍逐次核实。
        if self.frame_options is not None:
            for capability in ("review_names", "verify_gear_icons", "read_inventory_cells", "verify_opening_cards"):
                value = getattr(self.frame_options, capability)
                if value is not None:
                    setattr(self, capability, value)
        self._run_log = RunLog(self.tracked_employees, pending=self._unsettled_actions)
        self._selection_check = None
        self.autonomous_strategy: cw.AutonomousStrategy | None = None
        self.autonomous_steps = Counter()
        self.autonomous_catalog_misses = Counter()
        self.autonomous_exp_replanned = set()
        self.autonomous_shop_unavailable: dict[str, set[int]] = {}
        self._reset_board_tracking()
        self.autonomous_equip_done = set()
        self.autonomous_worn_gear: dict[tuple[cw.Point, str, int | None], tuple[str, ...]] = {}
        self.autonomous_equip_inventory: Counter | None = None
        self._consumable_reward: _ConsumableReward | None = None
        self.autonomous_equip_failed: set[tuple[str, ...]] = set()
        self._recipe_attempts: dict[tuple[str, str], _RecipeAttempts] = {}
        self.autonomous_halo_refreshes = Counter()
        self._last_autonomous_prep_prompt: cw.PrepSnapshot | None = None
        self._input_block = ""
        self.deadline = None
        self.frame = None
        self.in_match = False
        self.unidentified_since = None
        self.mode = None
        self.mode_confirmed = False
        self.lowest_difficulty = False
        self._abandon_pending = False
        self._last_match_page = None
        self._battle_entry_stage = None
        self._escaped_pages = set()
        self.screenshot = None
        self.result = None
        self._loop_matches = 0
        self.configured_strategy = None
        self.binding: cw.StrategyBinding | None = None
        self.requested_mode = None
        self._match_id = 0
        self.verify_saved_mode = False
        self.lineup = None
        self.last_board = None
        self.last_result_stage = None
        self.slot_cache = {}
        # 本节点拖动后按回执画面记下的卡位。回执可能取在落位动画中，卡面稳定后据此更新而不必重读详情。
        self.moved_identities = {}
        # 因备战席已满没能收下的晶矿位置，按节点记录。满席时先收其余晶矿并腾位，不再反复扫它。
        self.blocked_orbs = {}
        self.equipment_checks = {}
        # 开新局后在对局内读推荐攻略（按当前阵容动态推荐），首次备战页触发
        self._inmatch_guide_pending = False
        self._guide_capabilities = None
        # 核心穿满三件前只给这些角色配装。None 表示不限。
        self.equipment_focus = None
        # 最近一次开始备战前移开指针的节点。
        self.pointer_parked_stage = None
        self.shop_catalog = None
        # 刚买下的卡，以及本局读过详情的角色是否算输出。下次读盘只多出这一张时按商店的姓名记下，不再打开详情。
        self.purchased_card = None
        self.unit_outputs: dict[str, bool] = {}
        self.halo_candidate = None
        self.halo_identity_retries: dict[str, int] = {}
        self.tea_menu_fallback = None
        self.halo_excluded = set()
        self.stage_refreshes = {}
        self.match_grade = None
        self.unit_roles = {}
        self.deployment_stage = None
        self.deployment_moves = ()
        self.deployment_history = set()
        self.held_deployment = None
        self.deployment_replan_stage = None
        self.preparation_progress = 0
        self.experience_probes = set()
        self.experience_top_ups: Counter[str] = Counter()
        self.disassembly_attempted = set()
        self.equipment_deferred_stage = None
        self.default_sale_skips = set()
        self.overflow_moves = set()
        self.reserve_sales = {}
        self.battle_auto_attempts = 0
        self.battle_auto_retry_at = None
        self.deferred_operations = set()
        self.weekly_score = None
        self._start_match_sent = False
        self._pending_affix_count = None
        self.enemy_affixes = EnemyAffixes()
        self._dangerous_affixes = ()
        self._opening_danger_hits: tuple[str, ...] | None = None  # None 表示未收到预览结果，空元组表示不重开。
        self._check_dangerous_opening = False
        self._reset_supply()

    def _reset_supply(self):
        self.supply_pick: cw.DialogCard | None = None
        self.supply_stage = None
        self.supply_layout = None

    def _begin_run_log(self, selected, mode, weekly, resume, loop):
        self._match_number = getattr(self, "_match_number", 0) + 1
        self._run_log = RunLog(self.tracked_employees, pending=self._unsettled_actions, match=self._match_number)
        self._check_dangerous_opening = False
        self._opening_danger_hits = None
        self._pending_affix_count = None
        self._dangerous_affixes = ()
        if cfg.get_value("currencywars_avoid_dangerous_affixes", False) is True:
            self._dangerous_affixes = selected_affixes(cfg, selected)
            log.info(f"[危险词条] 策略={selected}，{'、'.join(self._dangerous_affixes) or '无可用清单，不自动重开'}")
        kind = "周常" if weekly else "循环" if loop else "接管" if resume else "单次"
        log.info(f"[运行配置] {kind}，策略={selected}，模式={mode}，难度={cfg.currencywars_rank_difficulty}，"
                 f"版本={getattr(cfg, 'version', '未知')}，快速模式={getattr(cfg, 'currencywars_fast_mode', '未知')}，"
                 f"自动战斗检测={game_option_enabled(cfg, 'auto_battle_detect_enable')}")

    def _capture_frame(self, frame_type):
        observation = io.CurrencyWarsIO.read_screen()
        self._run_log.capture(observation)
        if self._run_log.timing["帧"] == 1:
            handler = getattr(io.auto, "input_handler", None)
            scale = getattr(io.auto, "screenshot_scale_factor", None)
            pos = getattr(io.auto, "screenshot_pos", None)
            window = tuple(round(v / (scale or 1)) for v in pos[2:4]) if isinstance(pos, (tuple, list)) else "未知"
            log.info(f"[运行环境] 输入后端={type(handler).__name__}，游戏区域={window}，"
                     f"截图={observation.image.size}（宽、高），窗口缩放={scale}")
        try:
            if frame_type is ui.Frame and self.frame_options is not None:
                frame = frame_type.from_ocr(observation.image, observation.labels, options=self.frame_options)
            else:
                frame = frame_type.from_ocr(observation.image, observation.labels)
        except Exception as error:
            failure = CurrencyWarsReadTimeout(f"构建识别画面失败：{error}")
            failure.image = observation.image
            raise failure from error
        # 独立实现的帧类沿用它声明的识别能力。
        if frame_type is ui.Frame:
            frame.review_names = self.review_names
            frame.on_recognition_issue = getattr(self._run_log, "issue", None)
        if frame.dance_overlay:
            frame.dance_observation = f"截图 {observation.capture_seconds:.2f} 秒，OCR {observation.ocr_seconds:.2f} 秒"
            log.debug(f"梦境交织共舞{frame.dance_observation}")
        return frame

    def _tap(self, frame, point, *, enable_auto=False, hold=CLICK_HOLD, before_click=None, mark_sent=None):
        self._check_budget()
        if point is None or frame is not self.frame:
            raise CurrencyWarsActionUnready("当前画面未确认目标，取消输入")
        if enable_auto:
            if frame.page != Page.BATTLE or not frame.auto_off or point != ui.AUTO_TOGGLE:
                raise CurrencyWarsActionUnready("当前画面无法确认只开启游戏自动战斗")
        elif frame.page in (Page.BATTLE, Page.CONFLICT, Page.UNKNOWN):
            raise CurrencyWarsActionUnready("当前画面不允许发送战前输入")
        return self.click(point, hold=hold, before_click=before_click, mark_sent=mark_sent)

    def _drag(self, frame, start, end, *, page=Page.BOARD, mark_sent=None, before_drag=None,
              duration=0.5, end_pause=0.10):
        self._check_budget()
        if frame is not self.frame or frame.page != page:
            raise CurrencyWarsActionUnready("未确认备战棋盘，取消拖动")
        return self.drag(start, end, duration=duration, end_pause=end_pause, park=POINTER_REST,
                         before_drag=before_drag, mark_sent=mark_sent)

    def _capture(self):
        return self._capture_frame(ui.Frame)

    def _observe(self, *, until=None):
        def check_time():
            self._check_budget()
            now = time.monotonic()
            if until is not None and now >= until:
                raise CurrencyWarsReadTimeout("已到达当前操作的观察时限")
            return now

        first_frame = self.frame is None
        confirming_disconnect = False
        attempts = 0
        while attempts < MAX_CAPTURE_ATTEMPTS:
            now = check_time()
            attempts += 1
            remaining = CAPTURE_SECONDS if self.deadline is None else min(CAPTURE_SECONDS, self.deadline - now)
            if until is not None:
                remaining = min(remaining, until - now)
            frame = None
            try:
                with screenshot_retry_timeout(remaining):
                    frame = self._capture()
                page = frame.page
                # 与页面一起读取节点。识别抛错时整帧作废，仍受截图次数和操作时限约束。
                stage = getattr(frame, "stage", None) if page in (Page.BOARD, Page.CONFIRM_FIGHT) else None
            except CurrencyWarsTerminalError:
                raise
            except Exception as error:
                self._run_log.issue("截图或识别", frame, error, image=getattr(error, "image", None), attempt=attempts)
                check_time()
                if attempts == MAX_CAPTURE_ATTEMPTS:
                    failure = CurrencyWarsUnavailable(f"连续无法获取或识别游戏画面：{error}")
                    failure.observation_failed = True
                    raise failure from error
                log.warning(f"货币战争截图或识别暂时失败，重新获取：{error}")
            else:
                check_time()
                if (self.verify_saved_mode and page == Page.UNKNOWN
                        and frame.has("设备账号被强制下线", "账号已经在其它设备登录",
                                      area=(620, 480, 1300, 580), contains=True)):
                    self.frame = frame
                    raise CurrencyWarsUnavailable("星穹铁道提示账号已在其他设备登录，当前对局已保留")
                if page == Page.DISCONNECTED:
                    if not confirming_disconnect:
                        self._run_log.issue("连接", frame, "疑似连接中断，需要复核")
                        confirming_disconnect = True
                        # 即使断开提示出现在首帧重试的最后一次，也留出复核时间。
                        attempts = 1
                        log.warning("云游戏暂时显示连接中断，等待新画面复核")
                elif (page not in (Page.UNKNOWN, Page.CONFLICT)
                      or not confirming_disconnect and (not first_frame or attempts == MAX_CAPTURE_ATTEMPTS)):
                    if self.in_match and page in (Page.UNKNOWN, Page.CONFLICT):
                        now = time.monotonic()
                        if self.unidentified_since is None:
                            self.unidentified_since = now
                        elif now - self.unidentified_since >= MATCH_UNIDENTIFIED_SECONDS:
                            self._run_log.issue("页面", frame, "持续未识别对局画面")
                            raise CurrencyWarsPageBlocked(frame, "货币战争对局画面持续无法识别，已保留当前现场")
                    else:
                        if self.unidentified_since is not None:
                            elapsed = time.monotonic() - self.unidentified_since
                            log.info(f"[页面恢复] 已识别{page.value}，期间画面不明{elapsed:.1f}秒")
                        self.unidentified_since = None
                    self.frame = frame
                    self._run_log.observe(page.value)
                    if self.in_match and page in ACTIVE_PAGES:
                        self._last_match_page = page
                        if (page not in (Page.BOARD, Page.CONFIRM_FIGHT)
                                or self._battle_entry_stage and stage and stage != self._battle_entry_stage):
                            self._battle_entry_stage = None
                    elif self.in_match and page == Page.CONFLICT and frame.combat_buttons:
                        # 矛盾帧里的战斗控件足以阻止后续对不可读画面盲按 ESC。
                        self._last_match_page = Page.BATTLE
                    if page == Page.MATCH_RESULT and self.result is None and (self.in_match or self.mode_confirmed):
                        # 结算动画可能在当前操作确认前翻页。结束旧存档时尚未发出开局或续局请求。
                        self._record_match_result(frame)
                    if (page == Page.MATCH_RESULT and self.in_match and self.frame_options
                            and self.frame_options.read_match_grade
                            and not self._abandon_pending):
                        self._record_match_grade(frame)
                    return frame
                else:
                    if attempts in (1, MAX_CAPTURE_ATTEMPTS):
                        self._run_log.issue("入口识别", frame, f"{page.value}，重新取图", attempt=attempts)
                    log.debug(f"货币战争暂未确认页面（{page.value}），重新获取")
            if attempts < MAX_CAPTURE_ATTEMPTS:
                time.sleep(0.5 if until is None else max(0, min(0.5, until - time.monotonic())))
        raise CurrencyWarsUnavailable("多次复核后仍未确认云游戏连接恢复，请检查连接后继续对局")

    @measured("等待页面回执")
    def _wait(self, predicate, seconds, *, until=None):
        read_error = False
        end = time.monotonic() + seconds
        if until is not None:
            end = min(end, until)
        while time.monotonic() < end:
            if until is None:
                frame = self._observe()
            else:
                try:
                    frame = self._observe(until=end)
                except CurrencyWarsReadTimeout:
                    return None
            try:
                if predicate(frame):
                    return frame
            except CurrencyWarsError:
                raise
            except Exception as error:
                if not read_error:
                    self._run_log.issue("等待识别", frame, error)
                    read_error = True
                log.debug(f"货币战争暂未读到当前状态：{error}")
            time.sleep(0.35)
        return None

    def _expect(self, predicate, seconds, message):
        frame = self._wait(predicate, seconds)
        if frame is None:
            self._run_log.issue("等待超时", self.frame, message)
            raise CurrencyWarsReadTimeout(message)
        return frame

    def _park_pointer(self, stage):
        """每个节点第一次备战前把指针移到左上角。节点结算、节点说明等按钮落在备战席卡片上，
        指针停留会让卡面抬起，影响读卡和配装判断。只移动不点击，移不开时照常备战。后台模式会在每次操作后归还
        用户光标；光标原本落在游戏画面范围内时（即使游戏被其他窗口盖住）留在左上角，否则商店卡、棋盘卡会一直按
        用户光标的位置悬停。"""
        self.pointer_parked_stage = stage
        rest = POINTER_REST[0] / 1920, POINTER_REST[1] / 1080
        try:
            with self._recovery_input_wait():
                moved = self._move_pointer(rest)
        except CurrencyWarsTerminalError:
            raise
        except Exception as error:
            log.debug(f"{stage}开始备战前未能移开指针：{error}")
            return
        if moved is False:
            log.debug(f"{stage}开始备战前未能移开指针：输入未送达")
            return
        log.debug(f"{stage}开始备战前已把指针移到左上角")
        time.sleep(POINTER_SETTLE_SECONDS)

    @measured("操作")
    def _action(self, frame, locate, send, after, message, *, seconds, attempts, retry_after=2.2,
                track_control=True, same_view=None, until=None, require_same_points=False, receipt_seconds=None,
                position_only=False, single_input_label=""):
        """用新画面确认控件稳定，按实际回执推进；只有原操作仍可确认时才重发。"""
        context = frame.action_context
        self._input_block = ""
        started = time.monotonic()
        # 整次操作为稳定控件、各次输入后的复核和迟到回执预留一个有上限的预算。
        receipt_grace = 4
        retry_end = started + seconds * (attempts + 1)
        action_end = retry_end + receipt_grace
        if until is not None:
            action_end = min(action_end, until)
        deadline = min(started + seconds, action_end)
        receipt_end = None
        stable_since = None
        sent = checks = located = 0
        left_context = False
        previous = frame
        first_problem = None
        try:
            previous_target = locate(frame)
        except Exception as error:
            self._run_log.issue(message, frame, error)
            log.debug(f"货币战争暂未读到操作目标：{error}")
            previous_target = None
        first_miss = frame if previous_target is None else None
        if self._input_block:
            first_problem = frame
            self._run_log.issue(message, frame, self._input_block)
        while time.monotonic() < deadline:
            if until is None and receipt_end is None:
                try:
                    frame = self._observe()
                except CurrencyWarsReadTimeout as error:
                    if sent and self.autonomous_strategy is not None:
                        raise CurrencyWarsReceiptInterrupted(f"{message}，输入已派发：{error}") from error
                    raise
            else:
                try:
                    frame = self._observe(until=receipt_end if receipt_end is not None else action_end)
                except CurrencyWarsReadTimeout:
                    break
            now = time.monotonic()
            checks += 1
            same_context = False
            self._input_block = ""
            try:
                if after(frame):
                    if sent and self._unconfirmed_dialog == context:
                        self._unconfirmed_dialog = None
                    if not sent and frame.page != context[0]:
                        log.info(f"[操作中断] {context[0].value} → {frame.page.value}，输入0次，原检查项={message}")
                    return frame
                same_context = same_view(frame) if same_view else frame.action_context == context
                if self._selection_check is not None and frame.page not in (Page.UNKNOWN, Page.CONFLICT):
                    self._selection_check(frame)
                if sent and not same_context and frame.page not in (Page.UNKNOWN, Page.CONFLICT):
                    left_context = True
                target = locate(frame) if same_context and not left_context else None
                located += int(target is not None)
                stable = (target is not None and previous_target is not None
                          and (not require_same_points or target == previous_target)
                          and (not track_control or all(
                              ui.Frame.same_position(p, q) if position_only else frame.same_control(p, previous, q)
                              for p, q in zip(target, previous_target))))
            except CurrencyWarsError:
                raise
            except Exception as error:
                self._input_block = f"读取操作目标或回执异常 {error}"
                log.debug(f"货币战争暂未读到操作目标或回执：{error}")
                target, stable = None, False
            if not stable:
                if self._input_block:
                    reason = self._input_block
                elif not same_context or left_context:
                    reason = f"原页面{context[0].value}、节点{context[1]}，当前{frame.page.value}，已离开原操作环境"
                elif target is None:
                    reason = "未找到匹配的操作目标或按钮"
                elif single_input_label and previous_target is not None:
                    reason = ("按钮图像变化" if ui.Frame.same_position(target[0], previous_target[0])
                              else "按钮坐标偏移超过容差")
                else:
                    reason = f"目标未连续稳定，前次{previous_target}，当前{target}"
                self._run_log.blocked(reason)
                if not sent and first_miss is None:
                    first_miss = frame
                if not sent and first_problem is None and self._input_block:
                    first_problem = frame
                    self._run_log.issue(message, frame, reason)
                stable_since = None
            elif stable_since is None:
                self._run_log.blocked("")
                stable_since = now
            if single_input_label and not sent:
                # 识别及控件复核也会耗时。每轮最多调用一次输入后端，未派发交回调用方重新授权。
                checked = time.monotonic()
                input_end = min(deadline, self.deadline) if self.deadline is not None else deadline
                expired = checked >= input_end
                status = "派发前已到达操作时限" if expired else ("目标稳定" if stable else reason)
                self._run_log.dispatch_review(single_input_label, previous_target and previous_target[0],
                                              target and target[0],
                                              checked - started, input_end - checked, status)
                if expired:
                    self._run_log.blocked(status)
                    break
            if (stable and sent < attempts and (until is None or now < deadline)
                    and (not sent or now - stable_since >= retry_after)):
                dispatched = False

                def mark_sent(dispatched_at=None):
                    nonlocal sent, dispatched, receipt_end
                    now = time.monotonic() if dispatched_at is None else dispatched_at
                    # 有后端时间戳时输入已实际发出，不能将迟到的派发回报判为未输入。
                    if dispatched_at is None and now >= deadline:
                        raise CurrencyWarsActionUnready("已到达当前操作时限")
                    if not dispatched:
                        sent += 1
                        dispatched = True
                        # 选择已派发。共舞第二张、确认及到账检查由各自的回执流程负责。
                        self._selection_check = None
                        if self.autonomous_dialogs and context[0] in AUTONOMOUS_RECEIPT_PAGES:
                            self._unconfirmed_dialog = context
                        if receipt_seconds is not None and sent == attempts:
                            # 从最后一次实际输入开始限时，慢截图和迟到回执也计入预算。
                            receipt_end = now + receipt_seconds
                            if until is not None:
                                receipt_end = min(receipt_end, until)
                        log.debug(f"货币战争输入 {sent}/{attempts}，{context[0].value} {context[1] or ''}，{target}")

                try:
                    input_end = min(deadline, self.deadline) if self.deadline is not None else deadline
                    with input_wait_limit(input_end - time.monotonic(), deadline=input_end):
                        delivered = send(frame, *target, mark_sent=mark_sent)
                    if delivered is False and dispatched:
                        log.info("输入后端报告中断，继续核对画面回执")
                    elif not dispatched:
                        expired = single_input_label and time.monotonic() >= input_end
                        self._run_log.missed_input("输入时限已到，后端未报告派发" if expired else "输入后端未报告派发")
                except (CurrencyWarsTerminalError, _InvestmentEnvironmentReplan):
                    raise
                except Exception as error:
                    if dispatched:
                        self._run_log.blocked(f"输入回执待核对 {error}")
                        log.warning(f"货币战争输入回执待核对：{error}")
                    else:
                        self._run_log.missed_input(str(error))
                if single_input_label and not dispatched:
                    break
                if receipt_end is not None:
                    deadline = receipt_end
                elif dispatched:
                    deadline = min(retry_end, action_end, time.monotonic() + seconds)
                stable_since = None
            previous, previous_target = frame, target
            delay = ACTION_POLL if receipt_end is None else min(ACTION_POLL, max(0, receipt_end - time.monotonic()))
            time.sleep(delay)
        self._check_budget()
        remaining = min(receipt_grace, action_end - time.monotonic())
        if sent and remaining > 0 and receipt_end is None:
            try:
                recovered = self._wait(after, remaining) if until is None else self._wait(after, remaining, until=action_end)
            except CurrencyWarsReadTimeout as error:
                if self.autonomous_strategy is not None:
                    raise CurrencyWarsReceiptInterrupted(f"{message}，迟到回执读图失败：{error}") from error
                raise
            if recovered is not None:
                if self._unconfirmed_dialog == context:
                    self._unconfirmed_dialog = None
                return recovered
        self._check_budget()
        last = self.frame or frame
        if not sent and first_problem is None and first_miss is not None and first_miss is not last:
            self._run_log.issue(message, first_miss, "本轮首次未定位到稳定目标")
        if last is not first_problem:
            self._run_log.issue(message, last, self._run_log.block_reason or f"超过{seconds}秒，未核实目标或回执")
        if not sent:
            reason = self._run_log.block_reason or "目标未稳定或输入后端未派发"
            log.info(f"[未输入] {message}，{reason}，复核{checks}帧，其中{located}帧找到目标，时限{seconds}秒")
            if single_input_label:
                raise CurrencyWarsActionUnready(reason)
        elif (receipt_end is not None and (pending := self._pending_equipment)
              and isinstance(pending.action, cw.CraftEquipmentAction)
              and pending.operation == self._run_log.operation):
            self._run_log.late_crafts[pending.operation] = pending.action.result
        error = CurrencyWarsReceiptTimeout if sent else CurrencyWarsActionUnready
        raise error(f"{message}（最后识别为{last.page.value}，已尝试 {sent} 次）")

    def _click_to(self, frame, button, after, message, seconds=12, attempts=3, *,
                  retry_after=2.2, hold=CLICK_HOLD, track_control=True, before_click=None, same_view=None, until=None,
                  receipt_seconds=None, position_only=False):
        def locate(f):
            return (target,) if (target := button(f)) is not None else None

        def send(f, point, *, mark_sent):
            return self._tap(f, point, hold=hold, mark_sent=mark_sent, before_click=before_click)

        return self._action(frame, locate, send, after, message,
                            seconds=seconds, attempts=attempts, retry_after=retry_after,
                            track_control=track_control, same_view=same_view, until=until, receipt_seconds=receipt_seconds,
                            position_only=position_only)

    def _drag_to(self, frame, positions, after, message, *, seconds=8, attempts=3, track_control=True,
                 duration=0.5, end_pause=0.10, require_same_points=False, before_drag=None):
        page = frame.page
        options = {"before_drag": before_drag} if before_drag is not None else {}

        def send(f, start, end, *, mark_sent):
            return self._drag(f, start, end, page=page, mark_sent=mark_sent,
                              duration=duration, end_pause=end_pause, **options)

        return self._action(frame, positions, send,
                            after, message, seconds=seconds, attempts=attempts, track_control=track_control,
                            require_same_points=require_same_points)

    def _stable_preparation(self, stage, operation):
        previous = None

        def ready(f):
            nonlocal previous
            if f.page in (PLAY_PAGES - BOARD_PAGES - {Page.SHOP}) | {Page.CONFIRM_FIGHT}:
                return True
            if f.page in BOARD_PAGES | {Page.SHOP} and f.stage != stage and f.stage:
                return True
            if f.page in (Page.SHOP, Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT) or (
                    f.page == Page.BENCH_FULL and f.shop_open):
                return f.stage == stage
            context = None
            if f.page in BOARD_PAGES and stage and f.stage == stage and f.capacity and not f.preparation_banner:
                overflow = f.page == Page.BENCH_FULL
                try:
                    slots = f.bench_slots() if overflow else f.slots()
                except CurrencyWarsReadTimeout:
                    previous = None
                    return False
                if slots and (overflow or f.field_count_matches(slots)):
                    context = f.page, f.capacity, tuple((slot.point, slot.occupied, slot.blocked) for slot in slots)
            stable = context is not None and context == previous
            previous = context
            return stable

        return self._expect(ready, 7, f"{stage} {operation}后无法核对可继续的备战界面")

    def _invalidate_operation(self, stage, operation, slot=None):
        """只撤掉无法再逐格复核的观察。已派发输入的回执与暂存记录独立保留。"""
        if operation == "商店":
            self.shop_catalog = self.purchased_card = None
        if slot is not None:
            key = slot.zone, slot.index
            self.slot_cache.pop(key, None)
            self.moved_identities.pop(key, None)
            self._forget_autonomous_worn(slot.point)
        if slot is not None or operation in ("配装", "冶炼", "武装箱", "晶矿"):
            self._inventory_frame = None
            self._observed_loadout = None
            self.autonomous_equip_done.discard(stage)
            self.equipment_checks.clear()

    @measured("恢复备战")
    def _recover_preparation(self, stage, operation, error, *, keep_slot_cache=False):
        """复核备战并退出已知的子页面。恢复期间不会重发原操作。"""
        self._run_log.issue(f"备战恢复·{operation}", self.frame, error)
        # 部署会另行确认一次重规划机会。其他操作尚未发送时不保留跨轮的待核对标记。
        if operation == "部署" or not isinstance(error, CurrencyWarsActionUnready):
            self.deferred_operations.add((stage, operation))
        # 姓名缓存每次读盘都按卡位肖像核对。只有部署可能已挪动角色时才整体重认，其余操作保留已确认的姓名。
        if operation == "部署" and not keep_slot_cache:
            self.slot_cache.clear()
        self.deployment_moves = ()
        for attempt in range(3):
            self._run_log.count("恢复复核")
            log.info(f"{stage} [备战恢复] {operation} 第{attempt + 1}/3次，原因={error}")
            frame = self._stable_preparation(stage, operation)
            in_shop = frame.page == Page.SHOP or frame.page == Page.BENCH_FULL and frame.shop_open
            if frame.stage != stage or not (in_shop or frame.page in (Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT)):
                log.warning(f"{stage} {operation}暂缓：{error}，当前页面={frame.page.value}")
                return frame
            if attempt == 2:
                break
            close = self._close_shop if in_shop else self._return_from_equipment
            try:
                close(frame)
            except CurrencyWarsRecoverable:
                # 再看新页面，关闭成功的情况下无需再次点击。
                pass
        raise CurrencyWarsError(f"{stage} {operation}后无法退出当前备战子界面") from error

    def _go_back(self, frame, expected):
        # 只有已确认的赛季菜单、积分窗口及旧局结算提示可用返回键。
        if frame.page not in (Page.RANK, Page.MODES, Page.WEEKLY, Page.END_MATCH_CONFIRM):
            raise CurrencyWarsError("未识别可返回的货币战争菜单")
        def escape(_, *, mark_sent):
            return self._press_key("esc", mark_sent=mark_sent)

        return self._action(frame, lambda f: (), escape,
                            lambda f: f.page == expected, "未确认返回货币战争菜单",
                            seconds=10, attempts=3)

    @staticmethod
    def _at_world_entry(frame):
        return (frame.page == Page.UNKNOWN and frame.has("朝露公馆", area=(30, 6, 214, 56))
                and frame.has("货币战争", area=(1170, 571, 1440, 668)))

    def _recover_homepage_entry(self, attempts=MAX_ENTRY_ESCAPES):
        target = "currency_wars_homepage"

        def entry_settled(frame):
            if frame.page != Page.UNKNOWN:
                return frame.page != Page.REWARD_LIMIT
            return (screen.get_current_screen(autotry=False, max_retries=1)
                    and screen.can_change_from(screen.current_screen, target))

        for remaining in range(attempts, -1, -1):
            frame = self._observe()
            if frame.page == Page.HOME or (
                    frame.page == Page.UNKNOWN and screen.check_screen(target, take_screenshot=False)):
                return True
            if not remaining or frame.page not in (Page.UNKNOWN, Page.REWARD_LIMIT):
                break

            attempt = MAX_ENTRY_ESCAPES - remaining + 1
            log.warning(f"货币战争入口超时，按 ESC 尝试关闭弹窗（{attempt}/{MAX_ENTRY_ESCAPES}）")
            self._press_key("esc")
            frame = self._wait(entry_settled, 6)
            if frame is None:
                continue
            if frame.page == Page.UNKNOWN:
                if screen.current_screen != target:
                    # 重走入口时沿用剩余次数，避免同一个弹窗反复触发。
                    screen.change_to(target, max_recursion=0, autotry=False,
                                     on_timeout=lambda: self._recover_homepage_entry(remaining - 1))
                return True
            return frame.page == Page.HOME
        return False

    def _homepage(self, frame, *, keep_weekly=False, autotry=False):
        for _ in range(3):
            page = frame.page
            if page == Page.REWARD_LIMIT:
                message = "助燃券容量提示未确认关闭"
            elif page == Page.REWARD_RECEIPT:
                message = "奖励展示未确认关闭"
            else:
                break
            frame = self._click_to(
                frame, lambda f: f.reward_limit_close() if page == Page.REWARD_LIMIT else f.reward_close(),
                lambda f: f.page in REWARD_PAGES and f.page != page,
                message, seconds=8, attempts=2,
            )
        if frame.page in (Page.REWARD_RECEIPT, Page.REWARD_LIMIT):
            raise CurrencyWarsReadTimeout("多次关闭后仍显示货币战争领奖提示")
        if frame.page == Page.END_MATCH_CONFIRM:
            if self._native_exit_prompt(frame):
                raise CurrencyWarsError("当前存在进行中的货币战争对局，请使用「货币战争中途接管」继续")
            frame = self._cancel_end_match(frame)
        elif frame.page == Page.RANK:
            frame = self._go_back(frame, Page.MODES)
        if keep_weekly and frame.page == Page.WEEKLY:
            return frame
        if frame.page in (Page.MODES, Page.WEEKLY):
            frame = self._go_back(frame, Page.HOME)
        if frame.page == Page.HOME:
            return frame
        if frame.page in ACTIVE_PAGES:
            raise CurrencyWarsError("当前存在进行中的货币战争对局，请使用「货币战争中途接管」继续")
        if self.verify_saved_mode and self._at_world_entry(frame):
            log.info("已确认朝露公馆的货币战争交互入口，直接进入")

            def interact(_, *, mark_sent):
                return self._press_key("f", mark_sent=mark_sent)

            return self._action(frame, lambda f: () if self._at_world_entry(f) else None, interact,
                                lambda f: f.page == Page.HOME, "未确认从朝露公馆进入货币战争",
                                seconds=8, attempts=2)
        screen.change_to("currency_wars_homepage", max_recursion=0, autotry=autotry,
                         on_timeout=self._recover_homepage_entry)
        return self._expect(lambda f: f.page == Page.HOME, 10, "未识别到「货币战争·入画奇航」首页")

    def _select_rank(self, frame, difficulty=None):
        difficulty = difficulty or cfg.currencywars_rank_difficulty
        promotion_cap = difficulty == registry.PROMOTION_CAP_DIFFICULTY and self.mode == "overclock"

        def rank_page(f):
            return f.page == Page.RANK and f.rank_mode == self.mode

        if not rank_page(frame):
            frame = self._expect(rank_page, 8, "未确认同模式的职级页")
        if promotion_cap and frame.enemy_rank is None:
            self._run_log.issue("难度", frame, "敌人难度未识别")
            log.warning("敌人难度暂未识别，跳过晋升点封顶档调整，沿用当前职级")
            return frame
        return_to_highest = difficulty == "highest" or (
            promotion_cap and frame.enemy_rank < PROMOTION_CAP_ENEMY_RANK
        )
        if return_to_highest and (promotion_cap or frame.find("返回最高职级", area=ui.RANK_RETURN)):
            previous = False

            def at_highest(f):
                nonlocal previous
                candidate = rank_page(f) and not f.find("返回最高职级", area=ui.RANK_RETURN)
                settled = candidate and previous
                previous = candidate
                return settled

            frame = self._click_to(
                frame, lambda f: ui.point(f.find("返回最高职级", area=ui.RANK_RETURN)) if rank_page(f) else None,
                at_highest, "未确认回到最高职级",
            )
        if difficulty == "lowest":
            frame = self._select_lowest_rank(frame, rank_page)
        if promotion_cap:
            frame = self._select_promotion_rank(frame, rank_page)
        if frame.enemy_rank is None:
            self._run_log.issue("难度", frame, "敌人难度未识别")
            log.warning(f"已确认{ui.MODE_NAMES[self.mode]}，敌人难度暂未识别，按当前选择继续开局")
        else:
            log.info(f"已确认{ui.MODE_NAMES[self.mode]}，敌人难度 {frame.enemy_rank}")
        return frame

    def _tap_rank_batch(self, frame, point, count, *, mark_sent):
        # 连按期间沿用已确认的职级页，每次输入仍检查停止与输入后端。
        for _ in range(min(RANK_CLICK_BATCH, count)):
            if self._tap(frame, point, hold=RANK_CLICK_HOLD, mark_sent=mark_sent) is False:
                return False
        return True

    def _select_lowest_rank(self, frame, rank_page):
        if frame.lowest_rank:
            return frame

        def locate(f):
            if not rank_page(f) or f.lowest_rank:
                return None
            point = f.match("screen/currency_wars/level_down.png", ui.RANK_DOWN, 0.85)
            return (point,) if point is not None else None

        # 降级不消耗资源。固定批量点击，以难度 1 的徽章确认到底，不依赖中间档位的 OCR。
        return self._action(
            frame, locate,
            lambda f, point, *, mark_sent: self._tap_rank_batch(f, point, LOWEST_RANK_CLICK_BATCH, mark_sent=mark_sent),
            lambda f: rank_page(f) and f.lowest_rank, "连续降级后未确认最低职级",
            seconds=8, attempts=16, retry_after=0.5,
        )

    def _select_promotion_rank(self, frame, rank_page):
        target = PROMOTION_CAP_ENEMY_RANK
        for _ in range(12):
            level = frame.enemy_rank
            if level is None:
                raise CurrencyWarsReadTimeout("敌人难度暂未识别，无法继续调整晋升点封顶档")
            if level == target:
                return frame
            if level < target and not frame.find("返回最高职级", area=ui.RANK_RETURN):
                log.info(f"A4-6 尚未解锁，使用当前最高可选难度 {level}")
                return frame
            direction = 1 if level < target else -1
            point = ui.RANK_STEP_UP if direction > 0 else ui.RANK_STEP_DOWN
            # 敌人难度可能一档跳多点。大跨度按一半批量移动，临近目标时按剩余档数移动。
            gap = abs(target - level)
            count = gap if gap <= 5 else gap // 2
            previous = None

            def advanced(f):
                nonlocal previous
                candidate = f.enemy_rank if rank_page(f) else None
                settled = candidate is not None and candidate == previous and (candidate - level) * direction > 0
                previous = candidate
                return settled

            try:
                frame = self._action(
                    frame, lambda f: (point,) if rank_page(f) and f.enemy_rank == level else None,
                    lambda f, p, *, mark_sent: self._tap_rank_batch(f, p, count, mark_sent=mark_sent),
                    advanced, "调整超频职级后未确认难度变化", seconds=3, attempts=2, retry_after=1.4,
                    track_control=False,
                )
            except CurrencyWarsRecoverable:
                frame = self._expect(lambda f: rank_page(f) and f.enemy_rank is not None, 4,
                                     "未确认超频博弈职级页")
                if frame.enemy_rank != level:
                    continue
                raise
        if frame.enemy_rank == target:
            return frame
        raise CurrencyWarsReadTimeout("达到超频职级调整上限，未确认晋升点封顶档")

    def _mode_menu(self, frame, *, resume_match=False):
        if frame.page == Page.MODES:
            return frame
        return self._click_to(
            frame, lambda f: ui.point(f.find("开始货币战争", area=ui.HOME_START, contains=True)),
            lambda f: f.page == Page.MODES or (resume_match and self._accept_recovered_match(f)),
            "未进入入画奇航模式菜单", attempts=2,
        )

    def _rank_page(self, frame):
        """进入配置的职级页，或在存档出现时交回模式菜单。"""
        name = ui.MODE_NAMES[self.mode]
        if frame.page == Page.RANK:
            if frame.rank_mode != self.mode:
                raise CurrencyWarsError("当前职级页和设置中的博弈模式不一致")
            return frame
        entry = "进入" + name
        if not frame.unfinished_match and not frame.find(entry, area=ui.BOTTOM_RIGHT):
            frame = self._click_to(
                frame, lambda f: ui.point(f.find(name, area=ui.MODE_CARDS)) if not f.unfinished_match else None,
                lambda f: f.page == Page.MODES and (f.unfinished_match or f.find(entry, area=ui.BOTTOM_RIGHT)),
                f"{name}尚未解锁或无法确认入口", seconds=5,
            )
        if frame.unfinished_match:
            return frame
        return self._click_to(
            frame, lambda f: ui.point(f.find(entry, area=ui.BOTTOM_RIGHT)) if not f.unfinished_match else None,
            lambda f: (f.page == Page.RANK and f.rank_mode == self.mode
                       or f.page == Page.MODES and f.unfinished_match),
            f"未进入{name}职级页",
        )

    def _resume_from_live_board(self, frame):
        # 关闭已确认的预览，再从游戏的存档入口重新核对模式。
        if (any(self._unsettled_actions()) or self.held_deployment or self.deployment_moves
                or any(sale.forced for sale in self.reserve_sales.values())):
            raise CurrencyWarsUnavailable("接管时仍有未核实的操作，保留当前对局")
        if self._node_result_ready(frame):
            log.info("已确认节点结算，继续核对原货币战争存档")
            frame = self._result_page(frame)
        saved_stage = frame.stage
        for _ in range(4):
            if saved_stage and frame.stage != saved_stage:
                break
            if frame.page == Page.INVENTORY_CRAFT:
                frame = self._close_inventory_craft(frame)
            elif frame.page == Page.HALO:
                frame = self._return_halo_board(frame)
            elif self._can_resume_reward(frame):
                frame = self._run_autonomous_dialog(frame)
            elif self._saved_reveal_ready(frame):
                frame = self._play_step(frame)
            elif frame.page == Page.SHOP and frame.stage:
                log.info(f"{frame.stage} 续局前收起商店")
                frame = self._close_shop(frame)
            elif self._choice_board_return(frame) is not None:
                frame = self._click_to(
                    frame, self._choice_board_return,
                    lambda f: f.page in (Page.BOARD, Page.PREP_COLLAPSED) and f.stage
                    and saved_stage in (None, f.stage) and f.capacity,
                    "未确认从节点选择返回当前备战界面", seconds=8, attempts=1,
                )
            elif self._garden_board_return(frame) is not None:
                frame = self._click_to(
                    frame, self._garden_board_return,
                    lambda f: f.page in (Page.BOARD, Page.PREP_COLLAPSED) and f.stage == saved_stage and f.capacity,
                    "未确认收起奇兽花园，保留当前招募选项", seconds=8, attempts=1,
                )
            elif frame.page == Page.PREP_COLLAPSED and saved_stage:
                frame = self._click_to(
                    frame, lambda f: (55, 65) if f.page == Page.PREP_COLLAPSED and f.stage == saved_stage else None,
                    self._native_exit_prompt, "未确认收起弹层后的保存进度提示，保留当前对局",
                    seconds=8, attempts=1,
                )
            elif frame.page == Page.BOARD and frame.stage and frame.capacity and not frame.combat_buttons:
                stage, capacity = frame.stage, frame.capacity
                frame = self._action(
                    frame, lambda f: () if f.page == Page.BOARD and f.stage == stage
                    and f.capacity == capacity and not f.combat_buttons else None,
                    self._send_recovery_escape,
                    lambda f: self._native_exit_prompt(f) or f.page == Page.SHOP and f.stage == stage,
                    "未确认货币战争保存进度提示", seconds=6, attempts=1,
                )
            else:
                break
        if not self._native_exit_prompt(frame):
            raise CurrencyWarsUnavailable("未确认暂时离开按钮所在的局内提示，保留当前现场")

        def temporary_leave(f):
            area = (977, 696, 1364, 790)
            if (self._native_exit_prompt(f) and f.find("放弃并结算", "结束对局", area=ui.END_ACTIVE_MATCH_CONFIRM_BUTTON)
                    and not f.find("放弃并结算", "结束对局", area=area)):
                button = f.find("暂时离开", area=area)
                return ui.point(f.enabled_button(button))
            return None

        def returned(f):
            return f.page in (Page.HOME, Page.MODES) or self._at_world_entry(f)

        if not temporary_leave(frame):
            raise CurrencyWarsUnavailable("暂时离开和结束对局按钮未能区分，保留当前现场")
        frame = self._click_to(frame, temporary_leave, returned, "未确认暂时离开后的货币战争存档入口",
                               seconds=20, attempts=1)
        if frame.page != Page.MODES:
            frame = self._mode_menu(self._homepage(frame), resume_match=True)
        return self._resume_saved_match(frame)

    def _can_resume_reward(self, frame):
        allow = getattr(self.autonomous_strategy, "allows_reward_resume", None)
        return (self.autonomous_dialogs and frame.page == Page.CHOICE and frame.choice in ui.S2_REWARD_TOOLS
                and allow is not None and allow(frame.choice, frame.stage, self.mode))

    @staticmethod
    def _saved_reveal_ready(frame):
        return (frame.page == Page.REVEAL and
                (frame.stage and frame.reveal_kind == "奇遇说明"
                 or frame.reveal_button() and frame.has("强敌来袭", area=(845, 330, 1350, 500))))

    @staticmethod
    def _choice_board_return(frame):
        if frame.page == Page.CHOICE and frame.choice in ("补给阶段", "遭遇节点"):
            return ui.point(frame.find("返回备战界面", area=(1620, 30, 1920, 104)))
        return None

    @staticmethod
    def _garden_board_return(frame):
        if frame.page == Page.GARDEN and frame.stage:
            area = (377, 509, 610, 570)
            if fold := frame.find("收起", area=area, contains=True):
                return ui.point(fold)
            if frame.read_local(area) == "收起":
                return 498, 536
        return None

    @staticmethod
    def _node_result_ready(frame):
        return (frame.page == Page.NODE_RESULT and frame.has("小队生命值", area=(550, 460, 1000, 620), contains=True)
                and frame.find("继续挑战", area=ui.RESULT_BUTTON) is not None)

    def _resume_saved_match(self, frame, *, expected_mode=None):
        def resume_button(f, mode):
            if f.page == Page.MODES and f.menu_mode in ui.MODE_NAMES and (mode is None or f.menu_mode == mode):
                return f.find(*ui.CONTINUE_MATCH, area=ui.BOTTOM_RIGHT)

        if resume_button(frame, expected_mode) is None:
            try:
                frame = self._expect(
                    lambda f: resume_button(f, expected_mode) is not None, 10,
                    "入画奇航模式菜单没有可确认的续局入口，保留对局",
                )
            except CurrencyWarsReadTimeout as error:
                if self.verify_saved_mode:
                    raise CurrencyWarsUnavailable("未确认未完成对局的博弈模式或续局入口，已保留原存档") from error
                raise
        mode = frame.menu_mode
        self._set_strategy_for_mode(mode, confirmed=True)

        def continue_match():
            self.mode = mode
            self.mode_confirmed = True
            log.info(f"继续{ui.MODE_NAMES[mode]}存档，使用当前配置的阵容策略")
        return self._click_to(
            frame, lambda f: ui.point(resume_button(f, mode)),
            lambda f: self.mode_confirmed and self._accept_recovered_match(f),
            "未确认恢复入画奇航对局", seconds=25, attempts=3, before_click=continue_match,
        )

    def _recovery_input_wait(self):
        self._check_budget()
        remaining = CAPTURE_SECONDS if self.deadline is None else self.deadline - time.monotonic()
        return input_wait_limit(min(CAPTURE_SECONDS, remaining), deadline=self.deadline)

    def _send_recovery_escape(self, _, *, mark_sent=None):
        with self._recovery_input_wait():
            return self._press_key("esc", mark_sent=mark_sent)

    def _settle_saved_match(self, frame, *, current_match=False):
        if self.verify_saved_mode and current_match and (not self.mode_confirmed or self.mode not in ui.MODE_NAMES):
            raise CurrencyWarsUnavailable("局内模式未确认，禁止结束对局并保留现场")
        if self.verify_saved_mode and not current_match and frame.page == Page.END_MATCH_CONFIRM:
            raise CurrencyWarsUnavailable("未从存档入口核实模式，保留当前结算提示")
        log.info("结束未完成的货币战争对局并核对结算")
        confirmation_attempted = False
        continuation_context = None

        def menu_ready(f):
            return (f.page == Page.MODES and not f.unfinished_match
                    and f.find(*ui.MODE_ENTRIES, area=ui.BOTTOM_RIGHT) is not None)

        def settled(f):
            return f.page in (Page.MATCH_RESULT, Page.HOME) or menu_ready(f)

        def original_match_visible(f):
            if f.page == Page.BOARD:
                return self._restartable_board(f)
            return (f.page in ACTIVE_PAGES - {Page.MATCH_RESULT}
                    or f.page == Page.MODES and f.find(*ui.CONTINUE_MATCH, area=ui.BOTTOM_RIGHT) is not None)

        def locate_confirmation(f):
            if current_match and (self.result is not None or not self._native_exit_prompt(f)):
                return None
            if self.verify_saved_mode and not current_match and self._native_exit_prompt(f):
                return None
            button = f.end_match_confirm()
            return (button.point,) if button else None

        def confirmation_advanced(f):
            if settled(f):
                return True
            if current_match and f.page in (Page.BATTLE, Page.NODE_RESULT):
                self._abandon_pending = False
                return True
            # 局内弹窗在确认前消失时，交回原局处理已推进的新画面。
            return (current_match and not self._abandon_pending
                    and (f.page in ACTIVE_PAGES | {Page.MODES, Page.RANK}
                         or f.page == Page.END_MATCH_CONFIRM and not self._native_exit_prompt(f)))

        def stable_original(f):
            nonlocal continuation_context
            context = f.action_context if original_match_visible(f) else None
            stable = context is not None and context == continuation_context
            continuation_context = context
            if stable:
                self._abandon_pending = False
            return stable

        def settled_or_original(f):
            # 等待放弃回执用尽后，再核对仍然存在的对局，避免把结算动画中的棋盘当作恢复。
            return confirmation_advanced(f) or current_match and stable_original(f)

        def mark_confirmation():
            nonlocal confirmation_attempted
            confirmation_attempted = True

        def confirm(f, target, *, mark_sent):
            if current_match:
                with self._recovery_input_wait():
                    delivered = self._tap(f, target, before_click=mark_confirmation, mark_sent=mark_sent)
            else:
                delivered = self._tap(f, target, before_click=mark_confirmation, mark_sent=mark_sent)
            if current_match and delivered is True:
                self._abandon_pending = True
            return delivered

        pages_left = MAX_SETTLEMENT_PAGES
        try:
            if current_match and not self._abandon_pending and not self._native_exit_prompt(frame):
                return frame
            if frame.page not in {Page.MODES, Page.END_MATCH_CONFIRM} | ACTIVE_PAGES:
                frame = self._mode_menu(self._homepage(frame))
            if frame.page == Page.MODES and frame.unfinished_match:
                saved_mode = frame.menu_mode
                if self.verify_saved_mode and saved_mode not in ui.MODE_NAMES:
                    raise CurrencyWarsUnavailable("存档模式未确认，已停止结算并保留原存档")
                frame = self._click_to(
                    frame, lambda f: ui.point(f.end_match_button())
                    if not self.verify_saved_mode or (f.page == Page.MODES and f.unfinished_match
                                                      and f.menu_mode == saved_mode) else None,
                    lambda f: f.page == Page.END_MATCH_CONFIRM or settled(f),
                    "未确认旧对局的结束提示", seconds=10, attempts=2,
                )
            if frame.page == Page.END_MATCH_CONFIRM:
                if not current_match and self.verify_saved_mode and self._native_exit_prompt(frame):
                    raise CurrencyWarsUnavailable("存档入口与局内退出提示不符，停止结算")
                try:
                    frame = self._action(
                        frame, locate_confirmation, confirm, confirmation_advanced,
                        "未确认旧对局已结束", seconds=25, attempts=1,
                    )
                except CurrencyWarsReceiptTimeout:
                    frame = self._expect(settled_or_original, 10, "未确认旧对局已结束")
            if current_match and not self._abandon_pending:
                return frame
            if not settled(frame):
                frame = self._expect(settled, 10, "未确认旧对局已结束")
            result_seen = frame.page == Page.MATCH_RESULT
            while frame.page == Page.MATCH_RESULT and pages_left > 0:
                if current_match and self.result is not None:
                    return frame
                frame = self._result_page(frame, ending_saved_match=True)
                pages_left -= 1
            if current_match and self.result is not None:
                return frame
            if frame.page == Page.HOME:
                frame = self._mode_menu(frame)
            if not menu_ready(frame):
                def menu_or_original(f):
                    return (menu_ready(f) or current_match
                            and (self.result is not None or not result_seen and stable_original(f)))

                frame = self._expect(menu_or_original, 10, "未确认旧对局结算完成和新开局入口")
                if current_match and (not self._abandon_pending or self.result is not None):
                    return frame
            log.info("旧对局结算已完成，准备按设置开新局")
            return frame
        except CurrencyWarsTerminalError:
            raise
        except Exception as error:
            if confirmation_attempted or frame.page in ACTIVE_PAGES:
                raise CurrencyWarsUnavailable(f"旧对局结算待核对，保留当前现场：{error}") from error
            raise

    @staticmethod
    def _native_exit_prompt(frame):
        return frame.page == Page.END_MATCH_CONFIRM and frame.end_match_confirm_area == ui.END_ACTIVE_MATCH_CONFIRM_BUTTON

    def _restart_match(self, frame, *, can_exit, recovered=None, start_new=True, owns_exit_prompt=False,
                       require_same_origin=False):
        """核对局内退局回执，返回当前画面和原局是否已放弃。"""
        location = frame.stage or frame.page.value
        in_match = self.in_match
        self.in_match = True
        escape_sent = owns_exit_prompt

        def advanced(f):
            # 冲突棋盘的证据只用于当前 ESC：输入前有任何不同/不可读帧，先把现场交回原局。
            if require_same_origin and not escape_sent and not can_exit(f):
                return True
            return (f.page in {Page.END_MATCH_CONFIRM, Page.MATCH_RESULT, Page.HOME, Page.MODES, Page.RANK}
                    or recovered is not None and recovered(f))

        def escape(f, *, mark_sent):
            nonlocal escape_sent
            pressed = self._send_recovery_escape(f, mark_sent=mark_sent)
            escape_sent |= pressed is True
            return pressed

        try:
            if not advanced(frame):
                frame = self._action(
                    frame, lambda f: () if can_exit(f) else None, escape, advanced,
                    "按 ESC 后未确认货币战争退出或结算界面", seconds=8, attempts=2,
                )
            if not escape_sent or not self._native_exit_prompt(frame) or self.result is not None:
                return frame, False

            frame = self._settle_saved_match(frame, current_match=True)
            if not self._abandon_pending or self.result is not None:
                return frame, False
            # 旧局已结束。新局仍由现有入场回执开始记录结果。
            self._abandon_pending = False
            self.in_match = False
            self.mode_confirmed = False
            if not start_new:
                return frame, True
            if (reopened := self._enter_with_recovery(frame, resume=False)) is not None:
                return reopened, True
            raise CurrencyWarsUnavailable(f"{location} 旧对局已结束，未确认新对局成功进入")
        except CurrencyWarsRecoverable as error:
            raise CurrencyWarsUnavailable(f"{location} 货币战争重开未完成：{error}") from error
        finally:
            self.in_match = in_match
            self._abandon_pending = False

    def _cancel_end_match(self, frame):
        if not self._native_exit_prompt(frame):
            return self._go_back(frame, Page.MODES)
        try:
            return self._action(
                frame, lambda f: () if self._native_exit_prompt(f) else None, self._send_recovery_escape,
                lambda f: f.page in ACTIVE_PAGES, "未确认取消局内退局并返回原局", seconds=10, attempts=2,
            )
        except CurrencyWarsRecoverable as error:
            raise CurrencyWarsUnavailable("多次尝试后仍无法取消局内退局弹窗，已保留当前现场") from error


    def _start_match_callback(self, frame):
        # 先读最终职级，只有「开始对局」实际派发后才交给新局。续局不取上局的数量。
        expected = frame.rank_affixes if self.track_enemy_affixes or self._dangerous_affixes else None

        def start_match():
            self._start_match_sent = True
            self.mode_confirmed = True
            self._set_strategy_for_mode(self.mode, confirmed=True)
            self._pending_affix_count = expected

        return start_match

    def _reset_enemy_affixes(self):
        self.enemy_affixes = EnemyAffixes(self._pending_affix_count if self._start_match_sent else None)
        self._check_dangerous_opening = bool(self._dangerous_affixes and self.enemy_affixes.expected)
        self._opening_danger_hits = None
        self._pending_affix_count = None

    def _decide_opening_restart(self, active):
        # 仅用开局预览中核实的生效词条。后续投资和洗词条只更新 enemy_affixes.active。
        if not self._check_dangerous_opening or self._opening_danger_hits is not None:
            return
        self._opening_danger_hits = tuple(name for name in (active or ()) if name in self._dangerous_affixes)
        if active is None:
            log.warning("[危险词条] 开局预览未核全，保留当前对局，不自动重开")
        elif self._opening_danger_hits:
            log.info(f"[危险词条] 开局预览命中「{'、'.join(self._opening_danger_hits)}」，待 1-1 备战稳定后重开")
        else:
            log.info("[危险词条] 开局预览未命中，继续本局")

    def _check_opening_affixes(self, frame):
        # 预览和投资页不发 ESC。只在新局第一次稳定备战时执行一次预览决定。
        if not self._check_dangerous_opening:
            return
        self._check_dangerous_opening = False
        if not self._start_match_sent or frame.stage != "1-1" or frame.page != Page.BOARD:
            return
        hits = self._opening_danger_hits
        if not hits:
            if hits is None:
                self._run_log.issue("开局预览", frame, "词条无法核对")
                log.warning("[危险词条] 未读取开局预览，保留当前对局，不自动重开")
            return
        reason = f"命中危险词条「{'、'.join(hits)}」"
        if not self._restartable_board(frame):
            raise CurrencyWarsUnavailable(f"1-1 {reason}，无法核实备战棋盘，已保留现场")
        raise DangerousOpening(frame, reason)

    def _launch(self, frame, resume):
        if frame.page == Page.END_MATCH_CONFIRM:
            if self._native_exit_prompt(frame) and not resume:
                raise CurrencyWarsError("当前存在进行中的货币战争对局，请使用「货币战争中途接管」继续")
            frame = self._cancel_end_match(frame)
            if frame.page in ACTIVE_PAGES:
                return frame
        if frame.page != Page.RANK:
            frame = self._mode_menu(frame)
            if resume:
                return self._resume_saved_match(frame)
        elif resume:
            raise CurrencyWarsError("入画奇航模式菜单没有可确认的未完成对局")
        frame = self._rank_page(frame)
        if frame.page == Page.MODES:
            if self.verify_saved_mode and frame.menu_mode not in ui.MODE_NAMES:
                raise CurrencyWarsUnavailable("未确认未完成对局的博弈模式，已保留原存档")
            action = cfg.get_value("currencywars_unfinished_match", "restart")
            if action != "restart":
                if action != "resume":
                    self._run_log.issue("存档", frame, "未完成对局设置无法识别")
                    log.warning("未完成对局设置无法识别，继续当前存档")
                return self._resume_saved_match(frame)
            frame = self._rank_page(self._settle_saved_match(frame))
            if frame.page != Page.RANK:
                raise CurrencyWarsUnavailable("旧对局结算后仍有未完成进度，保留当前现场")
        try:
            frame = self._select_rank(frame)
        except CurrencyWarsTerminalError:
            raise
        except Exception as error:
            current = self.frame
            if current is None or current.page != Page.RANK or current.rank_mode != self.mode:
                raise
            log.warning(f"职级调整未完成，沿用当前选择继续开局：{error}")
            frame = current

        def start_button(f):
            if f.page == Page.RANK and f.rank_mode == self.mode:
                button = f.find("开始对局", area=ui.BOTTOM_RIGHT)
                if button is not None:
                    return button.point
            return None

        def entered(f):
            if self._start_match_sent and f.page == Page.MATCH_RESULT:
                return self._accept_recovered_match(f)
            return f.page in PLAY_PAGES - {Page.MATCH_RESULT, Page.NODE_RESULT, Page.BATTLE}

        return self._click_to(
            frame, start_button, entered, "未确认开局。请检查是否存在未完成对局",
            seconds=24, attempts=3, retry_after=5, before_click=self._start_match_callback(frame),
        )

    @staticmethod
    def _can_take_over(frame, *, resume):
        return resume and frame.page in ACTIVE_PAGES

    def _enter_match(self, frame, *, resume, weekly_entry=False):
        if self._can_take_over(frame, resume=resume or self.mode_confirmed):
            return frame
        if self.result is not None:
            return self._homepage(frame, keep_weekly=weekly_entry)
        if self.mode_confirmed and (
                not self._start_match_sent or frame.page != Page.RANK or frame.rank_mode != self.mode):
            # 开局或续局请求已发出，沿用已确认的模式核对存档。
            if frame.page != Page.MODES:
                frame = self._mode_menu(self._homepage(frame), resume_match=True)
            if frame.page in ACTIVE_PAGES:
                return frame
            return self._resume_saved_match(frame, expected_mode=self.mode)
        if not resume and not self.mode_confirmed and not self._start_match_sent:
            frame = self._finish_previous_results(frame)
        if weekly_entry:
            return self._homepage(frame, keep_weekly=True, autotry=not resume)
        if (frame.page not in (Page.MODES, Page.RANK, Page.END_MATCH_CONFIRM)
                or self._native_exit_prompt(frame) and not resume):
            frame = self._homepage(frame, autotry=not resume)
        if frame.page == Page.RANK and (resume or frame.rank_mode not in (None, self.mode)):
            frame = self._go_back(frame, Page.MODES)
        return self._launch(frame, resume)

    def _enter_with_recovery(self, frame, *, resume, weekly_entry=False, loop=False):
        self._start_match_sent = False
        for attempt in range(MAX_ENTRY_ATTEMPTS):
            try:
                return self._enter_match(frame, resume=resume, weekly_entry=weekly_entry)
            except FATAL_GAME_ERRORS:
                raise
            except Exception as error:
                last_error = str(error)
                self._run_log.issue("入口重读", self.frame, error, attempt=attempt + 1)
                log.warning(f"货币战争入口暂未推进（{attempt + 1}/{MAX_ENTRY_ATTEMPTS}）：{error}")
                time.sleep(1)
                frame = self._observe()
        if self._can_take_over(frame, resume=resume or self.mode_confirmed):
            return frame
        if frame.page in (Page.UNKNOWN, Page.CONFLICT):
            raise CurrencyWarsUnavailable("多次复核后仍无法确认货币战争入口，保留当前现场")
        if loop:
            raise CurrencyWarsUnavailable(
                f"货币战争入口连续 {MAX_ENTRY_ATTEMPTS} 次未推进，已停止循环并保留现场：{last_error}")
        self._run_log.issue("入口", frame, last_error)
        log.warning("暂未确认可进入的货币战争对局，保留当前游戏画面")
        return None

    def _on_match_result(self, frame):
        """记录游戏整局胜败画面。"""

    def _accept_recovered_match(self, frame):
        self._record_match_result(frame)
        return frame.page in ACTIVE_PAGES

    def _reset_board_tracking(self):
        self._gear_marks = {}
        self._gear_corrections = {}
        self._failed_gear_reads = {}
        self._empty_equip_result = None
        self._sold_slots = {}
        self._box_assets = None
        self._pending_equipment = None
        self._unsent_equipment = Counter()
        self._paused_wears = set()
        self._paused_recommendations = set()
        self._recommendation_stage = None
        self._loadout_transfers: list[_LoadoutTransfer] = []
        self._pending_consumables = set()
        self._inventory_frame = None
        self._observed_loadout = None
        self._supply_assets = None
        self._pending_supply = []
        self._unconfirmed_dialog = None
        self._dialog_sequence = 0
        self._reward_events = []
        self._recruit_events = []
        self._pending_reward_items = Counter()
        self._reward_inventory_before = None
        self._encounter_refreshes = set()
        self._reward_nodes = set()
        self._shop_batch_marks = {}
        self._automatic_batches = Counter()
        self._experience_dispatches = Counter()
        self._experience_prices = {}
        self._experience_gains = {}
        self._rail_boards = {}
        self._rail_attempts = set()
        self._withdrawals = set()
        self._special_sales = set()
        self._pending_move_check: PendingMove | None = None
        self._dispatching_move = None
        self._blocked_orb_space = {}
        self._orb_attempts = Counter()
        self._projector_rechecks = Counter()
        self.star_review = StarReview(self.independent_three_star) if self.independent_three_star else None
        self._blade_checks = set()
        self._projector_replans = set()
        self._halo_review_stage = None
        self._halo_review_end = 0
        self._halo_rereads = 0
        self._move_dispatched = False
        self._move_face = None
        self._move_dialog_slots = ()
        self._unsent_move_interrupts = Counter()
        self.confirmed_copies = {}
        self._star_history = {}
        self._changed_copies = set()
        self._copy_deltas = Counter()
        self._local_star_reads = {}
        self._unknown_reviews = {}
        # 上次核实的卡位只用于比较增减。不能用它补全操作后的星级。
        self._copy_basis = {}
        self._pending_departures = {}
        self._board_names = None
        self._pending_recruits = Counter()
        self._opening_checked = False
        self._opening_unsettled = False
        self._release_move()
        self._deployment_retries = Counter()
        self._failed_layouts = set()

    _card_name = staticmethod(employee_name)
    _copy_count = staticmethod(copy_count)

    def _record_recruits(self, source, names):
        # 弹窗已转场，只能证明作出了选择。连续聘用时用于排序，不能作为已到账的持牌。
        chosen = [self._card_name(n) for n in names if n and n not in cw.SPECIAL | cw.NON_CHARACTERS
                  and n not in ("角色未辨认", "补给卡片", "奖励卡片")]
        self._pending_recruits.update(chosen)
        if chosen:
            log.info(f"{source}已选{'、'.join(chosen)}，仅供连续选人排序")

    def _record_purchase(self, board, offer):
        name = self._card_name(offer.name)
        self._change_copies(name, 3 ** (offer.stars - 1), board)

    def _settle_opening_cards(self, frame):
        """开局提示结束后，首轮操作前等待初始角色落位。"""
        if self._opening_checked or frame.stage != "1-1" or frame.page != Page.BOARD or not frame.capacity:
            return frame
        self._opening_checked = True
        if frame.capacity[0] or frame.shop_open:
            return frame

        def occupied(f):
            return tuple(s.point for s in f.bench_slots() if s.occupied and not s.blocked)

        prior = occupied(frame)

        def settled(f):
            nonlocal prior
            if f.page != Page.BOARD or f.stage != "1-1" or f.capacity != frame.capacity:
                return True
            current = occupied(f)
            ready = current and current == prior
            prior = current
            return ready

        fresh = self._wait(settled, 5)
        if fresh is None:
            self._run_log.issue("初始持牌", self.frame, "备战席尚未稳定")
            log.warning("1-1 初始备战席尚未稳定，初始持牌量待核实")
            self._opening_unsettled = True
            return self.frame or frame
        return fresh

    def _change_copies(self, name, delta, board=None, *, source="商店购买"):
        """只在操作有回执时记账。合星可能换格，不能把旧星级补给新卡。"""
        name = self._card_name(name)
        count = self.confirmed_copies.get(name)
        if board is not None:
            cards = {s.point: s.unit.stars for s in board.slots if s.unit and not s.blocked
                     and not s.fixed_partner and self._card_name(s.unit.name) == name}
            if count is None and not self._opening_unsettled and not any(
                    s.occupied and not s.blocked and not s.unit for s in board.slots):
                count = self._copy_count(tuple(cards.values()))
            if count is not None and self._copy_count(tuple(cards.values())) == count:
                self._copy_basis[name] = cards
        after = count + delta if count is not None and delta is not None else None
        self._expect_copies(name, after, delta=delta)
        reason = source if delta and delta > 0 else "数量待核对" if delta is None else "出售"
        change = f"总数待核实，已确认净变化{self._copy_deltas[name]:+d}" if name in self._copy_deltas else f"{count}→{after}"
        log.info(f"{board.stage if board else self._run_log.stage} [持牌变化] {name} {change}，{reason} {delta}")

    def _expect_copies(self, name, count, *, delta=None):
        self._star_history.pop(name, None)
        self._pending_departures.pop(name, None)
        self._local_star_reads.pop(name, None)
        if count is None and delta is not None:
            # 购买前有未识别卡时只知道增减量，不能将它当作持牌总数。
            self._copy_deltas[name] += delta
        else:
            self._copy_deltas.pop(name, None)
        if count is not None and count >= 0:
            self.confirmed_copies[name] = count
            self._changed_copies.add(name)
        else:
            self.confirmed_copies.pop(name, None)
            self._changed_copies.discard(name)
            self._copy_basis.pop(name, None)

    def _record_landing(self, source, target):
        name = self._card_name(source.unit.name)
        self._local_star_reads.pop(name, None)
        self._pending_departures.pop(name, None)
        old = self._star_history.get(name)
        if old is not None:
            if source.point in old and old[source.point] == source.unit.stars and target.point not in old:
                old[target.point] = old.pop(source.point)
                self._copy_basis[name] = old.copy()
            else:
                self._star_history.pop(name)

    def _copy_correction(self, name, current, expected, slots):
        """只比较确认过的卡位与本次实盘。返回变化原因、待核实身份及需加强复核的星标。"""
        prior = self._copy_basis.get(name, {})
        count = self._copy_count(tuple(current.values()))
        before = self._copy_count(tuple(prior.values()))
        if count is None or before is None or count == expected or self.held_deployment or self.deployment_moves:
            return None
        if name in self._changed_copies and (count < expected or expected <= before):
            # 旧画面不能撤销刚确认的购买、投影或出售。
            return None
        missing = prior.keys() - current.keys()
        if missing:
            if any(p not in slots or slots[p].blocked or slots[p].fixed_partner for p in missing):
                return None
            if any(s.occupied and s.blocked and not s.fixed_partner and not s.unit for s in slots.values()):
                return None

        if count < expected:
            # 原位降星、移动后少卡、只读到部分卡位均不能证明离场。
            if not missing or any(prior.get(p) != n for p, n in current.items()):
                return None
            replaced = tuple(p for p in missing if slots[p].occupied)
            if any(not slots[p].unit or slots[p].unit.name in cw.SPECIAL | cw.NON_CHARACTERS
                   or self._card_name(slots[p].unit.name) == name for p in replaced):
                return None
            return ("角色替换" if replaced else "确认离场"), (*current, *sorted(missing)), ()

        if not missing and all(current[p] == n for p, n in prior.items()):
            added = current.keys() - prior.keys()
            if added:
                return "新增独立卡位", tuple(current), tuple(p for p in added if current[p] > 1)

        # 同名卡减少且总量恰好多一张，可由一次普通三合一或连锁合星解释。
        if (count == before + 1 and len(current) < len(prior)
                and all(not slots[p].occupied for p in missing)
                and all(tuple(current.values()).count(n) < 3 for n in (1, 2))):
            return "新增后合星", tuple(current), ()

        # 没有合星结构佐证的升星，必须在关闭详情后的棋盘上重新核对清晰的星标。
        if (any(slots[p].occupied for p in missing)
                or any(current[p] < prior[p] for p in current.keys() & prior.keys())):
            return None
        raised = tuple(p for p, star in current.items() if star > prior.get(p, 1))
        if raised:
            return "实盘升星", tuple(current), raised
        return None

    def _review_unknown_bench(self, frame, board):
        """下次读盘只重开影响持牌核实的未知格。同一格同一肖像只补读一次。"""
        if self.held_deployment or self.deployment_moves:
            return
        for slot in board.slots:
            if (slot.zone != "bench" or not slot.occupied or slot.blocked or slot.fixed_partner or slot.unit):
                continue
            key = slot.zone, slot.index
            entry = self.slot_cache.get(key)
            if entry is None or entry[1] is not None:
                continue
            prior = self._unknown_reviews.get(key)
            if prior is not None and frame.slot_portrait_matches(slot.point, prior):
                continue
            self._unknown_reviews[key] = frame.slot_mark(slot.point).copy()
            self.slot_cache.pop(key, None)
            self._run_log.issue("备战席", frame, f"{slot.point} 角色未识别")
            log.info(f"{board.stage} 持牌核对受阻，下次读盘复核备战席{slot.index + 1}的未知角色")

    @measured("星级复核")
    def _verify_board_stars(self, frame, board, *, require_pair=None, skip_name=None, detail_identities=None):
        """一次读盘的异常卡共用两帧。只在完整棋盘核对，局部读盘不能推算持牌量。"""
        departures, self._pending_departures = self._pending_departures, {}
        next_departures = {}
        groups = {}
        locked = set()
        for s in board.slots:
            if not s.occupied or not s.unit or not s.unit.name or s.unit.name in cw.SPECIAL | cw.NON_CHARACTERS:
                continue
            name = self._card_name(s.unit.name)
            if s.blocked or s.fixed_partner or name == skip_name:
                locked.add(name)
            else:
                groups.setdefault(name, []).append(s)
        for name in locked:
            groups.pop(name, None)
        history = self._star_history
        pending, samples, resolved = set(), {}, {}
        slots = {s.point: s for s in board.slots}
        complete = bool(slots) and all(not s.occupied or s.blocked or s.fixed_partner or s.unit and s.unit.name
                                       for s in board.slots)
        missing = self.confirmed_copies.keys() - groups.keys() - locked
        expected_counts = self.confirmed_copies.copy()
        # 上次已经在场但星级待核实的角色不能按原有零张处理，尤其是商店否定三星后。
        if complete and self._board_names is not None:
            for name in groups.keys() - self._board_names:
                expected_counts.setdefault(name, 0)
        # 上次完整读盘后出现的新卡，此时只能确认可见卡位的星级。即使有购买回执，
        # 也无法排除未知格中有同名副本。单卡证据与总量账本隔离。
        local_only = {name for name in groups if not complete and name not in expected_counts
                      and (name in self._copy_deltas or self._board_names is not None and name not in self._board_names)}
        cached, self._local_star_reads = self._local_star_reads, {}
        # 整组没读到时仍保留历史。只有原卡位能在本次棋盘中逐一查到，才可核实离场。
        if complete:
            for name in missing:
                prior = self._copy_basis.get(name)
                if (self.confirmed_copies[name] and prior and prior.keys() <= slots.keys()
                        and name not in self._changed_copies):
                    groups[name] = []
        for name, cards in groups.items():
            stars = tuple(s.unit.stars for s in cards)
            samples[name] = [stars]
            count = self._copy_count(stars)
            prior = history.get(name)
            if name in local_only:
                previous = cached.get(name)
                if (previous and previous[0] == board.stage and previous[1] == stars
                        and tuple(previous[2]) == tuple(s.point for s in cards)
                        and all(frame.slot_portrait_matches(p, mark) for p, mark in previous[2].items())):
                    self._local_star_reads[name] = previous
                else:
                    pending.add(name)
                continue
            if (name == require_pair or name in self._copy_deltas or None in stars
                    or count is not None and count > 9 and name != self.independent_three_star and not prior
                    or count is not None and (not self._valid_copy_count(name, count, stars)
                                              or expected_counts.get(name, count) != count)
                    or prior and prior != dict(zip((s.point for s in cards), stars))):
                pending.add(name)
            else:
                resolved[name] = stars

        if not complete and (pending or local_only):
            self._review_unknown_bench(frame, board)
        corrections = {}
        if pending:
            def layout(slots):
                return [(s.zone, s.index, s.point, s.occupied, s.blocked) for s in slots]

            # 详情页可能额外确认锁定或伙伴，连续帧只比较画面能直接观察到的状态。
            initial = layout(frame.slots()) if any(s.blocked for s in board.slots) else layout(board.slots)
            check_points = {s.point for name in pending for s in groups[name]}
            for name in pending:
                check_points.update(p for p in self._copy_basis.get(name, {}) if p in slots and slots[p].occupied
                                    and not slots[p].blocked)
            marks = {p: frame.slot_mark(p) for p in check_points}

            def unchanged(f):
                return (f.page == Page.BOARD and f.stage == board.stage
                        and f.capacity == (board.used, board.capacity) and layout(f.slots()) == initial
                        and all(f.slot_portrait_matches(p, mark) for p, mark in marks.items()))

            for attempt in range(2):
                self._run_log.count("星级复核")
                fresh = self._observe()
                if not unchanged(fresh):
                    self._run_log.issue("星级复核", fresh, f"{board.stage} 棋盘或肖像变化")
                    log.info(f"{board.stage} 星级复核期间页面、棋盘或肖像变化，作废原读盘")
                    return fresh, None
                frame = fresh
                for name in tuple(pending):
                    stars = tuple(self._card_stars(frame, s) for s in groups[name])
                    previous = samples[name][-1]
                    samples[name].append(stars)
                    count = self._copy_count(stars)
                    log.info(f"{board.stage} [星级取帧] {name} {attempt+1}/2，"
                             f"卡位{tuple(s.point for s in groups[name])}，初读{samples[name][0]}，"
                             f"复核{stars}，折合{count}，原持牌{expected_counts.get(name)}")
                    if (None in stars or count is not None
                            and (count < self._copy_deltas[name] or not self._valid_copy_count(name, count, stars))):
                        continue
                    if name in local_only:
                        # 必须三帧一致；高星另核图案，不用推测的总数补星或判定合星。
                        if (len(samples[name]) == 3 and len(set(samples[name])) == 1
                                and count is not None
                                and stars.count(1) < 3 and stars.count(2) < 3
                                and all(n == 1 or frame.card_star_pattern_matches(s, n)
                                        for s, n in zip(groups[name], stars))):
                            portraits = {s.point: marks[s.point].copy() for s in groups[name]}
                            self._local_star_reads[name] = board.stage, stars, portraits
                            pending.remove(name)
                            log.info(f"{board.stage} {name}单卡星级{stars}已核实，仅用于调位，持牌总数待核对")
                        continue
                    # 首次接管、购买回执和已有持牌相符时，也不能单凭星级读数确认超额副本。
                    if count is not None and count > 9 and name != self.independent_three_star:
                        continue
                    if name == require_pair and stars != previous:
                        continue
                    expected = expected_counts.get(name)
                    if count is not None and expected not in (None, count):
                        continue
                    prior = history.get(name, {})
                    if stars != previous and any(prior.get(s.point, n) != n for s, n in zip(groups[name], stars)):
                        continue
                    resolved[name] = stars
                    pending.remove(name)
                if not pending:
                    break

            # 额外取帧到此为止。仅当三帧一致且有增减依据时，重新点开详情核对身份。
            verified = set()
            for name in sorted(pending):
                reads = samples[name]
                if not complete or len(reads) != 3 or len(set(reads)) != 1:
                    continue
                stars = reads[0]
                count = self._copy_count(stars)
                if count is None or count < self._copy_deltas[name] or not self._valid_copy_count(name, count, stars):
                    continue
                current = dict(zip((s.point for s in groups[name]), stars))
                expected = expected_counts.get(name)
                surplus = count > 9 and name != self.independent_three_star
                if expected is None or expected == count:
                    if not surplus or self.held_deployment or self.deployment_moves:
                        continue
                    correction = "三星与额外副本", tuple(current), ()
                else:
                    correction = self._copy_correction(name, current, expected, slots)
                if not correction:
                    continue
                reason, points, raised = correction
                if surplus:
                    raised = set(raised) | {p for p, star in current.items() if star == 3}
                if any(not frame.card_star_pattern_matches(slots[p], current[p]) for p in raised):
                    continue
                if any(not slots[p].occupied for p in points):
                    # 单次漏读不能销账。两次独立的完整读盘都要看到相同空位和剩余卡牌。
                    signature = (board.stage, board.used, board.capacity, tuple(sorted(current.items())),
                                 tuple((p, slots[p].unit.name if slots[p].occupied else "") for p in points))
                    if departures.get(name) != signature:
                        next_departures[name] = signature
                        log.info(f"{board.stage} {name}原位变空，保留{expected}张，等待下一次完整读盘")
                        continue
                for point in points:
                    if point in verified or not slots[point].occupied:
                        continue
                    slot = slots[point]
                    # 仅省去本次读盘刚核实过的新卡详情。三帧星级、整盘布局和高星图案仍须通过。
                    identity = detail_identities.get(point) if detail_identities else None
                    if (identity is not None and reason == "新增独立卡位" and not surplus
                            and name != require_pair and point not in self._copy_basis.get(name, {})
                            and identity.name == slot.unit.name and self._cached_identity(frame, slot) is identity
                            and frame.slot_portrait_matches(point, identity.mark)):
                        verified.add(point)
                        continue
                    detail = self._open_detail(frame, slot, check_portrait=True)
                    if detail.page != Page.DETAIL:
                        if detail.page == Page.PARTNER_DETAIL:
                            detail = self._close_detail(detail)
                        return detail, None
                    actual = detail.employee_name(local=True)
                    locked_now = slot.zone == "bench" and detail.employee_deployment_locked()
                    frame = self._close_detail(detail)
                    if not unchanged(frame):
                        return frame, None
                    if locked_now or not actual or self._card_name(actual) != self._card_name(slot.unit.name):
                        key = slot.zone, slot.index
                        self.slot_cache.pop(key, None)
                        self.moved_identities.pop(key, None)
                        self._run_log.issue("持牌详情", detail, f"{slot.point} 预期{name}，实读{actual}")
                        log.warning(f"{board.stage} {name}纠正持牌前详情不符，{slot.zone}{slot.index+1}读到{actual}")
                        if locked_now or actual:
                            return frame, None
                        break
                    verified.add(point)
                else:
                    if any(not frame.card_star_pattern_matches(slots[p], current[p]) for p in raised):
                        log.warning(f"{board.stage} {name}升星后星标不清晰，保留{expected}张")
                        continue
                    resolved[name] = stars
                    corrections[name] = reason

        updates = {}
        for name, cards in groups.items():
            points = [s.point for s in cards]
            reads = samples[name]
            stars = resolved.get(name)
            if name in local_only:
                history.pop(name, None)
                if name not in self._local_star_reads:
                    self._run_log.issue("单卡星级", frame, f"{name} 读数{reads}")
                    log.warning(f"{board.stage} {name}单卡星级未核实，读数{reads}，持牌净变化{self._copy_deltas[name]}")
                for slot in cards:
                    local = slot.unit.stars if name in self._local_star_reads else None
                    cleared = self._set_slot_stars(slot, None)
                    updates[slot.point] = replace(cleared, unit=replace(cleared.unit, local_stars=local))
                continue
            if stars is None:
                prior = history.get(name, {})
                if (name != require_pair and set(points) == prior.keys()
                        and self.confirmed_copies.get(name) is not None
                        and self._copy_count(tuple(prior.values())) == self.confirmed_copies[name]
                        and all(n in (None, prior[p]) for row in reads for p, n in zip(points, row))):
                    stars = tuple(prior[p] for p in points)
                    log.info(f"{board.stage} {name}星标遮挡，同卡历史补全为{stars}")
                else:
                    # 单卡缺失不抹去同名的其他已核实副本。总数冲突时整组待核实。
                    stable = tuple(col[0] if len(set(col)) == 1 else None for col in zip(*reads))
                    stars = stable if None in stable and name not in self._changed_copies else (None,) * len(cards)
                    if name not in next_departures:
                        self._run_log.issue("星级", frame, f"{name} 读数{reads}，预期{expected_counts.get(name)}张")
                        log.warning(f"{board.stage} {name}星级复核未确认，读数{reads}，预期{expected_counts.get(name)}张")
            elif name in corrections:
                log.info(f"{board.stage} {name}持牌纠正 {expected_counts.get(name)} → {self._copy_count(stars)} 张，"
                         f"原因：{corrections[name]}，星级{stars}")
            elif len(reads) > 1:
                log.info(f"{board.stage} {name}星级复核 {reads[0]} → {stars}")
            if not cards:
                if name in resolved:
                    self._expect_copies(name, None)
                continue
            if complete and None not in stars:
                self._copy_deltas.pop(name, None)
                history[name] = dict(zip(points, stars))
                self._copy_basis[name] = history[name].copy()
                count = self._copy_count(stars)
                if count is None:
                    self.confirmed_copies.pop(name, None)
                else:
                    self.confirmed_copies[name] = count
                self._changed_copies.discard(name)
            else:
                history.pop(name, None)
            for slot, star in zip(cards, stars):
                if star != slot.unit.stars:
                    updates[slot.point] = self._set_slot_stars(slot, star)
        for name in missing:
            history.pop(name, None)
            if complete and self.confirmed_copies.get(name) == 0:
                self._expect_copies(name, None)
        if complete:
            self._unknown_reviews.clear()
            self._pending_departures = next_departures
            self._board_names = {n for n, cards in groups.items() if cards and (
                n in resolved or expected_counts.get(n) != 0)} | locked
            self._pending_recruits.clear()
            if board.stage != "1-1" or any(s.unit and not s.blocked for s in board.slots):
                self._opening_unsettled = False
        if updates:
            board = replace(board, slots=tuple(updates.get(s.point, s) for s in board.slots))
        return frame, board

    def _valid_copy_count(self, name, count, stars):
        # 九张是追星目标。三星实体卡可与额外副本共存，低星三合一尚未结束时先不入账。
        return count <= 9 or 3 in stars and (
            name == self.independent_three_star or all(stars.count(n) < 3 for n in (1, 2)))

    def _set_slot_stars(self, slot, stars):
        key = slot.zone, slot.index
        if isinstance(entry := self.slot_cache.get(key), SlotIdentity) and entry.name == slot.unit.name:
            self.slot_cache[key] = entry._replace(stars=stars)
            if (moved := self.moved_identities.get(key)) and moved[1] is entry:
                self.moved_identities[key] = moved[0], self.slot_cache[key]
        updated = replace(slot, unit=replace(slot.unit, stars=stars))
        # 自主读盘在同卡历史补全和独立三星复核后，再一起核对装备。
        if self.autonomous_strategy is not None and not self.verify_gear_icons:
            gear = self.autonomous_worn_gear.get((slot.point, slot.unit.name, slot.unit.stars))
            if gear is not None:
                self._remember_autonomous_worn(updated, gear)
        return updated

    def _card_stars(self, frame, slot):
        if self.anonymous_slots or self.lineup or self.autonomous_strategy is not None:
            return frame.card_stars(slot, separate_glow=True)
        return frame.card_stars(slot)

    def _board_layout(self, frame, *, bench_only=False):
        if not frame.capacity:
            raise CurrencyWarsReadTimeout("备战页未能确认部署人数")
        board_page = frame.page
        slots = frame.bench_slots() if bench_only else frame.slots()
        if not bench_only and (not slots or not frame.field_count_matches(slots)):
            frame = self._expect(
                lambda f: f.page in PREP_OVERLAYS - {board_page} or (
                    f.page == board_page and (current := f.slots()) and f.field_count_matches(current)),
                6, "棋盘卡位与部署人数冲突",
            )
            if frame.page != board_page:
                return frame, ()
            slots = frame.slots()
        return frame, slots

    def _read_default_board(self, frame, *, bench_only=False):
        frame, slots = self._board_layout(frame, bench_only=bench_only)
        if not slots:
            return frame, None
        scanned = []
        options = self.frame_options or cw.FrameOptions()
        for slot in slots:
            if slot.occupied and not slot.blocked:
                front, back = frame.card_role(slot)
                stars = self._card_stars(frame, slot)
                zone_name = {"front": "前台", "back": "后台", "bench": "备战席"}[slot.zone]
                unit = cw.Unit(f"{zone_name}第 {slot.index + 1} 格角色", front, back, stars,
                               equipment=frame.card_equipment(slot) if options.read_equipment else None,
                               has_halo=self._halo_field_slot(slot) and frame.assigned_halo(slot.point),
                               cost=frame.card_cost(slot) if options.read_card_cost is not False else None)
                slot = replace(slot, unit=unit)
            scanned.append(slot)
        board = cw.Board(frame.stage, getattr(frame, "gold", None), getattr(frame, "squad_health", None),
                         *frame.capacity, getattr(frame, "level", None), getattr(frame, "experience", None),
                         tuple(scanned))
        if self.anonymous_slots and not bench_only:
            self.last_board = board
        return frame, board

    def _cached_identity(self, frame, slot):
        """卡位肖像与读详情时一致就沿用姓名。缩略图有差异时，再用对位移和亮度不敏感的匹配复核。"""
        entry = self.slot_cache.get((slot.zone, slot.index))
        if entry is None:
            return None
        mark = frame.slot_mark(slot.point)
        if np.abs(entry[0] - cv2.resize(mark, (12, 12)).astype(np.int16)).mean() <= 6:
            return entry
        reference = entry[3] if len(entry) > 3 else None
        if reference is not None and frame.slot_portrait_score(slot.point, reference) >= IDENTITY_PORTRAIT_SCORE:
            return entry
        return None

    def _halo_field_slot(self, slot):
        return slot.zone == "front" or (self.autonomous_strategy is not None and slot.zone == "back"
                                        and not self.front_only_halo)

    def _settle_identities(self, frame, slots, *, front_only=False, bench_only=False):
        """认过的卡位暂时对不上时先看新画面。收起商店等转场结束后，同一张卡不必重开详情。"""
        stale = [slot for slot in slots
                 if slot.occupied and not slot.blocked and (slot.zone, slot.index) in self.slot_cache
                 and (not front_only or self._halo_field_slot(slot) and not frame.assigned_halo(slot.point))
                 and self._cached_identity(frame, slot) is None]
        if not stale:
            return frame, slots
        page, stage, capacity = frame.page, frame.stage, frame.capacity
        layout = [(slot.point, slot.occupied, slot.blocked) for slot in slots]
        marks = {slot.point: frame.slot_mark(slot.point) for slot in stale}
        settled = None
        stable_points = set()

        def ready(f):
            nonlocal settled, stable_points
            if f.page != page or f.stage != stage or f.capacity != capacity:
                return False
            current = f.bench_slots() if bench_only else f.slots()
            if not current or not bench_only and not f.field_count_matches(current):
                return False
            settled = f, current
            if [(slot.point, slot.occupied, slot.blocked) for slot in current] != layout:
                # 卡位占用已经变化，交给逐格读取按新画面处理。
                stable_points = set()
                return True
            stable_points = {slot.point for slot in stale
                             if cv2.absdiff(f.slot_mark(slot.point), marks[slot.point]).mean() <= IDENTITY_STABLE_DIFF}
            steady = all(slot.point in stable_points or self._cached_identity(f, slot) is not None for slot in stale)
            marks.update((slot.point, f.slot_mark(slot.point)) for slot in stale)
            return steady

        self._wait(ready, IDENTITY_SETTLE_SECONDS)
        if settled is None:
            return frame, slots
        frame, slots = settled
        self._refresh_moved_identities(frame, stale, stable_points)
        if log.logger.isEnabledFor(DEBUG):
            kept = [slot for slot in stale if slot.occupied and self._cached_identity(frame, slot) is not None]
            names = "、".join(f"{slot.zone}第 {slot.index + 1} 格" for slot in stale)
            log.debug(f"{stage}已认过的卡位暂时对不上（{names}），新画面复核后沿用 {len(kept)} 张")
        return frame, slots

    def _refresh_moved_identities(self, frame, stale, stable_points):
        """本节点拖动后记下的卡面取自落位动画。同一格在新画面里已稳定却仍对不上时，沿用拖动时确认的姓名并更新卡面。"""
        for slot in stale:
            key = slot.zone, slot.index
            entry = self.slot_cache.get(key)
            moved = self.moved_identities.get(key)
            if (entry is None or moved is None or moved[1] is not entry or moved[0] != frame.stage
                    or slot.point not in stable_points or self._cached_identity(frame, slot) is not None):
                continue
            mark = frame.slot_mark(slot.point)
            self.slot_cache[key] = entry._replace(portrait=cv2.resize(mark, (12, 12)).astype(np.int16), mark=mark.copy())
            del self.moved_identities[key]
            log.info(f"{frame.stage}{slot.zone}第 {slot.index + 1} 格刚挪入的{entry.name}卡面已稳定，沿用姓名并更新卡面")

    def _purchased_slot(self, frame, slots):
        """刚买下的卡落在买前空着的备战格。只多出这一张、且本局读过这名角色的详情时，沿用商店里的姓名。"""
        card, self.purchased_card = self.purchased_card, None
        if card is None or card.stage != frame.stage:
            return None
        output = self.unit_outputs.get(card.name)
        if output is None:
            return None
        fresh = [slot for slot in slots if slot.zone == "bench" and slot.occupied and not slot.blocked
                 and slot.index in card.empty_bench]
        if len(fresh) != 1:
            return None
        return ("bench", fresh[0].index), card.name, output

    @measured("读盘")
    def _read_board(self, frame, *, front_only=False, bench_only=False, gear_reads=None, detail_identities=None):
        # 完整自主读盘由调用方在星级复核后收尾。局部读盘只处理本次实际读到的格。
        reads = {} if gear_reads is None else gear_reads
        frame, slots = self._board_layout(frame, bench_only=bench_only)
        if not slots:
            return frame, None
        if self._sold_slots and not front_only:
            sold = {slot.point: self._sold_slots[frame.stage, slot.point] for slot in slots
                    if (frame.stage, slot.point) in self._sold_slots}
            if sold:
                frame, slots = self._settle_sold_slots(frame, slots, sold, bench_only=bench_only)
                if not slots:
                    return frame, None
                for slot in slots:
                    if slot.point in sold:
                        del self._sold_slots[frame.stage, slot.point]
                        self.slot_cache.pop((slot.zone, slot.index), None)
                        self.moved_identities.pop((slot.zone, slot.index), None)
                        log.debug(f"{frame.stage} 出售后原格{slot.point}已稳定，占用={slot.occupied}")
        frame, slots = self._settle_identities(frame, slots, front_only=front_only, bench_only=bench_only)
        bought = None if front_only else self._purchased_slot(frame, slots)
        occupied, capacity = frame.capacity
        board_page = frame.page
        autonomous = self.autonomous_strategy
        named = self.lineup is not None or autonomous is not None
        options = self.frame_options or cw.FrameOptions()
        scanned = []
        sources = Counter()
        for slot in slots:
            if front_only and (not self._halo_field_slot(slot) or frame.assigned_halo(slot.point)):
                scanned.append(slot)
                continue
            if slot.blocked or not slot.occupied:
                self.slot_cache.pop((slot.zone, slot.index), None)
                if autonomous is not None:
                    self._forget_autonomous_worn(slot.point)
                scanned.append(slot)
                continue
            key = slot.zone, slot.index
            mark = frame.slot_mark(slot.point)
            portrait = cv2.resize(mark, (12, 12)).astype(np.int16)
            previous = self._cached_identity(frame, slot)
            front, back = frame.card_role(slot)
            stars = self._card_stars(frame, slot)
            output = False
            detail_gear = ()
            if autonomous is not None and previous is None:
                self._forget_autonomous_worn(slot.point)
            if previous is not None:
                moved = self.moved_identities.get(key)
                sources["调位核实" if moved and moved[0] == frame.stage and moved[1] is previous else "沿用"] += 1
                name, output = previous[1], previous[2]
            elif bought is not None and bought[0] == key and (front or back):
                # 站位和认过的卡一样取卡面标记。
                sources["商店"] += 1
                name, output = bought[1], bought[2]
                self.slot_cache[key] = SlotIdentity(portrait, name, output, mark.copy())
                log.debug(f"{frame.stage}备战席第 {slot.index + 1} 格是刚买下的{name}，沿用商店里的姓名，不再打开详情")
            elif front or back or autonomous is not None:
                try:
                    sources["详情"] += 1
                    detail = self._open_detail(frame, slot)
                except CurrencyWarsRecoverable as error:
                    stage = frame.stage
                    expected = frame.capacity

                    def same_slot(f):
                        if f.page in PREP_OVERLAYS - {board_page}:
                            return True
                        return (f.page == board_page and f.stage == stage and f.capacity == expected
                                and f.slot_occupied(slot.point)
                                and np.abs(cv2.resize(f.slot_mark(slot.point), (12, 12)) - portrait).mean() <= 20)

                    fresh = self._wait(same_slot, 6)
                    if fresh is None:
                        if autonomous is not None and isinstance(error, (CurrencyWarsReadTimeout, CurrencyWarsActionUnready)):
                            raise SlotReadUnready(slot, f"{slot.point}角色详情未确认，{error}") from error
                        raise
                    if fresh.page != board_page:
                        return fresh, None
                    log.info(f"{error}，保留该格占用并继续读取其余角色")
                    frame = fresh
                    scanned.append(slot)
                    continue
                if detail.page == Page.PARTNER_DETAIL:
                    frame = self._close_detail(detail)
                    if frame.page != board_page:
                        return frame, None
                    partner = autonomous is not None and slot.zone == "back"
                    name = Page.PARTNER_DETAIL if options.reuse_detail_roles or partner else None
                    self.slot_cache[key] = SlotIdentity(portrait, name, False, mark.copy())
                    scanned.append(replace(slot, blocked=True, fixed_partner=partner) if name else slot)
                    continue
                if detail.page != Page.DETAIL:
                    return detail, None
                if slot.zone == "bench" and detail.employee_deployment_locked():
                    slot = replace(slot, blocked=True)
                    self.slot_cache.pop(key, None)
                name = detail.employee_name(local=True) if not slot.blocked else None
                if role := detail.find("前台", "后台", "前后台", area=ui.DETAIL_ROLE):
                    front, back = "前" in role.text, "后" in role.text
                    if options.reuse_detail_roles and name:
                        self.unit_roles[name] = front, back
                if name:
                    allow_dual = self.lineup is not None or autonomous is not None and autonomous.allow_dual_output
                    output = detail.employee_output(allow_dual=True) if allow_dual else detail.employee_output()
                    self.unit_outputs[name] = output
                    if options.read_equipment and autonomous is not None and name not in cw.SPECIAL:
                        detail_gear = detail.equipped_names()
                stage = frame.stage
                # 关详情前本就会获取新帧。两次姓名一致才允许省去持牌纠正时的再次开关。
                confirmed_name = False
                if detail_identities is not None and name and ui.known_employee(name):
                    def check_name(f):
                        nonlocal confirmed_name
                        confirmed_name = (f is not detail and f.stage in (None, stage)
                                          and not (slot.zone == "bench" and f.employee_deployment_locked())
                                          and f.employee_name() == name)

                    frame = self._close_detail(detail, check_name=check_name)
                else:
                    frame = self._close_detail(detail)
                if frame.page != board_page:
                    return frame, None
                if autonomous is not None and not slot.blocked:
                    if frame.stage != stage or frame.capacity != (occupied, capacity):
                        return frame, None
                    if (not frame.slot_occupied(slot.point) or
                            np.abs(cv2.resize(frame.slot_mark(slot.point), (12, 12)) - portrait).mean() > 27):
                        raise SlotReadUnready(slot, f"{slot.point}详情返回后原角色已变化")
                if not slot.blocked and frame.slot_occupied(slot.point):
                    # 未读出姓名也记住肖像，持牌冲突时仅复核未知格。
                    current = frame.slot_mark(slot.point)
                    self.slot_cache[key] = SlotIdentity(cv2.resize(current, (12, 12)).astype(np.int16),
                                                        name, output, current.copy())
                    if confirmed_name and frame.slot_portrait_matches(slot.point, mark):
                        detail_identities[slot.point] = self.slot_cache[key]
                    if name and named:
                        stars = self._card_stars(frame, slot)
            else:
                name = None
            if name == Page.PARTNER_DETAIL:
                scanned.append(replace(slot, blocked=True, fixed_partner=autonomous is not None and slot.zone == "back"))
                continue
            if not name:
                scanned.append(slot)
                continue
            if options.reuse_detail_roles:
                front, back = self.unit_roles.get(name, (front, back))
            equipped = frame.card_equipment(slot) if options.read_equipment and (named or name == cw.CORE) else None
            cost = None
            if options.read_card_cost is not False and options.strict_card_cost:
                cost = frame.card_cost(slot) if name in cw.VARIABLE_COST_EMPLOYEES else cw.s2_board_cost(name)
            elif options.read_card_cost or options.read_bench_cost and slot.zone == "bench":
                cost = frame.card_cost(slot)
            unit = cw.Unit(name, front, back, stars, output, equipment=equipped, cost=cost)
            identified = replace(slot, unit=unit)
            if autonomous is not None and options.read_equipment:
                identity = self._cached_identity(frame, slot)
                reads[slot.point] = slot, identity, detail_gear
            scanned.append(identified)
        # 读详情会多次切换画面，统一从返回棋盘后的同一帧确认光环。
        scanned = [replace(slot, unit=replace(slot.unit, has_halo=True))
                   if self._halo_field_slot(slot) and slot.unit and frame.assigned_halo(slot.point) else slot
                   for slot in scanned]
        hp = frame.squad_health if named else frame.number(ui.BOARD_HP, 150)
        level, exp = frame.level, frame.experience
        board = cw.Board(
            frame.stage, frame.gold, hp, occupied, capacity,
            level, exp, tuple(scanned), self.lineup,
            BOSS_STAGES[self.mode][-1] if named and (autonomous is None or self.mode_confirmed) else None,
        )
        if autonomous is not None:
            if gear_reads is None:
                frame, board = self._resolve_board_gear(frame, board, reads)
                if board is None:
                    return frame, None
            board = self._experience_board(board, frame.experience_cost)
        if not front_only and not bench_only:
            self.last_board = board
            if autonomous is None:
                self._run_log.board(board, sources)
            else:
                # 自主策略在外层完成星级纠正，再将核实的棋盘记入汇总。
                self._run_log.board_sources = sources
        return frame, board

    def _resolve_board_gear(self, frame, board, reads):
        """按复核后的身份、星级提交穿戴。临时星级不参与记录失效判断。"""
        resolved = []
        for slot in board.slots:
            if slot.point not in reads:
                resolved.append(slot)
                continue
            raw, identity, detail_gear = reads[slot.point]
            if identity is not None and not self._same_gear_target(frame, slot):
                raise SlotReadUnready(slot, f"{slot.point}星级复核后原角色已变化")
            name, stars, count = slot.unit.name, slot.unit.stars, slot.unit.equipment
            if isinstance(identity, SlotIdentity) and identity.stars != stars:
                self._set_slot_stars(slot, stars)
            if self.verify_gear_icons and (stars is None or count is None) and not detail_gear:
                # 读数尚未确定，不转记旧装备，也不把缺读当作卸装。
                resolved.append(slot)
                continue
            self._refresh_gear_failure(frame, slot)
            key = slot.point, name, stars
            confirmed = self.autonomous_worn_gear.get(key)
            if confirmed is None and isinstance(identity, SlotIdentity):
                confirmed = self.autonomous_worn_gear.get((slot.point, name, identity.stars))
            same_owner = isinstance(identity, SlotIdentity) and identity.stars in (None, stars)
            mismatch = self.verify_gear_icons and confirmed is not None and (
                not same_owner or not self._gear_count_matches(frame, slot, confirmed)
                or not self._worn_matches(frame, raw, confirmed))
            previous = confirmed
            if mismatch:
                self._forget_autonomous_worn(slot.point)
                confirmed = None
            fresh = detail_gear if detail_gear and all(detail_gear) else None
            if self.verify_gear_icons and confirmed is None and count and fresh is None:
                visible = frame.field_equipment(slot)
                if len(visible) == count and all(visible):
                    fresh = visible
            if mismatch and fresh is None and frame.page == Page.BOARD and name not in cw.SPECIAL:
                self._run_log.issue("棋盘穿戴复核", frame, f"{name}{slot.point} 原记录{previous}，卡面{count}件")
                frame, fresh = self._inspect_slot_gear(frame, slot)
                if frame.page != Page.BOARD or frame.stage != board.stage or frame.capacity != (board.used, board.capacity):
                    return frame, None
                if not self._same_gear_target(frame, slot):
                    raise SlotReadUnready(slot, f"{slot.point}核对穿戴后原角色已变化")
                if fresh is None:
                    self.autonomous_equip_done.discard(board.stage)
                    self._mark_gear_failure(frame, slot)
                    raise SlotReadUnready(slot, f"{name}穿戴有变化，详情未核实装备", gear_only=True)
            if mismatch and (not same_owner or fresh != previous):
                self.autonomous_equip_done.discard(board.stage)
            if fresh is not None:
                confirmed = fresh
            if confirmed is not None:
                observed = slot
                slot = replace(slot, unit=replace(slot.unit, equipment=len(confirmed)))
                if self.autonomous_worn_gear.get(key) != confirmed:
                    self._remember_autonomous_worn(slot, confirmed)
                if self.verify_gear_icons and fresh is not None:
                    self._record_gear_marks(frame, observed, confirmed)
            elif count == 0:
                if slot.point in self._failed_gear_reads:
                    slot = replace(slot, unit=replace(slot.unit, equipment=None))
                else:
                    self._forget_autonomous_worn(slot.point)
            resolved.append(slot)
        return frame, replace(board, slots=tuple(resolved))

    def _same_gear_target(self, frame, slot):
        key = slot.zone, slot.index
        return key not in self.slot_cache or (
            frame.slot_occupied(slot.point) and self._cached_identity(frame, slot) is not None)

    def _open_detail(self, frame, slot, *, check_portrait=False, ready=None):
        overlays = PREP_OVERLAYS - {frame.page}
        portrait = frame.slot_mark(slot.point) if check_portrait else None

        def card(f):
            if ((ready is None or ready(f)) and f.slot_occupied(slot.point) and (portrait is None
                    or cv2.absdiff(f.slot_mark(slot.point), portrait).mean() <= 20)):
                return slot.point
            return None

        detail = self._click_to(
            frame, card,
            lambda f: f.page in (Page.DETAIL, Page.PARTNER_DETAIL) or f.page in overlays,
            f"未确认{slot.zone}第 {slot.index + 1} 格的角色详情",
            seconds=AUTONOMOUS_DETAIL_SECONDS if self.autonomous_strategy is not None else 6,
            track_control=False,
        )
        return self._review_employee_detail(detail, slot, frame.stage)

    def _close_detail(self, frame, *, check_name=None):
        def closed(f):
            return f.page in BOARD_PAGES or f.page in PREP_OVERLAYS

        if self.autonomous_strategy is not None:
            stage = frame.stage or self.last_result_stage

            def same_detail(f):
                same = f.page == frame.page and (stage is None or f.stage in (None, stage))
                if same and check_name is not None:
                    check_name(f)
                return same

            # 这是详情页外的固定空白点；背景动画和节点号漏读不代表详情已经关闭。
            return self._click_to(frame, lambda f: (12, 12), closed, "未退出角色详情",
                                  seconds=AUTONOMOUS_DETAIL_SECONDS, track_control=False, same_view=same_detail)
        return self._click_to(frame, lambda f: (12, 12), closed, "未退出角色详情", seconds=7)

    def _return_matches(self, frame, source, target, portrait, board):
        # 同一格的原始场上肖像优先，候补卡移回场上时再按不同尺寸找唯一落点。
        if self._held_face is not None and self.held_deployment and target.point == self.held_deployment[0].point:
            original = self.held_deployment[0].unit
            if original.equipment and frame.card_equipment(target) != original.equipment:
                return False
            if frame.slot_portrait_matches(target.point, self._held_face):
                return True
        if source.zone != "bench" or target.zone == "bench":
            return frame.slot_portrait_matches(target.point, portrait)
        candidates = tuple(s for s in board.slots if s.zone != "bench" and not s.blocked
                           and (s.occupied or s.point == target.point))
        return frame.match_deployed_portrait(portrait[2:50], candidates) == target

    def _landed_card(self, frame, slot):
        """本节点刚拖到这一格的卡可能还在落位动画中。读盘那帧取作拖动基准时，之后每帧都对不上而一直不拖，
        到时限才暂缓部署。等这张卡的卡面连续两帧一致后再取基准，仍对不上缓存时沿用拖动时确认的姓名并更新卡面。"""
        page, stage, capacity = frame.page, frame.stage, frame.capacity
        previous = frame.slot_mark(slot.point)

        def landed(f):
            nonlocal previous
            if f.page != page or f.stage != stage or f.capacity != capacity:
                return True
            current = f.slot_mark(slot.point)
            steady = cv2.absdiff(current, previous).mean() <= IDENTITY_STABLE_DIFF
            previous = current
            return steady

        settled = self._wait(landed, LANDING_SETTLE_SECONDS) or self.frame or frame
        if settled.page == page and settled.stage == stage and settled.capacity == capacity:
            self._refresh_moved_identities(settled, (slot,), {slot.point})
        return settled

    def _authorized_handoff(self, board, action):
        source, target = action.source, action.target
        grant = action.halo_withdrawal
        if (not action.hold_step or not action.remaining or source not in board.slots or target not in board.empty_bench
                or source.zone == "bench" or not source.occupied or not source.unit or source.blocked or source.fixed_partner
                or source.unit.name in self.autonomous_strategy.cores or action.allow_core_withdrawal):
            return False
        successor, landing = action.remaining[-1]
        if (successor not in board.slots or successor.zone != "bench" or successor.blocked or not successor.occupied
                or not successor.unit or successor.fixed_partner or landing.zone == "bench"):
            return False
        if grant:
            if (not source.unit.has_halo or action.replacing_same_name or action.allow_same_star_equipped
                    or grant.stage != board.stage or not board.stage or grant.layout != board.slots
                    or grant.successor != successor or action in self._withdrawals
                    or successor.unit.name == source.unit.name):
                return False
            # 接替者也可落到中间一步腾出的场上空格。整条链不得借用暂存位。
            vacant = source.point
            for start, end in action.remaining:
                if (start not in board.slots or not start.unit or start.blocked or start.point == source.point
                        or (start.zone == "bench") != (start == successor)
                        or end.point != vacant or end.zone == "bench"):
                    return False
                vacant = start.point
            return True
        return (action.allow_same_star_equipped and action.replacing_same_name and len(action.remaining) == 1
                and landing.point == source.point and source.unit.name in self.same_star_equipped_names
                and source.unit.name == successor.unit.name and not source.unit.has_halo
                and source.unit.stars is not None and source.unit.stars == successor.unit.stars
                and source.unit.equipment == 0 and successor.unit.equipment in (1, 2, 3))

    def _move(self, frame, board, source, destination, *, restore=False, replacement=None, action=None,
              refresh_blade=False, original_face=None):
        self._move_dispatched = False
        sends_to_bench = destination.zone == "bench"
        held = self.held_deployment
        visual = bool(action and self.anonymous_slots)
        if visual:
            if (source, destination) != (action.source, action.target):
                raise CurrencyWarsActionUnready("匿名移动原格或目标与本次授权不符")
            if (action.allow_core_withdrawal or action.allow_same_star_equipped or action.halo_withdrawal
                    or action.replacing_same_name or source not in board.slots or destination not in board.slots
                    or destination.occupied or source.fixed_partner or destination.fixed_partner
                    or not source.unit or source.unit.name in cw.SPECIAL or board.is_core(source.unit.name)):
                raise CurrencyWarsActionUnready("匿名移动不能授予核心、特殊角色或带装换人许可")
            if action.remaining or action.hold_step:
                if (not action.hold_step or len(action.remaining) != 1 or not sends_to_bench
                        or source.unit.equipment != 0 or source.unit.has_halo):
                    raise CurrencyWarsActionUnready("匿名替换未绑定空装原卡与唯一接替者")
                replacement, seat = action.remaining[0]
                if (replacement not in board.slots or replacement.zone != "bench"
                        or seat != replace(source, occupied=False, unit=None, evidence=None)
                        or not self._visual_cards.matches(frame, board, source)
                        or not self._visual_cards.matches(frame, board, replacement, copies=True)
                        or replacement.evidence.deployed_copy not in (None, source.point)):
                    raise CurrencyWarsActionUnready("匿名替换原卡、候补或同副本证据变化")
        handoff = action and (action.allow_same_star_equipped or action.halo_withdrawal is not None)
        if handoff and (restore or refresh_blade or original_face is not None or frame.page != Page.BOARD
                        or (source, destination) != (action.source, action.target)
                        or held and held != (source, destination) or not self._authorized_handoff(board, action)):
            raise CurrencyWarsActionUnready("换阵首步、接替角色或当前布局与授权不符")
        halo_exit = handoff and action.halo_withdrawal is not None
        same_star = handoff and action.allow_same_star_equipped
        if refresh_blade or original_face is not None:
            # 只允许已登记的核心按原路径往返，普通部署仍禁止取下已有光环的主力。
            if (not held or not self.autonomous_strategy or source.unit.name not in self.autonomous_strategy.cores
                    or held[0].unit.name != source.unit.name or held[0].unit.equipment != 3
                    or held[0].unit.stars != source.unit.stars or held[1].zone != "bench"
                    or (refresh_blade and (held != (source, destination) or source.zone == "bench" or restore
                                           or not any(s.unit and s.unit.name == "千冶·刃" for s in board.field)))
                    or (original_face is not None and (not restore or held[0].point != destination.point
                                                       or held[1].point != source.point))):
                raise CurrencyWarsActionUnready("千冶·刃强化暂存计划与当前卡位不符")
            action = cw.MoveUnitAction(source, destination)
        restores_halo = bool(held and source.zone == "bench" and self._halo_field_slot(destination)
                             and held[0].unit.has_halo and held[0].unit.name == source.unit.name
                             and held[0].point == destination.point)

        def source_ready(f):
            return (f.slot_occupied(source.point)
                    and not f.fixed_partner(source.point)
                    and (source.zone != "bench" or source.point not in f.locked_bench_slots))

        def destination_free(f):
            return (not f.slot_occupied(destination.point)
                    and (destination.zone != "front" or destination.point not in f.front_markers)
                    and (destination.zone != "bench"
                         or destination.point not in f.black_hole_slots | f.locked_bench_slots))

        landed = self.moved_identities.get((source.zone, source.index))
        if not self.anonymous_slots and landed is not None and landed[0] == board.stage:
            settled = self._landed_card(frame, source)
            if action is not None and settled.page != frame.page and settled.page in MOVE_INTERRUPTS:
                return settled
            frame = settled
        if action is None:
            upgrade = self.formation.stronger_bench_copy(board, source) if sends_to_bench and not self.anonymous_slots else None
            next_move = self.deployment_moves[1:2]
            replacing_same_name = bool(upgrade and next_move and next_move[0][0] == upgrade
                                       and next_move[0][1].point == source.point)
            legal = self.formation.can_move(board, source, destination, replacing_same_name=replacing_same_name)
            core = board.is_core(source.unit.name)
        else:
            replacing_same_name = action.replacing_same_name
            upgrade = action.remaining[0][0] if replacing_same_name and action.remaining else None
            core = source.unit.name in self.autonomous_strategy.cores
            observed = {slot.point: slot for slot in board.slots}
            legal = (source.point in observed and destination.point in observed
                     and observed[source.point].unit is not None
                     and observed[source.point].unit.name == source.unit.name
                     and observed[source.point].unit.move_stars == source.unit.move_stars
                     and source.zone == observed[source.point].zone
                     and destination.zone == observed[destination.point].zone
                     and not observed[source.point].blocked and not observed[destination.point].blocked
                     and (source.zone != "bench" or destination.zone != "bench" and board.used < board.capacity)
                     and (not replacing_same_name or upgrade is not None and upgrade.unit.name == source.unit.name
                          and (same_star or (upgrade.unit.stars or 0) > (source.unit.stars or 0))))
        if (frame.stage != board.stage or frame.capacity != (board.used, board.capacity)
                or not legal
                or not source_ready(frame) or not destination_free(frame)):
            raise CurrencyWarsActionUnready("角色移动前的卡位或部署人数已变化")
        wanted = board.used + int(source.zone == "bench") - int(destination.zone == "bench")
        portrait = frame.slot_mark(source.point)
        if action is not None:
            self._move_face = portrait
        if action is not None and self.held_deployment == (source, destination):
            self._held_face = portrait.copy()
        withdraw_core = (action is not None and action.allow_core_withdrawal and core and sends_to_bench
                         and source.unit.equipment is not None and not source.unit.has_halo)
        if (sends_to_bench and (core or (board.lineup and upgrade is not None))
                and not (replacing_same_name or withdraw_core or refresh_blade)):
            raise CurrencyWarsActionUnready("移出角色前未核对高星同名替换计划")
        upgrade_portrait = frame.slot_mark(upgrade.point) if upgrade else None
        if halo_exit:
            successor = action.halo_withdrawal.successor
            successor_portrait = frame.slot_mark(successor.point)
        replacement_portrait = frame.slot_mark(replacement.point) if replacement else None
        # 默认阵容的棋盘按卡位命名，不和读过详情的姓名缓存比对，移动后只作废两端的缓存。
        for employee, mark in ((source, portrait), (upgrade, upgrade_portrait)) if not self.anonymous_slots else ():
            if employee is None:
                continue
            key = employee.zone, employee.index
            cached = self.slot_cache.get(key)
            # 与读盘一致：缩略图接近，或肖像对位匹配（容忍卡面抬起和亮度变化）都算同一张卡。
            if cached and (cached[1] != employee.unit.name or np.abs(
                    cached[0] - cv2.resize(mark, (12, 12)).astype(np.int16)).mean() > 20 and (
                    len(cached) < 4 or cached[3] is None
                    or frame.slot_portrait_score(employee.point, cached[3]) < IDENTITY_PORTRAIT_SCORE)):
                self.slot_cache.pop(key, None)
                raise CurrencyWarsActionUnready(f"{employee.unit.name}移动前待核对的卡位肖像已变化")
        verify_stars = source.unit.stars is not None and (
            self.anonymous_slots or (core or board.lineup is not None or action is not None) and any(
                unit.name == source.unit.name and unit.stars is not None and unit.stars != source.unit.stars
                for unit in board.units)
        )
        overflow_deploy = frame.page == Page.BENCH_FULL and source.zone == "bench" and destination.zone != "bench"
        sent = False
        last_blocker = None

        def not_ready(reason):
            nonlocal last_blocker
            last_blocker = self._input_block = reason
            return None

        source_has_halo = source.unit.has_halo

        def available(f):
            nonlocal source_has_halo, last_blocker
            if handoff and (f.page != Page.BOARD or f.stage != board.stage):
                return not_ready("换阵界面已变化")
            if self._held_successor and source == self._held_successor and (
                    f.card_equipment(source) != source.unit.equipment
                    or self._card_stars(f, source) != source.unit.stars):
                return not_ready("带装接替者的星级或件数已变化")
            if self.anonymous_slots and (f.preparation_banner or f.shop_open):
                return None
            if self._halo_field_slot(source) and (sends_to_bench or self.autonomous_strategy is not None):
                source_has_halo = f.assigned_halo(source.point) or (
                    self.autonomous_strategy is not None and source.unit.has_halo)
                if same_star and source_has_halo:
                    return not_ready("同星替换不能移出光环持有者")
                if halo_exit and (not f.assigned_halo(source.point) or action in self._withdrawals
                                  or successor.point in f.locked_bench_slots
                                  or cv2.absdiff(f.slot_mark(successor.point), successor_portrait).mean() > 20
                                  or self._card_stars(f, successor) != successor.unit.move_stars
                                  or f.card_equipment(successor) != successor.unit.equipment
                                  or any(f.slot_occupied(s.point) != s.occupied for s in board.slots)):
                    return not_ready("光环退场布局或接替者已变化")
                if sends_to_bench and not replacing_same_name and source_has_halo and not refresh_blade and not halo_exit:
                    return not_ready("来源卡位持有主角光环")
            if refresh_blade and (source_has_halo != source.unit.has_halo or f.blade_empowered(source)):
                return not_ready("千冶·刃强化或主角光环状态已变化")
            if ((withdraw_core or refresh_blade or original_face is not None)
                    and f.card_equipment(source) != source.unit.equipment):
                return not_ready("核心撤回前装备数量与读盘不一致")
            if visual and source.evidence and source.evidence.portrait_matches:
                if held and held[0].point == destination.point and not restore:
                    parked = next((s for s in board.slots if s.point == held[1].point), None)
                    if not _same_moving_card(parked, held[0]) or not self._visual_cards.matches(f, board, parked):
                        return not_ready("接替前未确认暂存角色仍在原备战格")
                if not self._visual_cards.matches(f, board, source, copies=bool(
                        held and held[0].point == destination.point and not restore)):
                    return not_ready("匿名原格、肖像、费用、星级或穿戴已变化")
                if replacement and not self._visual_cards.matches(f, board, replacement, copies=True):
                    return not_ready("匿名候补或副本证据已变化")
            if replacement:
                if (f.card_equipment(source) != 0 or not f.slot_occupied(replacement.point)
                        or replacement.point in f.locked_bench_slots
                        or cv2.absdiff(f.slot_mark(replacement.point), replacement_portrait).mean() > 20):
                    return None
            if upgrade and (not f.slot_occupied(upgrade.point) or upgrade.point in f.locked_bench_slots
                            or self._card_stars(f, upgrade) != upgrade.unit.stars
                            or f.card_equipment(upgrade) != upgrade.unit.equipment
                            or f.card_equipment(source) != source.unit.equipment
                            or cv2.absdiff(f.slot_mark(upgrade.point), upgrade_portrait).mean() > 20):
                return None
            if f.capacity != (board.used, board.capacity):
                return not_ready("部署人数与读盘不一致")
            if not source_ready(f):
                return not_ready("来源卡位未确认可部署")
            if not destination_free(f):
                return not_ready("目标卡位未确认空闲")
            if cv2.absdiff(f.slot_mark(source.point), portrait).mean() > 20:
                return not_ready("来源卡位肖像与读盘不一致")
            if handoff or verify_stars or source.unit.local_stars is not None or refresh_blade or original_face is not None:
                stars = self._card_stars(f, source)
                if stars != source.unit.move_stars and not (self.anonymous_slots and stars is None and not sent):
                    return not_ready("来源卡位星级与读盘不一致")
            last_blocker = None
            return source.point, destination.point

        def moved(f):
            if f.page in (MOVE_INTERRUPTS if action is not None else PREP_OVERLAYS) - {frame.page}:
                return True
            board_visible = f.page == Page.BOARD or overflow_deploy and f.page == Page.BENCH_FULL
            if (not board_visible or f.stage != board.stage or f.capacity != (wanted, board.capacity)
                    or not f.slot_occupied(destination.point)):
                return False
            keeps_halo = self.autonomous_strategy is not None and source_has_halo and self._halo_field_slot(destination)
            if (restores_halo or keeps_halo) and not f.assigned_halo(destination.point):
                return False
            if visual and source.evidence and source.evidence.portrait_matches:
                if not self._visual_cards.landed(f, source, destination, portrait):
                    return False
                if (source.unit.stars is not None and self._card_stars(f, destination) != source.unit.stars
                        or source.unit.equipment is not None and f.card_equipment(destination) != source.unit.equipment):
                    return False
            if not f.slot_occupied(source.point):
                if original_face is not None:
                    return (f.slot_portrait_score(destination.point, original_face) >= IDENTITY_PORTRAIT_SCORE
                            and self._card_stars(f, destination) == source.unit.stars
                            and f.card_equipment(destination) == source.unit.equipment)
                if action is not None and (restore or restores_halo):
                    return self._return_matches(f, source, destination, portrait, board)
                return not (restore or restores_halo or keeps_halo) or f.slot_portrait_matches(destination.point, portrait)
            if source.zone != "bench" or cv2.absdiff(f.slot_mark(source.point), portrait).mean() <= 27:
                return False
            # 原备战位可能马上被候补角色或占位图案填入。普通棋盘还要复核目标格的肖像。
            return (overflow_deploy or f.slot_portrait_matches(destination.point, portrait)
                    or self.anonymous_slots and wanted != board.used and source.unit.stars is not None
                    and self._card_stars(f, destination) == source.unit.stars)

        message = f"角色移动未确认（{source.unit.name}，{source.zone} → {destination.zone}）"
        if self.anonymous_slots or action is not None and source.zone == "bench" and not sends_to_bench:
            page = frame.page
            can_duplicate = source.zone == "bench" and destination.zone != "bench"

            def mark_drag():
                nonlocal sent
                sent = True
                self._mark_move_dispatched()

            def drag(f, a, b, *, mark_sent):
                return self._drag(f, a, b, page=page, mark_sent=mark_sent, before_drag=mark_drag)

            def rejected(f):
                return can_duplicate and f.page == page and f.stage == board.stage and f.duplicate_deployment()

            seconds = AUTONOMOUS_DEPLOY_SECONDS if action is not None else 3
            try:
                updated = self._action(frame, available, drag,
                                       lambda f: moved(f) or sent and rejected(f), message,
                                       seconds=seconds, attempts=1 if action is not None else 2, track_control=False)
            except CurrencyWarsActionUnready as error:
                if action is None:
                    raise
                diagnosis = last_blocker or f"{seconds} 秒内未确认可派发输入"
                raise CurrencyWarsActionUnready(f"{error}。末次复核：{diagnosis}") from error
            if sent and rejected(updated) and not moved(updated):
                raise CurrencyWarsDuplicateUnit(f"{source.unit.name}已存在同名在阵角色")
        else:
            options = {"attempts": 1, "before_drag": self._mark_move_dispatched} if action is not None else {}
            if halo_exit:
                def mark_withdrawal():
                    self._withdrawals.add(action)
                    self._mark_move_dispatched()

                options["before_drag"] = mark_withdrawal
            updated = self._drag_to(frame, available, moved, message, **options)
        if updated.page not in (Page.BOARD, frame.page):
            return updated
        autonomous = self.autonomous_strategy is not None
        if visual:
            self._visual_cards.transfer(updated, source, destination)
        landed_stars = self._card_stars(updated, destination) if autonomous and not visual else None
        for slot in (source, destination):
            key = slot.zone, slot.index
            self.slot_cache.pop(key, None)
            if self.anonymous_slots:
                self.moved_identities.pop(key, None)
        if not self.anonymous_slots:
            before = cv2.resize(frame.slot_mark(source.point), (12, 12)).astype(np.int16)
            after = cv2.resize(updated.slot_mark(destination.point), (12, 12)).astype(np.int16)
            key = destination.zone, destination.index
            # 原位已空而目标格新占用，落下的就是拖动的这张卡。备战席和场上卡面大小不同，不必再比肖像。
            if (not updated.slot_occupied(source.point) or np.abs(before - after).mean() < 32
                    or updated.slot_portrait_matches(destination.point, portrait)):
                entry = SlotIdentity(after, source.unit.name, source.unit.output,
                                     updated.slot_mark(destination.point).copy(), landed_stars)
                self.slot_cache[key] = entry
                self.moved_identities[key] = board.stage, entry
        if autonomous and not visual and updated.stage == board.stage:
            self._record_landing(source, destination)
            if refresh_blade:
                # 暂存可能退回第三件，不能让原来的三件缓存覆盖备战席实读数量。
                self._forget_autonomous_worn(source.point)
                self._forget_autonomous_worn(destination.point)
            else:
                self._move_autonomous_worn(source, destination, landed_unit=replace(source.unit, stars=landed_stars))
        if overflow_deploy:
            self.preparation_progress += 1
        self._run_log.count("调位")
        log.info(f"{source.unit.name}已移动到{destination.zone}第 {destination.index + 1} 格，"
                 f"原位{source.zone}{source.index + 1}，{source.point} → {destination.point}")
        return updated

    def _box_button(self, frame):
        return next((label for label in frame.texts(ui.BENCH_BOX) if label.text == "开启"), None)

    @staticmethod
    def _box_count(frame):
        return sum(label.text == "开启" for label in frame.texts(ui.BENCH_BOX))

    def _settled_box(self, frame, box):
        """晶矿刚扫出的武装箱还在落位。开启按钮的位置和箱面连续两帧一致后再作为开启基准，
        否则基准停在动画中的一帧，之后每帧都对不上而一直不点击。"""
        stage = frame.stage
        previous = frame, box

        def landed(f):
            nonlocal previous
            if f.page != Page.BOARD or f.stage != stage:
                return True
            last_frame, last_box = previous
            current = self._box_button(f)
            previous = f, current
            if current is None or last_box is None or abs(current.point[0] - last_box.point[0]) > 12:
                return False
            point = min(f.bench_slots(), key=lambda s: abs(s.point[0] - current.point[0])).point
            return cv2.absdiff(f.slot_mark(point), last_frame.slot_mark(point)).mean() <= 16

        settled = self._wait(landed, BOX_SETTLE_SECONDS)
        if settled is not None and (settled.page != Page.BOARD or settled.stage != stage):
            return settled, None
        # 没等到稳定时按最后一帧照常尝试，由开启动作自身的时限和箱位核对兜底。
        last_frame, last_box = previous
        return last_frame, last_box or box

    def _open_box(self, frame, box):
        original_x = box.point[0]
        frame, box = self._settled_box(frame, box)
        if box is None:
            # 先到了其它备战弹层或节点已变化，交回主流程按新画面处理。
            return frame
        x = box.point[0]
        if self.autonomous_strategy is not None and abs(x - original_x) > 46:
            raise CurrencyWarsActionUnready("武装箱原格已变，取消本次开启")
        area = (x - 46, ui.BENCH_BOX[1], x + 46, ui.BENCH_BOX[3])
        slot = min(frame.bench_slots(), key=lambda s: abs(s.point[0] - x))
        portrait = frame.slot_mark(slot.point)
        assets = self._reward_assets(frame) if self.autonomous_strategy is not None else None

        def sent():
            if assets is not None:
                self._box_assets = frame.stage, slot.point, assets

        updated = self._click_to(
            frame, lambda f: ui.point(f.find("开启", area=area))
            if f.stage == frame.stage
            and cv2.absdiff(f.slot_mark(slot.point), portrait).mean() <= 16 else None,
            # 其它备战弹层可能先到。交回主流程，回棋盘后再按实际箱位决定是否开启。
            lambda f: f.page in PREP_OVERLAYS or f.page == Page.BOARD and f.stage == frame.stage
            and not f.has("开启", area=area)
            and cv2.absdiff(f.slot_mark(slot.point), portrait).mean() > 16,
            "备战席开启后未确认奖励界面或物品变化", seconds=12, attempts=1, hold=BOX_HOLD, before_click=sent,
        )
        evidence = "原箱位已变化" if updated.page == Page.BOARD else f"出现{updated.page.value}，回场再核对箱位"
        log.info(f"{frame.stage} [武装箱回执] 备战席第{slot.index + 1}格，{evidence}")
        return updated

    def _reward_assets(self, frame):
        inventory = tuple(n for _, n in self._inventory_equipment(frame) if n)
        board = self.last_board
        worn = self._autonomous_loadouts(board, include_bench=True, include_confirmed=True,
                                         inventory=inventory)[0] if board and board.stage == frame.stage else ()
        return inventory, worn

    def _free_reward_slot(self, frame, *, optional=False, minimum_free=1):
        if self.autonomous_strategy is not None:
            return self._run_autonomous_overflow(frame, optional=optional)
        stage = frame.stage
        if (frame.page == Page.BOARD and (stage, "武装箱") not in self.deferred_operations
                and (box := self._box_button(frame))):
            return self._open_box(frame, box)
        board_page = frame.page
        overflow = board_page == Page.BENCH_FULL
        if overflow:
            frame = self._settle_board(frame)
            if frame.page != board_page or frame.stage != stage:
                return frame
            if frame.shop_open:
                return self._close_shop(frame)
        slots = frame.slots() if overflow else ()
        field_confirmed = (slots and frame.capacity
                           and sum(slot.occupied for slot in slots if slot.zone != "bench") == frame.capacity[0])
        frame, board = self._read_board(frame, bench_only=overflow and not field_confirmed)
        if (board is None or frame.page != board_page or frame.stage != stage
                or len(board.empty_bench) >= minimum_free):
            return frame
        if frame.shop_open:
            return self._close_shop(frame)
        deployable = replace(board, slots=tuple(
            replace(slot, blocked=True) if (board.stage, slot.point) in self.overflow_moves else slot
            for slot in board.slots
        )) if overflow and self.overflow_moves else board
        moves = self.formation.deployment(deployable, overflow=True)
        if moves:
            try:
                return self._move(frame, board, *moves[0])
            except CurrencyWarsRecoverable as error:
                if not overflow:
                    raise
                self.overflow_moves.add((board.stage, moves[0][0].point))
                return self._recover_play_step(frame, error)
        price = frame.experience_cost
        if not optional and (board.stage, "经验") not in self.deferred_operations and self._can_buy_exp(board, price):
            try:
                return self._buy_exp(frame, board, price)
            except CurrencyWarsRecoverable as error:
                if isinstance(error, CurrencyWarsReceiptTimeout):
                    self.deferred_operations.add((board.stage, "经验"))
                fresh = self._wait(lambda f: f.stage == board.stage and f.page == board_page, 6)
                if fresh is None:
                    raise
                self._run_log.issue("经验", self.frame, error)
                log.warning(f"{board.stage}经验暂未确认，重新读取可腾出的格子：{error}")
                return fresh
        kept = {} if board.lineup and log.logger.isEnabledFor(DEBUG) else None
        usual = self.shop_rules.disposable_bench(board, kept=kept)
        if board.lineup and board.stage == board.final_node and board.front_count > 0:
            # 终局已满编时，不能上阵的无装候补可以释放格子给强制安放。
            if board.used == board.capacity:
                leftovers = tuple(slot for slot in board.slots if slot.zone == "bench" and not slot.blocked
                                  and slot.unit and slot.unit.stars == 1 and slot.unit.equipment == 0
                                  and slot.unit.name not in cw.SPECIAL | set(board.cores) | {"昔涟", "砂金·戏浪"})
                usual = (*usual, *(slot for slot in leftovers if slot not in usual))
        reserves = self.shop_rules.overflow_reserves(board) if overflow else ()
        candidates = (*usual, *(slot for slot in reserves if slot not in usual))
        saleable = self._reserve_sale_candidates(frame, candidates)
        if kept is not None:
            for slot in candidates:
                kept.pop(slot, None)
                if slot not in saleable:
                    kept[slot] = "本节点暂未确认可再次尝试出售"
            self._log_bench_holds(board.stage, "出售候选", kept)
        if saleable:
            return self._sell_for_space(frame, saleable[0], identified=True)
        if optional:
            return frame
        if overflow:
            return self._recover_overflow_board(frame, board)
        raise CurrencyWarsBenchBlocked("备战席已满且没有可安全出售的过渡角色，保留晶矿奖励")

    def _recover_overflow_board(self, frame, board=None):
        """强制安放时，按当前卡位、装备与优先级寻找还能出售的候补。"""
        stage = frame.stage
        if frame.page != Page.BENCH_FULL:
            return frame
        frame, visual = self._read_default_board(frame, bench_only=True)
        if visual is None or frame.page != Page.BENCH_FULL or frame.stage != stage:
            return frame
        known = {slot.point: slot.unit.name for slot in board.slots if slot.unit} if board else {}
        preferred = set(board.lineup.preferences if board and board.lineup else ())
        # 保护全部核心：多核心阵容里第二个核心（如一费那刻夏）不能被排到最前卖掉。
        candidates = sorted((
            slot for slot in visual.slots if slot.zone == "bench" and slot.unit
            and not slot.blocked and slot.unit.equipment == 0
        ), key=lambda slot: (board.is_core(known.get(slot.point)) if board else False,
                            known.get(slot.point) in preferred,
                            *visual_policy.default_priority(slot)))
        saleable = self._reserve_sale_candidates(frame, candidates)
        if not saleable:
            raise CurrencyWarsBenchBlocked("备战席暂未找到可腾出的候补卡位")
        return self._sell_for_space(frame, saleable[0])

    def _sell_for_space(self, frame, slot, *, identified=False, minimum_price=None,
                        allow_equipped=False, inherit_to=None, as_three_star_spare=False, sale_action=None, board=None,
                        anonymous=None):
        stage, page = frame.stage, frame.page
        key = stage, slot.point
        previous = self.reserve_sales.get(key)
        options = {"allow_equipped": True, "inherit_to": inherit_to} if allow_equipped else {}
        if anonymous is not None:
            options["anonymous"] = anonymous
        if as_three_star_spare:
            options["as_three_star_spare"] = True
        if sale_action is not None or board is not None:
            options.update(sale_action=sale_action, board=board)
        try:
            frame, sold = self._sell_reserve(frame, slot, identified=identified, minimum_price=minimum_price, **options)
        except CurrencyWarsRecoverable as error:
            if self.autonomous_strategy is not None:
                self._invalidate_operation(stage, "出售", slot)
            if sale_action is not None or board is not None and key in self.reserve_sales:
                raise CurrencyWarsUnavailable(f"{stage} 出售{slot.unit.name}未核实，停止交易：{error}") from error
            if key not in self.reserve_sales:
                self.default_sale_skips.add(key)
            return self._recover_preparation(stage, "备战腾位", error)
        if anonymous and not sold and key in self.reserve_sales:
            raise CurrencyWarsUnavailable(f"{stage} 匿名出售未核实原格变化，停止交易并保留现场")
        same_context = frame.page == page or allow_equipped and frame.page in BOARD_PAGES
        if not sold and self.reserve_sales.get(key) is previous and same_context and frame.stage == stage:
            self.default_sale_skips.add(key)
        return frame

    @staticmethod
    def _final_boss_ready(frame):
        return (frame.page == Page.BOARD and frame.stage and frame.stage.startswith("3-")
                and frame.has("首领", area=(1120, 67, 1430, 121))
                and frame.find("出战", area=ui.BOARD_FIGHT)
                and frame.capacity and frame.capacity[0] == frame.capacity[1]
                and any(slot.zone == "front" and slot.occupied for slot in frame.slots()))

    def _preparation_orbs(self, frame, *, opening):
        orbs = frame.reward_orbs(include_large=True) if self.include_large_reward_orbs else frame.reward_orbs()
        return orbs or (frame.opening_orbs() if opening else ())

    def _reward_change(self, f, stage, blocked, overlays, reward_orbs, orbs, gold, items, bench, boxes):
        """只报告第一条已满足的领取回执，不额外识别或推断奖励来源。"""
        if blocked(f):
            return "备战席已满"
        if f.page in overlays:
            return "出现弹层，待复核"
        if f.page != Page.BOARD or f.stage != stage:
            return None
        if (left := len(reward_orbs(f))) < orbs:
            return f"晶矿{orbs}→{left}"
        if gold is not None and f.gold is not None and f.gold > gold:
            return f"金币{gold}→{f.gold}"
        if (size := len(f.inventory_items())) > items:
            return f"物品格{items}→{size}"
        if bench is not None and (occupied := sum(s.occupied for s in f.bench_slots())) > bench:
            return f"备战席占用{bench}→{occupied}"
        if (count := self._box_count(f)) > boxes:
            return f"武装箱{boxes}→{count}"
        return None

    @measured("领取奖励")
    def _gather(self, frame):
        track_bench = self.anonymous_slots or self.autonomous_strategy is not None
        opening = track_bench and frame.stage == "1-1" and frame.capacity and frame.capacity[0] == 0
        stage = frame.stage

        def reward_orbs(f):
            return self._preparation_orbs(f, opening=opening)

        if opening and not any(slot.occupied for slot in frame.bench_slots()) and not reward_orbs(frame):
            fresh = self._wait(
                lambda f: f.page in PREP_OVERLAYS or f.page == Page.BOARD and (
                    f.stage != stage or reward_orbs(f) or any(slot.occupied for slot in f.bench_slots())),
                5,
            )
            if fresh is not None:
                if fresh.page != Page.BOARD or fresh.stage != stage:
                    return fresh
                frame = fresh
        blocked_orbs = self.blocked_orbs.setdefault(stage, [])

        def near_blocked(point):
            return any(abs(point[0] - x) <= 40 and abs(point[1] - y) <= 40 for x, y in blocked_orbs)

        def collectable(f):
            # 装角色的晶矿在备战席满时开不了。挡下过的位置等腾出格子再收，先收其余晶矿。
            found = reward_orbs(f)
            if not blocked_orbs or (self.autonomous_strategy is None and any(
                    not slot.occupied and not slot.blocked for slot in f.bench_slots())):
                return found
            return tuple(point for point in found if not near_blocked(point))

        for _ in range(18):
            if self.autonomous_strategy is not None and self._orb_attempts[stage] >= 18:
                self.deferred_operations.add((stage, "晶矿"))
                log.warning(f"{stage} 晶矿领取已达 18 次，本节点不再尝试")
                return frame
            orbs = reward_orbs(frame)
            if not orbs:
                return frame
            if not collectable(frame):
                log.debug(f"{stage}备战席已满，被挡下的晶矿等腾出格子后再收")
                if self.autonomous_strategy is not None:
                    return self._make_space_for_orbs(frame, stage)
                frame, finished = self._free_slot_for_orbs(frame, stage)
                if finished or frame.page != Page.BOARD:
                    return frame
                continue
            gold = frame.gold
            items = len(frame.inventory_items())
            bench = sum(slot.occupied for slot in frame.bench_slots()) if track_bench else 0
            boxes = self._box_count(frame)
            swept = None

            def sweep(f):
                nonlocal swept
                if found := collectable(f):
                    # 球体会漂移，每次横扫都使用最新的坐标。
                    swept = x, y = found[0]
                    large = self.include_large_reward_orbs and swept in f.large_gold_orbs
                    # 大矿从可见球体内起拖，避免在上方路线栏内从旁边起拖。
                    return (x if large else max(1275, x - 86), y), (min(1638, x + 88), y)
                return None

            def blocked(f):
                return f.has("备战席已满", area=(440, 275, 1480, 327), contains=True)

            evidence = "变化待核对"

            def collected(f):
                nonlocal evidence
                evidence = self._reward_change(f, stage, blocked, PREP_OVERLAYS, reward_orbs,
                                               len(orbs), gold, items, bench if track_bench else None, boxes)
                return bool(evidence)

            log.info(f"{stage} [奖励核对] 晶矿{len(orbs)}，武装箱{boxes}，备战席占用{bench}，"
                     f"金币{gold}，可见物品{items}")
            if self.autonomous_strategy is not None:
                self._orb_attempts[stage] += 1
            frame = self._drag_to(frame, sweep, collected, "拖动后未确认收集节点奖励",
                                  seconds=4, attempts=1, track_control=False)
            log.info(f"{stage} [晶矿回执] 目标{swept}，页面={frame.page.value}，{evidence}")
            if (self.autonomous_strategy is not None and frame.page == Page.BENCH_FULL
                    and frame.stage in (None, stage) and swept is not None):
                if not near_blocked(swept):
                    blocked_orbs.append(swept)
                self._blocked_orb_space[stage] = self._free_bench_points(frame)
                self.deferred_operations.add((stage, "晶矿"))
                return frame
            if blocked(frame) and frame.page not in PREP_OVERLAYS:
                if swept is not None and not near_blocked(swept):
                    blocked_orbs.append(swept)
                frame = self._expect(lambda f: f.page in PREP_OVERLAYS or
                                     f.page == Page.BOARD and f.stage == stage and not blocked(f),
                                     7, "备战席满提示后未识别备战界面")
                if frame.page != Page.BOARD:
                    return frame
                if self.autonomous_strategy is not None:
                    if any(not near_blocked(p) for p in reward_orbs(frame)):
                        continue
                    return self._make_space_for_orbs(frame, stage)
                frame, finished = self._free_slot_for_orbs(frame, stage)
                if finished:
                    return frame
            elif swept is not None:
                blocked_orbs[:] = [(x, y) for x, y in blocked_orbs if abs(swept[0] - x) > 40 or abs(swept[1] - y) > 40]
            if frame.page != Page.BOARD:
                return frame
        raise CurrencyWarsReadTimeout("棋盘奖励收集达到操作上限")

    @staticmethod
    def _free_bench_points(frame):
        return {s.point for s in frame.bench_slots() if not s.occupied and not s.blocked}

    def _make_space_for_orbs(self, frame, stage):
        # 只有明确的满席提示可以解除暂停。未知拖动回执不走此分支。
        self._blocked_orb_space[stage] = self._free_bench_points(frame)
        self.deferred_operations.add((stage, "晶矿"))
        updated, _ = self._free_slot_for_orbs(frame, stage)
        return updated

    def _collect_orbs_first(self, frame, board, *, points=None):
        stage = board.stage
        if (self.held_deployment or self.deployment_moves or self._pending_move_check
                or self._pending_equipment or self._pending_consumables or self._unconfirmed_dialog):
            return False
        if stage in self._blocked_orb_space:
            previous = self._blocked_orb_space[stage]
            newly_free = self._free_bench_points(frame) - previous
            if not any(s.point in newly_free for s in board.empty_bench):
                return False
            self._blocked_orb_space.pop(stage)
            self.blocked_orbs.pop(stage, None)
            self.deferred_operations.discard((stage, "晶矿"))
        if (stage, "晶矿") in self.deferred_operations or self._orb_attempts[stage] >= 18:
            return False
        if points is None:
            points = self._preparation_orbs(frame, opening=stage == "1-1" and not board.used)
        return bool(points)

    def _reward_facts(self, frame, board, box, *, minerals=None, collectable=False, protected=()):
        """只描述可见位置和操作条件。默认仅允许处理已定位的第一只箱子。"""
        stage = board.stage
        boxes = ()
        available = False
        if box is not None and frame.page == Page.BOARD:
            buttons = [q for q in frame.texts(ui.BENCH_BOX) if q.text == "开启"]
            bench = tuple(s for s in board.slots if s.zone == "bench")
            boxes = tuple(s.point for s in bench if any(abs(s.point[0] - q.point[0]) <= 46 for q in buttons))
            available = ((stage, "武装箱") not in self.deferred_operations and not self._pending_move_check
                         and any(abs(s.point[0] - box.point[0]) <= 46 and s.point not in protected
                                 and not s.blocked for s in bench))
        return cw.RewardSnapshot(
            mineral_points=minerals, blocked_minerals=tuple(self.blocked_orbs.get(stage, ())),
            minerals_blocked=stage in self._blocked_orb_space, can_collect_minerals=collectable,
            box_slots=boxes, can_open_box=available,
            free_bench_points=tuple(s.point for s in board.empty_bench if s.point not in protected and s.point not in boxes),
        )

    def _free_slot_for_orbs(self, frame, stage):
        """为装角色的晶矿腾出备战位。腾不出时若当前阵容可以出战，保留余下晶矿。返回新画面和是否结束收集。"""
        try:
            if self.autonomous_strategy is not None:
                updated = self._free_reward_slot(frame, optional=True)
                finished = updated.page == Page.BOARD and (
                    updated.stage != stage or not any(not s.occupied and not s.blocked for s in updated.bench_slots()))
                return updated, finished
            return self._free_reward_slot(frame), False
        except CurrencyWarsBenchBlocked:
            frame = self.frame
            if not self._final_boss_ready(frame) and not (
                    (self.anonymous_slots or self.autonomous_strategy is not None) and self._front_ready(frame, stage)):
                raise
            log.info("当前阵容可以出战，余下晶矿未开采")
            return frame, True

    def _open_shop(self, frame):
        def button(f):
            if self.autonomous_strategy is not None and (
                    f.page != Page.BOARD or f.stage != frame.stage or self.held_deployment):
                return None
            return ui.point(f.find("商店", area=ui.BOARD_SHOP))

        return self._click_to(
            frame, button,
            lambda f: f.page in PREP_OVERLAYS,
            "未确认打开商店", seconds=12, attempts=2,
        )

    def _close_shop(self, frame):
        return self._click_to(
            frame, lambda f: ui.point(f.find("收起", area=ui.BOARD_SHOP)),
            lambda f: f.page == Page.BOARD or f.page in PREP_OVERLAYS - {Page.SHOP, Page.BENCH_FULL}
            or f.page == Page.BENCH_FULL and not f.shop_open and f.has("商店", area=ui.BOARD_SHOP),
            "未确认收起商店", seconds=7, attempts=2,
        )

    def _record_automatic_batch(self, stage, refreshes, gold_before, gold_after):
        batch = refreshes + self._automatic_batches[stage]
        self._automatic_batches[stage] += 1
        self.autonomous_shop_unavailable.setdefault(stage, set()).clear()
        self.autonomous_catalog_misses.pop((stage, refreshes), None)
        self._shop_batch_marks.pop((stage, refreshes), None)
        self.shop_catalog = None
        self._run_log.count("自动换批")
        if record := getattr(self.autonomous_strategy, "record_refresh", None):
            record(cw.RefreshReceipt(stage, batch, None, gold_before, gold_after,
                                     changed=True, dispatched=False, automatic=True))

    def _settle_shop(self, frame):
        previous = frame
        auto_refresh = frame.page == Page.SHOP and frame.shop_auto_refreshing

        def settled(f):
            nonlocal previous, auto_refresh
            if f.page in PREP_OVERLAYS - {Page.SHOP}:
                return True
            if f.page == Page.SHOP and f.shop_auto_refreshing:
                auto_refresh = True
            ready = (previous.page == f.page == Page.SHOP
                     and not (f.shop_auto_refreshing or previous.shop_auto_refreshing)
                     and f.gold is not None and f.gold == previous.gold and not f.shop_catalog_changed(previous))
            if ready:
                f.shop_settled_after_auto_refresh = auto_refresh
            previous = f
            return ready

        def finish(current):
            stage = frame.stage or current.stage
            if (auto_refresh and stage and current.page == Page.SHOP and current.stage in (None, stage)
                    and current.shop_catalog_changed(frame)):
                self._record_automatic_batch(stage, self.stage_refreshes.get(stage, 0), frame.gold, current.gold)
            return current

        try:
            return finish(self._expect(settled, 8, "商店商品尚未稳定"))
        except CurrencyWarsReadTimeout:
            current = self.frame
            if current is None or current.page != Page.SHOP or not current.shop_auto_refreshing:
                raise
        # 强制刷新期间商品每 4 秒一变，不读也不点，刷完再按常规核对。
        log.debug(f"{current.stage}商店正在强制刷新，刷完再读商品")
        return finish(self._expect(settled, SHOP_FORCED_REFRESH_SECONDS, "商店强制刷新后商品尚未稳定"))

    def _open_rail_shop(self, frame, board, action):
        stage = board.stage
        key = stage, "开拓商店查看"

        def entry(f):
            if (stage and f.page == Page.BOARD and f.stage == stage == action.stage and not self.held_deployment
                    and key not in self.deferred_operations and action.point and ui.point(f.rail_entry()) == action.point):
                return action.point

        if not self.enable_rail_shop or not entry(frame):
            raise CurrencyWarsUnavailable(f"{stage} 开拓银轨入口未授权、已派发或位置已变")

        def mark_entry():
            self.deferred_operations.add(key)
            self._rail_boards[stage] = board

        updated = self._click_to(
            frame, entry, lambda f: f.page == Page.CHOICE or f.page == Page.RAIL_SHOP and f.stage == stage,
            "未确认开拓银轨商店入口", seconds=5, attempts=1, before_click=mark_entry)
        if updated.page != Page.RAIL_SHOP:
            self._rail_boards.pop(stage, None)
        return updated

    def _exchange_rail(self, frame, board):
        stage = board.stage
        stop = stage, "停止开拓兑换"
        if not self.enable_rail_shop or self.autonomous_strategy is None:
            raise CurrencyWarsUnavailable(f"{stage} 未授权开拓力兑换")
        for _ in ui.RAIL_COLUMNS:
            if (frame.page != Page.RAIL_SHOP or not stage or frame.stage != stage or self.held_deployment
                    or stop in self.deferred_operations
                    or sum(node == stage for node, _, _ in self._rail_attempts) >= len(ui.RAIL_COLUMNS)):
                break
            catalog = frame.rail_catalog
            if not catalog or catalog.currency != "开拓力" or not catalog.balance or not catalog.offers:
                break
            state = cw.ShopSnapshot(replace(board, gold=None), None, (), rail_catalog=catalog)
            self._autonomous_step(frame, stage)
            action = self.autonomous_strategy.decide_shop(state)
            self._run_log.plan("商店", action)
            self._emit_autonomous_trace()
            if isinstance(action, cw.CloseShopAction):
                break
            if not isinstance(action, cw.ExchangeRailOfferAction):
                raise CurrencyWarsUnavailable(f"{stage} 银轨目录只接受开拓力兑换或关店")
            offer = action.offer
            if (action.stage != stage or action.currency != catalog.currency or action.balance != catalog.balance
                    or offer not in catalog.offers or not offer.name or not offer.point
                    or offer.column not in range(len(ui.RAIL_COLUMNS)) or not offer.price
                    or not 0 < offer.price <= catalog.balance):
                raise CurrencyWarsUnavailable(f"{stage} 开拓兑换授权与原列、报价或余额不符")
            key = stage, offer.name, catalog.balance
            if key in self._rail_attempts:
                break

            def locate(f):
                if (key not in self._rail_attempts and f.page == Page.RAIL_SHOP and f.stage == stage
                        and f.rail_catalog and f.rail_catalog.currency == action.currency
                        and f.rail_catalog.balance == action.balance and offer in f.rail_catalog.offers):
                    return offer.point

            def received(f):
                return (key in self._rail_attempts and f.page == Page.RAIL_SHOP and f.stage == stage
                        and f.rail_catalog and f.rail_catalog.currency == action.currency
                        and f.rail_catalog.balance == catalog.balance - offer.price)

            try:
                frame = self._click_to(frame, locate, received, "未核实开拓力扣减", seconds=5, attempts=1,
                                       before_click=lambda: self._rail_attempts.add(key))
            except CurrencyWarsRecoverable as error:
                self.deferred_operations.add(stop)
                self._run_log.issue("兑换", self.frame, f"{offer.name} {error}")
                log.warning(f"{stage} {offer.name}兑换未确认，本节点停止兑换：{error}")
                frame = self.frame or frame
                break
        return frame

    def _rail_shop(self, frame):
        stage = frame.stage
        next_pages = PREP_OVERLAYS - {Page.RAIL_SHOP} | {Page.BOARD, Page.END_MATCH_CONFIRM}
        if self._move_dialog_slots:
            next_pages |= MOVE_INTERRUPTS - {Page.RAIL_SHOP}
        key = stage, "开拓商店"

        def current_shop(f):
            return f.page == Page.RAIL_SHOP and f.stage == stage

        def advanced(f):
            return f.page in next_pages

        def catalog(f):
            return current_shop(f) and f.rail_catalog_ready()

        def launch(f):
            if current_shop(f) and (card := f.rail_launch()):
                return ui.RAIL_LAUNCH_CENTER if key in self.deferred_operations else card.point
            return None

        closes = 0

        def close_target(f):
            # 实机上免费启动前点击空白不会关店，只有确认目录后才发送退出输入。
            if catalog(f):
                return ((12, 12),) if closes < 2 else ()
            return None

        def close(f, *target, mark_sent):
            if not target:
                return self._press_key("esc", mark_sent=mark_sent)

            def remember_click():
                nonlocal closes
                closes += 1

            return self._tap(f, target[0], mark_sent=mark_sent, before_click=remember_click)

        try:
            frame = self._expect(
                lambda f: advanced(f) or catalog(f) or key not in self.deferred_operations and launch(f) is not None,
                10, "未确认开拓商店商品或免费启动项",
            )
            if current_shop(frame) and not catalog(frame):
                frame = self._click_to(
                    frame, launch, lambda f: advanced(f) or catalog(f),
                    "未确认免费开拓商店启动项到账", seconds=10, attempts=2, retry_after=4,
                    before_click=lambda: self.deferred_operations.add(key),
                )
                log.info("已确认免费开拓商店启动项或新的备战页面")
            if not current_shop(frame):
                return frame
            if self.enable_rail_shop and self.autonomous_strategy is not None and not self._move_dialog_slots:
                board = self._rail_boards.pop(stage, None) or self.last_board
                if board and board.stage == stage:
                    frame = self._exchange_rail(frame, board)
                    if not current_shop(frame):
                        return frame
            return self._action(
                frame, close_target, close, advanced, "未从开拓商店返回备战", seconds=6,
                attempts=2 if self._move_dialog_slots else 3,
            )
        except CurrencyWarsRecoverable as error:
            raise CurrencyWarsUnavailable(f"{stage} {error}，已保留当前现场") from error

    def _refresh_shop(self, before, price, refreshes, stage):
        batch = refreshes + self._automatic_batches[stage]
        record = getattr(self.autonomous_strategy, "record_refresh", None)
        if (price is None or price < 0 or before.gold is None or before.gold < price
                or self.free_refresh_only and (price != 0 or refreshes != 0)
                or before.stage not in (None, stage) or before.page != Page.SHOP):
            if record:
                record(cw.RefreshReceipt(stage, batch, price, before.gold, None, changed=False, dispatched=False))
            raise CurrencyWarsActionUnready(f"{stage} 商店或刷新报价、余额不符")
        minimum_gold = before.gold - price
        previous = None
        pressed = False
        confirmed = False
        labels = ("免费刷新",) if self.free_refresh_only else ui.SHOP_REFRESH_LABELS
        autonomous = self.autonomous_strategy is not None
        automatic = False

        def current_shop(f):
            return f.page == Page.SHOP and f.stage in (None, stage)

        def refresh_button(f):
            if pressed or not current_shop(f) or f.shop_auto_refreshing:
                return None
            if self.free_refresh_only and f.shop_refresh_price != 0:
                raise CurrencyWarsActionUnready(f"{stage} 免费刷新报价已变化或缺失，取消本次刷新")
            if f.gold == before.gold and f.shop_refresh_price == price and not f.shop_catalog_changed(before):
                if label := f.find(*labels, area=ui.SHOP_REFRESH):
                    return label.point
            return None

        def mark_refresh():
            nonlocal pressed
            pressed = True

        def refreshed(f):
            nonlocal previous, automatic
            if f.page in PREP_OVERLAYS - {Page.SHOP}:
                return True
            if (not pressed and self.track_reward_nodes and current_shop(f) and f.stage == stage
                    and stage not in self._reward_nodes and f.active_reward_node):
                # 首次发现奖励标记时，先将新事实交回策略，不沿用旧画面上的授权。
                return True
            # 稳定的新商品确认刷新，余额下限限制扣费，返还和额外收益随局内效果变化。
            if pressed and autonomous and current_shop(f) and f.shop_auto_refreshing:
                automatic = True
            changed = (pressed and current_shop(f) and f.gold is not None
                       and f.gold >= minimum_gold and f.shop_catalog_changed(before))
            settled = (changed and previous is not None and f.gold == previous.gold
                       and not f.shop_catalog_changed(previous))
            previous = f if changed else None
            return settled

        try:
            frame = self._click_to(
                before, refresh_button, refreshed, "商店刷新后未确认金币及商品变化",
                seconds=8, attempts=1, same_view=current_shop, before_click=mark_refresh,
                position_only=autonomous,
            )
            if automatic and frame.page == Page.SHOP:
                frame = self._settle_shop(frame)
                if frame.page == Page.SHOP and (not current_shop(frame) or frame.gold is None
                                                or frame.gold < minimum_gold or not frame.shop_catalog_changed(before)):
                    raise CurrencyWarsUnavailable(f"{stage} 自动刷新结束后未核实货架和余额，停止交易")
            confirmed = (pressed and current_shop(frame) and frame.gold is not None
                         and frame.gold >= minimum_gold and frame.shop_catalog_changed(before))
            if pressed and autonomous and not confirmed:
                raise CurrencyWarsUnavailable(f"{stage} 刷新已派发，货架回执中断，停止交易")
        except CurrencyWarsRecoverable as error:
            if self.autonomous_strategy is not None and pressed:
                raise CurrencyWarsUnavailable(f"{stage} 刷新已派发，结果未明，停止购买：{error}") from error
            raise
        finally:
            if pressed and not confirmed:
                self.deferred_operations.add((stage, "商店"))
            if confirmed:
                self.stage_refreshes[stage] = refreshes + 1
            if record:
                record(cw.RefreshReceipt(stage, batch, price, before.gold, frame.gold if confirmed else None,
                                         changed=confirmed, dispatched=pressed))
        if confirmed:
            self._run_log.count("免费刷新" if price == 0 else "付费刷新")
            self._run_log.trade("刷新", before.gold, frame.gold)
            log.info(f"商店已刷新，报价 {price} 金，金币 {before.gold} → {frame.gold}")
        return frame, confirmed

    @staticmethod
    def _shop_columns(frame, offers):
        offered = {offer.column for offer in offers}
        empty, special, unknown = set(), [], set()
        for column in range(5):
            if column in offered:
                continue
            if frame.shop_slot_empty(column):
                empty.add(column)
            elif ui.player_trailblazer(name := frame.shop_column_name(column)):
                special.append((column, name))
            else:
                unknown.add(column)
        return frozenset(empty), tuple(special), frozenset(unknown)

    def _allow_incomplete_catalog(self, stage, refreshes):
        return (self.allow_partial_shop and self.autonomous_strategy is not None
                and self.autonomous_catalog_misses[stage, refreshes] > SHOP_CATALOG_RETRIES)

    def _shop_offers(self, frame, stage, refreshes, *, receipt=None):
        offers = frame.offers
        for column, failure in getattr(frame, "shop_read_failures", {}).items():
            if receipt is not None and column == receipt.column and failure.blank:
                receipt.pending[failure.detail] = frame
            else:
                self._run_log.shop_failure(stage, refreshes, column, failure.detail,
                                           getattr(frame, "shop_read_context", ""), frame=frame)
        return offers

    def _read_shop_batch(self, frame, stage, refreshes, *, receipt=None):
        """每批只计实际读到的缺栏，不因购买回执再次缓存同一帧而重复计数。"""
        key = stage, refreshes
        track = self.allow_partial_shop and self.autonomous_strategy is not None
        exhausted = self._allow_incomplete_catalog(stage, refreshes)
        attempt = self.autonomous_catalog_misses[key] + 1
        if track:
            visit = "同批复访" if exhausted else f"第{attempt}次识别"
            frame.shop_read_context = f"{visit}，"
        offers = tuple(self._shop_offers(frame, stage, refreshes, receipt=receipt))
        empty, special, unknown = self._shop_columns(frame, offers)
        if track:
            # 同栏补货不会换批。多栏已知实物一起变化时，即使刷新数不变也须解除旧批限制。
            # 只以栏位指纹关联同批限次，不能代替买经验后应重新读取的商品记录。
            known = {o.column: hash((o.name, o.stars, o.cost)) for o in offers}
            known.update((i, None) for i in empty)
            known.update((i, hash(name)) for i, name in special)
            previous = self._shop_batch_marks.setdefault(key, {})
            changed = {i for i in previous.keys() & known.keys() if previous[i] != known[i]}
            if len(changed) > 1:
                self._record_automatic_batch(stage, refreshes, None, frame.gold)
                previous = self._shop_batch_marks.setdefault(key, {})
                exhausted, attempt = False, 1
                log.info(f"{stage} 货架多栏变化{sorted(i + 1 for i in changed)}，重新评估整批，解除上批限制")
            previous.update(known)
        if unknown and track and not exhausted:
            self.autonomous_catalog_misses[key] = attempt
            columns = "、".join(str(i + 1) for i in sorted(unknown))
            self._run_log.issue("商店重读", frame, f"批次{refreshes} 第{columns}栏未识别", attempt=attempt)
            if attempt <= SHOP_CATALOG_RETRIES:
                log.info(f"{stage} 第 {columns} 栏未识别，将安排第 {attempt}/{SHOP_CATALOG_RETRIES} 次重试，"
                         f"刷新批次={refreshes}")
            else:
                log.warning(f"{stage} 第 {columns} 栏仍未识别，已重试 {SHOP_CATALOG_RETRIES} 次，"
                            f"刷新批次={refreshes}，交由策略评估")
        return offers, empty, special, unknown

    def _remember_catalog(self, shop_frame, stage, offers, refreshes, *, sold=None):
        """部分缓存明确保留未知栏。仅授权的策略可在重试耗尽后使用。"""
        if self.anonymous_slots:
            return
        _, _, unknown = self._shop_columns(shop_frame, offers)
        if unknown and not self._allow_incomplete_catalog(stage, refreshes):
            self.shop_catalog = None
            return
        unavailable = self.autonomous_shop_unavailable.get(stage, ())
        remaining = tuple(offer for offer in offers if offer != sold and offer.column not in unavailable)
        self.shop_catalog = ShopCatalog(stage, remaining, shop_frame.shop_refresh_price, refreshes, unknown)

    def _shop_needs_visit(self, board, refreshes, experience_price):
        """本节点读过完整商品后，用当前棋盘复算商店决策。不会购买也不会刷新时不再打开商店。"""
        catalog = self.shop_catalog
        if catalog is None or catalog.stage != board.stage:
            log.debug(f"{board.stage}本节点还没读过商品，打开商店")
            return True
        if catalog.refreshes != refreshes:
            log.debug(f"{board.stage}商店刷新次数已变化，打开商店")
            return True
        if (offer := self.shop_rules.shop_purchase(board, catalog.offers, experience_price=experience_price)) is not None:
            log.debug(f"{board.stage}按当前阵容和金币会购买{offer.name}，打开商店")
            return True
        price = catalog.refresh_price
        if price is not None and self.shop_rules.should_refresh(board, price, refreshes, experience_price=experience_price):
            log.debug(f"{board.stage}按当前阵容和金币会刷新商店，打开商店")
            return True
        log.debug(f"{board.stage}商店商品已读过，按当前阵容和金币复算无需购买或刷新，不再打开")
        return False

    def _remember_open_shop(self, frame):
        """自动展开的商店等商品稳定后记下，备战时按当前阵容复算是否还要打开。"""
        if self.anonymous_slots or not frame.stage:
            return frame
        stage = frame.stage
        if self.track_reward_nodes:
            self._observe_reward_node(frame, stage)
        try:
            frame = self._settle_shop(frame)
        except CurrencyWarsReadTimeout:
            return self.frame or frame
        if frame.page == Page.SHOP and frame.stage == stage:
            refreshes = self.stage_refreshes.get(stage, 0)
            offers = (self._read_shop_batch(frame, stage, refreshes)[0] if self.allow_partial_shop
                      else self._shop_offers(frame, stage, refreshes))
            self._remember_catalog(frame, stage, offers, refreshes)
        return frame

    def _shop(self, frame, board, refreshes, *, experience_price=None):
        self.shop_catalog = None
        frame = self._open_shop(frame)
        unavailable_columns = set()
        while frame.page == Page.SHOP:
            frame = self._settle_shop(frame)
            if frame.page != Page.SHOP or frame.stage not in (None, board.stage):
                break
            shop_board = replace(board, gold=frame.gold)
            offers = tuple(offer for offer in self._shop_offers(frame, board.stage, refreshes)
                           if offer.column not in unavailable_columns)
            debug = bool(board.lineup and log.logger.isEnabledFor(DEBUG))
            skipped = {} if debug else None
            offer = self.shop_rules.shop_purchase(shop_board, offers, experience_price=experience_price, skipped=skipped)
            if debug:
                selected = f"本轮选中{offer.name}（第 {offer.column + 1} 栏）" if offer else "本轮没有购买计划"
                details = [f"第 {card.column + 1} 栏 {card.name}（{card.stars} 星，{card.cost} 金）{skipped[card]}"
                           for card in offers if card in skipped]
                if not offers:
                    details.append("未识别到商品")
                mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
                log.debug(f"货币战争 {mode_name} {board.stage} 商店，" + "；".join([selected, *details]))
            if offer:
                action = cw.BuyShopOfferAction(offer, self.shop_rules.merge_purchase(shop_board, offer))
                result = self._buy_shop_offer(frame, board, action, offers, refreshes,
                                             unavailable_columns=unavailable_columns)
                if result[2] is not None:
                    return result
                frame = result[0]
                continue
            price = frame.shop_refresh_price
            if price is None or not self.shop_rules.should_refresh(
                    shop_board, price, refreshes, experience_price=experience_price):
                self._remember_catalog(frame, board.stage, offers, refreshes)
                break
            frame, pressed = self._refresh_shop(frame, price, refreshes, board.stage)
            refreshes += int(pressed)
            if pressed:
                unavailable_columns.clear()
        if frame.page == Page.SHOP:
            frame = self._close_shop(frame)
        return frame, refreshes, False

    def _shop_purchase_target(self, frame, before, offer, same_offer):
        if frame.gold != before.gold or frame.gold is None or frame.gold < offer.cost:
            self._input_block = f"金币{before.gold}→{frame.gold}，需{offer.cost}金"
            return None
        card = same_offer(frame)
        if card is None or (self.anonymous_slots and not card.front):
            self._input_block = f"第{offer.column + 1}栏未核对到{offer.name} {offer.stars}★ {offer.cost}金"
            return None
        if not frame.shop_price_matches(card):
            self._input_block = f"第{card.column + 1}栏{card.name}局部报价未确认，预期{card.cost}金"
            return None
        return (card.point,)

    def _shop_purchase_balance(self, frame, balance, minimum_gold, offer, stage):
        # 售空后金币可能尚未更新，或成交时有额外收入。读数不符时用备战页复核。
        if balance == minimum_gold and (frame.page != Page.BOARD or frame.gold in (None, minimum_gold)):
            return frame, balance
        if frame.page == Page.BOARD:
            frame = self._expect(lambda f: f.page in PREP_OVERLAYS or f.page == Page.BOARD
                                 and f.gold is not None and f.gold >= minimum_gold, 8,
                                 f"{offer.name}卡位已售空，未确认剩余金币至少 {minimum_gold}")
            if frame.page == Page.BOARD:
                return frame, frame.gold
        self.deferred_operations.add((stage, "商店"))
        self._run_log.issue("购买余额", frame, f"{offer.name} 余额核验中断")
        log.warning(f"{stage} {offer.name}成交余额复核被{frame.page.value}打断，本节点暂停购买，等待读盘核对")
        return frame, None

    def _verify_restock(self, frame, board, offer, slot, balance, portrait):
        def arrived(f):
            return (f.page == Page.BOARD and f.stage == board.stage and f.gold == balance
                    and [s for s in board.empty_bench if f.slot_occupied(s.point)] == [slot]
                    and self._card_stars(f, slot) == offer.stars
                    and cv2.absdiff(f.slot_mark(slot.point), portrait).mean() <= 20)

        if not arrived(frame):
            raise CurrencyWarsUnavailable(f"{board.stage} 已扣款，{offer.name}新卡位置、肖像或星级未核实，停止购买")
        identity = self._cached_identity(frame, slot)
        if offer.name not in self.unit_outputs or identity and identity[1] != offer.name:
            detail = self._open_detail(frame, slot, check_portrait=True, ready=arrived)
            if (detail.page != Page.DETAIL or detail.stage not in (None, board.stage)
                    or ui._employee_name(detail.employee_name(local=True)) != ui._employee_name(offer.name)):
                raise CurrencyWarsUnavailable(f"{board.stage} 已扣款，新占候补详情未确认是{offer.name}，停止购买")
            self.unit_outputs[offer.name] = detail.employee_output(allow_dual=self.autonomous_strategy.allow_dual_output)
            frame = self._close_detail(detail)
            if not arrived(frame):
                raise CurrencyWarsUnavailable(f"{board.stage} 核实{offer.name}详情后棋盘变化，停止购买")
        else:
            log.debug(f"{board.stage} 同栏补货，唯一新增候补格和星级均吻合，沿用本局已核实姓名{offer.name}")
        mark = frame.slot_mark(slot.point)
        self.slot_cache[slot.zone, slot.index] = SlotIdentity(
            cv2.resize(mark, (12, 12)).astype(np.int16), offer.name, self.unit_outputs[offer.name], mark.copy())
        unit = cw.Unit(offer.name, offer.front, bool(offer.back), offer.stars)
        return frame, replace(slot, occupied=True, unit=unit)

    def _buy_shop_offer(self, frame, board, action, offers, refreshes, *, unavailable_columns=None):
        before = frame
        offer, merge_pair = action.offer, action.merges
        autonomous = self.autonomous_strategy is not None
        if autonomous and (offer not in offers or not board.stage or frame.stage not in (None, board.stage)
                           or frame.gold is None or offer.cost < 0 or offer.column in (unavailable_columns or ())):
            raise CurrencyWarsUnavailable(f"{board.stage} 购买授权与当前商品、节点或余额不符")
        minimum_gold = before.gold - offer.cost
        pressed = interfered = auto_refresh = restocked = False
        arrival = received_slot = None
        originals = tuple(s for s in board.slots if s.occupied and not s.blocked and s.unit
                          and ui._employee_name(s.unit.name) == ui._employee_name(offer.name))
        pair = tuple(s for s in originals if s.unit.stars == offer.stars)

        def same_offer(f):
            cards = self._shop_offers(f, board.stage, refreshes, receipt=receipt if pressed else None)
            return next((card for card in cards if (card.name, card.cost, card.column)
                         == (offer.name, offer.cost, offer.column) and card.stars == offer.stars), None)

        def unchanged_shop(f):
            return (not interfered and f is not None and f.page == Page.SHOP and before.stage == f.stage == board.stage
                    and f.gold == before.gold and not f.shop_auto_refreshing
                    and tuple(f.offers) == tuple(offers) and not f.shop_slot_empty(offer.column)
                    and not f.shop_changed(before, offer.column) and not f.shop_catalog_changed(before)
                    and all(not f.slot_occupied(s.point) for s in board.empty_bench)
                    and all(f.slot_occupied(s.point) and self._card_stars(f, s) == s.unit.stars
                            and f.slot_portrait_score(s.point, before.slot_mark(s.point)) >= IDENTITY_PORTRAIT_SCORE
                            for s in originals)
                    and (not merge_pair or len(pair) == 2))

        def locate(f):
            if pressed or autonomous and (f.stage not in (None, board.stage) or f.shop_auto_refreshing):
                return None
            return self._shop_purchase_target(f, before, offer, same_offer)

        purchase_note = f"第{offer.column + 1}栏{offer.name}成交"
        def mark_purchase():
            nonlocal pressed
            pressed = True
            if autonomous:
                self._run_log.unverified.add(purchase_note)
            if self.anonymous_slots:
                self.deferred_operations.add((board.stage, DEFAULT_OPENING_RECRUITMENT))

        def buy(f, point, *, mark_sent):
            return self._tap(f, point, mark_sent=mark_sent, before_click=mark_purchase)

        def restock_arrival(f):
            if any(before.slot_occupied(s.point) for s in board.empty_bench):
                return None
            fresh = [s for s in board.empty_bench if f.slot_occupied(s.point)]
            if len(fresh) == 1:
                return fresh[0], f.slot_mark(fresh[0].point).copy()
            return None

        def sold(f):
            nonlocal arrival, interfered, auto_refresh
            if not pressed or f.page != Page.SHOP or autonomous and f.stage not in (None, board.stage):
                return False
            if autonomous and f.shop_auto_refreshing:
                auto_refresh = interfered = True
                return False
            if autonomous and (f.gold != before.gold or f.shop_changed(before, offer.column)
                               or tuple(f.offers) != tuple(offers) or any(f.slot_occupied(s.point) for s in board.empty_bench)):
                interfered = True
            if f.shop_changed(before, offer.column) and same_offer(f) is None:
                return f.gold == minimum_gold or f.shop_slot_empty(offer.column)
            if (autonomous and offer.cost > 0 and f.gold == minimum_gold and not auto_refresh
                    and same_offer(f) is not None):
                if merge_pair:
                    return len(pair) == 2 and any(f.slot_occupied(s.point) and
                                                   (self._card_stars(f, s) or 0) > offer.stars for s in pair)
                arrival = restock_arrival(f)
                return arrival is not None
            return False

        with ShopReceipt(self._run_log, board.stage, refreshes, offer.column) as receipt:
            try:
                frame = self._action(
                    frame, locate, buy,
                    lambda f: f.page in PREP_OVERLAYS - {Page.SHOP} or sold(f),
                    f"购买{offer.name}后未确认扣费和商店卡位变化", seconds=8, attempts=1,
                )
            except (CurrencyWarsReceiptTimeout, CurrencyWarsActionUnready, CurrencyWarsReadTimeout) as error:
                current = self.frame
                if autonomous:
                    if not isinstance(error, CurrencyWarsReadTimeout) and unchanged_shop(current):
                        frame = self._settle_shop(current)
                        if unchanged_shop(frame) and not getattr(frame, "shop_settled_after_auto_refresh", False):
                            blocked = self.autonomous_shop_unavailable.setdefault(board.stage, set())
                            blocked.add(offer.column)
                            self._run_log.unverified.discard(purchase_note)
                            if unavailable_columns is not None:
                                unavailable_columns.add(offer.column)
                            log.warning(f"{board.stage} {offer.name}购买未生效，金币、货架、持牌均未变，"
                                        f"本批跳过第 {offer.column + 1} 栏：{error}")
                            return frame, refreshes, None
                    if pressed:
                        raise CurrencyWarsUnavailable(f"{board.stage} 购买{offer.name}已派发，结果未明：{error}") from error
                    raise
                raise
            if frame.page != Page.SHOP:
                if pressed:
                    self.deferred_operations.add((board.stage, "商店"))
                return frame, refreshes, False
            try:
                if autonomous:
                    frame = self._settle_shop(frame)
                    if frame.page != Page.SHOP or frame.stage not in (None, board.stage):
                        raise CurrencyWarsUnavailable(f"{board.stage} 购买{offer.name}后货架被打断，停止购买")
                    actual = self._read_shop_batch(frame, board.stage, refreshes, receipt=receipt)[0]
                    self._remember_catalog(frame, board.stage, actual, refreshes)
                    visible = next((o for o in actual if o.column == offer.column), None)
                    restocked = (visible is not None and (visible.name, visible.cost, visible.stars)
                                 == (offer.name, offer.cost, offer.stars))
                    # 特殊卡消失和底层常规卡露出之间，可能短暂显示空栏。
                    auto_refresh |= bool(getattr(frame, "shop_settled_after_auto_refresh", False))
                    if restocked and not merge_pair and arrival is None and offer.cost > 0:
                        arrival = restock_arrival(frame)
                    if restocked and (auto_refresh or not merge_pair and not arrival or frame.gold != minimum_gold):
                        raise CurrencyWarsUnavailable(f"{board.stage} {offer.name}原栏仍是同款，未核实唯一到账，停止购买")
                    status = ("同栏补货" if restocked else f"换为{visible.name}" if visible else
                              "售空" if frame.shop_slot_empty(offer.column) else "原栏未确认")
                    log.info(f"{board.stage} 购买后第{offer.column + 1}栏{status}，实读货架"
                             f"{[(o.column + 1, o.name, o.stars, o.cost) for o in actual]}")
                balance = frame.gold
                frame = self._close_shop(frame)
                if arrival:
                    frame, received_slot = self._verify_restock(frame, board, offer, arrival[0], minimum_gold, arrival[1])
                if autonomous and (frame.page not in (Page.BOARD, Page.BENCH_FULL) or frame.stage != board.stage):
                    raise CurrencyWarsUnavailable(f"{board.stage} 购买{offer.name}后未核实原棋盘，停止购买")
                frame, balance = self._shop_purchase_balance(frame, balance, minimum_gold, offer, board.stage)
            except CurrencyWarsRecoverable as error:
                if autonomous:
                    raise CurrencyWarsUnavailable(f"{board.stage} 购买{offer.name}后回执未核准：{error}") from error
                raise
            confirmed = balance is not None and balance >= minimum_gold
            receipt.confirmed = confirmed
        if confirmed:
            self._run_log.unverified.discard(purchase_note)
            stars = f"{offer.stars} 星" if offer.stars > 1 else ""
            self._run_log.count(f"购买{offer.name}")
            self._run_log.trade(f"购买{offer.name}", before.gold, balance)
            log.info(f"{self._run_log.prefix}已购买{stars}{offer.name}，金币 {before.gold} → {balance}，第{offer.column + 1}栏")
            if not autonomous:
                self._remember_catalog(before, board.stage, offers, refreshes, sold=offer)
            self.purchased_card = None
            if not arrival and not merge_pair and not self.anonymous_slots and not auto_refresh:
                self.purchased_card = PurchasedCard(board.stage, offer.name,
                                                    frozenset(slot.index for slot in board.empty_bench))
        if confirmed and merge_pair and frame.page == Page.BOARD:
            if self.autonomous_strategy is not None:
                frame = self._verify_merge(board, offer.name, stars=offer.stars, current=frame)
            else:
                frame = self._verify_merge(board, offer.name)
        if confirmed and autonomous:
            return frame, refreshes, cw.ShopPurchaseReceipt(
                board.stage, offer, before.gold - balance, received_slot, restocked)
        return frame, refreshes, confirmed

    def _verify_merge(self, before, name, *, stars=None, current=None):
        autonomous = self.autonomous_strategy is not None and stars is not None
        copies = (tuple(s for s in cw._owned(before, name) if s.unit.stars == stars) if autonomous else
                  tuple(s for s in before.slots if s.unit and s.unit.name == name))
        old_level = stars if autonomous else max(slot.unit.stars or 0 for slot in copies)
        previous_survivor = None

        def confirmed(f):
            nonlocal previous_survivor
            if f.page in PREP_OVERLAYS:
                return True
            if f.page != Page.BOARD or f.stage != before.stage:
                previous_survivor = None
                return False
            if autonomous:
                occupied = [slot for slot in copies if f.slot_occupied(slot.point)]
                if any((self._card_stars(f, slot) or 0) > stars for slot in occupied):
                    return True
                survivor = occupied[0] if len(copies) == 2 and len(occupied) == 1 else None
                if survivor is not None and not self._cached_identity(f, survivor):
                    survivor = None
                stable = survivor is not None and survivor == previous_survivor
                previous_survivor = survivor
                return stable
            return any((self._card_stars(f, slot) or 0) > old_level for slot in copies if f.slot_occupied(slot.point)) or (
                any(not f.slot_occupied(slot.point) for slot in copies if slot.unit.stars == 1)
            )

        # 收店回执已经是购买后的新帧。只有原两张明确合成同人高一星时才省去等待。
        settled = None
        if (autonomous and current is not None and current.page == Page.BOARD and current.stage == before.stage
                and current.capacity == (before.used, before.capacity) and len(copies) == 2):
            remaining = [s for s in copies if current.slot_occupied(s.point)]
            if len(remaining) == 1:
                survivor = remaining[0]
                identity = self._cached_identity(current, survivor)
                if (identity and identity[1] == survivor.unit.name
                        and self._card_stars(current, survivor) == stars + 1
                        and current.card_star_pattern_matches(survivor, stars + 1)):
                    settled = current
        # 星标被遮挡、动画未结束或改落其他格时，保留原来的独立取帧和等待时间。
        if settled is None:
            settled = self._wait(confirmed, 5)
        if settled is not None:
            if autonomous and settled.page == Page.BOARD:
                for slot in copies:
                    retained = None
                    if settled.slot_occupied(slot.point):
                        entry = self._cached_identity(settled, slot)
                        observed_stars = self._card_stars(settled, slot)
                        if isinstance(entry, SlotIdentity) and (slot == previous_survivor
                                or (observed_stars or 0) > stars):
                            self.slot_cache[slot.zone, slot.index] = entry._replace(stars=observed_stars)
                            if all(other.unit.equipment == 0 for other in copies if other != slot):
                                gear = self.autonomous_worn_gear.get((slot.point, slot.unit.name, stars))
                                if gear is not None:
                                    retained = replace(slot, unit=replace(slot.unit, stars=observed_stars)), gear
                    self._forget_autonomous_worn(slot.point)
                    if retained is not None:
                        self._remember_autonomous_worn(*retained)
            if settled.page == Page.BOARD:
                log.info(f"{self._run_log.prefix}已核对{name}自动合成的卡位变化")
            else:
                log.info(f"{self._run_log.prefix}{name}购买已确认，合星核对被弹窗打断，回场重读持牌")
            return settled
        log.info(f"{name}购买已到账，按最新棋盘重新读取星级")
        return self.frame

    def _can_buy_exp(self, board, price):
        return self.shop_rules.should_buy_exp(board, price) or (
            board.stage not in self.experience_probes and self.shop_rules.should_probe_exp(board, price)
        )

    def _experience_board(self, board, price):
        """只将当前有效的词条和同节点、同报价的实扣交给策略。"""
        growth = (board.level or 0) >= 8 and "成长的烦恼" in (self.enemy_affixes.active or ())
        charged = self._experience_prices.get((board.stage, price, growth))
        return replace(board, experience_surcharge=growth, experience_paid=(price, charged) if charged else None,
                       exp_per_purchase=self._experience_gains.get(board.stage, board.exp_per_purchase))

    def _execute_experience_plan(self, frame, board, price, action):
        """L4 在原授权内逐笔结算，只有明确的重新授权才会补点按钮。"""
        board = self._experience_board(board, price)
        stage = board.stage
        count = 1 if board.exp is None else board.purchases_to_level
        if (not stage or not price or price < 0 or action.quoted_price not in (None, price)
                or board.gold is None or board.level is None or action.probe != (board.exp is None)
                or not 4 <= action.max_gain <= 8
                or not 1 <= action.times <= count or (stage, "经验") in self.deferred_operations
                or action.probe and stage in self.experience_probes):
            raise CurrencyWarsActionUnready(f"{stage} 经验报价、数量或试买状态与指令不符")
        budget = min(board.gold, action.budget if action.budget is not None else action.times * price)
        log.info(f"{stage} [经验计划] 授权{action.times}次，预算{budget}金，单价{price}金，"
                 f"经验{board.exp}，等级{board.level}，人口{board.used}/{board.capacity}")
        for index in range(action.times):
            expected = board.experience_price(price)
            if budget < expected or expected > price and not action.allow_single_extra_gold:
                if not index:
                    raise CurrencyWarsActionUnready(f"{stage} 当前经验费用{expected}金超出授权预算或加价许可")
                log.info(f"{stage} 经验预算剩余{budget}金，停止原计划")
                break
            remaining = replace(action, times=action.times - index, budget=budget, quoted_price=price)
            updated, button = self._pay_experience(frame, board, price, remaining)
            retried = updated is None
            if retried:
                authorize = getattr(self.autonomous_strategy, "authorize_experience_retry", None)
                if not authorize or authorize(board, remaining) is not True:
                    raise CurrencyWarsUnavailable(f"{stage} 经验回执超时，未获策略重新授权，不补点")
                log.warning(f"{stage} 经验账面及按钮持续未变，已重新授权，本节点补点一次")
                updated, _ = self._pay_experience(self.frame, board, price, remaining, retry_button=button)
            if action.probe and stage not in self.experience_probes:
                return updated
            cost = board.gold - updated.gold
            self._run_log.unverified.discard("买经验扣款与到账")
            budget -= cost
            self.shop_catalog = None
            self.preparation_progress += 1
            self._experience_prices[stage, price, board.experience_surcharge] = cost
            leveled = updated.level != board.level or updated.capacity[1] > board.capacity
            if leveled:
                self.deferred_operations.discard((stage, "部署"))
            gain = None
            if board.exp and updated.experience and updated.level in (board.level, board.level + 1):
                gain = updated.experience[0] - board.exp[0] + (board.exp[1] if leveled else 0)
                if 4 <= gain <= action.max_gain:
                    self._experience_gains[stage] = gain
                else:
                    gain = None
            self._run_log.count("经验到账")
            self._run_log.trade("买经验", board.gold, updated.gold)
            self._run_log.count("经验扣金", cost)
            log.info(f"{stage} {self._run_log.prefix}[经验回执] 第{index + 1}/{action.times}笔，报价{price}，实扣{cost}，"
                     f"金币{board.gold}→{updated.gold}，等级{board.level}→{updated.level}，"
                     f"经验{board.exp}→{updated.experience}，补点={retried}，"
                     f"节点累计输入{self._experience_dispatches[stage]}次，剩余预算{budget}金")
            receipt = cw.ExperienceReceipt(stage, price, cost, 1 + int(retried), updated.level,
                                           *updated.capacity, updated.experience, retried,
                                           before=board, gold_after=updated.gold, gain=gain, page=updated.page)
            if record := getattr(self.autonomous_strategy, "record_experience", None):
                record(receipt)
            frame = updated
            if (leveled or action.probe or action.max_gain > 5 and gain != board.exp_per_purchase
                    or not frame.experience or frame.experience_cost != price
                    or frame.page not in (Page.BOARD, Page.BENCH_FULL)):
                log.info(f"{stage} 经验计划结束，已升级、结束试买或购买条件变化")
                break
            board = self._experience_board(replace(board, gold=frame.gold, exp=frame.experience), price)
        return frame

    def _pay_experience(self, frame, board, price, action, *, retry_button=None):
        """L3 只发送一次输入。原状持续不变时返回按钮供上层重新授权。"""
        stage, population = board.stage, (board.used, board.capacity)
        probe = action.probe
        sent = False
        button = ui.point(frame.find("购买经验", area=ui.BOARD_XP))
        retry = bool(not retry_button and action.allow_retry_once and button and not probe
                     and not self.experience_top_ups[stage] and not frame.experience_gain)
        previous = None
        unread = 0

        def same_board(f):
            return (f.page in (Page.BOARD, Page.BENCH_FULL) and f.stage == stage and not f.shop_open)

        def original(f):
            return (same_board(f) and f.page == frame.page and f.capacity == population and f.level == board.level
                    and f.gold == board.gold and f.experience == board.exp and f.experience_cost == price)

        def unchanged(f):
            nonlocal retry
            retry = bool(retry and original(f) and not f.experience_gain
                         and ui.point(f.find("购买经验", area=ui.BOARD_XP)) == button)
            return retry

        def locate(f):
            nonlocal unread
            ready = original(f)
            unread = unread + 1 if ready and probe else 0
            return () if ready and (not probe or unread >= 2) else None

        def mark_sent_once():
            nonlocal sent
            sent = True
            self._experience_dispatches[stage] += 1
            self._run_log.unverified.add("买经验扣款与到账")
            if probe:
                self.experience_probes.add(stage)
            if retry_button:
                self.experience_top_ups[stage] += 1

        def send(f, *, mark_sent):
            return self._press_key("f", mark_sent=mark_sent, before_input=mark_sent_once)

        def credited(f):
            if not same_board(f) or f.gold is None or not f.capacity or f.level is None:
                return False
            spent = board.gold - f.gold
            if spent != price and not (spent == price + 1 and board.experience_surcharge and price < 5
                                        and action.allow_single_extra_gold and spent <= action.budget
                                        and f.experience_cost == price and not probe):
                return False
            if probe:
                return f.experience is not None or f.capacity[1] > board.capacity or f.experience_gain
            if not f.experience or board.level is None:
                return False
            amount, limit = board.exp
            if f.level == board.level:
                return (f.capacity == population and f.experience[1] == limit and f.experience[0] < limit
                        and 4 <= f.experience[0] - amount <= action.max_gain)
            return (f.level == board.level + 1 and f.experience[1] != limit
                    and 4 <= f.experience[0] + limit - amount <= action.max_gain)

        def receipt(f):
            nonlocal previous
            if not sent:
                return probe and same_board(f) and f.experience is not None and f.gold == board.gold
            if f.page == Page.CHOICE and f.choice == "补给阶段" and f.stage in (None, stage):
                raise CurrencyWarsReceiptInterrupted(f"{stage} 购买经验后进入补给，未核实经验，本节点停止购买")
            if retry:
                unchanged(f)
            if not credited(f):
                previous = None
                return False
            current = f.gold, f.level, f.capacity, f.experience
            stable = current == previous
            previous = current
            return stable

        try:
            if retry_button:
                def target(f):
                    if (not sent and original(f) and not f.experience_gain
                            and ui.point(f.find("购买经验", area=ui.BOARD_XP)) == retry_button):
                        return retry_button

                return self._click_to(frame, target, receipt, "补点后未核实扣费及经验",
                                      attempts=1, seconds=8, before_click=mark_sent_once), None
            updated = self._action(frame, locate, send, receipt, "购买经验后未确认扣费及经验变化",
                                   seconds=10, attempts=1)
            return updated, None
        except CurrencyWarsReceiptInterrupted:
            raise
        except CurrencyWarsReceiptTimeout as error:
            if sent and self.frame is not None and unchanged(self.frame):
                try:
                    late = self._wait(lambda f: not unchanged(f), EXPERIENCE_LATE_SECONDS)
                    if late is None and retry:
                        return None, button
                    if late is not None:
                        updated = self._wait(receipt, EXPERIENCE_LATE_SECONDS)
                        if updated is not None:
                            return updated, None
                except CurrencyWarsReadTimeout as failure:
                    raise CurrencyWarsUnavailable(f"{stage} 经验迟到期读图失败：{failure}") from failure
            latest = self.frame
            self._run_log.issue("经验回执", latest, f"报价{price}，原金币{board.gold}")
            log.warning(f"{stage} 经验回执未确认，报价{price}，金币{board.gold}→{getattr(latest, 'gold', None)}，"
                        f"经验{board.exp}→{getattr(latest, 'experience', None)}，不再购买")
            raise CurrencyWarsUnavailable(f"{stage} 经验已派发，结果待核，停止购买：{error}") from error
        except CurrencyWarsRecoverable as error:
            if sent or retry_button:
                raise CurrencyWarsUnavailable(f"{stage} 经验输入已派发，无法核实：{error}") from error
            raise

    def _buy_exp(self, frame, board, price, *, retries=2, action=None):
        if action is not None:
            return self._execute_experience_plan(frame, board, price, action)
        # 未传动作的旧插件沿用批量按键和漏按核对。
        overlays = PREP_OVERLAYS - {frame.page}
        population = board.used, board.capacity
        probe = board.exp is None
        purchases = 1 if probe else board.purchases_to_level
        if not purchases or price is None or board.gold is None or board.gold < purchases * price:
            raise CurrencyWarsActionUnready("未确认本批经验的预算")
        log.info(f"{board.stage} [经验计划] 等级{board.level}，经验{board.exp}，单价{price}，"
                 f"计划{purchases}次，余额{board.gold}，人口{population}")
        sent = unread = 0
        notice_cleared = credit_seen = credited = batch_confirmed = False
        previous = None
        def same_board(f):
            return f.page in (Page.BOARD, Page.BENCH_FULL) and f.stage == board.stage and not f.shop_open

        def locate(f):
            nonlocal unread
            ready = (same_board(f) and f.capacity == population and f.gold == board.gold
                     and f.experience == board.exp and f.experience_cost == price)
            if not ready:
                self._input_block = f"未核对到同节点人口{population}、金币{board.gold}、经验{board.exp}、单价{price}"
            unread = unread + 1 if ready and probe else 0
            return () if ready and (not probe or unread >= 2) else None

        def mark_purchase():
            nonlocal sent
            sent += 1
            if probe:
                self.experience_probes.add(board.stage)

        def send(f, *, mark_sent):
            nonlocal notice_cleared
            notice_cleared = not f.experience_gain
            for _ in range(purchases):
                if self._press_key("f", mark_sent=mark_sent, before_input=mark_purchase) is False:
                    return False
            return True

        def in_budget(f):
            return (same_board(f) and f.capacity is not None and f.gold is not None
                    and f.gold >= board.gold - sent * price)

        def receipt(f):
            nonlocal previous, notice_cleared, credit_seen, credited, batch_confirmed
            if f.page in overlays:
                return True
            if not sent:
                return (probe and in_budget(f) and f.capacity == population and f.experience is not None
                        and f.gold == board.gold)
            if not in_budget(f):
                previous = None
                return False
            notice_cleared = notice_cleared or not f.experience_gain
            credit_seen = credit_seen or (notice_cleared and f.experience_gain)
            experience = f.experience
            leveled = f.capacity[1] > board.capacity or (
                not probe and experience is not None and experience[1] != board.exp[1]
                and f.level is not None and board.level is not None and f.level > board.level
            )
            if probe:
                gained = leveled or credit_seen or (experience is not None and f.gold < board.gold)
            elif experience is None:
                gained = leveled or credit_seen
            else:
                gained = leveled or experience[1] == board.exp[1] and experience[0] > board.exp[0]
            observed = (f.capacity, f.gold, experience) if gained or probe and experience is not None else None
            settled = observed is not None and observed == previous
            previous = observed
            if settled:
                credited = gained
                batch_confirmed = gained and (purchases == 1 or leveled)
            return settled

        # 先核对同节点及报价，按 F 完成一批后再读取账面，避免在每次按键之间做 OCR。
        try:
            updated = self._action(frame, locate, send, receipt, "购买经验后未确认扣费及经验变化",
                                   seconds=10, attempts=1)
        except CurrencyWarsReceiptTimeout:
            if not probe or not sent or self.frame is None or not in_budget(self.frame):
                raise
            self._check_budget()
            self._run_log.issue("经验重读", self.frame, "经验未核实")
            log.warning("本节点已尝试一次重读经验，保留当前棋盘继续")
            return self.frame
        top_up_limit = 1
        top_up = bool(sent and credited and not batch_confirmed and self.experience_top_ups[board.stage] < top_up_limit
                      and self._lost_experience_presses(board, updated, price, sent))
        if top_up:
            # 账面恰好少到账整数次且没有扣费：漏掉的按键没有生效。再等一会儿确认不是迟到的回执。
            def changed(f):
                return f.page != updated.page or (f.gold, f.experience, f.capacity) != (
                    updated.gold, updated.experience, updated.capacity)

            later = self._wait(changed, EXPERIENCE_LATE_SECONDS)
            if later is None:
                self.experience_top_ups[board.stage] += 1
                updated = self.frame or updated
            else:
                top_up = False
                updated = later
        if sent and not batch_confirmed and not top_up:
            # 部分经验是实际进展，剩余按键的回执仍可能迟到。
            self.deferred_operations.add((board.stage, "经验"))
        if credited:
            self.preparation_progress += 1
            if batch_confirmed:
                self._run_log.count("经验到账", sent)
                if updated.gold is not None and updated.gold < board.gold:
                    self._run_log.count("经验扣金", board.gold - updated.gold)
                status = "经验批次已到账"
            elif top_up:
                status = (f"部分按键未生效且没有扣费，将按剩余经验补买"
                          f"（第 {self.experience_top_ups[board.stage]}/{top_up_limit} 次）")
            else:
                status = "已确认部分经验到账，本节点暂缓再次购买"
            log.info(f"{board.stage} [经验回执] 计划{purchases}次，{status}，按 F {sent} 次，金币 {board.gold} → {updated.gold}，"
                     f"经验 {board.exp} → {updated.experience}")
        return updated

    @staticmethod
    def _lost_experience_presses(board, updated, price, sent):
        """扣费和经验恰好对应少于按键次数的整数次购买，其余按键没有生效。"""
        if (not price or board.gold is None or updated.gold is None or board.exp is None
                or updated.experience is None or updated.experience[1] != board.exp[1]
                or updated.capacity != (board.used, board.capacity)):
            return False
        spent = board.gold - updated.gold
        bought = spent // price
        return (spent > 0 and spent % price == 0 and bought < sent
                and updated.experience[0] - board.exp[0] == bought * EXPERIENCE_PER_PURCHASE)

    def _equip(self, frame, board):
        if self.equipment_deferred_stage == board.stage:
            return frame
        try:
            return self._equip_board(frame, board)
        except CurrencyWarsEquipmentReplan:
            self.slot_cache.clear()
            self.deployment_moves = ()
            raise
        except CurrencyWarsRecoverable:
            # 推荐/详情层的导航可能也会遇到动画。只在可确认原备战页后继续出战。
            self.equipment_deferred_stage = board.stage
            recovered = self._recover_equipment_menu(board.stage)
            log.warning(f"{board.stage}装备页已恢复，下一节点重新检查装备")
            return recovered

    def _equip_board(self, frame, board):
        if cfg.currencywars_fast_mode:
            if board.lineup and not self.mode_confirmed:
                # 直接接管高难对局时，配置的模式可能与当前对局不同。
                boss = any(board.stage in stages for stages in BOSS_STAGES.values())
            else:
                boss = board.stage in BOSS_STAGES[self.mode]
            if not boss:
                return frame
        return self._equip_team(frame, board) if board.lineup else frame

    def _equipment_waiting(self, frame, board, slot):
        """旧插件的装备关注名单优先，终局或低生命时开放其他角色。"""
        if self.equipment_focus is None or slot.unit.name in self.equipment_focus:
            return None
        threshold = cw.EQUIPMENT_SPREAD_HP
        if board.stage == board.final_node or board.hp is not None and board.hp < threshold:
            # 不再等核心穿满：她的推荐页可能整局配不上第三件，物品栏里的装备会一直闲置。
            return None
        core = next((s for s in board.field if s.unit and board.is_core(s.unit.name)), None)
        if core is None or frame.card_equipment(core) != 3:
            return f"{board.core}未配满"
        return f"留到最终节点或生命值低于 {threshold} 再配"

    def _equipment_ahead(self, frame, board, rest):
        """按打开推荐页前的棋盘看，后面还有没有要打开推荐页的角色。只作判断，不写日志。"""
        return any(frame.slot_occupied(slot.point) and not self._equipment_waiting(frame, board, slot)
                   and not self._equipment_skip_reason(frame, slot, quiet=True) for slot in rest)

    def _equipment_skip_reason(self, frame, slot, *, quiet=False):
        """已确认没有可执行配装的角色，物品栏没有新增物品时不重开推荐页。"""
        worn = frame.card_equipment(slot)
        if worn == 3:
            return "装备已满"
        check = self.equipment_checks.get((slot.unit.name, slot.point))
        if check is None:
            return None
        if worn != check.worn:
            if not quiet:
                self._log_equipment_recheck(frame, slot, f"卡面装备从 {check.worn} 件变为 {worn} 件")
            return None
        remaining = list(check.icons)
        items = frame.inventory_items() + frame.spare_inventory_items()
        for order, (x, y) in enumerate(items, 1):
            # 物品被用掉后其余物品会依次前移，扩列的物品也会挪进右列。同一件物品按图像对位比较。
            area = frame.crop((x - 28, y - 28, x + 28, y + 28))
            scores = [cv2.matchTemplate(area, icon, cv2.TM_CCOEFF_NORMED).max() for icon in remaining]
            match = next((index for index, score in enumerate(scores) if score >= INVENTORY_ICON_SCORE), None)
            if match is None:
                if not quiet:
                    closest = f"最高相似度 {max(scores):.2f}" if scores else "记录里的物品已对完"
                    self._log_equipment_recheck(
                        frame, slot, f"物品栏第 {order} 件没有对应（{closest}；记录 {len(check.icons)} 件，现在 {len(items)} 件）")
                return None
            remaining.pop(match)
        return "物品栏没有新增装备"

    @staticmethod
    def _log_equipment_recheck(frame, slot, reason):
        log.debug(f"{frame.stage}{slot.unit.name}的配装记录未沿用：{reason}，重新打开推荐页")

    def _remember_equipment(self, board_frame, slot):
        """记下角色在当时的物品栏下没有可执行的穿戴或合成。认不出名字的物品（如羁绊徽章）同样按图像记录。"""
        key = slot.unit.name, slot.point
        if board_frame.page != Page.BOARD:
            self.equipment_checks.pop(key, None)
            return
        items = board_frame.inventory_items() + board_frame.spare_inventory_items()
        icons = tuple(board_frame.crop((x - 24, y - 24, x + 24, y + 24)) for x, y in items)
        self.equipment_checks[key] = EquipmentCheck(board_frame.card_equipment(slot), icons)

    def _log_equipment_skips(self, stage, skipped):
        if skipped:
            mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
            details = "；".join(f"{name}（{reason}）" for name, reason in skipped.items())
            log.debug(f"货币战争 {mode_name} {stage} 配装跳过：{details}")

    def _disassemble_for_upgrade(self, frame, board):
        tool_origin = frame.disassembly_tool() if board.has_bench_space else None
        if tool_origin is None:
            return None
        for source in board.field:
            unit = source.unit
            if unit is None or not unit.equipment or (board.stage, unit.name) in self.disassembly_attempted:
                continue
            # 正式服同名换卡可继承主角光环，装备仍需先卸回物品栏。
            target = self.formation.stronger_bench_copy(board, source, preserve_gear=False)
            if target is None or target.unit.equipment >= unit.equipment:
                continue
            return self._disassemble_slot(frame, board, source, target, tool_origin)
        return None

    def _disassemble_slot(self, frame, board, source, target, tool_origin):
        unit = source.unit
        x, y = tool_origin
        tool_area = (x - 24, y - 24, x + 28, y + 36)
        source_face = frame.slot_mark(source.point)
        target_face = frame.slot_mark(target.point) if target else None
        remaining_gear = unit.equipment - unit.removable_equipment if (
            self.autonomous_strategy is not None and unit.removable_equipment is not None) else 0
        sent_frame = None

        def loadout_unchanged(f, before, equipped):
            target_equipment = f.card_equipment(target) if target is not None else 0
            return (equipped > 0 and equipped == before.card_equipment(source)
                    and target_equipment is not None and (target is None or target_equipment == before.card_equipment(target))
                    and f.inventory_items() == before.inventory_items()
                    and not self._equipment_inventory_changed(before, f))

        def tool_unchanged(f):
            # 扳手图像包含剩余次数，消耗未核实时不能重发。
            return np.array_equal(f.crop(tool_area), sent_frame.crop(tool_area))

        def positions(f):
            tool = f.disassembly_tool()
            equipped = f.card_equipment(source) or 0
            if (tool is not None and max(abs(a - b) for a, b in zip(tool, tool_origin)) <= 5
                    and f.capacity == (board.used, board.capacity)
                    and f.slot_occupied(source.point) and equipped > 0
                    and self._card_stars(f, source) == unit.stars
                    and f.slot_portrait_matches(source.point, source_face)
                    and (target is None or f.slot_occupied(target.point)
                         and target.point not in f.locked_bench_slots | f.black_hole_slots
                         and equipped > target.unit.equipment
                         and self._card_stars(f, target) == target.unit.stars
                         and f.slot_portrait_matches(target.point, target_face))
                    and (sent_frame is None or loadout_unchanged(f, sent_frame, equipped) and tool_unchanged(f))):
                return tool, source.point
            return None

        def mark_disassembly(f):
            nonlocal sent_frame
            sent_frame = f
            self.disassembly_attempted.add((board.stage, unit.name))

        def disassemble(f, tool, recipient, *, mark_sent):
            return self._drag(f, tool, recipient, mark_sent=mark_sent, before_drag=lambda: mark_disassembly(f))

        def transferred(f):
            return f.page in PREP_OVERLAYS or (sent_frame is not None
                    and f.page == Page.BOARD and f.stage == board.stage
                    and f.slot_portrait_matches(source.point, source_face)
                    and f.card_equipment(source) == remaining_gear
                    and (len(f.inventory_items()) > len(sent_frame.inventory_items())
                         or self._equipment_inventory_changed(sent_frame, f)))

        try:
            # 卡面动画会改变中心像素，连续两帧核对工具位置、星级和肖像后即可拖动。
            updated = self._action(frame, positions, disassemble, transferred,
                                   f"未确认取下{unit.name}低星版本的装备", seconds=8, attempts=2,
                                   retry_after=4, track_control=False)
        except CurrencyWarsRecoverable:
            if sent_frame is None:
                raise
            self._check_budget()
            current = self.frame
            if (current is None or current.page != Page.BOARD or current.stage != board.stage
                    or current.capacity != (board.used, board.capacity)
                    or not current.slot_portrait_matches(source.point, source_face)
                    or target is not None and not current.slot_portrait_matches(target.point, target_face)
                    or not loadout_unchanged(current, sent_frame, current.card_equipment(source) or 0)
                    or not tool_unchanged(current)):
                raise
            log.warning(f"{unit.name}拆装未生效，保留原装备和阵容")
            return current
        if updated.page == Page.BOARD:
            if self.autonomous_strategy is not None:
                self._forget_autonomous_worn(source.point)
            log.info(f"{unit.name}低星版本的装备已返回物品栏，重新规划上阵")
        return updated

    @staticmethod
    def _equipment_inventory_changed(before, after):
        # 装备放满后会向左扩列，右列格数可能不变。对比可见装备栏内的稳定图像。
        area = (1650, 219, 1880, 682)
        before_inventory, after_inventory = before.crop(area), after.crop(area)
        if before_inventory.shape != after_inventory.shape:
            return False
        return cv2.absdiff(before_inventory, after_inventory).mean() > 1.8

    def _equip_team(self, frame, board):
        started = perf_counter()
        rounds = opened_menus = confirmed = 0
        skipped = {}
        try:
            candidates = [slot for slot in board.field if slot.unit and slot.unit.name not in cw.SPECIAL]
            candidates.sort(key=lambda slot: self.formation.slot_priority(board, slot.unit, slot.zone), reverse=True)
            for _ in range(12):
                inventory = self._inventory_equipment(frame)
                if not inventory:
                    break
                # 单独的简易材料留给后续奖励配对。终局交给游戏推荐的可穿戴项。
                if (board.stage != board.final_node and len(inventory) == 1 and inventory[0][1] in ui.ITEMS[:8]):
                    break
                rounds += 1
                options = []
                tried = None
                applied = False
                for index, slot in enumerate(candidates):
                    if not frame.slot_occupied(slot.point):
                        continue
                    # 已穿满或上一轮已确认无可配的角色不再打开推荐页，原因写进配装跳过日志。
                    if reason := self._equipment_waiting(frame, board, slot) or self._equipment_skip_reason(frame, slot):
                        skipped[slot.unit.name] = reason
                        continue
                    original = frame
                    frame = self._open_equipment(frame, slot)
                    if frame.page != Page.EQUIPMENT:
                        if frame.page != Page.BOARD:
                            return frame
                        continue
                    opened_menus += 1
                    worn = frame.equipped_names()
                    actions = () if frame.equipment_refused() else frame.equipment_actions()
                    if not actions:
                        self._remember_equipment(original, slot)
                    options.extend(EquipmentOption(slot, frame.equipment_option(button), worn) for button in actions)
                    last = tried is None and actions and not self._equipment_ahead(original, board, candidates[index + 1:])
                    best = equipment_order(board, tuple(options))[:1] if last else ()
                    if best and best[0].slot == slot:
                        # 后面没有要看的角色，这一页正是本轮首选：就地配装，不必关页再重开。
                        log.debug(f"{board.stage}{slot.unit.name}的推荐页正是本轮首选，就地配装")
                        tried = best[0]
                        frame, applied = self._equip_on_page(frame, original, slot, preferred=tried.action)
                        confirmed += int(applied)
                        if frame.page != Page.BOARD or self.equipment_deferred_stage == board.stage:
                            return frame
                        if applied:
                            break
                        continue
                    frame = self._return_from_equipment(frame)
                    if frame.page != Page.BOARD or frame.stage != original.stage:
                        return frame
                if applied:
                    continue
                choices = tuple(choice for choice in equipment_order(board, tuple(options)) if choice != tried)
                if not choices:
                    break
                for choice in choices:
                    # 能执行的选择随材料变化。每次有回执后重新读取全队可合成项。
                    frame, applied = self._equip_once(frame, choice.slot, preferred=choice.action)
                    confirmed += int(applied)
                    if frame.page != Page.BOARD or self.equipment_deferred_stage == board.stage:
                        return frame
                    if applied:
                        break
                if not applied:
                    break
            return frame
        finally:
            mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
            log.debug(f"货币战争 {mode_name} {board.stage} 全队配装扫描 {rounds} 轮（打开推荐页 {opened_menus} 次），"
                      f"确认装备更新或扣料 {confirmed} 次，用时 {perf_counter() - started:.2f} 秒")
            self._log_equipment_skips(board.stage, skipped)

    @staticmethod
    def _inventory_points_match(before, after, required):
        """Allow an unrelated icon to blink, but retain the occupied cells and all selected items."""
        after = dict(after)
        return len(before) == len(after) and all(
            point in after and (after[point] == name or point not in required and (after[point] is None or name is None))
            for point, name in before
        )

    def _close_inventory_craft(self, frame, *, stage=None):
        def cancel(f):
            if f.page != Page.INVENTORY_CRAFT:
                return None
            controls = f.inventory_craft_buttons
            return controls[0] if controls else None

        return self._click_to(
            frame, cancel,
            lambda f: f.page in PREP_OVERLAYS or f.page == Page.BOARD and (stage is None or f.stage == stage),
            "未确认取消背包合成弹层", track_control=False, seconds=AUTONOMOUS_CRAFT_SECONDS,
            attempts=2,
        )

    def _return_from_equipment(self, frame):
        if frame.page == Page.EQUIPMENT:
            frame = self._close_equipment(frame)
        return self._close_detail(frame) if frame.page in (Page.DETAIL, Page.PARTNER_DETAIL) else frame

    @measured("恢复装备页面")
    def _recover_equipment_menu(self, stage):
        def known(f):
            return f.page in PREP_OVERLAYS or (
                f.page in (Page.BOARD, Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT) and f.stage == stage
                or f.page == Page.INVENTORY_CRAFT
            )

        frame = self._expect(known, 7, "装备操作后无法核对备战界面")
        for _ in range(2):
            if frame.page in PREP_OVERLAYS or frame.page == Page.BOARD:
                return frame
            try:
                recovered = (self._close_inventory_craft(frame, stage=stage) if frame.page == Page.INVENTORY_CRAFT
                             else self._return_from_equipment(frame))
                if recovered.page in PREP_OVERLAYS or recovered.page == Page.BOARD and recovered.stage == stage:
                    return recovered
            except CurrencyWarsRecoverable:
                pass
            frame = self._expect(known, 5, "装备层关闭后无法识别当前页面")
        if frame.page in PREP_OVERLAYS or frame.page == Page.BOARD:
            return frame
        if frame.page == Page.INVENTORY_CRAFT:
            raise CurrencyWarsError("背包装备合成弹层仍未关闭，已保留当前页面")
        raise CurrencyWarsError("装备推荐层仍未关闭，已保留当前页面")

    def _close_equipment(self, frame):
        return self._click_to(frame, lambda f: (12, 12),
                              lambda f: f.page in (Page.DETAIL, Page.BOARD) or f.page in PREP_OVERLAYS,
                              "未退出装备推荐", seconds=8)

    def _open_equipment(self, frame, slot, *, keep_full_detail=False, ready=None):
        stage = frame.stage
        board_frame = frame
        try:
            check_portrait = self.anonymous_slots or self.autonomous_strategy is not None
            frame = (self._open_detail(frame, slot, check_portrait=True, **({"ready": ready} if ready else {}))
                     if check_portrait else self._open_detail(frame, slot))
        except CurrencyWarsRecoverable:
            log.info(f"{slot.unit.name}的详情暂未打开，继续检查其他角色")
            return self._recover_equipment_menu(stage)
        if frame.page == Page.PARTNER_DETAIL:
            return self._close_detail(frame)
        if frame.page != Page.DETAIL:
            return frame
        target = frame.employee_name(local=True) if not self.anonymous_slots else None
        expected = slot.unit.name
        if keep_full_detail and self.autonomous_strategy is not None:
            target, expected = ui._employee_name(target), ui._employee_name(expected)
        if not self.anonymous_slots and target != expected:
            self._run_log.issue("角色详情", frame, f"{slot.point} 预期{expected}，实读{target}")
            log.warning(f"未确认{slot.unit.name}的装备目标，跳过本次穿戴")
            return self._close_detail(frame)
        if keep_full_detail:
            return frame
        if frame.equipment_full() or not frame.find(*ui.DETAIL_RECOMMEND, area=ui.DETAIL_EQUIP):
            if not self.anonymous_slots:
                self._remember_equipment(board_frame, slot)
            return self._close_detail(frame)
        try:
            frame = self._click_to(
                frame, lambda f: ui.point(f.find(*ui.DETAIL_RECOMMEND, area=ui.DETAIL_EQUIP)),
                lambda f: f.page == Page.EQUIPMENT or f.page in PREP_OVERLAYS,
                "未打开装备推荐", seconds=6,
            )
        except CurrencyWarsRecoverable:
            log.info(f"{slot.unit.name}的装备推荐未打开，继续检查其他角色")
            current = self.frame
            if current and current.page == Page.DETAIL and current.stage == stage:
                return self._close_detail(current)
            return self._recover_equipment_menu(stage)
        return frame

    def _equip_once(self, frame, slot, *, preferred=None):
        """打开推荐页执行一项配装。指定 preferred 时只执行与它一致的那一项。第二项返回是否已确认更新。"""
        board_before = frame
        frame = self._open_equipment(frame, slot)
        if frame.page != Page.EQUIPMENT:
            return frame, False
        return self._equip_on_page(frame, board_before, slot, preferred=preferred)

    def _equip_on_page(self, frame, board_before, slot, *, preferred=None):
        """在已打开的推荐页上执行一项配装。board_before 是打开前的备战棋盘，用于回执核对。"""
        stage = board_before.stage
        employee_name = frame.employee_name() if self.anonymous_slots else slot.unit.name

        def same_employee(f):
            if self.anonymous_slots:
                current = f.employee_name()
                # 同节点从已点击卡片的详情进入推荐，姓名漏一帧无需重读或重开。
                return not (employee_name and current and current != employee_name)
            return f.employee_name(local=True) == employee_name

        if preferred is None:
            action = frame.equipment_action()
        else:
            matching = [button for button in frame.equipment_actions() if frame.equipment_option(button) == preferred]
            action = matching[0] if len(matching) == 1 else None
        if action and action.text == "合成" and (preferred or frame.equipment_option(action)).needs_recipe_review:
            self._run_log.issue("推荐合成", frame, f"{slot.point} 材料或成品未核实")
            log.warning(f"{stage} 推荐合成的材料或成品未核实，已取消本次输入")
            action = None
        worn = verify_on_board = False
        if action and not frame.equipment_full() and not frame.equipment_refused():
            before = frame
            craft = action.text == "合成"
            x, y = action.point
            recipe_area = (x - 65, y - 97, x + 59, y - 23)
            original_recipe = before.crop(recipe_area)
            pressed = False
            recipe_changed = 0

            def equipment_changed(f):
                if self.anonymous_slots:
                    return same_employee(f) and f.equipment_slots_changed(before)
                return f.equipment_changed(before)

            def same_action(f):
                matches = [button.point for button in f.equipment_actions() if button.text == action.text
                           and abs(button.point[0] - x) <= 7 and abs(button.point[1] - y) <= 7]
                return matches[0] if len(matches) == 1 else None

            def locate(f):
                button = same_action(f)
                if (button is None or not same_employee(f)
                        or f.equipment_full() or f.equipment_refused()):
                    return None
                # 已确认的同一格配方以成品和材料图像为准。图标名称有时会在两帧间漏识别。
                if cv2.absdiff(f.crop(recipe_area), original_recipe).mean() > 17:
                    return None
                return (button,)

            def mark_equipment():
                nonlocal pressed
                pressed = True

            def send(f, button, *, mark_sent):
                return self._tap(f, button, mark_sent=mark_sent, before_click=mark_equipment)

            def receipt(f):
                nonlocal recipe_changed
                if f.page in PREP_OVERLAYS:
                    return True
                if not pressed:
                    return False
                if f.page == Page.BOARD and f.stage == stage:
                    return True
                if f.page not in (Page.EQUIPMENT, Page.DETAIL) or not same_employee(f):
                    recipe_changed = 0
                    return False
                if equipment_changed(f) or f.equipment_refused():
                    return True
                disappeared = craft and same_action(f) is None and not f.same_control(action.point, before, action.point)
                recipe_changed = recipe_changed + 1 if disappeared else 0
                return recipe_changed >= 2

            try:
                frame = self._action(
                    frame, locate, send, receipt, "装备操作后未确认材料或装备变化",
                    seconds=4 if self.anonymous_slots else 7, attempts=1,
                )
            except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout):
                current = self.frame
                if current and current.page in (Page.EQUIPMENT, Page.DETAIL) and current.stage == stage:
                    current = self._return_from_equipment(current)
                else:
                    current = self._recover_equipment_menu(stage)
                if not pressed:
                    self._run_log.issue("推荐配方", self.frame, f"{slot.point} 配方未稳定")
                    log.info(f"{slot.unit.name}的装备配方未稳定，继续检查其他装备")
                    return current, False
                return self._verify_equipment_on_board(current, board_before, slot)
            if frame.page in PREP_OVERLAYS:
                if pressed:
                    self.equipment_deferred_stage = stage
                    log.info(f"{slot.unit.name}的装备操作遇到备战转场，本节点先处理新页面")
                return frame, False
            worn = equipment_changed(frame)
            if worn:
                item = f"（{preferred.name}）" if preferred is not None and preferred.name else ""
                log.info(f"{slot.unit.name}的装备已更新{item}")
            elif frame.equipment_refused():
                log.info(f"游戏提示{slot.unit.name}当前不符合穿戴条件，继续检查其他角色")
            else:
                verify_on_board = True
        frame = self._return_from_equipment(frame)
        if verify_on_board:
            return self._verify_equipment_on_board(frame, board_before, slot)
        return frame, worn

    def _verify_equipment_on_board(self, frame, before, slot):
        stage = before.stage
        portrait = before.slot_mark(slot.point)
        before_count = before.card_equipment(slot)
        materials = len(before.inventory_items())
        previous = stable_board = None

        def receipt(f):
            nonlocal previous, stable_board
            if f.page in PREP_OVERLAYS:
                return True
            same_board = (f.page == Page.BOARD and f.stage == stage and f.capacity == before.capacity
                          and f.slot_occupied(slot.point) and f.slot_portrait_matches(slot.point, portrait))
            current = (f.inventory_items(), f.card_equipment(slot)) if same_board else None
            stable_board = f if current is not None and current == previous else None
            previous = current
            return stable_board is not None and (len(current[0]) < materials or current[1] > before_count)

        confirmed = frame if frame.page in PREP_OVERLAYS else self._wait(receipt, 2.5 if self.anonymous_slots else 6)
        if confirmed is not None and confirmed.page == Page.BOARD:
            log.info(f"已从备战棋盘确认{slot.unit.name}装备更新或材料扣除")
            return confirmed, True
        if not self.anonymous_slots:
            self.equipment_deferred_stage = stage
        if confirmed is None and stable_board is None:
            current = self.frame
            if current and current.page == Page.BOARD and current.stage == stage and current.capacity:
                raise CurrencyWarsEquipmentReplan("装备操作后角色或卡位已变化，需要重读备战")
            raise CurrencyWarsError("装备操作后无法核对原备战棋盘与角色")
        self._run_log.issue("装备回执", self.frame, f"{slot.point} 装备未确认")
        log.warning(f"{slot.unit.name}装备回执暂未确认，保留当前装备与阵容")
        return confirmed if confirmed is not None else stable_board, False

    def _enter_halo(self, frame, board):
        available = [slot for slot in board.slots if slot.zone == "front" and slot.occupied and not slot.blocked
                     and (board.stage, slot.point) not in self.halo_excluded
                     and not frame.assigned_halo(slot.point)]
        fronts = [slot for slot in available if slot.unit
                  and (slot.point if self.anonymous_slots else slot.unit.name) not in self.halo_excluded]
        if not fronts:
            # 姓名或站位标记漏读时，仍能用已占用且未分配光环的真实卡位进入选主角页。
            fronts = [slot for slot in available if slot.unit is None and frame.slot_occupied(slot.point)]
            if not fronts:
                raise CurrencyWarsError("主角光环节点没有可确认的前台角色")
            target = fronts[0]
        else:
            target = max(fronts, key=lambda slot: (
                board.is_core(slot.unit.name), slot.unit.is_output,
                self.formation.slot_priority(board, slot.unit, "front")))
        ordered = (target, *(slot for slot in fronts if slot.index != target.index))
        self.halo_candidate = HaloSelection(
            board.stage, tuple((slot, frame.slot_mark(slot.point).copy()) for slot in ordered),
        )
        return self._open_halo_selection(frame)

    def _open_halo_selection(self, frame):
        return self._click_to(
            frame, lambda f: ui.point(f.find("返回主角选择", area=ui.TEA_RETURN)
                                      or f.find("选择主角", area=ui.BOARD_FIGHT)),
            lambda f: f.page == Page.HALO, "未打开主角光环", seconds=18,
        )

    def _skip_halo(self, frame, advanced):
        return self._click_to(frame, lambda f: ui.point(f.halo_skip()), advanced,
                              "跳过主角光环后未确认转场", seconds=8, attempts=1)

    def _settle_board(self, frame):
        page = frame.page
        previous = frame

        def ready(f):
            nonlocal previous
            if f.page in PLAY_PAGES - {page}:
                return True
            stable = (f.page == previous.page == page and f.stage == previous.stage
                      and f.capacity == previous.capacity and (self.anonymous_slots or f.gold == previous.gold)
                      and f.shop_open == previous.shop_open
                      and not f.preparation_banner and not previous.preparation_banner)
            previous = f
            return stable

        # 等待等级、金币和中央入场提示稳定，再操作棋盘。
        stable = self._wait(ready, 16)
        if stable is not None:
            verify = (self.verify_opening_cards if self.autonomous_strategy is not None
                      else registry.legacy_opening_check(self.lineup))
            if self.frame_options and self.frame_options.verify_opening_cards is not None:
                verify = self.frame_options.verify_opening_cards
            if verify:
                return self._settle_opening_cards(stable)
            return stable
        if page != Page.BOARD:
            raise CurrencyWarsReadTimeout("备战阶段入场或等级动画未结束")
        # 币面持续波动只影响花钱，人数和格子稳定时仍可部署和推进。
        stable = self._stable_preparation(frame.stage, "读取金币")
        self.deferred_operations.update(((frame.stage, "商店"), (frame.stage, "经验"),
                                         (frame.stage, "备战腾位")))
        self._run_log.issue("棋盘金币", frame, "金币未稳定")
        log.warning(f"{frame.stage}金币暂未稳定，保留本节点经济操作")
        return stable

    @staticmethod
    def _deployment_layout(board):
        slots = frozenset((s.zone, s.index, s.occupied, s.blocked, s.unit,
                           s.evidence.portrait_id if s.evidence and s.evidence.portrait_matches else None)
                          for s in board.slots)
        return board.stage, board.used, board.capacity, board.hp, slots

    def _next_deployment(self, board):
        if self.deployment_stage != board.stage:
            self.deployment_stage = board.stage
            self.deployment_moves = ()
            self.held_deployment = None
        slots = {(slot.zone, slot.index): slot for slot in board.slots}
        while self.deployment_moves:
            original, target = self.deployment_moves[0]
            source = slots.get((original.zone, original.index))
            destination = slots.get((target.zone, target.index))

            def same_unit(slot):
                return (slot.unit and slot.unit.name == original.unit.name
                        and slot.unit.stars == original.unit.stars)

            if source and destination:
                # 暂存核心前重新从当前棋盘确认两张卡；补位时核对原计划的星级。
                if (same_unit(source) and self.formation.can_move(board, source, destination)
                        and (not board.is_core(original.unit.name) and not board.lineup or destination.zone != "bench")):
                    return source, destination
                if not source.occupied and same_unit(destination):
                    # 页面遮罩可能先到，回到棋盘后只根据实际落位消化这一条。
                    self.deployment_moves = self.deployment_moves[1:]
                    if not self.deployment_moves:
                        self.held_deployment = None
                    continue
            log.debug("部署计划的角色或卡位已变化，按当前棋盘重新规划")
            self.deployment_moves = ()
        if self.held_deployment is not None:
            return None
        if (board.front_count and board.used <= board.capacity
                and self._deployment_layout(board) in self.deployment_history):
            # 同节点已从这套阵容成功执行过部署。保留当前阵容，继续商店、经验和装备。
            log.debug(f"{board.stage}已回到本节点部署过的阵容，暂缓重复换位")
            return None
        self.deployment_moves = self.formation.deployment(board)
        return self.deployment_moves[0] if self.deployment_moves else None

    def _recover_deployment(self, board, error):
        # 在重新识别前保存暂存角色。它可能已经移动，失败回执不能作为仍在原位的依据。
        held = self.held_deployment
        if held is not None:
            # 暂存这一步最多挪动两端的卡，只作废这两格的姓名。其余卡位读盘时仍逐格核对肖像，不必整盘重认。
            for slot in held:
                self.slot_cache.pop((slot.zone, slot.index), None)
        # 尚未输入时，只重读肖像发生变化的角色。其余缓存仍要逐格核对新画面。
        frame = self._recover_preparation(
            board.stage, "部署", error,
            keep_slot_cache=held is not None or isinstance(error, CurrencyWarsActionUnready),
        )
        if frame.page != Page.BOARD or frame.stage != board.stage:
            return frame
        if held is None:
            needs_front = not any(slot.zone == "front" and slot.occupied for slot in frame.slots())
            can_replan = needs_front or isinstance(error, (CurrencyWarsReadTimeout, CurrencyWarsActionUnready))
            if can_replan and self.deployment_replan_stage != board.stage:
                self.deployment_replan_stage = board.stage
                self.deferred_operations.discard((board.stage, "部署"))
            return frame

        original, temporary = held
        frame, actual = self._read_board(frame)
        if actual is None:
            return frame
        stored = next((s for s in actual.slots if s.point == temporary.point and s.unit
                       and s.unit.name == original.unit.name and s.unit.stars == original.unit.stars), None)
        if stored is None:
            self.held_deployment = None
            return frame
        targets = [s for s in actual.slots if s.zone == original.zone and self.formation.can_move(actual, stored, s)]
        if not targets:
            self.held_deployment = None
            return frame
        target = min(targets, key=lambda s: (s.index != original.index, s.index))
        self.held_deployment = None
        try:
            frame = self._move(frame, actual, stored, target, restore=True)
        except CurrencyWarsRecoverable as restore_error:
            return self._recover_preparation(board.stage, "部署", restore_error)
        log.info(f"{board.stage}已把暂存角色{stored.unit.name}放回{target.zone}第 {target.index + 1} 格")
        return frame

    def _reserve_sale_candidates(self, frame, slots):
        fresh, retry = [], []
        for slot in slots:
            key = frame.stage, slot.point
            if key in self.default_sale_skips:
                continue
            previous = self.reserve_sales.get(key)
            if previous is None:
                fresh.append(slot)
            elif not previous.forced and previous.unchanged(frame, slot):
                retry.append(slot)
        return (*fresh, *retry)

    def _sell_reserve(self, frame, slot, *, identified=False, minimum_price=None,
                      allow_equipped=False, inherit_to=None, visual_board=None):
        key = frame.stage, slot.point
        if allow_equipped and (not identified or slot.blocked or not slot.unit
                               or slot.unit.has_halo or slot.unit.name in cw.SPECIAL
                               or slot.unit.equipment is None
                               or self._halo_field_slot(slot) and frame.assigned_halo(slot.point)):
            return frame, False
        previous = self.reserve_sales.get(key)
        if previous is not None:
            context = frame.action_context
            unchanged_reads = 0

            def rechecked(f):
                nonlocal unchanged_reads
                if f.action_context != context:
                    unchanged_reads = 0
                    return f.page not in (Page.UNKNOWN, Page.CONFLICT)
                if f.preparation_banner or f.shop_open or not previous.unchanged(f, slot):
                    unchanged_reads = 0
                    return f.gold is not None and f.capacity is not None
                unchanged_reads += 1
                return unchanged_reads >= 2

            # 两帧都确认原卡、部署人数和金币仍一致，才允许再点一次出售。
            frame = self._wait(rechecked, 5) or self.frame
            if unchanged_reads < 2:
                return frame, False
        before = frame
        portrait = before.slot_mark(slot.point).copy()

        def sale_still_pending(f):
            return not f.shop_open and not f.preparation_banner and previous.unchanged(f, slot)

        def ready(f):
            if previous is not None and not sale_still_pending(f):
                return False
            return visual_board is None or self._visual_cards.matches(f, visual_board, slot, copies=True)

        detail = self._open_detail(before, slot, check_portrait=True, ready=ready)
        if detail.page == Page.PARTNER_DETAIL:
            return self._close_detail(detail), False
        if detail.page != Page.DETAIL:
            return detail, False
        name = slot.unit.name if identified else detail.employee_name()
        verify_quote = identified and minimum_price is not None
        expected_balance = None
        original_gear = None

        def verified_gear(f):
            return self._autonomous_detail_gear(f, before.stage, name)

        if allow_equipped:
            detail, original_gear = self._read_autonomous_detail_gear(detail, slot, before.stage)
            if detail.page != Page.DETAIL:
                return detail, False
            if original_gear is None:
                self._run_log.issue("候补出售", self.frame, f"{name} 穿戴未核对")
                log.info(f"{before.stage} {name}的装备暂未核对，保留该角色并继续备战")
                return self._close_detail(detail), False

        def sell(f):
            current = f.employee_name(local=identified)
            if visual_board is not None and (
                    f.stage not in (None, before.stage) or (current or name) in cw.SPECIAL
                    or visual_board.is_core(current or name) or (current or name) in self.autonomous_strategy.cores
                    or name and current != name):
                return None
            if minimum_price is not None and (current != name or (f.sell_price or 0) < minimum_price):
                return None
            if (f.preparation_banner or f.shop_open or f.employee_deployment_locked()
                    or (current or name) in cw.SPECIAL):
                return None
            if allow_equipped:
                if verified_gear(f) != original_gear:
                    return None
            elif (name and current and current != name
                  or any(mark.std(axis=(0, 1)).max() >= 24 for mark in f.equipped_slots())):
                return None
            point = ui.point(f.find("出售", area=ui.DETAIL_SELL))
            return (point,) if point is not None else None

        def cleared(f):
            attempt = self.reserve_sales.get(key)
            if allow_equipped and (attempt is None or attempt is previous
                                  or attempt.expected_balance is not None and f.gold != attempt.expected_balance
                                  or attempt.expected_balance is None and f.slot_occupied(slot.point)):
                return False
            return (f.page in BOARD_PAGES and f.stage == before.stage and not f.shop_open
                    and (not f.slot_occupied(slot.point)
                         or cv2.absdiff(f.slot_mark(slot.point), portrait).mean() > 27)
                    and (expected_balance is None or f.gold == expected_balance)
                    and (minimum_price is None or before.gold is not None and f.gold is not None
                         and f.gold >= before.gold + minimum_price))

        def advanced(f):
            if f.page in PREP_OVERLAYS - {Page.BENCH_FULL, Page.SHOP}:
                return True
            return (f.page in BOARD_PAGES | {Page.SHOP} and f.stage == before.stage
                    and (cleared(f) or f.shop_open or before.page == Page.BENCH_FULL and f.page == Page.BOARD))

        def mark_sale(f):
            nonlocal expected_balance
            if verify_quote and before.gold is not None:
                expected_balance = before.gold + f.sell_price
            inheritance = (inherit_to, original_gear) if allow_equipped else None
            receipt_balance = (before.gold + f.sell_price if inheritance is not None
                               and before.gold is not None and f.sell_price else None)
            count = 1 if previous is None else previous.count + 1
            self.reserve_sales[key] = ReserveSaleAttempt(
                slot.unit.name, before.gold, before.capacity, portrait, count, inheritance, receipt_balance,
                operation=self._run_log.operation,
            )

        def send(f, point, *, mark_sent):
            return self._tap(f, point, mark_sent=mark_sent, before_click=lambda: mark_sale(f))

        if not sell(detail):
            return self._close_detail(detail), False
        message = f"出售{name}后未确认腾出备战位" if identified else "出售候补后未确认备战格变化"
        frame = self._action(detail, sell, send, advanced, message, seconds=8 if identified else 4, attempts=1)
        if allow_equipped and (frame.page == Page.SHOP or frame.page == Page.BENCH_FULL and frame.shop_open):
            frame = self._close_shop(frame)
        if cleared(frame) and (receipt := self.reserve_sales.get(key)) is not None and receipt is not previous:
            if allow_equipped:
                self._confirm_autonomous_sale(key, receipt, frame)
            else:
                self.reserve_sales.pop(key)
            # 腾出的备战位随后可能放进新卡，旧姓名不再适用。
            self.slot_cache.pop((slot.zone, slot.index), None)
            self.preparation_progress += 1
            balance = (f"，金币 {before.gold} → {frame.gold}" if before.gold is not None and frame.gold is not None
                       and (minimum_price is not None or self.autonomous_strategy is not None) else "")
            self._run_log.count(f"出售{name or slot.unit.name}")
            if balance and not allow_equipped:
                self._run_log.trade(f"出售{name or slot.unit.name}", before.gold, frame.gold)
            log.info(f"已出售多余角色{name or slot.unit.name}{balance}")
            return frame, True
        if frame.page == Page.SHOP or frame.page == Page.BENCH_FULL and frame.shop_open:
            log.info("出售期间商店展开，关闭后重新读取棋盘")
            frame = self._close_shop(frame)
        return frame, False

    def _special_sale_authorized(self, frame, board, slot, action, minimum_price):
        """策略决定出售对象和时机。入口与提交前均核对本次原格、身份和报价授权。"""
        return (isinstance(action, cw.SellUnitAction) and action.slot == slot and action.identified
                and action.special_name_once in cw.SPECIAL - cw.NON_CHARACTERS
                and action.exact_price is not None and action.exact_price > 0
                and (minimum_price is None or minimum_price <= action.exact_price)
                and (action.minimum_price is None or action.minimum_price <= action.exact_price)
                and not action.allow_equipped and not action.inherit_to and not action.as_three_star_spare
                and frame.page == Page.BOARD and board is not None and bool(board.stage)
                and frame.stage == board.stage == action.stage and slot in board.slots
                and slot.zone == "bench" and not slot.blocked and not slot.fixed_partner and slot.occupied
                and slot.unit is not None and slot.unit.name == action.special_name_once
                and slot.unit.equipment == 0 and not slot.unit.has_halo and not self.held_deployment
                and (frame.stage, slot.point) not in self._special_sales)

    def _force_sell_reserve(self, frame, slot, *, minimum_price=None, inheritance=(None, ()), require_empty=False,
                            sale_action=None, board=None):
        stage = frame.stage
        key = stage, slot.point
        special = sale_action is not None
        checked_reserve = board is not None and not special and minimum_price is not None and require_empty

        def original_slot(f):
            if checked_reserve:
                if (slot not in board.slots or not slot.occupied or not slot.unit or slot.zone != "bench"
                        or slot.fixed_partner or slot.blocked or slot.unit.has_halo or slot.unit.equipment != 0
                        or f.page != frame.page or f.stage != stage or stage != board.stage
                        or not f.slot_occupied(slot.point)):
                    return False
            elif not self._special_sale_authorized(f, board, slot, sale_action, minimum_price):
                return False
            return (require_empty and not f.shop_open
                    and f.gold is not None and f.gold == board.gold and f.capacity == (board.used, board.capacity)
                    and slot.point not in f.locked_bench_slots and not f.assigned_halo(slot.point)
                    and f.card_equipment(slot) == 0)

        if checked_reserve and not original_slot(frame):
            raise CurrencyWarsUnavailable(f"{stage} 出售前候补位、装备、人口或余额变化，保留原角色")
        if special and (not original_slot(frame) or not frame.slot_occupied(slot.point)):
            raise CurrencyWarsUnavailable(f"{stage} 特殊出售的授权、角色、格位或余额未核实")
        if (not stage or frame.page not in BOARD_PAGES or slot.blocked or not slot.unit
                or slot.unit.has_halo or not special and ui._employee_name(slot.unit.name) in self.regular_sale_exclusions
                or self._halo_field_slot(slot) and frame.assigned_halo(slot.point)):
            return frame, False
        if key in self.reserve_sales:
            return frame, self._finish_forced_sale(frame, key, slot)
        if not frame.slot_occupied(slot.point):
            return frame, False
        before = frame
        name = ui._employee_name(slot.unit.name)
        portrait = before.slot_mark(slot.point).copy()

        guard = {"ready": original_slot} if special or checked_reserve else {}
        detail = self._open_detail(before, slot, check_portrait=True, **guard)
        if detail.page == Page.PARTNER_DETAIL:
            return self._close_detail(detail), False
        if detail.page != Page.DETAIL:
            return detail, False

        if require_empty and detail.equipped_names():
            return self._close_detail(detail), False
        if slot.unit.equipment and not inheritance[1] and not require_empty:
            detail, actual = self._read_autonomous_detail_gear(detail, slot, stage)
            if actual is None:
                self._run_log.issue("出售", self.frame, f"{name} 穿戴未核实")
                log.warning(f"{stage} {name}出售前未核实穿戴，取消出售")
                return (self._close_detail(detail) if detail.page == Page.DETAIL else detail), False
            inheritance = inheritance[0], actual

        def same_detail(f):
            return f.page == Page.DETAIL and f.stage in (None, stage)

        def sell(f):
            if special and (f.page != Page.DETAIL or f.stage not in (None, stage)
                            or f.employee_name(local=True) != sale_action.special_name_once
                            or f.sell_price != sale_action.exact_price or key in self._special_sales
                            or any(mark.std(axis=(0, 1)).max() >= 24 for mark in f.equipped_slots())):
                return None
            if (not same_detail(f) or ui._employee_name(f.employee_name(local=True)) != name
                    or f.preparation_banner or f.shop_open or f.employee_deployment_locked()
                    or require_empty and f.equipped_names()
                    or checked_reserve and any(mark.std(axis=(0, 1)).max() >= 24 for mark in f.equipped_slots())):
                return None
            if minimum_price is not None and (before.gold is None or (f.sell_price or 0) < minimum_price):
                return None
            point = ui.point(f.find("出售", area=ui.DETAIL_SELL))
            return (point,) if point is not None else None

        def mark_sale(f):
            price = sale_action.exact_price if special else f.sell_price
            if special:
                self._special_sales.add(key)
            log.info(f"{stage} [出售输入] {name} {slot.unit.stars}★，位置{slot.point}，售价{price}金")
            expected_balance = before.gold + price if before.gold is not None and price else None
            # 迟到的金币回执可能晚于下一次读盘，按出售前的持牌量只扣一次。
            count = self.confirmed_copies.get(self._card_name(slot.unit.name))
            sold = self._copy_count((slot.unit.stars,))
            self.reserve_sales[key] = ReserveSaleAttempt(
                slot.unit.name, before.gold, before.capacity, portrait, 1, inheritance, expected_balance, forced=True,
                copies_after_sale=count - sold if count is not None and sold is not None else None, sold_copies=sold,
                operation=self._run_log.operation,
            )

        def send(f, point, *, mark_sent):
            return self._tap(f, point, mark_sent=mark_sent, before_click=lambda: mark_sale(f))

        def advanced(f):
            receipt = self.reserve_sales.get(key)
            return (f.page in PREP_OVERLAYS - {Page.BENCH_FULL, Page.SHOP}
                    or f.page in BOARD_PAGES | {Page.SHOP} and f.stage == stage
                    and (f.shop_open or receipt is not None and receipt.confirms_forced_sale(f, *key)))

        if not sell(detail):
            raise CurrencyWarsActionUnready(f"未出售{name}：详情身份、售价或出售按钮未确认")
        frame = self._action(detail, sell, send, advanced, f"出售{name}后未确认原角色离开",
                             seconds=8, attempts=1, same_view=same_detail)
        if frame.page == Page.SHOP or frame.page == Page.BENCH_FULL and frame.shop_open:
            frame = self._close_shop(frame)
        sold = self._finish_forced_sale(frame, key, slot)
        if not sold and (special or checked_reserve):
            raise CurrencyWarsUnavailable(f"{stage} 未核实原位变化和准确售价到账，已停止出售")
        return frame, sold

    def _finish_forced_sale(self, frame, key, slot):
        receipt = self.reserve_sales.get(key)
        if receipt is None or not receipt.confirms_forced_sale(frame, *key):
            return False
        self._confirm_autonomous_sale(key, receipt, frame)
        name = self._card_name(receipt.unit)
        log.info(f"{key[0]} [出售回执] {name}，原位{key[1]}，"
                 f"持牌{self.confirmed_copies.get(name)}→{receipt.copies_after_sale}，交接{receipt.inheritance}")
        self._expect_copies(name, receipt.copies_after_sale,
                            delta=-receipt.sold_copies if receipt.sold_copies is not None else None)
        self._run_log.count(f"出售{name}")
        if slot is not None:
            self.slot_cache.pop((slot.zone, slot.index), None)
        self.preparation_progress += 1
        balance = f"，金币 {receipt.gold} → {frame.gold}" if receipt.gold is not None and frame.gold is not None else ""
        log.info(f"已出售多余角色{receipt.unit}{balance}")
        return True

    def _collect_preparation_rewards(self, frame):
        stage = frame.stage
        for _ in range(2):
            if (stage, "武装箱") not in self.deferred_operations and (box := self._box_button(frame)):
                try:
                    opened = self._open_box(frame, box)
                except CurrencyWarsRecoverable as error:
                    frame = self._recover_preparation(stage, "武装箱", error)
                else:
                    return opened, False
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame, False
            if (stage, "晶矿") in self.deferred_operations:
                break
            try:
                frame = self._gather(frame)
            except CurrencyWarsRecoverable as error:
                frame = self._recover_preparation(stage, "晶矿", error)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame, False
            if not self._box_button(frame) or (stage, "武装箱") in self.deferred_operations:
                break
        return frame, True

    def _should_make_shop_space(self, board):
        kept = {} if board.lineup and log.logger.isEnabledFor(DEBUG) else None
        needed = self.shop_rules.should_make_shop_space(board, kept=kept)
        if kept and not needed:
            self._log_bench_holds(board.stage, "商店腾位筛选", kept)
        return needed

    def _log_bench_holds(self, stage, context, kept):
        if kept:
            mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
            details = []
            for slot, reason in kept.items():
                name = f" {slot.unit.name}" if slot.unit else ""
                details.append(f"第 {slot.index + 1} 格{name}（{reason}）")
            log.debug(f"货币战争 {mode_name} {stage} 备战席{context}，" + "；".join(details))

    def _prepare(self, frame):
        stage = frame.stage
        if stage and self.pointer_parked_stage != stage:
            self._park_pointer(stage)
        frame = self._settle_board(frame)
        if frame.page != Page.BOARD or frame.stage != stage:
            return frame
        self._check_opening_affixes(frame)
        if self._inmatch_guide_pending and stage == "1-1":
            raise CurrencyWarsUnavailable("当前插件不支持局内推荐攻略的自主执行，已停止备战")
        if frame.halo_preview():
            # 从光环临时返回的预览棋盘会锁住商店，先恢复主角选择。正常准备页仍先运营。
            frame, board = self._read_board(frame, front_only=True)
            return self._enter_halo(frame, board) if board is not None else frame
        frame, ready = self._collect_preparation_rewards(frame)
        if not ready:
            return frame
        return self._plan_board(frame, stage)

    def _plan_board(self, frame, stage):
        refreshes = self.stage_refreshes.get(stage, 0)
        shop_needed = True
        shop_space_checks = 0
        try_experience = try_disassembly = True

        for _ in range(64 if self.lineup else 40):
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
            if self.held_deployment is not None and not self.deployment_moves:
                frame = self._recover_deployment(board, CurrencyWarsActionUnready("暂存角色的布阵计划需要重读"))
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                continue
            move = self._next_deployment(board) if (stage, "部署") not in self.deferred_operations else None
            if self.held_deployment is not None and not self.deployment_moves:
                continue
            if move:
                source, destination = move
                if destination.zone == "bench" and len(self.deployment_moves) > 1 and self.held_deployment is None:
                    self.held_deployment = move
                try:
                    frame = self._move(frame, board, source, destination)
                except CurrencyWarsRecoverable as error:
                    if isinstance(error, CurrencyWarsActionUnready) and self.held_deployment == move:
                        # 暂存这一步还没发出输入，角色仍在原位，按普通部署失败恢复。
                        self.held_deployment = None
                    frame = self._recover_deployment(board, error)
                else:
                    if frame.page == Page.BOARD and frame.stage == stage:
                        self.deployment_history.add(self._deployment_layout(board))
                        self.deployment_moves = self.deployment_moves[1:]
                        if not self.deployment_moves:
                            self.held_deployment = None
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if not board.has_bench_space and move[0].zone == "bench":
                    shop_needed = True
                continue
            # 阵容外的卡不占备战席：部署已先用它们补满空位，其余立即出售（第一位面留一张过渡卡）。
            if (stage, "备战腾位") not in self.deferred_operations and (
                    outsiders := self._reserve_sale_candidates(frame, self.shop_rules.off_roster_bench(board))):
                slot = outsiders[0]
                log.debug(f"{stage}备战席的{slot.unit.name}不在阵容内，出售腾出备战位")
                frame = self._sell_for_space(frame, slot, identified=True)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = True
                continue
            if try_disassembly and (stage, "拆装") not in self.deferred_operations:
                try:
                    disassembled = self._disassemble_for_upgrade(frame, board)
                except CurrencyWarsRecoverable as error:
                    if isinstance(error, CurrencyWarsActionUnready):
                        try_disassembly = False
                    disassembled = self._recover_preparation(stage, "拆装", error)
                if disassembled is not None:
                    frame = disassembled
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    continue
            price = frame.experience_cost
            can_merge = board.lineup and self.shop_rules.has_merge_pair(board)
            if ((stage, "备战腾位") not in self.deferred_operations and shop_space_checks < 2
                    and (not shop_needed or not can_merge) and self._should_make_shop_space(board)):
                shop_space_checks += 1
                empty = len(board.empty_bench)
                try:
                    frame = self._free_reward_slot(frame, optional=True, minimum_free=empty + 1)
                except CurrencyWarsRecoverable as error:
                    frame = self._recover_preparation(stage, "备战腾位", error)
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    continue
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if sum(not s.occupied and not s.blocked for s in frame.bench_slots()) > empty:
                    shop_needed = True
                    continue
            if ((stage, "商店") not in self.deferred_operations and shop_needed and board.gold is not None
                    and (board.gold > 0 or board.lineup) and (board.has_bench_space or can_merge)
                    and self._shop_needs_visit(board, refreshes, price)):
                try:
                    frame, refreshes, bought = self._shop(frame, board, refreshes, experience_price=price)
                except CurrencyWarsRecoverable as error:
                    frame = self._recover_preparation(stage, "商店", error)
                    bought = False
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = bought
                continue
            if (try_experience and (stage, "经验") not in self.deferred_operations and frame.find("购买经验", area=ui.BOARD_XP)
                    and self._can_buy_exp(board, price)):
                try:
                    frame = self._buy_exp(frame, board, price)
                except CurrencyWarsRecoverable as error:
                    if isinstance(error, CurrencyWarsActionUnready):
                        try_experience = False
                    frame = self._recover_preparation(stage, "经验", error)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = (frame.capacity is not None and frame.capacity[1] != board.capacity
                               or board.exp is not None and frame.experience is not None
                               and frame.experience[1] != board.exp[1])
                if (frame.capacity is not None and board.capacity is not None and frame.capacity[1] > board.capacity
                        and (stage, "部署") in self.deferred_operations and self.held_deployment is None):
                    # 升级后人口上限变大，暂缓的部署按新棋盘重新规划一次，备战席的角色可以补上。
                    self.deferred_operations.discard((stage, "部署"))
                    log.info(f"{stage}人口上限提高到 {frame.capacity[1]}，重新规划上阵")
                continue
            break
        else:
            # 达到优化上限后仍可用已经核对的前台出战。先读取最后一次实际操作的结果。
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
            log.warning(f"{stage}备战优化达到上限，使用当前阵容")

        return self._finish_preparation(frame, board)

    @staticmethod
    def _front_ready(frame, stage):
        return (frame is not None and frame.page == Page.BOARD and frame.stage == stage
                and any(slot.zone == "front" and slot.occupied for slot in frame.slots()))

    def _restartable_board(self, frame):
        if (self.result is not None or frame.page != Page.BOARD or not frame.stage
                or frame.preparation_banner or frame.shop_open or frame.halo_preview()):
            return False
        field = frame.field_slots()
        return bool(any(s.zone == "front" for s in field) and frame.field_count_matches(field))

    def _conflicted_board_key(self, frame, tried=None):
        # 这些是棋盘自身的锚点，不依赖读出任何一个卡位。不可读、蒙层和刚出战的画面不能用于弃局。
        try:
            if (not self.in_match or self.result is not None
                    or frame.page != Page.BOARD or not frame.stage or not frame.capacity
                    or frame.combat_buttons or frame.shop_open or frame.preparation_banner or frame.halo_preview()
                    or not frame.has("备战阶段", area=ui.BOARD_STAGE) or not frame.find("商店", area=ui.BOARD_SHOP)
                    or not (advance := frame.board_advance)):
                return None
            key = frame.stage, frame.capacity, advance.text
            # 只有本次亲自尝试推进、却仍停留在完全相同棋盘时，才允许继续观察。真正的战斗转场不在这里。
            if self._battle_entry_stage is not None and (tried != key or self._battle_entry_stage != frame.stage):
                return None
            field = frame.field_slots()
            return None if field and frame.field_count_matches(field) else key
        except CurrencyWarsTerminalError:
            raise
        except Exception as error:
            log.debug(f"无法独立核对卡住的备战页：{error}")
            return None

    def _opening_front_empty(self, frame):
        if (not self.anonymous_slots or self.result is not None or frame.page != Page.BOARD
                or frame.stage != "1-1" or frame.shop_open or frame.halo_preview()):
            return False
        fight = frame.board_advance
        if fight is None or fight.text != "出战" or frame.preparation_banner:
            return False
        field = frame.field_slots()
        front = tuple(s for s in field if s.zone == "front")
        return bool(front and frame.field_count_matches(field) and not any(s.occupied for s in front))

    @staticmethod
    def _opening_can_continue(frame):
        if frame.page != Page.BOARD:
            return frame.page in (Page.BATTLE, Page.NODE_RESULT, Page.CONFIRM_FIGHT)
        if not frame.stage:
            return False
        if frame.stage != "1-1":
            return True
        field = frame.field_slots()
        return frame.field_count_matches(field) and any(s.zone == "front" and s.occupied for s in field)

    def _finish_preparation(self, frame, board):
        stage = board.stage
        if (self.held_deployment is None
                and (stage, "部署") not in self.deferred_operations and (move := self.formation.anaxa_front_fallback(board))):
            try:
                frame = self._move(frame, board, *move)
            except CurrencyWarsRecoverable as error:
                frame = self._recover_deployment(board, error)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
        frame = self._equip(frame, board)
        if frame.page != Page.BOARD or frame.stage != board.stage:
            return frame
        fight = frame.board_advance
        if fight is None or (fight.text == "出战" and not board.front_count):
            raise CurrencyWarsActionUnready("备战结束时未确认可推进按钮或前台角色")
        if fight.text == "出战" and board.used > board.capacity:
            raise CurrencyWarsActionUnready("部署人数仍超过上限")
        if fight.text == "选择主角":
            return self._enter_halo(frame, board)
        return self._advance_board(frame, fight)

    def _mark_battle_entry(self):
        previous_stage = self._battle_entry_stage
        stage = self._battle_entry_stage = self.frame.stage or self.last_result_stage or ""
        format_roster = getattr(self.autonomous_strategy, "battle_roster", None)
        if format_roster is None or stage == previous_stage:
            return
        board = self.last_board
        prefix = f"{stage or '未知节点'} [{self.autonomous_strategy.display_name}·出战阵容]"
        if (board is None or board.stage != stage
                or self.frame.page == Page.BOARD and self.frame.capacity != (board.used, board.capacity)):
            self._run_log.issue("战斗入场", self.frame, "阵容未核对")
            log.warning(f"{prefix} 当前节点的棋盘阵容未核对")
            return
        worn_gear = dict(self._autonomous_loadouts(board, include_confirmed=True)[0])
        rows = format_roster(board, worn_gear)
        self._run_log.last_lineup = f"{stage} {' / '.join(rows)}"
        for row in rows:
            log.info(f"{prefix} {row}")

    def _advance_board(self, frame, fight):
        stage = frame.stage

        def advance(f):
            if self.autonomous_strategy is not None and fight.text == "出战" and (
                    not self.last_board or f.stage != stage or self.last_board.stage != stage
                    or f.capacity != (self.last_board.used, self.last_board.capacity)):
                return None
            button = f.board_advance
            return button.point if button is not None and button.text == fight.text else None

        return self._click_to(
            frame, advance,
            lambda f: f.page in PLAY_PAGES | {Page.CONFIRM_FIGHT}
            and (f.page != Page.BOARD and (f.page != Page.SHOP or self.anonymous_slots)
                 or f.stage != stage),
            f"点击{fight.text}后未确认离开当前备战节点", seconds=22, attempts=2,
            before_click=self._mark_battle_entry if fight.text == "出战" or fight.text.startswith("跳过") else None,
        )

    @staticmethod
    def _deployment_blocks_fight(frame):
        try:
            slots = frame.field_slots()
        except Exception as error:
            log.debug(f"出战前暂未识别棋盘卡位：{error}")
            slots = ()
        try:
            capacity = frame.capacity
        except Exception as error:
            log.debug(f"出战前暂未识别部署人数：{error}")
            capacity = None
        return (bool(slots) and not any(s.occupied for s in slots if s.zone == "front")
                or capacity is not None and capacity[0] > capacity[1])

    def _advance_existing_team(self):
        frame = self._observe()
        if frame.page != Page.BOARD:
            return frame
        if frame.shop_open:
            return self._close_shop(frame)
        fight = frame.board_advance
        if fight is None or fight.text == "出战" and self._deployment_blocks_fight(frame):
            # 旧插件也按自己的布阵和商店规则补位，不能绕过插件决策直接拖动匿名卡。
            return self._prepare(frame)
        if fight.text == "选择主角" or frame.halo_preview():
            frame, board = self._read_board(frame, front_only=True)
            return self._enter_halo(frame, board) if board is not None else frame
        # 可见的出战按钮由游戏校验前台与人数，识别不全时仍可尝试推进。
        return self._advance_board(frame, fight)

    @measured("战斗")
    def _watch_battle(self, frame):
        started = time.monotonic()
        auto_enabled = game_option_enabled(cfg, "auto_battle_detect_enable")
        off_frames = 0
        next_context = None

        def mark_auto():
            self.battle_auto_attempts += 1
            log.info(f"{self._run_log.stage} [自动战斗] 已请求开启 {self.battle_auto_attempts}/{MAX_AUTO_ATTEMPTS}")
            self.battle_auto_retry_at = time.monotonic() + AUTO_RETRY_SECONDS

        # 游戏开着自动且战斗 HUD 始终存活时，仍有整局和单场的有界超时。
        while time.monotonic() - started < BATTLE_SECONDS:
            if frame.page in (Page.NODE_RESULT, Page.MATCH_RESULT):
                break
            if frame.page != Page.BATTLE:
                off_frames = 0
                current = frame.action_context if frame.page in ACTIVE_PAGES | {Page.HOME} else None
                if current is not None and current == next_context:
                    break
                next_context = current
            elif frame.auto_off:
                next_context = None
                off_frames += 1
                retry_at = self.battle_auto_retry_at
                if (off_frames >= 2 and auto_enabled and self.battle_auto_attempts < MAX_AUTO_ATTEMPTS
                        and (retry_at is None or time.monotonic() >= retry_at)):
                    off_frames = 0
                    try:
                        self._tap(frame, ui.AUTO_TOGGLE, enable_auto=True, before_click=mark_auto)
                    except CurrencyWarsActionUnready as error:
                        log.debug(f"自动战斗输入尚未发出：{error}")
                elif off_frames == 2 and not auto_enabled:
                    log.warning("游戏自动战斗已关闭，等待当前战斗结束")
            else:
                next_context = None
                if off_frames or self.battle_auto_attempts:
                    if self._run_log.once("自动战斗", self.battle_auto_attempts):
                        log.info(f"{self._run_log.stage} [自动战斗] 当前未见自动关闭提示")
                off_frames = 0
            time.sleep(1)
            frame = self._observe()
        else:
            self._run_log.issue("战斗观察", frame, "超时未确认战斗或结算状态")
            log.warning("当前战斗耗时较长，重新读取战斗与结算画面")
            return frame
        self.battle_auto_attempts = 0
        self.battle_auto_retry_at = None
        return frame

    def _investment_card_effect(self, frame, index):
        text = "".join(label.text for label in frame.investment_card_texts(index))
        if frame.review_names:
            # 原标题也可能是错位的首行说明。补读改名不能抹掉已经读到的禁选或代价信息。
            card = frame.investment_card_title(index)
            if card and card.raw_text:
                raw = investment_text(card.raw_text)
                risks = (*guide.INVESTMENT_BLACKLIST, *guide.INVESTMENT_RESTRICTIONS, *guide.EVENT_RISKS)
                if raw != investment_text(card.text) and any(word in raw for word in risks):
                    text += "。" + raw
        return text

    def _investment_effects(self, frame, group):
        # 联动卡逐张检查。已确认的被动收益只排除本卡的风险词，不放行同组的其他卡。
        effects = []
        costs = []
        whitelisted = True
        for index in group:
            card = frame.investment_card_title(index)
            safe = (frame.choice in ui.INVESTMENT_CHOICES and card is not None
                    and investment_text(card.text) in guide.INVESTMENT_WHITELIST)
            whitelisted &= safe
            text = self._investment_card_effect(frame, index)
            effects.append(text)
            if not safe:
                costs.append(text)
        return effects, costs, whitelisted

    def _blacklisted_investment_columns(self, frame):
        excluded = guide.INVESTMENT_BLACKLIST
        blocked = set()
        for group in frame.investment_groups:
            for index in group:
                text = investment_text(self._investment_card_effect(frame, index))
                if any(name in text for name in excluded):
                    # 泡泡狼右侧卡片会成组领取，同组另一张也不能代选。
                    blocked.update(group)
                    break
        return blocked

    def _choice_option(self, frame):
        title = frame.choice
        labels = frame.texts((200, 220, 1735, 835))
        priorities = () if self.anonymous_slots or self.lineup is None else self.lineup.preferences
        investment = title == "投资环境" or title in ui.INVESTMENT_CHOICES
        blocked_columns = self._blacklisted_investment_columns(frame) if investment else set()
        catalog_first = investment and (
            self.anonymous_slots or cfg.get_value("currencywars_investment_priority", "strategy") == "catalog"
        )
        uncollected = frame.uncollected_investment_columns - blocked_columns if catalog_first else ()
        environments = ()
        preferred_environment = None
        if title == "补给阶段":
            return guide.supply_choice(frame.supply_cards(self.supply_layout), default=self.anonymous_slots,
                                       board=self.last_board, priorities=priorities)
        if title == "投资环境":
            environments = guide.environments_for(self.anonymous_slots, self.lineup)
            for name in environments:
                if preferred_environment := frame.find(name, area=(210, 360, 1720, 420)):
                    if not uncollected:
                        return preferred_environment
                    break
        if title in ("请选择主角", "选择主角") and not self.anonymous_slots:
            for name in (self.lineup.front if self.lineup else ()):
                if label := frame.find(name, area=(350, 235, 1615, 795)):
                    return label
        if title == "遭遇节点":
            area = (215, 250, 1720, 1005)
            digits = "一二三四五六七八九"
            levels = []
            for label in frame.texts(area):
                if match := re.fullmatch(r"遭遇其([一二三四五六七八九1-9])", label.text):
                    number = match[1]
                    levels.append((digits.index(number) + 1 if number in digits else int(number), label))
            if levels:
                return min(levels, key=lambda option: (option[0], option[1].point))[1]
            return (frame.find("普通遭遇", "普通挑战", "稳妥迎战", area=area)
                    or frame.find("离开", "跳过", area=area))
        if title in ui.RECRUIT_CHOICES or title and title == frame.priced_recruitment:
            return min(frame.recruitment_cards, key=lambda label: (
                label.text in cw.SPECIAL,
                priorities.index(label.text) if label.text in priorities else len(priorities),
                label.text not in cw.SUSTAIN, label.point[0],
            ), default=None)
        if title in REWARD_CHOICES:
            if title == "星徽秘典":
                emblems = [label for label in frame.item_cards() if label.text.endswith("星徽")]
                return guide.emblem_choice(emblems, self.lineup)
            area = ui.ITEM_CARD_NAMES if title in (ui.EQUIPMENT_REWARD, ui.AHA_EQUIPMENT_REWARD) else (230, 220, 1750, 839)
            for name in (*priorities, *guide.SUPPLY_ITEMS):
                if label := frame.find(name, area=area):
                    return label
            if title in ui.ITEM_CHOICES:
                return next(iter(frame.item_cards()), None)

        # 对可选说明逐栏检查；拿不到完整效果时等候可识别选项。
        # 主要匹配显式收益，排除涉及放弃、支付或替换角色的效果。
        scores = []
        catalog_scores = []
        catalog_fallback = None
        columns = ((195, 700), (700, 1225), (1225, 1740))
        groups = frame.investment_groups if investment else ((0,), (1,), (2,))
        for group in groups:
            if group[0] in blocked_columns:
                continue
            whitelisted = False
            if investment:
                effects, cost_effects, whitelisted = self._investment_effects(frame, group)
                effect = "。".join(effects)
                cost_text = "。".join(cost_effects)
            else:
                left, right = columns[group[0]]
                column = [label for label in labels if left <= label.point[0] < right]
                effect = "".join(label.text for label in column)
                cost_text = effect
            assessment = guide.investment_score(
                effect, cost_text, known_score=0, lineup=self.lineup,
                stage=self.last_result_stage, board=self.last_board, priorities=priorities,
            )
            if assessment is None:
                continue
            score, restricted = assessment
            if score or whitelisted:
                if investment:
                    index = group[0]
                    card = frame.investment_card_title(index) or ui.Label("投资卡牌", frame.investment_card_point(index))
                else:
                    card = next((label for label in column if 353 <= label.point[1] <= 559), column[0])
                scores.append((score, card))
            if restricted or not uncollected or re.search(
                    r"从商店中移除|交换[^。；]{0,24}(?:生命值|金币)|移除[^。；]{0,24}角色", effect):
                continue
            for index in group:
                if index not in uncollected:
                    continue
                if card := frame.investment_card_title(index):
                    rank = len(environments) - environments.index(card.text) if card.text in environments else 0
                    catalog_scores.append((rank, score, card))
                elif self.anonymous_slots and catalog_fallback is None and not any(word in effect for word in guide.EVENT_RISKS):
                    # 新图鉴图标已定位卡片。漏读标题时仍可选择同组内的固定卡位。
                    catalog_fallback = ui.Label("未收录投资", frame.investment_card_point(index))
        if catalog_scores:
            return max(catalog_scores, key=lambda option: option[:2])[2]
        return catalog_fallback or preferred_environment or max(scores, key=lambda option: option[0], default=(0, None))[1]

    def _refresh_unusable_investments(self, frame):
        kind = frame.choice
        key = frame.stage or self.last_result_stage, "投资刷新"
        if key in self.deferred_operations:
            return frame
        refresh_points = frame.investment_refresh_points

        def worth_refreshing(f):
            return self._choice_option(f) is None

        for group, point in zip(frame.investment_groups, refresh_points):
            if (frame.investment_refresh_points != refresh_points
                    or frame.investment_confirm(enabled_only=True)):
                break
            if not worth_refreshing(frame):
                continue
            titles = frame.investment_titles()
            if not all(titles) or frame.investment_refresh_count(point) != 1:
                continue
            issued = False

            def available(f):
                if (f.choice == kind and f.investment_refresh_points == refresh_points
                        and f.investment_titles() == titles and f.investment_refresh_count(point) == 1
                        and not f.investment_confirm(enabled_only=True) and worth_refreshing(f)):
                    return (point,)
                return None

            def mark_refresh():
                nonlocal issued
                issued = True

            def send(f, target, *, mark_sent):
                return self._tap(f, target, mark_sent=mark_sent, before_click=mark_refresh)

            def changed(f):
                if f.page != Page.CHOICE or f.choice != kind:
                    return False
                if not issued:
                    return bool(f.investment_confirm(enabled_only=True) or not worth_refreshing(f))
                if f.investment_refresh_points != refresh_points or f.investment_refresh_count(point) != 0:
                    return False
                current = f.investment_titles()
                return any(current[index] not in (None, titles[index]) for index in group)

            try:
                frame = self._action(frame, available, send, changed, "未确认投资策略免费刷新生效",
                                     seconds=10, attempts=1)
            except CurrencyWarsRecoverable as error:
                if issued:
                    self.deferred_operations.add(key)
                frame = self._expect(
                    lambda f: f.page == Page.CHOICE and f.choice == kind or f.page in PLAY_PAGES - {Page.CHOICE},
                    7, "投资刷新后未确认当前页面",
                )
                log.warning(f"暂停投资刷新，按当前选项推进：{error}")
                return frame
            if issued:
                current = frame.investment_titles()
                before = "、".join(titles[index] for index in group)
                after = "、".join(current[index] for index in group if current[index])
                log.info(f"已确认投资卡免费刷新：{before} → {after}")
        return frame

    def _choose_single(self, frame, option, confirm, advanced, message, *, seconds=8, retry_after=2.2,
                       can_confirm=None, ready_confirm=None, on_confirm=None, on_select=None,
                       on_select_interrupted=None):
        """点选并尝试确认，已有可提交的选项时直接确认，以游戏转场为准。"""
        page, stage, dialog = frame.action_context
        reviewed = self._selection_check is not None
        attempts = 1 if reviewed or dialog == "补给阶段" else 3
        attempted = 0
        # 同名武装箱可能连续弹出，上一箱的确认不可发往下一箱。
        original = (dialog_cards.read(frame).cards if reviewed and dialog in ui.ITEM_CHOICES
                    and self._consumable_reward is None else ())
        next_box = None

        def same_view(f):
            current_page, current_stage, current_dialog = f.action_context
            return (current_page == page and current_dialog == dialog
                    and (stage is None or current_stage is None or current_stage == stage))

        def received(f):
            nonlocal next_box
            if advanced(f):
                return True
            if not attempted or len(original) < 2 or not same_view(f):
                next_box = None
                return False
            names = dialog_cards.read(f).cards
            changed = len(names) == len(original) and names != original
            stable = changed and names == next_box
            next_box = names if changed else None
            return stable

        def locate(f):
            if attempted >= attempts:
                return None
            if ready_confirm is not None and ready_confirm(f):
                # 用空候选表示此轮直接点击确认。
                return (None,)
            candidate = option(f, attempted)
            return (candidate,) if candidate else None

        def mark_choice(f, candidate):
            nonlocal attempted
            attempted += 1
            if candidate is not None and on_select is not None:
                on_select(f, candidate.point)

        def send_confirmation(f, point, mark_sent, *, count_attempt=False):
            def before_click():
                if count_attempt:
                    mark_choice(f, None)
                if on_confirm is not None:
                    on_confirm(f)

            log.info(f"{stage} [选择确认] {dialog or page.value}，按钮{point}")
            return self._tap(f, point, mark_sent=mark_sent, before_click=before_click)

        def send(f, candidate, *, mark_sent):
            if candidate is None:
                return send_confirmation(f, confirm(f), mark_sent, count_attempt=True)
            log.info(f"{dialog or page.value}：选择「{candidate.text}」，位置{candidate.point}")
            result = self._tap(f, candidate.point, mark_sent=mark_sent, before_click=lambda: mark_choice(f, candidate))
            if result is False and on_select_interrupted is not None:
                on_select_interrupted()
            if confirm is None or reviewed and not attempted or (page == Page.SVAROG_MODIFICATION and result is False):
                return result
            current = self._observe()
            if received(current):
                return result
            if not same_view(current):
                current = self._wait(lambda latest: same_view(latest) or advanced(latest), 2)
            if (current is not None and same_view(current)
                    and (not original or dialog_cards.read(current).cards == original)
                    and (can_confirm is None or can_confirm(current, candidate))):
                if (point := confirm(current)) is not None:
                    return send_confirmation(current, point, mark_sent)
            return result

        updated = self._action(
            frame, locate, send, received, message, seconds=seconds, attempts=attempts,
            retry_after=retry_after, track_control=False, same_view=same_view,
        )
        log.info(f"{stage} [选择回执] {dialog or page.value}，尝试{attempted}次，转到{updated.page.value}")
        return updated

    def _choose_investment(self, frame, *, authorization=None):
        title = frame.choice
        original = frame.investment_titles() if authorization else None
        original_groups = frame.investment_groups if authorization else ()
        if authorization is None and title in ui.INVESTMENT_CHOICES and not self.anonymous_slots:
            frame = self._refresh_unusable_investments(frame)
            if frame.page != Page.CHOICE or frame.choice != title:
                return frame
        stage = frame.stage
        submitted_frame = None
        submitted_titles = ()
        submitted_group = ()
        previous_titles = None
        selected_layout = ()
        selected_group = ()

        def same_investment(f):
            return f.page == Page.CHOICE and f.choice == title and (stage is None or f.stage in (None, stage))

        def option(f, _):
            if previous_titles is not None:
                return None
            if authorization:
                if (f.investment_titles() != original or f.investment_groups != original_groups
                        or authorization.indices not in original_groups or submitted_frame is not None):
                    return None
                index = authorization.indices[0]
                return f.investment_card_title(index) or ui.Label("投资卡牌", f.investment_card_point(index))
            candidate = self._choice_option(f)
            if candidate is not None:
                return candidate
            blocked = self._blacklisted_investment_columns(f)
            for column in (1, 0, 2):
                if column not in blocked:
                    return ui.Label("投资卡牌", f.investment_card_point(column))
            return None

        def remember_selection(f, point):
            nonlocal selected_layout, selected_group
            if self._check_dangerous_opening or self.anonymous_slots and authorization:
                column = min(range(len(ui.INVESTMENT_CENTERS)),
                             key=lambda index: abs(f.investment_card_point(index)[0] - point[0]))
                selected_layout = f.investment_titles()
                selected_group = next((group for group in f.investment_groups if column in group), ())

        def remember_confirmation(f):
            nonlocal submitted_frame, submitted_titles, submitted_group
            submitted_frame = f
            submitted_titles = f.investment_titles()
            submitted_group = selected_group if selected_layout == submitted_titles else ()
            if self._check_dangerous_opening and (column := f.investment_selected_column()) is not None:
                submitted_group = next((group for group in f.investment_groups if column in group), ())

        def accepted(updated):
            if self._check_dangerous_opening and submitted_frame is not None:
                for index in submitted_group:
                    if index < len(submitted_titles):
                        self._record_affix_change(submitted_titles[index])
            return updated

        def enabled_confirmation(f):
            if authorization:
                marked = f.investment_selected_column()
                titles = f.investment_titles()
                # 点选后有时只剩确认键。只接受刚点的原组，重新出现不同卡名或选中标记时不提交。
                obscured = (self.anonymous_slots and selected_group == authorization.indices
                            and selected_layout == original and not any(titles))
                if (submitted_frame is not None or titles != original and not obscured
                        or f.investment_groups != original_groups or marked is not None
                        and marked not in authorization.fixed_columns):
                    return None
            if previous_titles is not None:
                return None
            return f.investment_confirm(enabled_only=True)

        def confirm(f):
            if button := enabled_confirmation(f):
                return button.point

        def advanced(f):
            nonlocal previous_titles
            if f.page not in PLAY_PAGES:
                return False
            if not same_investment(f):
                return True
            if submitted_frame is not None:
                titles = f.investment_titles()
                changed = sum(bool(old and new and old != new) for old, new in zip(submitted_titles, titles))
                new_title = any(name is not None and name not in submitted_titles for name in titles)
                if changed >= 2 or new_title and f.investment_layout_changed(submitted_frame):
                    settled = titles == previous_titles
                    previous_titles = titles
                    return settled
            previous_titles = None
            return False

        message = f"「{title}」点选并确认后未转场"
        try:
            updated = self._choose_single(
                frame, option, confirm, advanced, message, seconds=10, retry_after=4,
                ready_confirm=enabled_confirmation, on_confirm=remember_confirmation, on_select=remember_selection,
            )
            return accepted(updated)
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            frame = self.frame
            if frame is None or not same_investment(frame):
                raise
            if authorization and submitted_frame is not None:
                raise CurrencyWarsPageBlocked(frame, f"「{title}」未确认可选投资或提交回执，已保留当前现场") from error

        log.warning(f"「{title}」常规点选未推进，改用固定卡位")
        next_column = 0

        def locate_fixed(f):
            if authorization and (submitted_frame is not None or f.investment_titles() != original
                                  or f.investment_groups != original_groups):
                return None
            if previous_titles is not None:
                return None
            if button := enabled_confirmation(f):
                return button.point, None
            blocked = self._blacklisted_investment_columns(f)
            for column in range(next_column, len(ui.INVESTMENT_CENTERS)):
                if column not in blocked and (not authorization or column in authorization.fixed_columns):
                    return f.investment_card_point(column), column
            return None

        def mark_card(column):
            nonlocal next_column
            next_column = column + 1
            log.info(f"「{title}」尝试第 {next_column} 张卡的固定位置")

        def send_fixed(f, point, column, *, mark_sent):
            before_click = (lambda: remember_confirmation(f)) if column is None else (lambda: mark_card(column))
            return self._tap(f, point, mark_sent=mark_sent, before_click=before_click)

        try:
            updated = self._action(
                frame, locate_fixed, send_fixed, advanced, message, seconds=10,
                attempts=len(ui.INVESTMENT_CENTERS) + 3, track_control=False, same_view=same_investment,
            )
            return accepted(updated)
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            if self.frame is not None and same_investment(self.frame):
                raise CurrencyWarsPageBlocked(self.frame, f"「{title}」多次尝试后仍无法提交，已保留当前现场") from error
            raise

    def _choose_s2_consumable_reward(self, frame):
        self._reset_supply()
        title = frame.choice

        def option(f, _):
            card = min(f.s2_consumable_reward_cards(), key=lambda label: label.point[0], default=None)
            if card is not None and title == ui.FORTUNE_REWARD:
                return ui.Label(card.text, (card.point[0], 220))
            return card

        return self._choose_single(
            frame, option, lambda f: ui.point(f.choice_confirm()),
            lambda f: f.page in ACTIVE_PAGES and (f.page != Page.CHOICE or f.choice != title),
            f"「{title}」未确认装备选择完成",
        )

    def _choose(self, frame):
        if self.autonomous_dialogs:
            return self._run_autonomous_dialog(frame)
        title = frame.choice
        if title in ui.S2_REWARD_TOOLS:
            return self._choose_s2_consumable_reward(frame)
        if title == "补给阶段":
            if frame.stage is not None:
                if self.supply_stage not in (None, frame.stage):
                    self._reset_supply()
                self.supply_stage = frame.stage
            self.supply_layout = frame.supply_layout or self.supply_layout
            supply_layout = self.supply_layout or ui.SUPPLY_CENTERS
            return self._choose_supply(frame, supply_layout)
        self._reset_supply()
        if title == "投资环境" or title in ui.INVESTMENT_CHOICES:
            return self._choose_investment(frame)
        equipment_reward = title == ui.EQUIPMENT_REWARD
        reward_choice = title in REWARD_CHOICES or frame.priced_recruitment is not None
        confirm_area, confirm_point = {
            "遭遇节点": (ui.ENCOUNTER_CONFIRM, (1083, 900)),
        }.get(title, (ui.CHOICE_CONFIRM, None))

        def option(f, attempt):
            chosen = self._choice_option(f)
            if chosen is not None:
                return chosen
            if title in ui.ITEM_CHOICES:
                details = f.matching(("查看详情",), ui.ITEM_CARD_DETAILS)
                if details:
                    return ui.Label("详情上方的奖励", (min(details, key=lambda label: label.point[0]).point[0], 230))
            if title == "遭遇节点":
                return ui.Label("左侧遭遇", (666, 390))
            if reward_choice:
                centers = {
                    ui.EQUIPMENT_REWARD: ui.EQUIPMENT_REWARD_CENTERS,
                    ui.AHA_EQUIPMENT_REWARD: ui.AHA_EQUIPMENT_CENTERS,
                }.get(title, (960, 1174, 746))
                return ui.Label("奖励卡片", (centers[attempt], 230))
            # 其它明确标明单选的弹窗，可用正文中的可见卡片位置。
            if (f.has("请选择1个", "请选择一个", area=ui.ITEM_SELECTION)
                    or f.has("确认", "确认选择", "选定", "选择", area=confirm_area)):
                return next(iter(f.texts((350, 304, 1660, 740))), ui.Label("中间卡片", (960, 460)))
            return None

        def confirm(f):
            button = f.find("确认", "确认选择", "选定", "选择", area=confirm_area)
            if button or reward_choice:
                return ui.point(button)
            if confirm_point is not None:
                return confirm_point
            if f.has("请选择1个", "请选择一个", area=ui.ITEM_SELECTION):
                return (960, 984)

        def advanced(f):
            return f.page in ACTIVE_PAGES and (f.page != Page.CHOICE or f.choice != title)

        auto_claim = not equipment_reward and (title in ui.ITEM_CHOICES or frame.priced_recruitment is not None)
        updated = self._choose_single(
            frame, option, None if auto_claim else confirm, advanced, f"「{title}」选择后未转场",
            ready_confirm=ui.Frame.choice_confirm if equipment_reward else None,
        )
        return updated

    @staticmethod
    def _supply_confirm(frame):
        selected = frame.supply_selected()
        button = frame.find("确认", area=ui.SUPPLY_CONFIRM) or ui.Label("确认", (1692, 984))
        if selected is None:
            return frame.enabled_button(button)
        return button if selected else None

    def _choose_supply(self, frame, layout, card=None, *, on_confirm=None):
        """一次补给只选一张。已选中或已经发出点卡时只等确认，不改选。"""
        stage = self.supply_stage or frame.stage

        def same_popup(f):
            return (f.page == Page.CHOICE and f.choice == "补给阶段"
                    and f.supply_layout in (None, layout)
                    and (not stage or not f.stage or f.stage == stage))

        def advanced(f):
            return f.page in ACTIVE_PAGES and (f.page != Page.CHOICE or f.choice != "补给阶段"
                                               or bool(stage and f.stage and stage != f.stage))

        def ready(f):
            if (self.supply_pick is None and f.page == Page.CHOICE and f.choice == "补给阶段"
                    and f.supply_layout not in (None, layout)):
                return True  # 未输入时发现布局改变，交回主流程重读
            return advanced(f) or (same_popup(f) and self._supply_confirm(f) is not None)

        def selected(f):
            return next((x for x in layout if f.supply_card_selected(x)), None)

        if self.supply_pick is None and not ready(frame) and selected(frame) is None:
            if card is None:
                label = self._choice_option(frame)
                x = min(layout, key=lambda x: abs(x - (label.point[0] if label else 960)))
                card = cw.DialogCard(x, label.text if label else "")
            if card.index not in layout:
                raise CurrencyWarsPageBlocked(frame, "补给目标不在当前卡位")

            def option(f, attempt):
                if same_popup(f) and selected(f) is None and self.supply_pick is None:
                    return ui.Label(card.title or "补给卡片", (card.index, 566))

            def remember(f, point):
                self.supply_pick = card

            frame = self._choose_single(frame, option, None, ready, "补给点卡后未见可确认状态",
                                        seconds=8, on_select=remember)
            if not same_popup(frame):
                return frame

        return self._click_to(
            frame, lambda f: ui.point(self._supply_confirm(f)) if same_popup(f) else None,
            advanced, "补给确认后未转场", seconds=8, attempts=1,
            same_view=same_popup, before_click=on_confirm,
        )

    def _return_halo_board(self, frame):
        return self._click_to(
            frame, lambda f: ui.point(f.find("返回备战界面", area=ui.TEA_RETURN)),
            lambda f: f.page in HALO_EXIT_PAGES, "未能返回备战页核对主角身份", seconds=8, attempts=2,
        )

    def _recover_halo_identity(self, frame, scores, reason):
        if frame.page != Page.HALO:
            return frame
        selection = self.halo_candidate
        target, _ = selection.cards[0]
        stage = selection.stage
        readings = " / ".join(f"{score:.3f}" for score in scores) or "未取得"
        if selection.strict_identity:
            raise CurrencyWarsUnavailable(f"{stage} 未严格核实光环目标{target.point}，保留页面：{reason}")
        name = f"「{target.unit.name}」" if target.unit else ""
        if self.autonomous_dialogs and not selection.position_candidates:
            zone = "前台" if target.zone == "front" else "后台"
            raise CurrencyWarsPageBlocked(
                frame, f"{stage} 未确认{zone}第 {target.index + 1} 格{name}：{reason}，肖像相似度 {readings}，已暂停授予光环")
        log.warning(f"{stage} 前台第 {target.index + 1} 格{name}{reason}，前台相似度 {readings}")
        attempts = self.halo_identity_retries.get(stage, 0)
        if target.unit is None or attempts >= MAX_HALO_IDENTITY_RETRIES:
            return self._place_halo_by_position(frame, selection)

        self.halo_identity_retries[stage] = attempts + 1
        log.info(f"{stage} 返回备战重新读取前台（{attempts + 1}/{MAX_HALO_IDENTITY_RETRIES}）")
        try:
            updated = self._return_halo_board(frame)
        except CurrencyWarsRecoverable as error:
            self._run_log.issue("光环身份", self.frame, error)
            log.warning(f"{stage} 返回备战暂未确认：{error}")
            if self.frame.page == Page.HALO:
                return self._place_halo_by_position(self.frame, selection)
            return self.frame
        if updated.page == Page.BOARD and updated.stage == stage:
            # 只有前台身份待核对，后台和备战席的姓名缓存仍按肖像逐格核对。
            for key in [key for key in self.slot_cache if key[0] == "front"]:
                self.slot_cache.pop(key, None)
        return updated

    def _place_halo_by_position(self, frame, selection):
        if self.autonomous_dialogs:
            if (not selection.position_candidates or selection.strict_identity
                    or selection.position_candidates[0] != selection.target):
                raise CurrencyWarsUnavailable("光环原格未获许可")
            faces = dict(selection.cards)
            selection = replace(selection, cards=tuple((s, faces[s]) for s in selection.position_candidates))
        before = frame.crop(ui.HALO_TARGET_FACE)
        previous = None
        attempted = 0

        def positions(_):
            if attempted < len(selection.cards) and previous is None:
                slot, _ = selection.cards[attempted]
                return ui.HALO_FRONT[slot.index], ui.HALO_TARGET
            return None

        def mark_drag():
            nonlocal attempted
            slot, _ = selection.cards[attempted]
            attempted += 1
            log.info(f"{selection.stage} 按固定位置尝试前台第 {slot.index + 1} 格")

        def drag(f, start, end, *, mark_sent):
            return self._drag(f, start, end, page=Page.HALO, mark_sent=mark_sent, before_drag=mark_drag)

        def placed(f):
            nonlocal previous
            if f.page != Page.HALO:
                return f.page in HALO_EXIT_PAGES
            face = f.halo_target_face
            changed = (attempted > 0 and face is not None
                       and cv2.absdiff(face, before).mean() > 20)
            settled = changed and previous is not None and cv2.absdiff(face, previous).mean() <= 12
            previous = face if changed else None
            return settled

        try:
            updated = self._action(
                frame, positions, drag, placed, "未确认固定卡位放入主角",
                seconds=6, attempts=len(selection.cards), track_control=False,
            )
        except CurrencyWarsRecoverable as error:
            raise CurrencyWarsPageBlocked(self.frame, f"{selection.stage} {error}，已保留当前现场") from error
        if updated.page == Page.HALO:
            index = attempted - 1
            cards = selection.cards[index:] + selection.cards[:index]
            self.halo_candidate = replace(selection, cards=cards, target=cards[0][0] if selection.target else None,
                                          selected_face=updated.crop(ui.HALO_TARGET_FACE).copy())
        return updated

    def _read_worn_halo(self, frame, slot, catalog_names):
        owner = slot.unit.name
        result = None
        stage = frame.stage
        detail = self._open_detail(frame, slot, check_portrait=True)
        if detail.page != Page.DETAIL:
            return (self._close_detail(detail) if detail.page == Page.PARTNER_DETAIL else detail), None
        tab = detail.find("主角光环", area=(1375, 485, 1885, 720))
        if tab and detail.employee_name(local=True) == owner:
            area = (1380, tab.point[1] + 16, 1885, min(840, tab.point[1] + 195))
            def worn_title(f):
                if f.page != Page.DETAIL or f.stage != stage or f.employee_name(local=True) != owner:
                    return None
                labels = f.texts(area)
                names = {label.text for label in labels if label.text in catalog_names}
                if names:
                    return next(iter(names)) if len(names) == 1 else None
                # 只复核本人详情页标签下方的标题行，不把效果里提到的名称当作已装备光环。
                left, top, right, bottom = area
                band = left, top, right, min(bottom, top + 74)
                titles = f.texts(band)
                if len(titles) > 1:
                    return None
                title = titles[0] if titles else None
                cy = title.point[1] if title else top + 44
                line = left, max(top, cy - 25), right, min(bottom, cy + 25)
                read = f.review_name(title, line, catalog_names.__contains__, f"{owner}已有光环",
                                     title_fixes=ui.HALO_TITLE_FIXES)
                return read.text if read else None

            detail = self._click_to(
                detail, lambda f: ui.point(f.find("主角光环", area=(1375, 485, 1885, 720)))
                if f.page == Page.DETAIL and f.employee_name(local=True) == owner else None,
                lambda f: f.page != Page.DETAIL or bool(worn_title(f)),
                f"未识别{owner}面板中的已有光环", seconds=5, attempts=1,
            )
            if title := worn_title(detail):
                result = title
                log.info(f"{stage} 从{owner}本人面板核实已有光环「{title}」")
        return (self._close_detail(detail) if detail.page in (Page.DETAIL, Page.PARTNER_DETAIL) else detail), result

    def _select_halo_target(self, frame):
        selection = self.halo_candidate
        if selection.strict_identity and (not selection.target or not selection.target.unit
                                          or selection.cards[0][0] != selection.target):
            raise CurrencyWarsUnavailable("严格光环目标缺少姓名或原位")
        if selection.same_face(frame):
            return frame
        target, portrait = selection.cards[0]
        points = (*ui.HALO_FRONT, *selection.rear_points)
        index = target.index + (len(ui.HALO_FRONT) if target.zone == "back" else 0)
        source = points[index]
        scores = ()

        def portrait_matches(f):
            return f.halo_portrait_scores((ui.HALO_TARGET,), portrait)[0] >= ui.HALO_PORTRAIT_MIN_SCORE

        def source_matches(f):
            nonlocal scores
            scores = f.halo_portrait_scores(points, portrait)
            score = scores[index]
            other = max(value for i, value in enumerate(scores) if i != index)
            return score >= ui.HALO_PORTRAIT_MIN_SCORE and score - other >= ui.HALO_PORTRAIT_MIN_GAP

        def ready(f):
            if f.page != Page.HALO:
                return f.page in HALO_EXIT_PAGES
            return f.halo_target_present() or portrait_matches(f) or source_matches(f)

        try:
            frame = self._expect(ready, 8, "未能核对主角选择页的目标角色")
        except CurrencyWarsReadTimeout as error:
            return self._recover_halo_identity(self.frame, scores, str(error))
        if frame.page != Page.HALO:
            return frame

        placed_target = False
        for attempt in range(2):
            if portrait_matches(frame):
                break
            if frame.halo_target_present():
                if placed_target and not selection.strict_identity and (self.anonymous_slots or target.unit is None):
                    break
                if target.unit is not None and (not self.anonymous_slots or not target.unit.name.endswith("格角色")):
                    try:
                        frame, matches = self._inspect_halo_target(frame, target.unit.name)
                    except CurrencyWarsRecoverable as error:
                        return self._recover_halo_identity(self.frame, scores, str(error))
                    if matches or (not selection.strict_identity and matches is None
                                   and placed_target and not self.autonomous_dialogs):
                        break
                    if selection.strict_identity and (placed_target or matches is None):
                        return self._recover_halo_identity(frame, scores, "中央头像不符且详情未肯定匹配")
            if attempt:
                return self._recover_halo_identity(frame, scores, "光环详情未确认角色")

            # 取消替换后，游戏可能仍保留前一次预选。拖放后核对中央角色已变化。
            previous_face = frame.crop(ui.HALO_TARGET_FACE) if frame.halo_target_present() else None

            def placed(f):
                if f.page != Page.HALO:
                    return f.page in HALO_EXIT_PAGES
                return portrait_matches(f) or (placed_target and f.halo_target_present() and (
                    previous_face is None or cv2.absdiff(f.crop(ui.HALO_TARGET_FACE), previous_face).mean() > 20
                ))

            def mark_drag():
                nonlocal placed_target
                placed_target = True

            def drag(f, start, end, *, mark_sent):
                return self._drag(f, start, end, page=Page.HALO, mark_sent=mark_sent, before_drag=mark_drag)

            try:
                frame = self._action(
                    frame, lambda f: (source, ui.HALO_TARGET) if source_matches(f) else None,
                    drag, placed, "主角光环未确认放入角色", seconds=8, attempts=3,
                )
            except CurrencyWarsActionUnready as error:
                return self._recover_halo_identity(self.frame, scores, str(error))
            if frame.page != Page.HALO:
                return frame
        self.halo_candidate = replace(selection, selected_face=frame.crop(ui.HALO_TARGET_FACE).copy())
        return frame

    def _halo(self, frame):
        if self.halo_candidate is None:
            return self._return_halo_board(frame)
        frame = self._select_halo_target(frame)
        if frame.page != Page.HALO:
            if frame.page not in (Page.HALO_DETAIL, Page.HALO_REPLACE):
                self.halo_candidate = None
            return frame
        selection = self.halo_candidate
        target, _ = selection.cards[0]

        halos = self.lineup.halos if self.lineup else ()
        if not any(frame.halo_effect_texts()):
            frame = self._wait(lambda f: f.page == Page.HALO and any(f.halo_effect_texts()), 3) or frame
        stage = self.last_result_stage
        retry_refresh = (stage, "光环刷新") not in self.deferred_operations
        max_difficulty = 5 if (self.lineup is None and cfg.currencywars_rank_difficulty == "lowest"
                               and target.unit is not None and (target.unit.stars or 0) >= 2) else 0
        effect = frame.halo_effect(preferred=halos)
        if self.lineup:
            effect = effect or frame.halo_effect(allow_support=True, preferred=halos)
        refresh_limit = 10 if self.lineup else 6
        for attempt in range(refresh_limit):
            index = attempt % 2
            if effect or not retry_refresh:
                break
            refresh = frame.halo_refresh_status()
            if refresh is None or not frame.halo_title(index):
                break
            cost, remaining = refresh
            gold = frame.halo_gold
            reserve = 0 if self.lineup else 5
            if remaining == 0 or gold is None or cost > 0 and gold - cost < reserve:
                break
            try:
                frame = self._refresh_halo(frame, refresh, index)
            except CurrencyWarsRecoverable as error:
                if isinstance(error, CurrencyWarsReceiptTimeout):
                    self.deferred_operations.add((stage, "光环刷新"))
                frame = self._expect(
                    lambda f: f.page in PLAY_PAGES - {Page.HALO_DETAIL},
                    7, "光环刷新后未确认当前页面",
                )
                log.warning(f"暂停光环刷新，读取实际卡片和现有前台：{error}")
                if frame.page != Page.HALO:
                    self.halo_candidate = None
                    return frame
                break
            effect = frame.halo_effect(preferred=halos)
            if self.lineup:
                effect = effect or frame.halo_effect(allow_support=True, preferred=halos)
        effect = (effect or frame.halo_effect(allow_support=True, preferred=halos)
                  or frame.halo_effect(max_difficulty=max_difficulty, preferred=halos))
        if effect is None and self.lineup:
            # 强制选择且预算已耗尽时，可以接受有明确增益的难度词条。自伤和手动条件仍排除。
            effect = frame.halo_effect(max_difficulty=5, allow_support=True, preferred=halos)

        def advanced(f):
            return f.page in PLAY_PAGES - {Page.HALO} and (f.page != Page.BOARD or not f.halo_preview())

        if effect is None and frame.halo_skip():
            try:
                frame = self._skip_halo(frame, advanced)
            except CurrencyWarsRecoverable as error:
                frame = self._expect(lambda f: f.page == Page.HALO or advanced(f),
                                     5, "跳过光环后未识别当前界面")
                if frame.page == Page.HALO:
                    log.warning(f"跳过光环未推进，尝试选择光环：{error}")
            if frame.page != Page.HALO:
                if frame.page != Page.HALO_REPLACE:
                    self.halo_candidate = None
                return frame
        effect = effect or frame.halo_effect(max_difficulty=5, allow_support=True, preferred=halos)

        def option(f, attempt):
            if not selection.same_face(f):
                return None
            if effect is not None:
                _, index, title = effect
                return f.halo_title_label(index) or ui.Label(title.text, ui.HALO_OPTION_POINTS[index])
            choices = f.halo_fallbacks()
            if choices:
                return choices[attempt % len(choices)]
            index = attempt % 2
            return ui.Label("光环卡片", ui.HALO_OPTION_POINTS[index])

        def confirm(f):
            return ui.point(f.find("确认", area=ui.HALO_CONFIRM)) or (969, 954)

        updated = self._choose_single(
            frame, option, confirm, advanced, "主角光环点选并确认后未转场",
            can_confirm=lambda f, _: selection.same_face(f),
        )
        return self._settle_halo_confirmation(updated)


    def _settle_halo_confirmation(self, frame):
        if frame.page == Page.BOARD:
            # 授予光环后的备战画面可能只是过渡。确认已生效，静候「从师」等后续页面。
            frame = self._wait(lambda f: f.page in HALO_EXIT_PAGES - {Page.BOARD},
                               HALO_FOLLOWUP_SECONDS) or self.frame
        if frame.page != Page.HALO_REPLACE:
            self.halo_candidate = None
        return frame

    def _halo_mentor(self, frame):
        def option(f, attempt):
            cards = f.mentor_candidates
            return cards[attempt % len(cards)] if cards else None

        def confirm(f):
            return ui.point(f.mentor_confirm())

        try:
            return self._choose_single(
                frame, option, confirm, lambda f: f.page == Page.BOARD and not f.halo_preview(),
                "从师选择后未确认返回备战", seconds=6, ready_confirm=confirm,
            )
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            if self.frame.page in (Page.HALO_MENTOR, Page.UNKNOWN, Page.CONFLICT):
                raise CurrencyWarsPageBlocked(self.frame, f"{error}，已保留当前现场") from error
            raise

    def _inspect_halo_target(self, frame, name):
        detail = self._click_to(
            frame, lambda f: ui.point(f.find("角色详情", area=ui.HALO_DETAIL_BUTTON))
            if f.halo_target_present() else None,
            lambda f: f.page == Page.HALO_DETAIL, "未打开主角光环角色详情",
        )
        actual = detail.find(name, area=ui.HALO_DETAIL_NAME)
        actual = actual.text if actual else (
            detail.value(ui.EMPLOYEE_NAME, ui.HALO_DETAIL_NAME) or detail.read_local(ui.HALO_DETAIL_NAME)
        )
        matches = actual == name if actual and re.fullmatch(ui.EMPLOYEE_NAME, actual) else None
        self._close_halo_detail(detail)
        previous_face = None

        def settled_target(f):
            nonlocal previous_face
            face = f.crop(ui.HALO_TARGET_FACE) if f.page == Page.HALO and f.halo_target_present() else None
            settled = face is not None and previous_face is not None and cv2.absdiff(face, previous_face).mean() <= 12
            previous_face = face
            return settled

        # 详情确认后用稳定画面记录肖像，避开拖放和关闭弹层的过渡。
        frame = self._expect(settled_target, 8, "未确认返回光环页后的主角肖像")
        return frame, matches

    def _appoint_ranger(self, frame):
        preferences = () if self.anonymous_slots or self.lineup is None else self.lineup.preferences

        def priority(label):
            return preferences.index(label.text) if label.text in preferences else len(preferences), label.point[0]

        stage = frame.stage

        def advanced(f):
            return (f.page in PLAY_PAGES - {Page.RANGER}
                    or f.page in (Page.DETAIL, Page.PARTNER_DETAIL) and f.stage == stage)

        def option(f, attempt):
            if f.employee_event_candidates:
                return min(f.employee_event_candidates, key=priority)
            positions = sorted(label.point[0] for label in f.employee_event_details) or [973, 1045, 927]
            return ui.Label("候选角色", (positions[attempt % len(positions)], 355))

        def confirm(f):
            return ui.point(f.find("确认选择", area=ui.EMPLOYEE_EVENT_CONFIRM)) or (1492, 598)

        return self._choose_single(frame, option, confirm, advanced, "巡海游侠任命后未转场")

    def _dance(self, frame, *, select_card=None):
        started = time.monotonic()
        end = started + DANCE_SECONDS
        stage = frame.stage
        preferences = () if self.anonymous_slots or self.lineup is None else self.lineup.preferences
        if preferences:
            dancers = self.lineup.dancers
            preferences = tuple(dict.fromkeys((*dancers, *preferences)))

        # 记录已派发或已识别为选中的卡列。回执被漏读时仍预留名额。
        selections: dict[int, bool] = {}
        card_dispatches = 0
        confirm_dispatches = 0
        successor = None

        def failure(message):
            self._check_budget()
            observation = getattr(self.frame, "dance_observation", None)
            timing = f"，最近一帧{observation}" if observation else ""
            return CurrencyWarsUnavailable(
                f"{stage or '节点待核对'} 梦境交织共舞{message}"
                f"（选卡派发 {card_dispatches} 次，确认派发 {confirm_dispatches} 次，"
                f"耗时 {time.monotonic() - started:.1f} 秒{timing}），已保留当前现场"
            )

        def step_end(seconds):
            return min(end, time.monotonic() + seconds)

        def same_popup(f):
            return f.page == Page.DANCE and f.stage is not None and (stage is None or f.stage == stage)

        def advanced(f):
            nonlocal successor
            # 弹窗淡出时，底下的棋盘可能先被 OCR 读到，等同一后续界面连续可辨认。
            if not f.dance_overlay and (f.page in PLAY_PAGES - {Page.DANCE}
                    or f.page in (Page.DETAIL, Page.PARTNER_DETAIL) and f.stage == stage):
                context = f.action_context
                matched = successor == context
                successor = context
                return matched
            successor = None
            return False

        def ready(f):
            return same_popup(f) and (len(f.dance_cards) >= 2 or f.employee_event_confirm())

        if not ready(frame):
            try:
                frame = self._wait(lambda f: advanced(f) or ready(f), DANCE_CARD_SECONDS, until=end)
            except CurrencyWarsUnavailable as error:
                raise failure(f"读取候选时画面持续不可用：{error}") from error
            if frame is None:
                message = "未确认当前备战节点" if stage is None else "未确认两个共舞候选卡位"
                raise failure(f"在时限内{message}")
            if not same_popup(frame):
                return frame
            stage = frame.stage

        def column_key(x):
            return next((column for column in selections if abs(x - column) <= ui.DANCE_MIN_CARD_GAP // 2), x)

        def remember_selection(f):
            for _, x in f.dance_cards:
                if f.employee_event_card_selected(x):
                    selections[column_key(x)] = True

        def wait_for_confirm(f):
            return len(selections) >= 2 or f.employee_event_confirm() or f.unlabeled_dance_confirm

        def priority(entry):
            card, _ = entry
            return preferences.index(card.text) if card.text in preferences else len(preferences), card.point[0]

        for _ in range(2):
            remember_selection(frame)
            if wait_for_confirm(frame):
                break
            sent_column = None
            reference = None
            authorized = None
            if select_card is not None:
                # 只把本帧的栏位交给策略。坐标微移时，已派发但尚未亮标的列仍占名额。
                attempted = frozenset(x for _, x in frame.dance_cards if column_key(x) in selections)
                authorized = select_card(frame, attempted)
                if not authorized or column_key(authorized[1]) in selections:
                    raise failure("未授权可选的新卡位")

            def target(f):
                if len(f.dance_cards) < 2:
                    return None
                if sent_column is not None:
                    # 名额仍保留给原卡。双选提示和派发前的姓名、徽标区域都未变时才重发，
                    # 避免把迟到或漏读的选中回执变成取消选择。
                    if selections.get(sent_column) or not f.dance_needs_pair:
                        return None
                    original, old_point, old_x = reference
                    for card, x in f.dance_cards:
                        # 姓名漏读时会改用详情中心定位，图像仍按原卡位复核。
                        if (column_key(x) == sent_column
                                and f.same_control(old_point, original, old_point)
                                and f.same_control((old_x - 52, 195), original, (old_x - 52, 195))):
                            return (card.point,)
                elif not wait_for_confirm(f):
                    available = [entry for entry in f.dance_cards if column_key(entry[1]) not in selections
                                 and not f.employee_event_card_selected(entry[1])]
                    if authorized is not None:
                        original, column = authorized
                        choice = next(((card, x) for card, x in available
                                       if abs(x - column) <= ui.DANCE_MIN_CARD_GAP // 2
                                       and (card.text == original.text or "候选角色" in (card.text, original.text))), None)
                    else:
                        choice = min(available, key=priority, default=None)
                    if choice is not None:
                        return (choice[0].point,)

            def select(f, point, *, mark_sent):
                x = next(x for card, x in f.dance_cards if card.point == point)

                def record():
                    nonlocal card_dispatches, sent_column, reference
                    card_dispatches += 1
                    sent_column = column_key(x)
                    selections.setdefault(sent_column, False)
                    if reference is None:
                        reference = f, point, x

                return self._tap(f, point, mark_sent=mark_sent, before_click=record)

            def receipt(f):
                if advanced(f):
                    return True
                if same_popup(f):
                    remember_selection(f)
                    return (f.employee_event_confirm() or f.unlabeled_dance_confirm
                            or sum(selections.values()) >= 2 or selections.get(sent_column))

            try:
                frame = self._action(
                    frame, target, select, receipt, "共舞点选未收到选中回执",
                    seconds=DANCE_CARD_SECONDS, attempts=DANCE_CARD_ATTEMPTS, retry_after=4,
                    same_view=same_popup, until=step_end(DANCE_CARD_SECONDS),
                )
            except CurrencyWarsReceiptTimeout:
                # 徽标漏读时，只能补选另一张。已发过的卡仍占一个名额，避免取消或超选。
                self._run_log.issue("共舞", self.frame, f"已派发{card_dispatches}次，选中未确认")
                log.warning(f"{stage} 梦境交织共舞点选已派发但暂未确认选中，已派发 {card_dispatches} 次")
                frame = self.frame
                if not same_popup(frame) or time.monotonic() >= end:
                    break
            except CurrencyWarsActionUnready as error:
                if not self.inline_dialog_review and select_card is not None and not card_dispatches and not selections:
                    raise CurrencyWarsActionUnready(str(failure("选卡尚未派发，重新识别候选"))) from error
                raise failure("选卡未派发，已到单次操作或弹窗处理时限") from error
            except CurrencyWarsUnavailable as error:
                raise failure(f"点选期间画面持续不可用：{error}") from error
            if not same_popup(frame):
                return frame

        confirm_seen = False

        def confirm(f):
            nonlocal confirm_seen
            if same_popup(f):
                remember_selection(f)
                if button := f.employee_event_confirm():
                    confirm_seen = True
                    return button.point

        def record_confirm():
            nonlocal confirm_dispatches
            confirm_dispatches += 1

        try:
            frame = self._click_to(
                frame, confirm, advanced, "梦境交织共舞确认后未转场",
                seconds=DANCE_CONFIRM_SECONDS, attempts=1, same_view=same_popup,
                before_click=record_confirm, until=step_end(DANCE_CONFIRM_SECONDS),
            )
        except (CurrencyWarsRecoverable, CurrencyWarsUnavailable) as error:
            if confirm_dispatches:
                message = "确认已派发但未转场"
            elif confirm_seen:
                message = "确认键已可用，但确认输入未派发"
            elif False in selections.values():
                message = "点选已派发但未确认选中，未确认两个共舞卡位已选中及按钮可用"
            else:
                message = "未确认两个共舞卡位已选中及按钮可用，确认键持续不可用"
            raise failure(message) from error
        if confirm_dispatches:
            log.info(f"{stage} 梦境交织共舞已确认，转到{frame.page.value}（选卡派发 {card_dispatches} 次）")
        return frame

    def _choose_special_event(self, frame, *, select_free=None):
        event = frame.page
        confirmed = False

        def submitted(_):
            nonlocal confirmed
            confirmed = True

        def advanced(f):
            return f.page in ACTIVE_PAGES and f.page != event

        def option(f, attempt):
            if select_free:
                return None if confirmed else select_free(f)
            free = tuple(card for card, price in f.svarog_offers if price == 0)
            if free:
                return free[attempt % len(free)]
            last, price = f.svarog_offers[-1]
            # 免费报价漏读时，用实拍三列和四列共用的末卡，下一帧仍要复核是否收费。
            return ui.Label(last.text, ui.SVAROG_LAST_CARD) if price is None else None

        def can_confirm(f, selected):
            if select_free and (confirmed or select_free(f) != selected):
                return False
            for card, price in f.svarog_offers:
                intended = abs(card.point[0] - selected.point[0]) < 60
                if intended and price not in (0, None):
                    return False
                # 点选可能尚未生效。先排除旧选中的可能付费卡，再按确认。
                if not intended and price != 0 and f.svarog_card_outlined(card):
                    return False
            return True

        def confirm(f):
            return ui.point(f.find("确认选择", area=ui.EMPLOYEE_EVENT_CONFIRM)) or ui.SVAROG_CONFIRM_POINT

        message = f"{event.value}点选并确认后未转场"
        for retry in (False, True):
            try:
                return self._choose_single(frame, option, confirm, advanced, message, can_confirm=can_confirm,
                                           on_confirm=submitted if select_free else None)
            except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
                if confirmed:
                    raise
                if current := self._wait(advanced, 10):
                    log.warning(f"操作回执延迟，已确认转到{current.page.value}：{error}")
                    return current
                frame = self.frame
                if frame.page != event:
                    raise
                if retry:
                    raise CurrencyWarsPageBlocked(self.frame, f"{message}，已保留当前现场") from error
                self._run_log.issue("事件重试", self.frame, error)
                log.warning(f"{event.value}仍在等待选择，复核后重试：{error}")

    def _claim_treasury(self, frame):
        try:
            return self._click_to(
                frame, lambda f: ui.point(f.enabled_button(f.treasury_claim)),
                lambda f: f.page in ACTIVE_PAGES - {Page.TREASURY} and f.treasury_claim is None,
                "未确认珠珠鱼宝库领取全部奖励并转场", seconds=12, attempts=2, retry_after=5,
            )
        except (CurrencyWarsRecoverable, CurrencyWarsPageBlocked) as error:
            raise CurrencyWarsUnavailable(f"{error}，已保留当前现场") from error

    def _record_affix_change(self, source, removed=None):
        """只在选项已提交且收到转场回执后更新。无法确定被禁用的名称时保留开局清单。"""
        active = self.enemy_affixes.active
        if not active or source not in ("退化", "敌后破坏", "苍龙濯世"):
            return
        if source == "退化":
            removed = active[-1]
        # 敌后破坏不指明目标。吸星魔王被移除后也无法从预览确定左侧是否恢复。
        if removed in active and removed != "吸星魔王":
            active = tuple(name for name in active if name != removed)
        else:
            active = None
        self.enemy_affixes = replace(self.enemy_affixes, active=active)
        remaining = "未知" if active is None else "、".join(active) or "无"
        log.info(f"[敌人词缀] {source}，当前生效={remaining}")

    def _submit_dragon_cleanse(self, frame, option, confirm, advanced, message, *, can_confirm=None):
        if not self.enemy_affixes.active:
            return self._choose_single(
                frame, option, confirm, advanced, message, can_confirm=can_confirm, ready_confirm=confirm,
            )
        selected = None
        submitted = False

        def remember(f, point):
            nonlocal selected
            selected = next((card.text for card in f.dragon_affixes if card.point == point), None)

        def confirmed(_frame):
            nonlocal submitted
            submitted = True

        updated = self._choose_single(
            frame, option, confirm, advanced, message, can_confirm=can_confirm, ready_confirm=confirm,
            on_select=remember, on_confirm=confirmed,
        )
        if submitted:
            self._record_affix_change("苍龙濯世", selected)
        return updated

    def _choose_dragon_cleanse(self, frame):
        stage = frame.stage

        def option(f, attempt):
            cards = f.dragon_affixes
            return cards[attempt % len(cards)] if cards else None

        def confirm(f):
            return ui.point(f.dragon_confirm())

        def advanced(f):
            return f.page in ACTIVE_PAGES - {Page.DRAGON_CLEANSE}

        message = "苍龙濯世选择敌人词缀后未确认继续对局"
        try:
            return self._submit_dragon_cleanse(frame, option, confirm, advanced, message)
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            current = self.frame
            if (current is not None and current.page == Page.DRAGON_CLEANSE
                    and (stage is None or current.stage in (None, stage))):
                raise CurrencyWarsPageBlocked(current, f"{message}，已保留当前现场") from error
            raise

    def _choose_dragon_bond(self, frame, *, target=None, select_card=None):
        if target is None:
            target = self.lineup.dragon_bond if self.lineup else None
        use_default = target not in ui.DRAGON_BOND_NAMES
        stage = frame.stage or self.last_result_stage

        def advanced(f):
            return f.page == Page.BOARD and f.stage == stage

        def same_dialog(f):
            return f.page == Page.DRAGON_BOND and f.stage in (None, stage)

        def target_card(f):
            if not same_dialog(f):
                return None
            if select_card:
                return select_card(f)
            if not use_default:
                return f.dragon_bond_card(target) if all(f.dragon_bond_heading) else None
            cards = [card for name in guide.DRAGON_BOND_PREFERENCES if (card := f.dragon_bond_card(name))]
            if not cards:
                return ui.Label("羁绊卡片", ui.DRAGON_BOND_FIRST_CARD)
            return next((card for card in cards if f.has(card.text, area=ui.DRAGON_BOND_SIDEBAR)), cards[0])

        def option(f):
            card = target_card(f)
            return card.point if card and not f.dragon_bond_selected(card) else None

        def confirm(f):
            if use_default:
                return ui.point(f.dragon_bond_confirm(allow_unlabeled=True)) if same_dialog(f) else None
            card = target_card(f)
            return ui.point(f.dragon_bond_confirm()) if card and f.dragon_bond_selected(card) else None

        try:
            if stage is None:
                frame = self._expect(lambda f: f.page == Page.DRAGON_BOND and f.stage is not None,
                                     5, "双龙吟未确认当前备战节点")
                stage = frame.stage
            selection = "可用羁绊" if use_default else f"「{target}」"
            frame = self._click_to(
                frame, option, lambda f: advanced(f) or confirm(f) is not None,
                f"双龙吟未确认{selection}及可用的确认按钮", seconds=7, attempts=2, same_view=same_dialog,
            )
            if not advanced(frame):
                frame = self._click_to(
                    frame, confirm, advanced, "双龙吟确认后未返回原节点备战",
                    seconds=8, attempts=1, same_view=same_dialog,
                )
        except (CurrencyWarsRecoverable, CurrencyWarsPageBlocked) as error:
            raise CurrencyWarsUnavailable(f"{error}，已保留当前现场") from error
        log.info(f"双龙吟弹窗已关闭，回到节点 {stage} 备战")
        return frame

    def _choose_board_effect(self, frame):
        event = frame.page
        stage = frame.stage
        priorities = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升", "幸运一击伤害提升",
                      *guide.SAFE_BENEFITS, "获得更多", "获得额外")

        def option(f, attempt):
            offers = []
            cards = f.board_effect_cards
            for label, effect in cards:
                risky = any(risk in effect for risk in guide.EVENT_RISKS) or bool(re.search(
                    r"(?:敌人|敌方(?:小队|全体|目标)?)(?:获得|提高|提升|增加)", effect
                ))
                score = next((i for i, word in enumerate(priorities) if word in effect), None)
                if score is None and re.search(
                        r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", effect):
                    score = len(priorities)
                offers.append((risky, score if score is not None else len(priorities) + 1, label.point[0], label))
            if not offers:
                return None
            ranked = sorted((offer for offer in offers if not offer[0]), key=lambda offer: offer[1:3])
            ranked = ranked or sorted(offers, key=lambda offer: offer[1:3])
            return ranked[attempt % len(ranked)][3]

        def advanced(f):
            return (f.page in PREP_OVERLAYS - {event}
                    or f.page in (Page.BOARD, Page.DETAIL, Page.PARTNER_DETAIL)
                    and (stage is None or f.stage in (None, stage)))

        def confirm(f):
            return ui.point(f.find("确认选择", area=ui.BOARD_EFFECT_CONFIRM)) or (1492, 599)

        return self._choose_single(frame, option, confirm, advanced, f"{event.value}点选并确认后未返回备战")

    @staticmethod
    def _same_halo_page(frame, stage):
        return frame.page == Page.HALO and frame.stage in (None, stage)

    @staticmethod
    def _halo_refresh_quote(frame):
        # 后续每次 2 金币的常规刷新没有剩余次数，免费或优惠价必须同时读到余次。
        quote = frame.halo_refresh_status()
        if quote is None or quote[0] is None or quote[0] != 2 and quote[1] is None:
            return None
        return quote

    def _review_halo(self, frame, stage, needs_refresh):
        """同一批卡片共用重读预算，只用最后一张整屏，不拼接跨帧的标题或报价。"""
        if self._halo_review_stage != stage:
            self._halo_review_stage = stage
            self._halo_review_end = self._dialog_review_deadline()
            self._halo_rereads = 0
        while self._same_halo_page(frame, stage):
            entries = [resolve_halo(frame.halo_title(i) or "") for i in (0, 1)]
            if self.halo_target_first and not self.catalog_halos:
                missing = [f"{side}栏标题或效果" for index, side in enumerate("左右")
                           if not frame.halo_title(index) or not frame.halo_effect_texts()[index]]
            else:
                missing = [f"{side}栏标题" for side, entry in zip("左右", entries) if not entry]
            if frame.halo_gold is None and any(e and e.name == "炼金术" for e in entries):
                missing.append("炼金术金币")
            if not missing and (stage, "光环刷新") not in self.deferred_operations:
                status = self._halo_refresh_quote(frame)
                if (status is None or frame.halo_gold is None and status[1] != 0) and needs_refresh(frame):
                    missing.append("刷新报价或余次" if status is None else "光环金币")
            if not missing:
                break
            reason = "、".join(missing)
            self._run_log.issue("光环", frame, reason, attempt=self._halo_rereads)
            if self._halo_rereads >= MAX_DIALOG_REREADS or time.monotonic() >= self._halo_review_end:
                log.warning(f"{stage} 光环{reason}未核对，按当前画面可确认的信息决策")
                break
            self._halo_rereads += 1
            log.info(f"{stage} 光环整屏重读 {self._halo_rereads}/{MAX_DIALOG_REREADS}，{reason}未核对")
            try:
                frame = self._observe(until=self._halo_review_end)
            except CurrencyWarsReadTimeout:
                self._check_budget()
                self._halo_rereads = MAX_DIALOG_REREADS
                log.warning(f"{stage} 光环复核超时，按当前画面可确认的信息决策")
                break
        return frame

    def _choose_catalog_halo(self, frame, selection, index, title, advanced, *, on_confirm=None):
        """按原栏完整标题与佩戴者定位，确认已发出后只等转场。"""
        entry = resolve_halo(title)
        read_effect = self.halo_target_first and not self.catalog_halos
        if not entry and not (read_effect and title):
            raise CurrencyWarsUnavailable("光环标题未匹配图鉴，已停止授予")
        expected_title = entry.name if entry else title
        effect = frame.halo_effect_texts()[index] if read_effect else None
        sent = False

        def option(f, _):
            if sent:
                self._input_block = "光环确认已派发，等待转场"
                return None
            if not self._same_halo_page(f, selection.stage) or not selection.same_face(f):
                self._input_block = "光环页面、节点或授予角色肖像不符"
                return None
            label = f.halo_title_label(index)
            if (label is None or normalize_catalog_name(label.text) != normalize_catalog_name(expected_title)
                    or read_effect and (not effect or f.halo_effect_texts()[index] != effect)):
                self._input_block = "光环词条标题或效果不符"
                return None
            return label

        def confirm(f):
            if option(f, 0) is not None and f.halo_effect_selected(index):
                return ui.point(f.find("确认", area=ui.HALO_CONFIRM)) or (969, 954)
            return None

        def mark_confirm(f):
            nonlocal sent
            sent = True
            if on_confirm:
                on_confirm(f)

        try:
            updated = self._choose_single(
                frame, option, confirm, advanced, "主角光环点选并确认后未转场",
                ready_confirm=confirm, on_confirm=mark_confirm,
            )
        except CurrencyWarsRecoverable as error:
            if not sent:
                raise
            updated = self._wait(advanced, 10)
            if updated is None:
                raise CurrencyWarsUnavailable(f"{selection.stage} 光环确认已发出，未核实转场，保留现场") from error
        return updated, sent

    def _refresh_halo(self, frame, refresh, index=0):
        cost, remaining = refresh
        gold = frame.halo_gold
        target_first = self.halo_target_first and self.autonomous_strategy is not None
        checked = self.catalog_halos or target_first
        stage = self.halo_candidate.stage if checked and self.halo_candidate else frame.stage

        def read_title(f):
            raw = f.halo_title(index)
            return normalize_catalog_name(raw) if checked and raw else raw

        title = read_title(frame)
        if gold is None or gold < cost or remaining == 0 or not title:
            raise CurrencyWarsActionUnready("主角光环刷新费用、额度或卡片尚未确认")

        def consumed(status):
            if remaining is None:
                return status == refresh
            if remaining > 1:
                return status == (cost, remaining - 1)
            # 最后一张优惠/免费额度可能先显示 0，或直接显示下一档付费价格。
            return status is not None and (status == (cost, 0) or status[0] > cost)

        previous = None
        checks = None

        def dispatched():
            nonlocal checks, previous
            checks, previous = 0, None

        def refreshed(f):
            nonlocal previous, checks
            if checked:
                if f.page in ACTIVE_PAGES and not self._same_halo_page(f, stage):
                    raise CurrencyWarsActionUnready("光环刷新期间页面或节点已变化")
                if checks is None:
                    return False
                checks += 1
            current = None
            current_title = read_title(f) if f.page == Page.HALO else None
            if current_title and current_title != title and f.halo_gold is not None and f.halo_gold >= gold - cost:
                status = f.halo_refresh_status()
                if consumed(status) and (not target_first and (not checked or remaining is not None)
                                         or f.halo_gold == gold - cost):
                    current = current_title, status, f.halo_gold
            settled = current is not None and current == previous
            previous = current
            if checks is not None and not settled and checks >= MAX_DIALOG_REREADS:
                raise CurrencyWarsReceiptTimeout(f"光环刷新后复核{checks}次，卡片、金币或计价变化未确认")
            return settled

        limits = dict(before_click=dispatched, receipt_seconds=DIALOG_REVIEW_SECONDS) if checked else {}
        updated = self._click_to(
            frame, lambda f: ui.point(f.find("刷新", area=ui.HALO_REFRESH_AREAS[index]))
            if f.halo_gold == gold and f.halo_refresh_status() == refresh
            and (not target_first or self.halo_candidate.same_face(f))
            and read_title(f) == title else None,
            refreshed,
            "刷新主角光环后未确认卡片、金币及计价变化", seconds=10, attempts=1, **limits,
        )
        if checked:
            self._halo_review_stage = None
        log.info(f"主角光环「{title}」→「{updated.halo_title(index)}」，金币 {gold} → {updated.halo_gold}")
        return updated

    def _stop_halo_refresh(self, stage, error):
        self.deferred_operations.add((stage, "光环刷新"))
        self._halo_rereads = MAX_DIALOG_REREADS
        log.warning(f"{stage} 暂停光环刷新，按当前画面重新决策，{error}")
        return self.frame

    def _close_halo_detail(self, frame):
        return self._click_to(frame, lambda f: (1863, 65), lambda f: f.page == Page.HALO,
                              "未退出主角光环角色详情", seconds=8)

    def _dismiss_event_overlay(self, frame, close, advanced, message):
        def same_overlay(f):
            return (f.page == frame.page and (frame.stage is None or f.stage in (None, frame.stage)))

        try:
            return self._click_to(frame, close, advanced, message, seconds=10, attempts=2)
        except CurrencyWarsRecoverable:
            current = self.frame
            if current is None or not same_overlay(current):
                raise

        log.warning(f"{message}，尝试用 ESC 关闭当前弹层")
        try:
            return self._action(
                current, lambda f: (), self._send_recovery_escape, advanced, message,
                seconds=6, attempts=1, same_view=same_overlay,
            )
        except CurrencyWarsRecoverable as error:
            if self.frame is not None and same_overlay(self.frame):
                raise CurrencyWarsPageBlocked(self.frame, f"{message}，已保留当前现场") from error
            raise

    def _cancel_halo_replacement(self, frame):
        selection = self.halo_candidate
        if self.autonomous_dialogs:
            if selection is not None and (target := selection.target) is not None:
                self.halo_excluded.add((selection.stage, target.point))
                self.halo_candidate = replace(selection, target=None, selected_face=None,
                                              cards=tuple(pair for pair in selection.cards if pair[0].point != target.point))
                name = target.unit.name if target.unit else target.point
                log.info(f"{selection.stage} 取消替换主角光环，本节点排除卡位 {name} 并重新评估")
        elif selection is not None:
            target, _ = self.halo_candidate.cards[0]
            if target.unit is None:
                self.halo_excluded.add((self.halo_candidate.stage, target.point))
            else:
                self.halo_excluded.add(target.point if self.anonymous_slots else target.unit.name)
            self.halo_candidate = None
        return self._dismiss_event_overlay(
            frame, lambda f: ui.point(f.find("取消", area=(552, 631, 930, 720))),
            lambda f: f.page == Page.HALO, "未取消主角光环替换提示",
        )

    def _open_tea_dialogue(self, frame, button, *, allow_menu_change=None):
        reference = frame
        preferred = button.text
        change = self.allow_tea_menu_change and allow_menu_change is not False
        alternate = "聊一聊" if preferred == "摇一摇" else "摇一摇"
        if change and preferred == self.tea_menu_fallback:
            preferred, alternate = alternate, preferred

        def advanced(f):
            if f.page != Page.TEA:
                return f.page in ACTIVE_PAGES or f.page in (Page.HOME, Page.WEEKLY)
            current = f.tea_button()
            return current is not None and current not in f.tea_menu_actions

        def original_control_remains(f, name):
            if any(option.text == name for option in f.tea_menu_actions):
                return True
            # 「摇一摇」文字漏读时，两个菜单标题与原按钮图像仍需同时吻合。
            original = next((option for option in reference.tea_menu_actions if option.text == name), None)
            return (name == "摇一摇" and original and reference.tea_shake_layout and f.tea_shake_layout
                    and f.same_control(original.point, reference, original.point))

        def choose(current, name, *, require=None):
            lost = False
            def locate(f):
                nonlocal lost
                actions = f.tea_menu_actions
                if not change and (lost or not any(option.text == name for option in actions)):
                    lost = True
                    return None
                if f.tea_button() not in actions or (require and not original_control_remains(f, require)):
                    return None
                return next(((option.point,) for option in actions if option.text == name), None)

            def mark_choice(f):
                nonlocal reference
                if name == preferred:
                    reference = f

            def send(f, point, *, mark_sent):
                return self._tap(f, point, mark_sent=mark_sent, before_click=lambda: mark_choice(f))

            limits = {} if change else dict(until=time.monotonic() + 12)
            return self._action(current, locate, send, advanced, f"幕后茶歇「{name}」未推进",
                                seconds=12, attempts=2, same_view=lambda f: f.page == Page.TEA, **limits)

        if not change:
            try:
                return choose(frame, preferred)
            except CurrencyWarsRecoverable as error:
                raise CurrencyWarsUnavailable(f"幕后茶歇「{preferred}」未确认转场，保留菜单") from error

        try:
            try:
                return choose(frame, preferred)
            except CurrencyWarsActionUnready:
                # 第一次没有发送输入，给恢复稳定的原控件一次完整机会。
                return choose(self.frame, preferred)
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            self._check_budget()
            if alternate == self.tea_menu_fallback:
                # 备选对话已打开过，返回原菜单后不能反复打开同一个对话。
                raise CurrencyWarsPageBlocked(self.frame, "幕后茶歇返回菜单后仍无法继续，已保留当前现场") from error
            if (isinstance(error, CurrencyWarsReceiptTimeout)
                    and not any(option.text == preferred for option in self.frame.tea_menu_actions)
                    and (updated := self._wait(advanced, 4)) is not None):
                return updated
            log.warning(f"{error}，重新核对茶歇菜单后尝试「{alternate}」")
        try:
            updated = choose(self.frame, alternate, require=preferred)
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            self._check_budget()
            raise CurrencyWarsPageBlocked(self.frame, "幕后茶歇多次复核后仍无法推进，已保留当前现场") from error
        self.tea_menu_fallback = alternate
        return updated

    def _tea(self, frame):
        button = frame.tea_button()
        if button is None:
            def ready(f):
                if f.page == Page.TEA:
                    return f.tea_button() is not None
                return f.page in ACTIVE_PAGES or f.page in (Page.HOME, Page.WEEKLY)

            try:
                return self._click_to(
                    frame, lambda f: (1534, 922) if f.page == Page.TEA and not f.tea_button() else None,
                    ready, "幕后茶歇尝试继续后未推进", seconds=8, attempts=2, track_control=False,
                )
            except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
                if (updated := self._wait(ready, 8)) is not None:
                    return updated
                self._check_budget()
                raise CurrencyWarsPageBlocked(self.frame, "幕后茶歇持续未识别到可继续的控件，已保留当前现场") from error
        if button in frame.tea_menu_actions:
            if self.decide_tea_menu and self.autonomous_strategy:
                cards = tuple(cw.DialogCard(i, label.text, point=label.point)
                              for i, label in enumerate(frame.tea_menu_actions))
                state = cw.DialogSnapshot(Page.TEA, Page.TEA.value, frame.stage, self.last_board, cards)
                action = self.autonomous_strategy.decide_dialog(state)
                self._emit_autonomous_trace()
                if isinstance(action, cw.ClickDialogPointAction):
                    selected = next((q for q in frame.tea_menu_actions if q.point == action.point), None)
                    if selected:
                        return self._open_tea_dialogue(frame, selected, allow_menu_change=action.allow_menu_change)
                raise CurrencyWarsUnavailable("未获有效茶歇选项许可")
            return self._open_tea_dialogue(frame, button)
        before = frame.tea_signature()
        dragon = button.text.startswith("使出苍龙")
        meal = button.text == "美餐时间"

        def same_button(f):
            label = f.tea_button()
            return ui.point(label) if label and (label.text == button.text or dragon
                                                  and label.text.startswith("使出苍龙")) else None

        def progressed(f):
            if f.page not in PLAY_PAGES:
                return False
            if f.page != Page.TEA:
                return True
            if button.text == "点击空白处继续":
                return f.tea_signature() != before
            return same_button(f) is None and (f.tea_button() is not None or f.tea_signature() != before)

        if button.text == "圆硬币咖啡" or dragon or meal:
            had_back = frame.has("返回", area=(1115, 546, 1860, 870))

            def option(f, _):
                target = same_button(f)
                return ui.Label(button.text, target or button.point)

            def confirm(f):
                _, y = same_button(f) or button.point
                label = f.find("确认", area=(1630, y + 30, 1858, y + 113))
                return ui.point(label) or (1762, y + 72)

            def advanced(f):
                if f.page != Page.TEA:
                    return f.page in PLAY_PAGES
                next_button = f.tea_button()
                return (next_button is not None and same_button(f) is None
                        and (next_button.text != "返回" or not had_back))

            return self._choose_single(frame, option, confirm, advanced, "茶歇点选并确认后未推进")

        return self._click_to(frame, same_button, progressed, "幕后茶歇对话未推进", seconds=12, attempts=2)

    def _record_match_grade(self, frame):
        grade = frame.match_grade
        if not grade or grade == self.match_grade:
            return
        if self.match_grade is None:
            self.match_grade = grade
            log.info(f"游戏结算评分：{grade}")
        elif self.match_grade != "冲突":
            self.match_grade = "冲突"
            self._run_log.issue("结算", frame, "评分识别冲突")
            log.warning("游戏结算评分：冲突，留待核对")

    def _record_match_result(self, frame):
        if frame.page != Page.MATCH_RESULT:
            return
        win = frame.has(*ui.MATCH_WINS, area=ui.RESULT_TITLE) or (
            self.mode == "normal" and frame.promoted_rank is not None
        )
        loss = frame.has(*ui.MATCH_LOSSES, area=ui.RESULT_TITLE)
        if win and loss:
            self._run_log.issue("结算", frame, "同一画面同时识别到胜利和战败")
            return
        if not (loss or win) or self._abandon_pending and not win:
            return
        # 放弃只会失败。已经发生的明确胜利仍属于原局，即使点击回执待核对。
        result = bool(win)
        if self.result is not None and result != self.result:
            self._run_log.issue("结算", frame, "胜负识别冲突")
            log.warning("整局结算的胜负识别有冲突，沿用先前确认的结果")
            return
        if self.result is None:
            self.result = result
            self.screenshot = frame.image
            self._on_match_result(frame)

    @staticmethod
    def _node_ends_match(frame):
        return (frame.page == Page.NODE_RESULT and frame.node_result_heading == "挑战结束"
                and frame.result_buttons(ui.RESULT_BUTTON) == ("前往结算",))

    def _finish_previous_results(self, frame):
        """仅收尾启动时已结束的旧局，不接管仍能继续挑战的节点，也不记入新局战绩。"""
        if frame.page != Page.MATCH_RESULT and not self._node_ends_match(frame):
            return frame
        log.info(f"入口发现上局{frame.page.value}，先完成结算，不计入本次局数")
        for index in range(MAX_SETTLEMENT_PAGES):
            self._check_budget()
            try:
                frame = self._result_page(frame, ending_saved_match=True)
            except FATAL_GAME_ERRORS:
                raise
            except Exception as error:
                raise CurrencyWarsUnavailable(
                    f"上局结算第 {index + 1} 页未能推进，保留当前现场：{error}") from error
            if frame.page == Page.HOME:
                self._reset_match_state()
                log.info("上局结算已完成，已返回货币战争主页")
                return frame
            if frame.page != Page.MATCH_RESULT:
                raise CurrencyWarsUnavailable(f"上局结算后进入{frame.page.value}，未确认返回主页，保留当前现场")
        raise CurrencyWarsUnavailable(f"上局结算已推进 {MAX_SETTLEMENT_PAGES} 页仍未返回主页，保留当前现场")

    def _result_page(self, frame, *, ending_saved_match=False):
        page = frame.page
        button_area = (520, 735, 1900, 1055) if page == Page.MATCH_RESULT else ui.RESULT_BUTTON
        later = {Page.MATCH_RESULT, Page.HOME, Page.MODES} if ending_saved_match else PLAY_PAGES | {Page.HOME}
        actions = RESULT_ACTIONS if page == Page.MATCH_RESULT else (*RESULT_ACTIONS, "继续挑战")

        def result_button(f):
            if ending_saved_match and page == Page.NODE_RESULT:
                # 每次实际点击前重新核实，不允许「继续挑战」替代同一位置的「前往结算」。
                return f.find("前往结算", area=button_area) if self._node_ends_match(f) else None
            options = f.matching(actions, button_area)
            if len(options) == 1:
                return options[0]
            # 结算界面可能同时有下一页和返回。先读完结算流水与晋升页。
            forward = [option for option in options if option.text in RESULT_ACTIONS[:3]]
            if not forward and page == Page.MATCH_RESULT:
                return f.find("返回货币战争", area=button_area)
            return forward[0] if len(forward) == 1 else None

        def ready(f):
            if f.page != page:
                return False
            # 晋升赛在评价动画后会自动翻页，动画上的胜负仍是正式结果。
            if not ending_saved_match:
                self._record_match_result(f)
            return result_button(f) is not None

        if not ready(frame):
            def ready_or_advanced(f):
                if f.page == page:
                    return ready(f)
                if f.page not in later:
                    return False
                if f.page == Page.MATCH_RESULT:
                    if not ending_saved_match:
                        self._record_match_result(f)
                    return True
                return (ending_saved_match or page == Page.NODE_RESULT
                        or f.page == Page.HOME and self.result is not None)

            frame = self._wait(ready_or_advanced, 15)
            if frame is None:
                self._check_budget()
                if page == Page.MATCH_RESULT and not ending_saved_match and self.result is not None:
                    outcome = "胜利" if self.result else "战败"
                    raise CurrencyWarsUnavailable(f"货币战争已确认整局{outcome}，未识别结算操作，保留当前现场")
                raise CurrencyWarsReadTimeout("结算操作按钮未显示")
            if frame.page != page:
                return frame
        before = frame
        before_buttons = tuple(button for button in before.result_buttons(button_area) if button in actions)

        def next_result(f):
            if not ending_saved_match:
                self._record_match_result(f)
            if f.page not in later:
                return False
            if f.page != before.page:
                return True
            buttons = tuple(button for button in f.result_buttons(button_area) if button in actions)
            if buttons and buttons != before_buttons:
                return True
            return (f.page == Page.MATCH_RESULT and result_button(f) is not None
                    and f.result_heading and f.result_heading != before.result_heading)

        return self._click_to(frame, lambda f: ui.point(result_button(f)), next_result,
                              "结算页未确认转场", seconds=16, attempts=2, retry_after=5)

    def _recover_transit(self, before, error):
        # 当前操作可能已经生效。只观察明确的新阶段或结算操作，不跨回去补点。
        result_area = (520, 735, 1900, 1055)

        def advanced(f):
            if f.page == Page.HOME:
                return self.result is not None
            if f.page == Page.MATCH_RESULT:
                self._record_match_result(f)
                if before.page != Page.MATCH_RESULT:
                    return True
                buttons = f.result_buttons(result_area)
                return bool(f.result_heading and f.result_heading != before.result_heading
                            or buttons and buttons != before.result_buttons(result_area))
            if f.page == Page.BOARD:
                confirmed_board = f.stage is not None and not f.halo_preview()
                if not confirmed_board:
                    return False
                if before.page == Page.CHOICE and before.stage == f.stage:
                    # 奖励的本地回执未读清。查新棋盘，但不重新消费同一个箱或晶矿。
                    self.deferred_operations.update(((f.stage, "武装箱"), (f.stage, "晶矿")))
                return before.page != Page.BOARD or f.stage != before.stage
            return (f.page in PLAY_PAGES | {Page.CONFIRM_FIGHT} and f.page not in (Page.UNKNOWN, Page.CONFLICT)
                    and not self._same_recovery_layer(before.action_context, f.action_context))

        current = self._wait(advanced, 10)
        if current is not None:
            log.warning(f"操作回执延迟，已确认转到{current.page.value}：{error}")
            if before.page == Page.HALO:
                return self._settle_halo_confirmation(current)
        return current

    def _recover_dialog_receipt(self, before, error):
        """只读迟到回执。读图中断时重读一次，任何未核实的输入都不能重新派发。"""
        self._run_log.issue("弹窗回执", self.frame, error)
        current = None
        interrupted = not isinstance(error, CurrencyWarsReceiptTimeout)
        if not interrupted:
            try:
                current = self._recover_transit(before, error)
            except CurrencyWarsReadTimeout:
                interrupted = True
        if interrupted:
            time.sleep(0.35)
            current = self._observe()
        if (current is None or current.page in (Page.UNKNOWN, Page.CONFLICT)
                or current.page == Page.BOARD and (not current.stage or current.halo_preview())
                or self._same_recovery_layer(before.action_context, current.action_context)):
            latest = current or self.frame
            if (before.page == Page.CHOICE and before.choice in ui.INVESTMENT_CHOICES and latest is not None
                    and latest.action_context == before.action_context):
                raise CurrencyWarsPageBlocked(latest, f"「{before.choice}」未确认可选投资或提交回执，保留现场：{error}") from error
            raise CurrencyWarsUnavailable(f"{before.page.value}输入后未能核实转场，保留现场，不重复操作：{error}") from error
        self._unconfirmed_dialog = None
        log.warning(f"{before.choice or before.page.value}仅确认转场到{current.page.value}，奖励待核实")
        return current

    def _recover_play_step(self, before, error):
        self._run_log.issue("对局恢复", self.frame, error)
        log.warning(f"{self._run_log.prefix}恢复{before.page.value}，原因={error}，"
                    f"待核实={'、'.join(self._unsettled_actions()) or '无'}")
        if isinstance(error, CurrencyWarsReceiptTimeout):
            advanced = self._recover_transit(before, error)
            if advanced is not None:
                return advanced
        log.warning(f"{self.last_result_stage or ''} {before.page.value}操作暂未完成，重新读取现场：{error}")
        # 已确认的姓名缓存保留，下次读盘仍逐格比对肖像，换过的卡会重新读取。
        self.deployment_moves = ()
        time.sleep(0.35)
        return self._observe()

    @staticmethod
    def _same_recovery_layer(first, second):
        page, stage, title = first
        current, node, label = second
        unidentified = (Page.UNKNOWN, Page.CONFLICT)
        same_page = current == page or current in unidentified and page in unidentified
        same_stage = node == stage or node is None or stage is None
        same_choice = label == title or label is None or title is None
        return same_page and same_stage and same_choice

    def _escape_blocked_page(self, error, attempted):
        self._run_log.issue("页面恢复", error.frame, error)
        if self._held_layout is not None or self._move_dialog_slots:
            raise CurrencyWarsUnavailable(f"调位尚未核实，不尝试退出页面，已保留现场：{error}") from error
        before = error.frame
        unidentified = (Page.UNKNOWN, Page.CONFLICT)
        if self.autonomous_strategy is not None and (
                self._pending_move_check or self._unconfirmed_dialog is not None
                or self._consumable_reward is not None or self._pending_consumables):
            raise CurrencyWarsUnavailable(f"尚有输入待核实，不尝试退出页面，已保留现场：{error}") from error
        if (before is not None and self.autonomous_dialogs and self.halo_target_first and (
                before.page in {Page.HALO, Page.HALO_DETAIL, Page.HALO_REPLACE, Page.HALO_TIP, Page.HALO_INFO,
                                Page.HALO_MENTOR} or before.page == Page.BOARD and before.halo_preview())):
            raise CurrencyWarsUnavailable(f"主角光环待处理，已保留当前对局：{error}") from error

        def can_escape(f):
            return (self.result is None and f.page in ESC_RECOVERY_PAGES and not f.combat_buttons
                    and (f.page not in unidentified or self._battle_entry_stage is None
                         and self._last_match_page not in BATTLE_RESULT_PAGES))

        if before is None or not can_escape(before):
            raise error
        page, stage, title = before.action_context
        # 正式服已核对投资和补给都需先处理选项，ESC 不推进。
        if page == Page.CHOICE and title in ("投资环境", *ui.INVESTMENT_CHOICES, "补给阶段"):
            raise error
        # 道具已使用但选装未完成，保留弹窗，不能用 ESC 丢弃奖励。
        if self.autonomous_strategy is not None and page == Page.CHOICE and (
                title in ui.S2_REWARD_TOOLS
                or self._consumable_reward is not None and self._consumable_reward.matches(before)):
            raise error
        key = (Page.UNKNOWN if page in unidentified else page, stage or self.last_result_stage, title)
        if key in attempted:
            raise error
        attempted.add(key)
        # 未知画面已达到原识别时限。为这一次复核留出时间，任务总时限仍有效。
        self.unidentified_since = None

        def same_layer(f):
            return self._same_recovery_layer(before.action_context, f.action_context)

        def advanced(f):
            if same_layer(f):
                return False
            if f.page == Page.BOARD:
                return bool(f.stage and (field := f.field_slots()) and f.field_count_matches(field))
            if f.page == Page.MODES:
                return f.unfinished_match
            if f.page == Page.HOME:
                return self.result is not None
            return f.page in ACTIVE_PAGES | {Page.END_MATCH_CONFIRM}

        owns_exit_prompt = False

        def escape(f, *, mark_sent):
            nonlocal owns_exit_prompt
            # 不可读画面及尚未核对的棋盘可以尝试退出弹层，但不能据此放弃对局。
            can_end_match = f.page not in unidentified and (f.page != Page.BOARD or self._restartable_board(f))
            self._check_budget()
            log.warning(f"{page.value}多次恢复未推进，尝试一次 ESC：{error}")
            pressed = self._send_recovery_escape(f, mark_sent=mark_sent)
            owns_exit_prompt = pressed is True and can_end_match
            return pressed

        try:
            updated = self._action(before, lambda f: () if can_escape(f) else None, escape, advanced,
                                   "ESC 后未确认局内页面变化", seconds=4, attempts=1, track_control=False, same_view=same_layer)
        except (CurrencyWarsRecoverable, CurrencyWarsPageBlocked) as failure:
            log.warning(failure)
            raise error from failure
        if owns_exit_prompt and self._native_exit_prompt(updated):
            raise CurrencyWarsRestartRequested(updated, str(error), owns_exit_prompt=True)
        if updated.page == Page.BOARD and updated.stage == (before.stage or self.last_result_stage):
            # 返回同一节点后按实况部署。可能已领取的晶矿和已发送的商店操作留在本节点待核对。
            if page in (Page.CHOICE, Page.UNKNOWN, Page.CONFLICT):
                self.deferred_operations.update(((updated.stage, "晶矿"), (updated.stage, "武装箱")))
            if page in (Page.SHOP, Page.RAIL_SHOP, Page.UNKNOWN, Page.CONFLICT):
                self.deferred_operations.add((updated.stage, "商店"))
        log.info(f"已确认局内页面切换到{updated.page.value}，继续当前对局")
        return updated

    def _play_with_restarts(self, frame):
        dangerous_restarts = abnormal_restarts = 0
        # 自主策略接管局内页面或从模式菜单续局时，沿用已确认的单局状态。
        resume_current = self.autonomous_strategy is not None and not self._start_match_sent
        self.in_match = True
        try:
            while True:
                try:
                    return self._play(frame, resume_current=True) if resume_current else self._play(frame)
                except CurrencyWarsRestartRequested as error:
                    frame, reason = error.frame, str(error)
                    dangerous = isinstance(error, DangerousOpening)
                    opening = isinstance(error, CurrencyWarsOpeningBlocked)
                    conflict = error.board_key if isinstance(error, CurrencyWarsLayoutStalled) else None
                    owns_exit_prompt = error.owns_exit_prompt
                stage = frame.stage
                location = stage or frame.page.value
                self._check_budget()
                retry = dangerous or abnormal_restarts < MAX_MATCH_RESTARTS
                if dangerous:
                    log.info(f"[危险词条] {location} {reason}，准备第 {dangerous_restarts + 1} 次自动重开，次数不限")
                elif retry:
                    log.warning(f"[异常重开] {location} {reason}，尝试重开（{abnormal_restarts + 1}/{MAX_MATCH_RESTARTS}）")
                else:
                    log.warning(f"[异常重开] {location} {reason}，已达重开上限，尝试结束当前对局")

                def can_exit(f):
                    if dangerous:
                        return f.stage == "1-1" and self._restartable_board(f)
                    if conflict is not None:
                        return self._conflicted_board_key(f, conflict) == conflict
                    if opening:
                        return self._opening_front_empty(f)
                    return f.stage == stage and self._restartable_board(f)

                def board_state(f):
                    advance = f.board_advance
                    field = tuple((s.zone, s.point, s.occupied) for s in f.field_slots())
                    return f.stage, f.capacity, advance.text if advance else None, field

                blocked_state = (board_state(frame)
                                 if frame.page == Page.BOARD and not opening and conflict is None else None)

                def recovered(f):
                    if f.page != Page.BOARD:
                        return f.page in ACTIVE_PAGES
                    if conflict is not None:
                        # ESC 发出前棋盘已恢复、节点/控件已变或不再可信，交回原局，不弃局。
                        return self._conflicted_board_key(f, conflict) != conflict
                    if f.stage and f.halo_preview():
                        return True
                    if opening:
                        return self._opening_can_continue(f)
                    return self._restartable_board(f) and board_state(f) != blocked_state

                frame, ended = self._restart_match(
                    frame, can_exit=can_exit, recovered=recovered, start_new=retry, owns_exit_prompt=owns_exit_prompt,
                    require_same_origin=dangerous or conflict is not None,
                )
                if dangerous and not ended:
                    raise CurrencyWarsUnavailable(f"{location} {reason}，未确认安全退局，已停止重开并保留现场")
                if ended and not retry:
                    limit = "开局重开" if opening else "对局重开"
                    raise CurrencyWarsUnavailable(
                        f"{location} 已达{limit}上限（{MAX_MATCH_RESTARTS} 次），{reason}，已结束最后一局"
                    )
                resume_current = not ended
                if ended:
                    # 只有旧局已结算且新局已入场才计数。节点恢复后继续原局不计次。
                    if dangerous:
                        dangerous_restarts += 1
                    else:
                        abnormal_restarts += 1
                    counts = f"危险词条重开{dangerous_restarts}次，异常重开{abnormal_restarts}/{MAX_MATCH_RESTARTS}"
                    self._run_log.finish(f"内部重开，{reason}")
                    self._match_number = self._run_log.match + 1
                    self._run_log = RunLog(self.tracked_employees, pending=self._unsettled_actions, match=self._match_number)
                    self._run_log.entry = f"{counts}，策略={self.configured_strategy}，模式={self.mode}"
                    # 旧局已放弃并开了新局：_inmatch_guide_pending 在首局 1-1 已消耗。
                    # 先恢复配置阵容作为干净基线（否则新局读攻略失败会沿用上一局阵容），
                    # 再重新挂起本局读取。
                    if self.configured_strategy is not None:
                        self._set_strategy_for_mode(self.mode)
                    self._inmatch_guide_pending = self._inmatch_guide_enabled()
                    log.info(f"内部重开成功，{counts}，已恢复配置阵容并重新挂起推荐攻略读取")
        finally:
            self.in_match = False
            self.unidentified_since = None

    def _reset_match_state(self):
        self._reset_enemy_affixes()
        self._match_id += 1
        entry = catalog().get(self.configured_strategy)
        if entry is not None and "AUTONOMOUS_STRATEGY" in entry.attributes:
            self._set_strategy_for_mode(self.mode)
        if self.autonomous_strategy is not None:
            self.autonomous_strategy.reset_match()
        self._clear_match_evidence()

    def _clear_match_evidence(self):
        self.autonomous_steps.clear()
        self.autonomous_catalog_misses.clear()
        self.autonomous_exp_replanned.clear()
        self.autonomous_shop_unavailable.clear()
        self._reset_board_tracking()
        self.autonomous_equip_done.clear()
        self.autonomous_worn_gear.clear()
        self.autonomous_equip_inventory = None
        self._consumable_reward = None
        self.autonomous_equip_failed.clear()
        self._recipe_attempts.clear()
        self.autonomous_halo_refreshes.clear()
        self._last_autonomous_prep_prompt = None
        self.slot_cache.clear()
        self.moved_identities.clear()
        self.blocked_orbs.clear()
        self.equipment_checks.clear()
        self.pointer_parked_stage = None
        self.shop_catalog = None
        self.purchased_card = None
        self.unit_outputs.clear()
        self.stage_refreshes.clear()
        self.match_grade = None
        self.unit_roles.clear()
        self.deployment_stage = None
        self.deployment_moves = ()
        self.deployment_history.clear()
        self.held_deployment = None
        self.deployment_replan_stage = None
        self.preparation_progress = 0
        self.experience_probes.clear()
        self.experience_top_ups.clear()
        self.disassembly_attempted.clear()
        self.equipment_deferred_stage = None
        self.default_sale_skips.clear()
        self.overflow_moves.clear()
        self.reserve_sales.clear()
        self.battle_auto_attempts = 0
        self.battle_auto_retry_at = None
        self._reset_supply()
        self.deferred_operations.clear()
        self.halo_excluded.clear()
        self.halo_identity_retries.clear()
        self.halo_candidate = None
        self.tea_menu_fallback = None
        self.last_board = None
        self.last_result_stage = None
        self._last_match_page = None
        self._battle_entry_stage = None
        self._escaped_pages.clear()

    @staticmethod
    def _inmatch_guide_enabled():
        """局内推荐攻略开关：显式环境变量优先，否则读配置（默认关闭）。"""
        import os as _os
        env = _os.environ.get("M7A_INMATCH_GUIDE")
        if env is not None:
            return env != "0"
        return bool(cfg.get_value("currencywars_inmatch_guide", False))

    def _apply_inmatch_guide(self, frame):
        """只在详情、阵容和返回页均已确认后绑定。失败不会进入任何备战决策。"""
        from tasks.weekly.currency_wars_strategies._autonomous import AutonomousRunner, RecommendedEquipmentRunner
        from tasks.weekly.currency_wars_strategies._guide_strategy import GuideStrategy

        if not isinstance(self, AutonomousRunner):
            raise CurrencyWarsUnavailable("当前插件不支持局内推荐攻略的自主执行，已停止备战")
        try:
            from dynamic_guide import read_and_build_lineup
            guide_input = read_and_build_lineup(self, log)
            if not isinstance(guide_input, cw.GuideInput) or not guide_input.confirmed:
                raise CurrencyWarsUnavailable("局内推荐攻略成员、前后台或核心不完整，停止本局备战")
            current = self._observe()
            if current.page != Page.BOARD or current.stage != frame.stage:
                raise CurrencyWarsUnavailable("读取局内推荐攻略后未返回原节点备战页，已停止操作")
            policy = GuideStrategy(guide_input)
        except (CurrencyWarsTerminalError, *FATAL_GAME_ERRORS):
            raise
        except Exception as error:
            raise CurrencyWarsUnavailable(f"局内推荐攻略读取失败，已停止备战：{error}") from error

        # 沿用公共推荐页入口的能力，不能把匿名读盘或原策略专用的授权带进攻略。
        capabilities = {name: value for name, value in vars(RecommendedEquipmentRunner).items()
                        if not name.startswith("_") and not callable(value)}
        capabilities.update(free_refresh_only=False, independent_three_star=None, three_star_spare_only=frozenset(),
                            same_star_equipped_names=frozenset(), tracked_bonds=(),
                            review_names=False, verify_gear_icons=False, read_inventory_cells=False,
                            verify_opening_cards=registry.legacy_opening_check(policy.lineup))
        capabilities["frame_options"] = replace(capabilities["frame_options"],
                                                verify_opening_cards=capabilities["verify_opening_cards"])
        self._guide_capabilities = {name: getattr(self, name) for name in capabilities}
        for name, value in capabilities.items():
            setattr(self, name, value)
        self.autonomous_strategy = policy
        self.lineup = policy.lineup
        self.star_review = self.last_board = self.shop_catalog = self.purchased_card = None
        self.slot_cache.clear()
        self.equipment_checks.clear()
        self.equipment_focus = None
        log.info(f"局内推荐攻略第一条 {guide_input.title} 核心={policy.cores} "
                 f"前台={policy.lineup.front} 后台={policy.lineup.back}")
        return current

    def _play(self, frame, *, resume_current=False):
        if not resume_current:
            self._reset_match_state()
        stage = self.last_result_stage
        if stage:
            self._run_log.stage_changed(stage)
        same_stage = 0
        prepare_failures = 0
        preparation_fallbacks = 0
        page_failures = 0
        failed_context = None
        tried_conflict = None
        resumed_from_world = False
        while True:
            if tried_conflict is not None and frame.page != Page.BOARD:
                same_stage = prepare_failures = preparation_fallbacks = 0
                tried_conflict = None
            if frame.page in ACTIVE_PAGES:
                self._last_match_page = frame.page
            if frame.page in (Page.HOME, Page.WEEKLY):
                outcome = {True: "胜利", False: "失败", None: "未知"}[self.result]
                log.info(f"已离开货币战争对局，整局结果：{outcome}")
                return frame
            self._check_budget()
            progress = self.preparation_progress
            before = frame
            try:
                if (not resumed_from_world and self.verify_saved_mode and self.mode_confirmed
                        and self.result is None and self._at_world_entry(frame)):
                    resumed_from_world = True
                    log.warning("已返回朝露公馆入口，重新核实存档模式后继续")
                    menu = self._mode_menu(self._homepage(frame), resume_match=True)
                    frame = self._resume_saved_match(menu) if menu.page == Page.MODES else menu
                    continue
                if frame.page not in (Page.CHOICE, Page.UNKNOWN, Page.CONFLICT):
                    self._reset_supply()
                current_stage = frame.stage
                if current_stage and current_stage != stage:
                    tried_conflict = None
                    stage = current_stage
                    self.last_result_stage = stage
                    same_stage = 0
                    prepare_failures = 0
                    preparation_fallbacks = 0
                    if frame.page in BOARD_PAGES:
                        self.battle_auto_attempts = 0
                        self.battle_auto_retry_at = None
                    self._run_log.stage_changed(stage)
                    self._unsent_equipment.clear()
                    self._paused_wears.clear()
                    self._paused_recommendations.clear()
                    self._loadout_transfers.clear()
                    log.info(f"货币战争节点 {stage}")
                if frame.page in (Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT, Page.TIMED_SHOP):
                    # 游戏内倒计时、战斗和结算有各自的时限，仍受任务总预算约束。
                    same_stage = 0
                else:
                    same_stage += 1
                    if same_stage == 17:
                        log.warning(f"节点 {stage or '开局'} 转场较慢，优先推进现有阵容")
                # 匿名备战也沿用有界的停滞复核。仍调用自主决策，未决输入不得进入弃局流程。
                visual_retry = self._can_review_field(frame)
                if ((self.autonomous_strategy is None or visual_retry) and frame.page == Page.BOARD
                        and (same_stage > 16 or prepare_failures >= 2)):
                    conflict = self._conflicted_board_key(frame, tried_conflict)
                    if tried_conflict is not None:
                        if conflict == tried_conflict:
                            # 已用原方法尝试推进；另行观察整段时间，不把之前其它备战失败算作人数冲突。
                            until = time.monotonic() + STALLED_LAYOUT_SECONDS
                            while time.monotonic() < until:
                                time.sleep(ACTION_POLL)
                                frame = self._observe()
                                if self._conflicted_board_key(frame, tried_conflict) != conflict:
                                    break
                            else:
                                raise CurrencyWarsLayoutStalled(frame, conflict)
                        # 推进返回时就已恢复，或观察途中变了：都交回普通备战，不继承旧的降级次数。
                        same_stage = prepare_failures = preparation_fallbacks = 0
                        tried_conflict = None
                        continue
                    if conflict is not None:
                        # 保留正常的推进机会。例如角色数不符时，明确的「出战」仍可能由游戏判定成功。
                        tried_conflict = conflict
                    elif preparation_fallbacks >= MAX_PREPARATION_FALLBACKS:
                        if self._opening_front_empty(frame):
                            raise CurrencyWarsOpeningBlocked(frame, "多次复核后仍无法部署前台角色")
                        reason = "多次复核后仍无法完成备战并推进"
                        if self._restartable_board(frame):
                            raise CurrencyWarsRestartRequested(frame, reason)
                        raise CurrencyWarsPageBlocked(frame, f"节点 {stage or '开局'} {reason}，已保留当前现场")
                    preparation_fallbacks += 1
                    frame = self._advance_existing_team()
                else:
                    frame = self._play_step(frame)
                page_failures = 0
            except CurrencyWarsEquipmentReplan as error:
                log.info(error)
                frame = self.frame
            except CurrencyWarsRestartRequested:
                raise
            except Exception as error:
                dialog = self.autonomous_dialogs and before.page in AUTONOMOUS_RECEIPT_PAGES
                if isinstance(error, CurrencyWarsPageBlocked):
                    if not dialog:
                        frame = self._escape_blocked_page(error, self._escaped_pages)
                        same_stage = prepare_failures = preparation_fallbacks = page_failures = 0
                        continue
                elif isinstance(error, CurrencyWarsTerminalError):
                    raise
                if dialog and (self._unconfirmed_dialog is not None or isinstance(
                        error, (CurrencyWarsReceiptTimeout, CurrencyWarsReceiptInterrupted))):
                    frame = self._recover_dialog_receipt(before, error)
                    page_failures = 0
                    continue
                if before.page in BOARD_PAGES:
                    prepare_failures += 1
                    review_field = self._can_review_field(before) and isinstance(
                        error, (CurrencyWarsReadTimeout, CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout,
                                FileNotFoundError))
                    if self.autonomous_strategy is not None and not review_field:
                        if isinstance(error, (CurrencyWarsReadTimeout, CurrencyWarsActionUnready,
                                              CurrencyWarsMoveUnconfirmed)):
                            if prepare_failures > 2:
                                raise CurrencyWarsUnavailable(f"{stage} 备战连续重读仍失败：{error}") from error
                            self._run_log.issue("备战重读", self.frame, error, attempt=prepare_failures)
                            log.warning(f"{stage} 备战重读（{prepare_failures}/2）：{error}")
                            frame = self._reread_autonomous(before, stage, error)
                            continue
                        if isinstance(error, (CurrencyWarsReceiptTimeout, CurrencyWarsReceiptInterrupted)):
                            raise CurrencyWarsUnavailable(f"{stage} 备战输入结果未确认，停止重复操作：{error}") from error
                        if not isinstance(error, CurrencyWarsRecoverable):
                            raise CurrencyWarsUnavailable(f"{stage} 备战操作失败：{error}") from error
                try:
                    frame = self._recover_play_step(before, error)
                    if (before.page != Page.BOARD and (dialog or before.page in ESC_RECOVERY_PAGES)
                            and self._same_recovery_layer(before.action_context, frame.action_context)):
                        page, node, title = frame.action_context
                        _, previous_node, previous_title = before.action_context
                        context = page, node or previous_node or stage, title or previous_title
                        if failed_context is None or not self._same_recovery_layer(failed_context, context):
                            page_failures = 0
                        page_failures += 1
                        failed_context = context
                        if page_failures >= MAX_PAGE_FAILURES:
                            raise CurrencyWarsPageBlocked(frame, f"{frame.page.value}多次复核未推进：{error}") from error
                    else:
                        page_failures = 0
                except CurrencyWarsPageBlocked as blocked:
                    frame = self._escape_blocked_page(blocked, self._escaped_pages)
                    same_stage = prepare_failures = preparation_fallbacks = 0
                    page_failures = 0
            if self._box_assets and frame.page == Page.BOARD:
                # 本次开箱已交回棋盘。只记录流程进展，装备仍按首次背包增量核实。
                self._box_assets = None
                self.preparation_progress += 1
            if self.preparation_progress != progress:
                tried_conflict = None
                # 连续待安放时可留在同一页。只用已确认的经验到账、出队部署或腾位回执重置停滞计数。
                same_stage = 0
                prepare_failures = 0
                preparation_fallbacks = 0
            time.sleep(ACTION_POLL)

    def _can_review_field(self, frame):
        return (self.anonymous_slots and frame.page == Page.BOARD and not self._inmatch_guide_pending
                and not self.deployment_moves and not self.reserve_sales and not any(self._unsettled_actions()))

    def _unsettled_actions(self):
        """汇总现存回执，不根据日志推断是否成功。"""
        for key, name in (
                ("_pending_move_check", "调位落点"), ("held_deployment", "暂存角色回场"),
                ("_pending_equipment", "配装产物"), ("_pending_consumables", "道具消耗"),
                ("_unconfirmed_dialog", "弹窗输入"), ("_pending_supply", "补给回场"),
                ("_pending_reward_items", "奖励入包"), ("_pending_recruits", "招募到账"),
                ("_consumable_reward", "选装来源"), ("pending_halo_check", "光环穿戴")):
            if getattr(self, key, None):
                yield name

    def _autonomous_step(self, frame, stage=None):
        self._check_budget()
        stage = stage or frame.stage or "未知节点"
        if self.autonomous_steps[stage] >= MAX_AUTONOMOUS_STEPS:
            raise CurrencyWarsUnavailable(f"{stage} 自主策略达到 {MAX_AUTONOMOUS_STEPS} 步操作上限")
        self.autonomous_steps[stage] += 1
        return stage

    def _step_budget(self, stage):
        used = self.autonomous_steps[stage or "未知节点"]
        return dict(steps_used=used, steps_remaining=max(0, MAX_AUTONOMOUS_STEPS - used))

    def _autonomous_deferred(self, stage):
        ops = {operation for node, operation in self.deferred_operations if node == stage}
        ops.update(f"已拆装:{ui._employee_name(name)}" for node, name in self.disassembly_attempted if node == stage)
        if stage in self.experience_probes:
            ops.add("经验探买")
        return frozenset(ops)

    def _mark_move_dispatched(self):
        self._move_dispatched = True
        if self._dispatching_move is not None:
            self._pending_move_check = self._dispatching_move
            self._pending_move_check.face = self._move_face

    def _deploy_move(self, frame, board, move, *, action=None):
        """同一次拖动只核实一份回执。弹窗只结束等待，不代表移动已经完成。"""
        source, target = move
        if action and (action.allow_same_star_equipped or action.halo_withdrawal):
            if self.held_deployment or not self._authorized_handoff(board, action):
                raise CurrencyWarsActionUnready("调位首步与当前棋盘的换阵许可不符")
        if self.held_deployment and self.deployment_moves and self._held_successor:
            if source != self._held_successor or source not in board.slots:
                raise CurrencyWarsActionUnready("同星带装接替者已变化，停止沿用旧计划")
        remaining = action.remaining if action else self.deployment_moves[1:]
        hold = action.hold_step if action else target.zone == "bench" and bool(remaining)
        if hold and self.held_deployment is None:
            self._hold_move(board, move)
            if action and action.allow_same_star_equipped:
                self._held_successor = remaining[0][0]
        self._move_dispatched = False
        self._move_face = None
        if self._pending_move_check:
            raise CurrencyWarsMoveUnconfirmed("上一笔调位尚未核实，禁止再次拖动")
        overflow = frame.page == Page.BENCH_FULL
        self._dispatching_move = PendingMove(board, move, remaining, overflow=overflow)
        try:
            try:
                options = {"action": action} if action is not None else {}
                updated = self._move(frame, board, source, target, **options)
            finally:
                self._dispatching_move = None
        except CurrencyWarsRecoverable as error:
            if isinstance(error, CurrencyWarsDuplicateUnit) and self._move_dispatched:
                self._notify_deployment(board, move, rejected=True)
            if overflow and not self._pending_move_check:
                self._reject_move(self._deployment_layout(board), move, str(error))
                return self._recover_play_step(frame, error)
            return self._recover_move(frame, board, move, error, remaining)
        if overflow and updated.page in BOARD_PAGES and updated.stage == board.stage:
            self._pending_move_check = None
            return updated
        if updated.page != Page.BOARD or updated.stage != board.stage:
            return self._recover_move(updated, board, move, remaining=remaining)
        self._finish_move(board, remaining, move=move if self._move_dispatched else None)
        return updated

    def _notify_deployment(self, board, move, *, rejected=False):
        if record := getattr(self.autonomous_strategy, "record_deployment", None):
            withdrawn = self.held_deployment[0] if self.held_deployment else None
            record(board.stage, move, withdrawn, rejected=rejected)

    def _finish_move(self, board, remaining, *, move=None):
        self._pending_move_check = None
        self._unsent_move_interrupts.clear()
        self.deployment_history.add(self._deployment_layout(board))
        self.deployment_moves = remaining
        if not remaining:
            if move is not None:
                self._notify_deployment(board, move)
            self._release_move()
        self.autonomous_equip_done.discard(board.stage)

    def _protected_move_points(self, board):
        # 弹窗奖励可能重新排列候补。原坐标和同名副本都不能用来腾位。
        protected = self._move_dialog_slots or self.held_deployment or ()
        if not protected and not self.deployment_moves:
            return set()
        involved = (*protected, *(slot for pair in self.deployment_moves for slot in pair))
        names = {self._card_name(s.unit.name) for s in involved if s.unit}
        return {s.point for s in involved} | {
            s.point for s in board.slots if s.unit and self._card_name(s.unit.name) in names
        }

    @staticmethod
    def _overflow_board(board, protected):
        if not protected:
            return board
        return replace(board, slots=tuple(replace(s, blocked=True) if s.point in protected else s
                                          for s in board.slots))

    def _resolve_move_dialogs(self, frame, stage, affected):
        """在当前移动的调用栈内处理连续弹层，保留原计划，绝不递归进入备战或推进出战。"""
        if frame.page == Page.BOARD and frame.stage == stage:
            return frame
        if self._move_dialog_slots:
            raise CurrencyWarsUnavailable(f"{stage} 弹窗内出现嵌套调位，停止并保留现场")
        self._move_dialog_slots = affected
        try:
            failures = 0
            for _ in range(16):
                self._check_budget()
                page = frame.page
                if page in BATTLE_RESULT_PAGES or frame.stage not in (None, stage):
                    if self._pending_move_check:
                        raise CurrencyWarsUnavailable(f"{stage} 调位待核实期间节点发生变化，保留现场")
                    self.deployment_moves = ()
                    self._release_move()
                    log.info(f"{stage} [调位中断] 已转到{frame.stage or ''}{page.value}，取消旧节点计划")
                    return frame
                if page == Page.BOARD and frame.stage == stage:
                    frame = self._settle_board(frame)
                    if frame.page == Page.BOARD and frame.stage == stage:
                        return frame
                    continue
                if page in (Page.UNKNOWN, Page.CONFLICT, Page.BOARD):
                    frame = self._expect(lambda f: f.page not in (Page.UNKNOWN, Page.CONFLICT)
                                         and (f.page != Page.BOARD or f.stage is not None),
                                         7, "调位后无法确认页面或节点")
                    continue
                if page not in MOVE_INTERRUPTS or page in (Page.CONFIRM_FIGHT, Page.END_MATCH_CONFIRM, Page.DISCONNECTED):
                    raise CurrencyWarsUnavailable(f"{stage} 调位尚未核实，无法安全处理{page.value}，已保留现场")
                if page != Page.CHOICE:
                    self._reset_supply()
                log.info(f"{stage} [调位中断] 先处理{page.value}，返回棋盘后核对落点")
                try:
                    frame = self._play_step(frame)
                    failures = 0
                except (CurrencyWarsActionUnready, CurrencyWarsReadTimeout, CurrencyWarsPageBlocked) as error:
                    failures += 1
                    if failures >= MAX_PAGE_FAILURES or page not in AUTONOMOUS_RECEIPT_PAGES or self._unconfirmed_dialog:
                        raise
                    # 暂存角色未归位时不按 Esc，也不因一次未点击的识别波动丢失调位计划。
                    frame = self._recover_play_step(frame, error)
            raise CurrencyWarsUnavailable(f"{stage} 调位期间连续弹窗未结束，停止并保留现场")
        except CurrencyWarsError as error:
            if isinstance(error, CurrencyWarsTerminalError) and not isinstance(error, CurrencyWarsPageBlocked):
                raise
            raise CurrencyWarsUnavailable(f"{stage} 调位被{frame.page.value}打断，未能安全返回棋盘，保留现场：{error}") from error
        finally:
            self._move_dialog_slots = ()

    def _resolve_held_dialogs(self, frame):
        # 首步回执已到、下一步尚未开始时，也可能在读盘过程中遇到弹窗。
        pending = self.deployment_moves
        stage = self._held_layout[0]
        affected = (*self.held_deployment, *(s for pair in pending for s in pair))
        current = self._resolve_move_dialogs(frame, stage, affected)
        if current.page == Page.BOARD and current.stage == stage:
            self.deployment_moves = pending
        return current

    def _hold_move(self, board, move):
        self.held_deployment = move
        log.info(f"{board.stage} [暂存计划] {move[0].unit.name} {move[0].point} → {move[1].point}，"
                 f"星级{move[0].unit.stars}，装备{move[0].unit.equipment}，光环{move[0].unit.has_halo}")
        self._held_face = None
        self._held_layout = self._deployment_layout(board)
        self._return_sent = False

    def _release_move(self):
        self._held_successor = None
        self.held_deployment = self._held_layout = self._held_face = None
        self._blade_board = None
        self._return_sent = False

    def _failed_moves(self, board):
        layout = self._deployment_layout(board)
        return frozenset((a, b) for (key, a, b), count in self._deployment_retries.items()
                         if key == layout and count >= 2)

    def _reject_move(self, layout, move, reason):
        source, target = move
        key = layout, source.point, target.point
        self._deployment_retries[key] += 1
        self.deployment_history.discard(layout)
        log.warning(f"{layout[0]} {source.unit.name} {source.zone}{source.index + 1} → "
                    f"{target.zone}{target.index + 1}，{reason}，"
                    + ("按实盘重规划一次" if self._deployment_retries[key] == 1 else "当前棋盘不再重复此移动"))

    def _resume_deployment(self, frame, board):
        """接续已授权计划。未派发的新步骤发生矛盾时，清理相关格复读，再决定是否恢复。"""
        moves = self.deployment_moves
        if not moves:
            return self._recover_move(frame, board)
        for attempt in range(2):
            action = next_deployment_move(board, moves, self._failed_moves(board))
            if self.held_deployment and isinstance(action, cw.MoveUnitAction):
                original, temporary = self.held_deployment
                parked = next((s for s in board.slots if s.point == temporary.point), None)
                if not _same_moving_card(parked, original):
                    action = cw.BlockPrepAction(f"{board.stage} 暂放的{original.unit.name}在{temporary.point}未确认")
                elif self._held_successor and (
                        action.source != self._held_successor
                        or frame.card_equipment(action.source) != action.source.unit.equipment
                        or self._card_stars(frame, action.source) != action.source.unit.stars):
                    action = cw.BlockPrepAction(f"{board.stage} 同星带装接替者的身份、星级或穿戴件数未核实")
            if not isinstance(action, cw.BlockPrepAction):
                break
            if attempt:
                log.warning(f"{action.reason}，取消剩余步骤并核对暂存角色")
                if self.held_deployment:
                    return self._recover_move(frame, board)
                self.deployment_moves = ()
                self._reject_move(self._deployment_layout(board), moves[0], action.reason)
                return frame
            for cell in (*(self.held_deployment or ()), *(s for pair in moves for s in pair)):
                self.slot_cache.pop((cell.zone, cell.index), None)
                self.moved_identities.pop((cell.zone, cell.index), None)
            current = self._observe()
            if current.page != Page.BOARD or current.stage != board.stage:
                return current
            frame, actual = self._read_board(current)
            if not actual or frame.page != Page.BOARD or actual.stage != board.stage or frame.stage != board.stage:
                return frame
            board = actual
        if action is None:
            log.info(f"{board.stage} [连续调位] 已核实剩余 {len(moves)} 步全部落位，不重复拖动")
            self._finish_move(board, ())
            return frame
        skipped = len(moves) - len(action.remaining) - 1
        self.deployment_moves = moves[skipped:]
        log.info(f"{board.stage} [连续调位] 跳过已完成 {skipped} 步，{action.source.unit.name} "
                 f"{action.source.point} → {action.target.point}，后续 {len(action.remaining)} 步")
        return self._execute_autonomous_prep(frame, board, action)

    def _move_outcome(self, board, actual, move, slots, *, interrupted, frame, face):
        """只根据新棋盘判断落点。返回 None 表示证据不足，不能沿用旧计划或认定拖动失败。"""
        start, end = move
        src, dst = slots.get(start.point), slots.get(end.point)
        if not src or not dst:
            return None
        same = _same_moving_card
        held = self.held_deployment
        if start.evidence:
            if (held and held != move and held[1].point != start.point
                    and not same(slots.get(held[1].point), held[0])):
                return None
            interrupted = False  # 位置描述随移动改变，按已复核的肖像编号判定。
        if interrupted:
            if held and held != move and held[1].point != start.point and not same(slots.get(held[1].point), held[0]):
                return None
            if (held and held[0].point == end.point and held[0].unit.has_halo
                    and self._card_name(held[0].unit.name) == self._card_name(start.unit.name)
                    and dst.unit and not dst.unit.has_halo):
                return None
            if any(s.occupied and not s.unit for s in (src, dst)):
                return None
            # 其它同名副本换位或星级不清时，不能只凭名字认定角色已落位。
            def copies(b):
                return {s.point for s in b.slots if s.unit
                        and self._card_name(s.unit.name) == self._card_name(start.unit.name)
                        and (start.unit.move_stars is None or s.unit.move_stars in (None, start.unit.move_stars))}

            previous = copies(board) - {start.point}
            found = copies(actual)
            if found not in (previous | {start.point}, previous | {end.point}):
                # 奖励可能使角色升星，或者将它挪至第三格。只在能唯一定位时重新布阵。
                name = self._card_name(start.unit.name)
                if sum(1 for s in board.slots if s.unit and self._card_name(s.unit.name) == name) != 1:
                    return None
                candidates = [s for s in actual.slots if s.unit and self._card_name(s.unit.name) == name]
                return "重排" if len(candidates) == 1 and same(candidates[0], start, allow_upgrade=True) else None
            # 场上与候补肖像尺寸不同。跨区靠重新打开详情后的身份和星级核实。
            position = dst if end.point in found else src
            if (face is not None and (start.zone == "bench") == (position.zone == "bench")
                    and not frame.slot_portrait_matches(position.point, face)):
                return None

        expected = board.used + (start.zone == "bench") - (end.zone == "bench")
        if not src.occupied and same(dst, start) and (actual.used, actual.capacity) == (expected, board.capacity):
            return "已落位"
        if same(src, start) and not dst.occupied and not dst.blocked and (
                actual.used, actual.capacity) == (board.used, board.capacity):
            return "未移动"
        if (same(src, start) and not same(dst, start)) or (same(dst, start) and src.occupied and not same(src, start)):
            return "重排"
        return None

    @measured("调位恢复")
    def _recover_move(self, frame, board, move=None, error=None, remaining=(), *,
                      blade_returned=None, blade_parked=None):
        """仅恢复调位。已发出的输入先查两端，不能把回执超时当作未移动。"""
        stage = board.stage
        held = self.held_deployment
        layout = self._deployment_layout(board)
        original_layout = self._held_layout or layout
        reason = str(error or "后续调位条件变化")
        pending = self._pending_move_check
        sent = pending is not None or self._move_dispatched
        affected = (*(held or ()), *(move or ()), *(s for pair in remaining for s in pair))
        overflow = pending is not None and pending.overflow
        if not overflow:
            self.deployment_moves = ()

        def readable(f):
            return f.stage == stage and (f.page == Page.BOARD or overflow and f.page == Page.BENCH_FULL)

        def recover(failure):
            try:
                return self._recover_preparation(stage, "部署", failure, keep_slot_cache=True)
            except CurrencyWarsRecoverable as exc:
                if pending is not None:
                    pending.checks += 1
                    if pending.checks < 2:
                        raise CurrencyWarsMoveUnconfirmed(f"{stage} 调位后读盘中断，交主流程复核") from exc
                raise CurrencyWarsUnavailable(f"{stage} 调位后未能核实棋盘，保留现场：{exc}") from exc
            finally:
                self.deferred_operations.discard((stage, "部署"))

        if error is not None:
            frame = recover(error)
        interrupted = not readable(frame) or bool(pending and pending.interrupted)
        if not interrupted and not sent and not held and isinstance(error, CurrencyWarsActionUnready):
            self._reject_move(layout, move, reason)
            return frame

        face = pending.face if pending else self._move_face
        same = _same_moving_card

        def resolve(f):
            nonlocal interrupted
            if not readable(f):
                interrupted = True
                if pending:
                    pending.interrupted = True
                return self._resolve_move_dialogs(f, stage, affected)
            return f

        # 回退是一条新的输入，也要单独复核。回退前又弹窗且确认未派发时，最多再准备一次。
        returning = self._return_sent
        return_attempts = 0
        checks = pending.checks if pending else 0
        while checks < 2:
            checks += 1
            if pending is not None:
                pending.checks = checks
            try:
                frame = resolve(self._observe() if frame is None else frame)
            except CurrencyWarsRecoverable as failure:
                if pending is not None and checks < 2:
                    pending.interrupted = True
                    raise CurrencyWarsMoveUnconfirmed(f"{stage} 调位弹层中断，交主流程复核") from failure
                reason = str(failure)
                continue
            if not readable(frame):
                return frame
            for slot in affected:
                key = slot.zone, slot.index
                self.slot_cache.pop(key, None)
                self.moved_identities.pop(key, None)
                # 保留同名同星的已确认装备供图标复核，落位不符时由读盘作废。
            try:
                current, actual = self._read_board(frame)
            except CurrencyWarsRecoverable as failure:
                if pending is not None and checks < 2:
                    pending.interrupted = True
                    raise CurrencyWarsMoveUnconfirmed(f"{stage} 调位读盘中断，交主流程复核") from failure
                reason = str(failure)
                frame = None
                continue
            if not readable(current):
                frame = resolve(current)
                if not readable(frame):
                    return frame
                continue
            frame = None
            if actual is None:
                continue
            slots = {s.point: s for s in actual.slots}
            if move is not None and not returning:
                start, end = move
                src, dst = slots.get(start.point), slots.get(end.point)
                outcome = self._move_outcome(board, actual, move, slots, interrupted=interrupted,
                                             frame=current, face=face)
                if outcome is None:
                    self._run_log.issue("调位复核", current, f"{start.point} → {end.point}，已派发={sent}")
                if interrupted:
                    reason = "弹窗后调位结果不明确"
                    log.info(f"{stage} [调位复核] {start.unit.name}，{'已派发' if sent else '未派发'}，"
                             f"来源={src and src.unit}，目标={dst and dst.unit}，人口={actual.used}/{actual.capacity}，"
                             f"结果={outcome or '待核实'}")
                if start.evidence and outcome is None:
                    continue
                if pending is not None:
                    if outcome is None:
                        continue
                    self._pending_move_check = pending = None
                if sent and outcome == "未移动" and isinstance(error, CurrencyWarsReceiptTimeout):
                    self._notify_deployment(board, move, rejected=True)
                if overflow:
                    # 溢出卡可立即填回来源格。只核实这次腾位，不清除被打断的成组调位。
                    if outcome == "已落位" or (same(dst, start) and not same(src, start)
                                             and actual.used == board.used + 1 and actual.capacity == board.capacity):
                        self.preparation_progress += 1
                        self._run_log.count("调位")
                        self.autonomous_equip_done.discard(stage)
                    else:
                        self._reject_move(layout, move, reason)
                    return current
                if outcome == "已落位":
                    if (start.point, start.unit.name, start.unit.stars) in self.autonomous_worn_gear:
                        self._move_autonomous_worn(start, end, landed_unit=dst.unit)
                    self.preparation_progress += 1
                    self._finish_move(board, remaining, move=move if sent else None)
                    self._run_log.count("调位")
                    log.info(f"{stage} 已核实{start.unit.name}实际落位，不重复拖动")
                    return current
                if interrupted:
                    if outcome is None:
                        continue
                    if outcome == "重排":
                        self._release_move()
                        self.autonomous_equip_done.discard(stage)
                        log.info(f"{stage} 弹窗后卡位已变，取消旧调位计划，按实盘重新布阵")
                        return current
                    if sent:
                        self._reject_move(layout, move, "弹窗后仍在原位")
                    else:
                        key = layout, start.point, end.point
                        self._unsent_move_interrupts[key] += 1
                        if self._unsent_move_interrupts[key] >= MAX_PAGE_FAILURES:
                            raise CurrencyWarsUnavailable(f"{stage} {start.unit.name}连续被弹窗打断，保留现场")
                    if not held or held == move:
                        self._release_move()
                        return current
                    if (start.point, end.point) not in self._failed_moves(actual):
                        self.deployment_moves = ((src, dst), *remaining)
                        return current
                elif not held:
                    if not any(same(s, start) for s in actual.slots):
                        continue
                    self._reject_move(layout, move, reason)
                    return current
            original, temporary = held
            source, target = slots.get(temporary.point), slots.get(original.point)
            restore = False
            if blade_returned is not None:
                # 回场有迟到回执时按原场上肖像、装备及光环核实，不能再拖一次。
                if blade_returned(current):
                    return current
                if target and target.occupied:
                    reason = f"{original.unit.name}原位已占用，回场后的肖像、星级、装备、光环或人口未核实"
                    continue
                if not blade_parked(current, actual, source, target):
                    reason = f"{original.unit.name}暂存格、原位、星级、装备或人口未核实"
                    continue
                if self._return_sent:
                    reason = f"{original.unit.name}回场已派发，仍未确认返回原位"
                    continue
                restore = True
            elif same(target, original):
                if (same(source, original) or self._held_face is not None and interrupted
                        and not current.slot_portrait_matches(target.point, self._held_face)):
                    continue
                if returning and interrupted and (actual.used, actual.capacity) != original_layout[1:3]:
                    continue
                log.info(f"{stage} 已核实{original.unit.name}在原位，无需再次回退")
            elif (same(source, original) and target and not target.occupied and not target.blocked
                  and (source.zone != "bench" or actual.used < actual.capacity)):
                restore = True
            else:
                located = [s for s in actual.slots if same(s, original)
                           and (s.zone != "bench" or not original.unit.equipment and not original.unit.has_halo)]
                if len(located) != 1:
                    continue
                log.info(f"{stage} {original.unit.name}实际位于{located[0].zone}第{located[0].index + 1}格，重新布阵")
            if restore:
                if self._return_sent or return_attempts >= 2:
                    continue
                returning = True
                return_attempts += 1
                checks = 0
                self._move_dispatched = False
                try:
                    options = {}
                    if blade_returned is not None:
                        options = {"original_face": self._held_face}
                    elif self.autonomous_strategy:
                        options = {"action": cw.MoveUnitAction(source, target)}
                    frame = self._move(current, actual, source, target, restore=True, **options)
                    self._return_sent = self._move_dispatched or frame.page == Page.BOARD
                except CurrencyWarsRecoverable as failure:
                    reason = str(failure)
                    self._return_sent = self._move_dispatched or not isinstance(failure, CurrencyWarsActionUnready)
                    frame = recover(failure)
                continue
            self._reject_move(original_layout, held, reason)
            self._release_move()
            return current
        name = (held or move)[0].unit.name
        raise CurrencyWarsUnavailable(f"{stage} {name}调位后无法核实落点或回场，停止出战并保留现场：{reason}")

    def _confirm_autonomous_sale(self, key, receipt, frame):
        stage, point = key
        self._run_log.trade(f"出售{receipt.unit}", receipt.gold, frame.gold, operation=receipt.operation)
        if record := getattr(self.autonomous_strategy, "record_sale", None):
            target, items = receipt.inheritance
            record(receipt.unit, target, tuple(item for item in items if item != "翻飞之币"))
        self.reserve_sales.pop(key)
        if self.verify_gear_icons:
            self._sold_slots[key] = receipt.portrait
        self._forget_autonomous_worn(point)
        self.autonomous_equip_done.discard(stage)
        self._retry_autonomous_item_actions()

    def _autonomous_sale_blocks(self, frame, board, *, allow_equipped=False):
        if self.anonymous_slots:
            return frozenset(s.point for s in board.slots if s.occupied and (
                not self._anonymous_reserve(board, s) or (board.stage, s.point) in self.reserve_sales
                or (board.stage, s.point) in self.default_sale_skips))
        if allow_equipped:
            # 出售后若弹出商店或等待超时，用同节点的缺位与准确金币回执补确认。
            for key, receipt in tuple(self.reserve_sales.items()):
                stage, point = key
                if receipt.forced:
                    if stage == board.stage:
                        slot = next((s for s in board.slots if s.point == point), None)
                        self._finish_forced_sale(frame, key, slot)
                elif (receipt.inheritance is not None and stage == board.stage and frame.gold is not None
                        and frame.gold == receipt.expected_balance and (not frame.slot_occupied(point)
                        or cv2.absdiff(frame.slot_mark(point), receipt.portrait).mean() > 27)):
                    self._confirm_autonomous_sale(key, receipt, frame)
                    if (slot := next((s for s in board.slots if s.point == point), None)) is not None:
                        self.slot_cache.pop((slot.zone, slot.index), None)
        candidates = tuple(slot for slot in board.slots if slot.unit and (slot.zone == "bench" or allow_equipped))
        saleable = self._reserve_sale_candidates(frame, candidates)
        return frozenset(s.point for s in candidates if s not in saleable)

    def _emit_autonomous_trace(self, *, prep: cw.PrepSnapshot | None = None):
        consume = getattr(self.autonomous_strategy, "consume_decision_trace", None)
        trace = consume() if consume is not None else None
        repeated = prep is not None and prep == self._last_autonomous_prep_prompt
        self._last_autonomous_prep_prompt = prep
        if prep:
            blocks = {op: "本节点暂缓，下一节点重新评估" for op in prep.deferred_ops}
            for col in self.autonomous_shop_unavailable.get(prep.stage, ()):
                blocks[f"商店第{col+1}栏"] = "购买未确认，本批商品暂停"
            for key in prep.unavailable_equip_actions:
                if key[0] == "craft":
                    attempts = self._recipe_attempts.get((prep.stage, key[1]))
                    if attempts:
                        blocks[f"合成{key[1]}"] = attempts.reason()
                elif key[0] != "sync":
                    blocks[str(key)] = "穿戴或冶炼未确认，等待配装状态变化"
            blocks.update(self.autonomous_strategy.equipment_restrictions())
            self._run_log.restrictions_changed(prep.stage, blocks)
        if trace is None:
            return
        if not repeated:
            statuses = {i: (key, value) for i, key, value in trace.once}
            for i, line in enumerate(trace.info):
                if i in statuses:
                    key, value = statuses[i]
                    if not self._run_log.once((trace.stage, key), value):
                        continue
                log.info(line)
            for event in trace.milestones:
                self._run_log.milestones.setdefault(event, trace.stage)
        for line in trace.debug:
            log.debug(line)

    def _review_offer_stars(self, state: cw.PrepSnapshot | cw.ShopSnapshot):
        """仅本批有效商品可否定旧星级。不给策略暴露跨帧计数和持牌缓存。"""
        review = self.star_review
        if not review:
            return state
        if isinstance(state, cw.ShopSnapshot):
            offers = (o for o in state.offers if o.column not in state.unavailable_columns)
        else:
            cached = state.cached_shop
            same = cached is not None and cached.stage == state.stage and cached.refreshes == state.refreshes_used
            offers = cached.offers if same else ()
        board = state.board
        conflict = review.observe_offers(board, offers)
        if review.conflict:
            # 本次决策也不能继续按旧三星评估，原始读数留给后续整盘复核。
            board = replace(board, slots=tuple(
                replace(s, unit=replace(s.unit, stars=None, local_stars=None))
                if s.occupied and not s.blocked and s.unit and s.unit.stars == 3
                and employee_name(s.unit.name) == review.name else s for s in board.slots))
        if isinstance(state, cw.PrepSnapshot):
            state = replace(state, star_conflict=review.conflict)
        return replace(state, board=board, offer_contradicts_stars=conflict)

    def _observe_reward_node(self, frame, stage):
        if stage and frame.stage == stage and stage not in self._reward_nodes and frame.active_reward_node:
            if self.track_reward_nodes:
                self._notify_reward(stage)
            else:
                self._reward_nodes.add(stage)
        return stage in self._reward_nodes

    def _review_projector_charges(self, frame, stage):
        """先复核工具栏，最后一帧再完整读盘。余次仍由同一帧的整屏与局部读数共同确认。"""
        while self._projector_rechecks[stage] < 2:
            unknown = [(t.name, t.point) for t in frame.s2_consumables
                       if t.name in cw.PROJECTORS and t.charges is None]
            if not unknown:
                break
            self._projector_rechecks[stage] += 1
            names = "、".join(name for name, _ in unknown)
            self._run_log.issue("道具次数", frame, names, attempt=self._projector_rechecks[stage])
            log.info(f"{stage} {names}次数未确认，重新取帧复核（{self._projector_rechecks[stage]}/2）")
            previous, frame = frame, self._observe()
            if frame.page != Page.BOARD or frame.stage != stage:
                break
            if self.track_reward_nodes:
                self._observe_reward_node(frame, stage)
            if self.track_battle_health:
                self._observe_battle_progress(frame)
            positions = {(t.name, t.point) for t in frame.s2_consumables}
            if not frame.capacity or frame.capacity != previous.capacity or not positions.issuperset(unknown):
                break
        return frame

    def _run_autonomous_prepare(self, frame):
        if self.track_battle_health:
            self._observe_battle_progress(frame)
        stage = frame.stage
        if self._pending_equipment:
            frame = self._settle_equipment(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
        if not stage:
            raise CurrencyWarsReadTimeout("备战节点未知，等待读清后重新规划")
        if self.track_reward_nodes:
            self._observe_reward_node(frame, stage)
        if self.pointer_parked_stage != stage:
            self._park_pointer(stage)
        frame = self._settle_board(frame)
        if frame.page != Page.BOARD or frame.stage != stage:
            return frame
        self._check_opening_affixes(frame)
        if self._inmatch_guide_pending and stage == "1-1":
            frame = self._apply_inmatch_guide(frame)
            self._inmatch_guide_pending = False
            # 原策略可能只读匿名卡位。用攻略的读盘选项复核返回页及开局赠卡。
            frame = self._settle_board(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame

        if self._recommendation_stage == stage:
            # 重新进入备战时依靠角色及物品图像记录决定是否重访，不能以相同名称推断同一批材料。
            self.autonomous_equip_done.discard(stage)
        last_empty = None
        repeated_empty = False
        while frame.page == Page.BOARD and frame.stage == stage:
            self._check_budget()
            if self.autonomous_steps[stage] >= MAX_AUTONOMOUS_STEPS:
                if self.held_deployment is not None:
                    raise CurrencyWarsUnavailable(f"{stage} 达到备战上限，仍有暂存角色待核对")
                if self.deployment_moves or self._move_dialog_slots or any(self._unsettled_actions()):
                    raise CurrencyWarsUnavailable(f"{stage} 达到备战上限，未决操作尚未核实，停止推进")
                if frame.board_advance and frame.board_advance.text != "出战":
                    raise CurrencyWarsUnavailable(f"{stage} 达到备战上限，未获跳过或非战斗推进许可")
                log.warning(f"{stage} 自主备战达到 {MAX_AUTONOMOUS_STEPS} 步上限，核对当前阵容后推进")
                return self._advance_autonomous_board(frame)
            if self.track_reward_nodes:
                self._observe_reward_node(frame, stage)
            self._box_assets = None
            if self._pending_equipment and frame.page == Page.BOARD:
                frame = self._settle_equipment(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
            if self.deployment_stage != stage:
                if self.held_deployment and self.deployment_stage:
                    raise CurrencyWarsUnavailable(f"{stage} 暂存角色尚未核实，节点已改变，保留现场")
                self.deployment_stage, self.deployment_moves = stage, ()
                self._release_move()
            if (getattr(self.autonomous_strategy, "restore_halo_preview_first", False) is True
                    and not (self.held_deployment or self.deployment_moves or any(self._unsettled_actions()))
                    and frame.halo_preview()):
                frame, board = self._read_board(frame, front_only=True)
                if not board or frame.page != Page.BOARD or frame.stage != stage or not frame.halo_preview():
                    return frame
                state = cw.PrepSnapshot(board, mode=self.mode, halo_preview=True, **self._step_budget(stage))
                action = self.autonomous_strategy.decide_prep(state)
                if not isinstance(action, cw.EnterHaloAction):
                    raise CurrencyWarsUnavailable("预览棋盘未获恢复光环选择的许可")
                self._autonomous_step(frame, stage)
                return self._execute_autonomous_prep(frame, board, action)
            # 有待核实的操作时先处理其回场证据，避免为余次跳过首张棋盘。
            if not (self.deployment_moves or self._sold_slots or self.purchased_card or any(self._unsettled_actions())):
                frame = self._review_projector_charges(frame, stage)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
            frame, board = self._read_board(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
            if board is None:
                self._autonomous_step(frame, stage)
                raise CurrencyWarsReadTimeout("自主备战未确认棋盘卡位")
            if self.track_reward_nodes:
                self._observe_reward_node(frame, stage)
            if self.held_deployment or self.deployment_moves:
                self._autonomous_step(frame, stage)
                frame = self._resume_deployment(frame, board)
                continue
            minerals = self._preparation_orbs(frame, opening=stage == "1-1" and not board.used)
            collectable = self._collect_orbs_first(frame, board, points=minerals)
            if collectable and self.autonomous_strategy.prioritize_minerals(board):
                self._autonomous_step(frame, stage)
                action = cw.CollectRewardsAction("minerals")
                self._run_log.plan("备战", action)
                frame = self._execute_autonomous_prep(frame, board, action)
                continue
            # 读盘可能开过详情并换帧。新出现的缺读仍使用本节点剩余的复核次数。
            if self._projector_rechecks[stage] < 2 and any(
                    t.name in cw.PROJECTORS and t.charges is None for t in frame.s2_consumables):
                frame = self._review_projector_charges(frame, stage)
                continue
            deferred = self._autonomous_deferred(stage)
            if self._deployment_layout(board) in self.deployment_history and not self.deployment_moves:
                deferred |= {"部署"}
            advance = frame.board_advance
            rewards = self._reward_facts(frame, board, self._box_button(frame), minerals=tuple(minerals),
                                         collectable=collectable, protected=self._protected_move_points(board))
            layout = self._inventory_equipment(frame)
            inventory = tuple(name for _, name in layout if name)
            blocked_sales = self._autonomous_sale_blocks(frame, board, allow_equipped=True)
            worn_gear, unsynced = self._autonomous_loadouts(
                board, include_bench=True, include_confirmed=True, inventory=inventory,
            )
            self._observe_autonomous_inventory(stage, inventory, worn_gear, frame=frame, board=board)
            if frame.privilege_card_unlocated and (stage, "特权赋予卡定位") not in self.deferred_operations:
                self.deferred_operations.add((stage, "特权赋予卡定位"))
                self._run_log.issue("道具定位", frame, "特权赋予卡未确认坐标")
                log.warning(f"{stage} 已识别到特权赋予卡文字，但未核对到工具栏位置，需补充道具图标模板")
            unsynced = tuple(s for s in unsynced if s.zone != "bench")
            sync_attempted = all(self._autonomous_sync_key(stage, s) in self.autonomous_equip_failed for s in unsynced)
            state = cw.PrepSnapshot(
                board=board, mode=self.mode, experience_cost=frame.experience_cost,
                refreshes_used=self.stage_refreshes.get(stage, 0),
                advance_text=advance.text if advance else None, halo_preview=frame.halo_preview(),
                inventory_items=inventory, inventory_layout=tuple(layout),
                cached_shop=self.shop_catalog, deferred_ops=deferred,
                has_uncollected_rewards=rewards.can_open_box, disassembly_tool_ready=bool(frame.disassembly_tool()),
                rewards=rewards, **self._step_budget(stage),
                is_reward_node=stage in self._reward_nodes,
                rail_entry=ui.point(frame.rail_entry()) if self.enable_rail_shop and not self.held_deployment
                and (stage, "开拓商店查看") not in self.deferred_operations else None,
                equip_done=stage in self.autonomous_equip_done and sync_attempted, fast_mode=cfg.currencywars_fast_mode,
                failed_moves=self._failed_moves(board),
                blocked_sales=blocked_sales, returned_to_prep=stage in self._fight_returns,
                mode_confirmed=self.mode_confirmed, worn_gear=worn_gear, equip_sync_needed=bool(unsynced),
                unavailable_equip_actions=self._unavailable_equipment(stage, layout),
                consumables=frame.s2_consumables,
                **self._equipment_facts(frame),
                acquired_basic_counts=getattr(self.autonomous_strategy, "acquired_basic_counts", ()),
            )
            state = self._review_offer_stars(state)
            if self.track_battle_health:
                self._observe_battle_progress(frame)
                # 完整棋盘仍未读出生命时，不能把后续节点的生命变化计入上一场。
                if self._pending_health and self._pending_health.source_stage != stage:
                    self._pending_health = None
            if self._empty_equip_result is None:
                last_empty = None
            if repeated_empty and last_empty and last_empty[0] == state and not self._pending_equipment:
                # 只影响本轮决策。仍由策略选择后续操作，不把配装永久加入节点暂停名单。
                log.warning(f"{stage} 相同棋盘连续两轮无可执行配装，本轮暂缓配装，请策略继续备战")
                state = replace(state, deferred_ops=state.deferred_ops | {"配装"})
            action = self.autonomous_strategy.decide_prep(state)
            self._run_log.plan("备战", action)
            self._emit_autonomous_trace(prep=state if isinstance(action, cw.AdvanceBoardAction) else None)
            if isinstance(action, cw.MoveUnitAction):
                if self.autonomous_steps[stage] + action.required_steps > MAX_AUTONOMOUS_STEPS:
                    log.warning(f"{stage} 备战剩余步数不足以完成换阵，保留当前站位")
                    if board.front_count and "部署" not in deferred:
                        self.deferred_operations.add((stage, "部署"))
                        continue
                    raise CurrencyWarsUnavailable(f"{stage} 剩余步数不足且未获可完成的调位计划，停止推进")
            self._autonomous_step(frame, stage)
            step = self.autonomous_steps[stage]
            self._empty_equip_result = None
            frame = self._execute_autonomous_prep(frame, board, action)
            # 合成、穿戴和主动打开详情都会额外计步。只累计直接返回空操作的评估。
            empty = None
            if self._empty_equip_result is not None and step == self.autonomous_steps[stage]:
                empty = state, self._empty_equip_result
            repeated_empty = empty is not None and empty == last_empty
            last_empty = empty
        return frame

    def _execute_autonomous_prep(self, frame, board, action):
        if isinstance(action, cw.BlockPrepAction):
            if action.opening_blocked and self._opening_front_empty(frame):
                raise CurrencyWarsOpeningBlocked(frame, action.reason)
            if (action.opening_blocked and board.stage == "1-1" and board.used > board.capacity
                    and self._restartable_board(frame)):
                raise CurrencyWarsRestartRequested(frame, action.reason)
            raise CurrencyWarsUnavailable(action.reason)
        stage = board.stage
        operation = None
        try:
            if isinstance(action, cw.CollectRewardsAction):
                operation = "晶矿"
                if self.track_reward_nodes:
                    self._observe_reward_node(frame, stage)
                if action.target == "minerals":
                    return self._gather(frame) if self._collect_orbs_first(frame, board) else frame
                if action.target != "box":
                    raise CurrencyWarsUnavailable(f"{stage} 收奖目标未经确认")
                if (stage, "武装箱") not in self.deferred_operations and (box := self._box_button(frame)):
                    operation = "武装箱"
                    if not self._reward_facts(frame, board, box, protected=self._protected_move_points(board)).can_open_box:
                        raise CurrencyWarsActionUnready("武装箱原格受阻或尚未确认，取消开启")
                    return self._open_box(frame, box)
                return frame
            if isinstance(action, cw.MoveUnitAction):
                return self._deploy_move(frame, board, (action.source, action.target), action=action)
            if isinstance(action, cw.SellUnitAction):
                if action.slot not in board.slots or action.slot.point in self._protected_move_points(board):
                    raise CurrencyWarsUnavailable(f"{stage} 未确认可售原格，保留棋盘")
                if action.inherit_to and (not action.allow_equipped or action.slot not in board.slots):
                    raise CurrencyWarsUnavailable("出售移交未获带装许可或未确认原格")
                guard = {"board": board} if action.minimum_price is not None and not action.allow_equipped else {}
                if action.special_name_once is not None or action.exact_price is not None:
                    guard = {"sale_action": action, "board": board}
                if action.anonymous is not None:
                    guard.update(anonymous=action.anonymous, board=board)
                return self._sell_for_space(frame, action.slot, identified=action.identified,
                                            minimum_price=action.minimum_price, allow_equipped=action.allow_equipped,
                                            inherit_to=action.inherit_to, as_three_star_spare=action.as_three_star_spare,
                                            **guard)
            if isinstance(action, cw.DisassembleAction):
                operation = f"拆装:{action.slot.point}"
                return self._run_disassembly(frame, board, action)
            if isinstance(action, cw.UseConsumableAction):
                operation = action.item
                return self._use_autonomous_consumable(frame, board, action)
            if isinstance(action, cw.BuyExpAction):
                operation = "经验"
                return self._buy_exp(frame, board, frame.experience_cost, action=action)
            if isinstance(action, cw.OpenRailShopAction):
                operation = "开拓商店查看"
                return self._open_rail_shop(frame, board, action)
            if isinstance(action, cw.OpenShopAction):
                operation = "商店"
                return self._run_autonomous_shop(frame, board)
            if isinstance(action, cw.ScanRecommendationsAction):
                operation = "配装"
                return self._run_recommendations(frame, board, action)
            if isinstance(action, cw.RunEquipAction):
                if action.sync_slot is not None:
                    operation = f"穿戴核对:{action.sync_slot.point}"
                    return self._run_autonomous_inventory_equip(frame, board, sync_slot=action.sync_slot)
                operation = "配装"
                return self._run_autonomous_inventory_equip(frame, board, before_battle=action.before_battle)
            if isinstance(action, cw.EnterHaloAction):
                operation = "光环"
                return self._enter_autonomous_halo(frame, board)
            if isinstance(action, cw.AdvanceBoardAction):
                return self._advance_autonomous_board(frame)
            raise TypeError(f"未知自主备战动作 {action!r}")
        except CurrencyWarsRecoverable as error:
            if self._pending_equipment:
                raise CurrencyWarsUnavailable("装备操作已派发但未核实结果，停止重发") from error
            if operation is None:
                raise
            if operation == "光环":
                self.halo_candidate = None
                raise
            if isinstance(action, cw.UseConsumableAction) and action.item in cw.PROJECTORS:
                return self._recover_projector(stage, action.item, error, self.deferred_operations)
            # 商店与经验已有自己的扣款复核。超时后暂停本节点，不再发起同类交易。
            if (isinstance(error, (CurrencyWarsReceiptInterrupted, CurrencyWarsReceiptTimeout))
                    and operation not in ("晶矿", "商店", "经验")):
                raise CurrencyWarsUnavailable(f"{stage} {operation}已派发，结果未核实，停止重复输入") from error
            self._invalidate_operation(stage, operation, getattr(action, "sync_slot", None))
            if (operation == "经验" and isinstance(error, CurrencyWarsActionUnready)
                    and stage not in self.autonomous_exp_replanned):
                self.autonomous_exp_replanned.add(stage)
                # ActionUnready 表示本次尚未发出 F，可按重新读出的整块棋盘重算一次预算。
                return self._recover_preparation(stage, "经验重新核对", error, keep_slot_cache=True)
            self.deferred_operations.add((stage, operation))
            return self._recover_preparation(stage, operation, error)

    def _recover_projector(self, stage, item, error, paused):
        # 回到备战主循环重读棋盘、道具和目标。不能在恢复过程中复用原拖动坐标。
        key = stage, item
        sent = key in self._pending_consumables
        self._pending_consumables.discard(key)
        if not sent and isinstance(error, CurrencyWarsActionUnready) and key not in self._projector_replans:
            self._projector_replans.add(key)
            paused.discard(key)
            log.info(f"{stage} {item}未输入，恢复备战后重新规划（1/1）")
        else:
            paused.add(key)
            reason = "未输入，已用完重新规划次数" if isinstance(error, CurrencyWarsActionUnready) else "复制到账未确认"
            log.warning(f"{stage} {item}{reason}，本节点暂停使用")
        return self._recover_preparation(stage, item, error)

    def _use_autonomous_consumable(self, frame, board, action):
        stage, slot, item = board.stage, action.slot, action.item
        key = stage, item
        token = item == cw.FORTUNE_TOKEN
        directed = not token and item not in cw.PROJECTORS and action.source_point is not None
        loose = token
        if key in self._pending_consumables or key in self.deferred_operations or (directed or token) and (
                directed and not action.source_point or slot not in board.slots or slot.blocked or not slot.unit
                or slot.unit.stars not in (1, 2, 3) or self._consumable_reward is not None):
            raise CurrencyWarsUnavailable("道具原位、角色或上一次使用结果未确认")
        tools = tuple(tool for tool in frame.s2_consumables if tool.name == item)
        if action.expected_charges is not None and (
                item not in cw.PROJECTORS or len(tools) != 1 or tools[0].charges != action.expected_charges
                or tools[0].point != action.source_point or board.gold is None or slot not in board.field):
            raise CurrencyWarsActionUnready("投影仪原格、余次或目标变化，取消复制")
        if action.token_points and (not token or tuple(t.point for t in tools) != action.token_points
                                    or action.source_point != action.token_points[0] or slot not in board.field):
            raise CurrencyWarsActionUnready("令牌原格、数量或目标变化，取消使用")
        if directed or token and action.source_point is not None:
            tools = tuple(tool for tool in tools if tool.point == action.source_point)
        if not tools or not loose and not all(tool.charges for tool in tools) or (directed or token) and tools[0].charges == 0:
            raise CurrencyWarsActionUnready(f"{stage} 未核对{item}的位置和次数")
        tool = tools[0]
        charges = None if loose else sum(entry.charges for entry in tools)
        portrait = frame.slot_mark(slot.point)
        name = ui._employee_name(slot.unit.name)

        def same_board(f):
            return f.page == Page.BOARD and f.stage == stage and f.capacity == (board.used, board.capacity)

        def remaining(f):
            counts = [entry.charges for entry in f.s2_consumables if entry.name == item
                      and (not directed or entry.point == tool.point)]
            return sum(counts) if None not in counts else None

        def positions(f):
            if not same_board(f):
                self._input_block = "使用道具前节点或人口变化"
            elif action.expected_charges is not None and (
                    f.gold != board.gold or not any(not f.slot_occupied(s.point) for s in board.empty_bench)
                    or tuple(t for t in f.s2_consumables if t.name == item) != tools):
                self._input_block = "投影仪原格、余额或空位变化"
            elif action.token_points and (tuple(t.point for t in f.s2_consumables if t.name == item) != action.token_points
                                          or f.card_equipment(slot) != slot.unit.equipment
                                          or self._inventory_equipment(f) != self._inventory_equipment(frame)):
                self._input_block = "令牌原格、目标穿戴或库存变化"
            elif (not any(t.name == item and t.point == tool.point and t.charges != 0 for t in f.s2_consumables)
                  if loose else tool not in f.s2_consumables or remaining(f) != charges):
                self._input_block = f"{item}位置或剩余次数未核对，预期{tool.point} 共{charges}次"
            elif slot.point in f.locked_bench_slots | f.black_hole_slots or not f.slot_occupied(slot.point):
                self._input_block = f"{name}目标格{slot.point}锁定或为空"
            elif not f.slot_portrait_matches(slot.point, portrait) or self._card_stars(f, slot) != slot.unit.stars:
                self._input_block = f"{name}目标肖像或星级未核对"
            elif directed and item not in cw.PROJECTORS and f.card_equipment(slot) != slot.unit.equipment:
                self._input_block = "道具目标原穿戴数变化"
            else:
                return tool.point, slot.point
            return None

        message = f"{stage} 未确认对{name}使用{item}"
        drag_options = dict(attempts=1, seconds=8, track_control=False, require_same_points=True,
                            duration=0.7, end_pause=0.35)
        if item in cw.PROJECTORS:
            copies = tuple(s for s in board.slots if s.unit and not s.blocked
                           and ui._employee_name(s.unit.name) == name and s.unit.stars in (1, 2, 3))
            portraits = {s.point: frame.slot_mark(s.point) for s in copies}
            slots = (*copies, *board.empty_bench)
            owned = sum(3 ** (s.unit.stars - 1) for s in copies)
            previous = None
            sent = False

            def dispatched():
                nonlocal sent
                sent = True
                self._pending_consumables.add(key)

            def copied(f):
                nonlocal previous
                if not sent:
                    return False
                total = 0
                if (same_board(f) and remaining(f) == charges - 1
                        and (action.expected_charges is None or f.gold == board.gold and (
                            charges == 1 or any(t.name == item and t.point == tool.point and t.charges == charges - 1
                                                for t in f.s2_consumables)))):
                    for candidate in slots:
                        if not f.slot_occupied(candidate.point):
                            continue
                        mark = portraits.get(candidate.point, portrait)
                        if (f.slot_portrait_matches(candidate.point, mark)
                                or candidate.unit is None and f.deployed_copy(candidate, (slot,)) == slot):
                            stars = f.card_stars(candidate, separate_glow=True)
                            if stars in (1, 2, 3):
                                total += 3 ** (stars - 1)
                received = total == owned + 1
                stable = received and previous is not None and (action.expected_charges is None or previous is not f)
                previous = f if received else None
                return stable

            try:
                updated = self._drag_to(frame, positions, copied, message + "并复制到账",
                                        before_drag=dispatched, **drag_options)
            except CurrencyWarsActionUnready as error:
                if sent:
                    raise CurrencyWarsReceiptTimeout(f"{message}，拖动后回执中断") from error
                raise
            finally:
                if sent:
                    # 同名卡可能合星或被消耗。保留姓名，由读盘逐格核对肖像、占用和当前星级。
                    self._star_history.pop(self._card_name(name), None)
                    self.autonomous_equip_done.discard(stage)
                    for candidate in copies:
                        self._forget_autonomous_worn(candidate.point)
            self._run_log.count(f"使用{item}")
            log.info(f"{stage} [身份重新核对] 投影后复核{name}同名卡及变化卡位，肖像匹配时沿用姓名")
            self._change_copies(name, 1, board, source=item)
            self._pending_consumables.discard(key)
            self._equipment_progress(cw.EquipmentReceipt(stage, action))
            log.info(f"{stage} {item}用于{name}，剩余次数 {charges} → {charges - 1}，"
                     f"已确认新增一张角色卡，等价张数 {owned} → {owned + 1}")
            return updated

        worn = ()
        if directed or token:
            worn = self._reward_assets(frame)[1]
            if directed and slot.unit.equipment and len(dict(worn).get(slot.point, ())) != slot.unit.equipment:
                raise CurrencyWarsActionUnready("请先核对道具目标的原穿戴")
        source = _ConsumableReward(
            item, name, stage, charges, Counter(name for _, name in self._inventory_equipment(frame) if name),
            action if directed or token else None, worn,
        )

        def remember_source():
            self._consumable_reward = source
            if source.action:
                self._pending_consumables.add(key)

        def reward(f):
            return self._consumable_reward is source and source.matches(f)

        return self._drag_to(frame, positions, reward, message + "并打开装备选择",
                             before_drag=remember_source, **drag_options)

    def _read_blade_gear(self, frame, core):
        count = frame.card_equipment(core)
        slot = replace(core, unit=replace(core.unit, equipment=count))
        return self._inspect_slot_gear(frame, slot)

    def _blade_returned_item(self, before, after, worn, authorization):
        extra = after - before
        if not before <= after or extra.total() != 1:
            return None
        item = next(iter(extra))
        if not item or item not in worn:
            return None
        if authorization is None:
            return None
        allowed = authorization.allowed_restore_items
        if authorization.restore_returned and (allowed is None or item in allowed):
            return item

    def _restore_blade_gear(self, frame, board, core, remaining, item, before):
        slot = replace(core, unit=replace(core.unit, equipment=len(remaining)))
        board = replace(board, slots=tuple(slot if s.point == slot.point else s for s in board.slots))
        after = tuple(frame.visible_inventory_equipment())
        action = self.autonomous_strategy.decide_blade_restore(slot, item, tuple(remaining), before, after)
        if (not isinstance(action, cw.EquipInventoryItemAction) or action.slot != slot or action.item != item
                or action.expected_worn != tuple(remaining) or (action.source_cell, item) in before
                or (action.source_cell, item) not in after):
            raise CurrencyWarsUnavailable(f"{board.core}回场后未核实{item}的新增格位与补穿许可，停止出战")
        # 刚从详情确认了余下两件，按这张棋盘的图标核对拖动前的原状。
        self._remember_autonomous_worn(slot, tuple(remaining))
        if self.verify_gear_icons:
            self._gear_marks[slot.point] = frame.gear_icon_marks(slot, len(remaining))
        return self._equip_directed(frame, board, action, tuple(remaining))

    def _check_blade_empowerment(self, frame, board, *, authorization: cw.BladeAuthorization | None = None):
        if not authorization or self.held_deployment or not any(
                not s.blocked and s.unit and s.unit.name == "千冶·刃" for s in board.field):
            return None
        core = next((s for s in board.field if not s.blocked and s.unit and s.unit.name == board.core
                     and s.unit.equipment == 3 and s.unit.stars), None)
        if not core or frame.blade_empowered(core):
            return None
        holders = [s for s in board.field if s != core and not s.blocked and s.unit
                   and s.unit.equipment == 3 and frame.blade_empowered(s)]
        if len(holders) != 1:
            return None
        spare = next(iter(board.empty_bench), None)
        key = self._deployment_layout(board)
        if key in self._blade_checks or spare is None:
            return None
        holder = holders[0]
        frame, worn = self._read_blade_gear(frame, core)
        if frame.page != Page.BOARD or frame.stage != board.stage:
            return frame
        if not worn or len(worn) != 3 or not all(worn):
            return None
        def still_misplaced(f):
            return (f.page == Page.BOARD and f.stage == board.stage and not f.shop_open
                    and f.capacity == (board.used, board.capacity) and f.card_equipment(core) == 3
                    and not f.blade_empowered(core) and f.card_equipment(holder) == 3
                    and f.blade_empowered(holder)
                    and not any(f.blade_empowered(s) for s in board.field if s not in (core, holder)
                                and not s.blocked and s.unit and s.unit.equipment == 3))

        confirmed = self._wait(still_misplaced, 3)
        if confirmed is None:
            return None
        self._blade_checks.add(key)
        face = confirmed.slot_mark(core.point).copy()
        before = tuple(confirmed.visible_inventory_equipment())
        bag = Counter(n for _, n in before)

        def detached_item(f):
            # 暂存时第三件成装可能退回背包。只认背包净增一件且原本穿在核心身上的成装。
            after = Counter(n for _, n in f.visible_inventory_equipment())
            return self._blade_returned_item(bag, after, worn, authorization)

        def returned(f):
            return (f.page == Page.BOARD and f.stage == board.stage and f.capacity == (board.used, board.capacity)
                    and f.slot_occupied(core.point) and not f.slot_occupied(spare.point)
                    and f.slot_portrait_score(core.point, face) >= IDENTITY_PORTRAIT_SCORE
                    and self._card_stars(f, core) == core.unit.stars
                    and (f.card_equipment(core) == 3 or f.card_equipment(core) == 2 and detached_item(f) is not None)
                    and (not core.unit.has_halo or f.assigned_halo(core.point)))

        def parked_ok(f, actual, parked, origin):
            return (actual and actual.stage == board.stage and parked and not parked.blocked and parked.occupied
                    and parked.unit and parked.unit.name == core.unit.name and parked.unit.stars == core.unit.stars
                    and origin and not origin.occupied and not origin.blocked
                    and (actual.used, actual.capacity) == (board.used - 1, board.capacity)
                    and (parked.unit.equipment == 3 or parked.unit.equipment == 2 and detached_item(f)))

        self._hold_move(board, (core, spare))
        self._blade_board = board
        self._held_face = face
        try:
            current = self._move(confirmed, board, core, spare, refresh_blade=True)
            if current.page != Page.BOARD or current.stage != board.stage:
                current = self._resolve_move_dialogs(current, board.stage, (core, spare))
                if current.page != Page.BOARD or current.stage != board.stage:
                    return current
                if returned(current) and current.card_equipment(core) == 3:
                    self._release_move()
                    log.info(f"{board.stage} 千冶·刃强化被弹窗打断，{board.core}仍在原位，本节点不重复暂存")
                    return current
            current, reread = self._read_board(current)
            origin = next((s for s in reread.slots if s.point == core.point), None) if reread else None
            parked = next((s for s in reread.slots if s.point == spare.point), None) if reread else None
            if not parked_ok(current, reread, parked, origin):
                raise CurrencyWarsActionUnready(f"{board.core}暂存后的原位、星级或装备未确认")
            self._move_dispatched = False
            try:
                current = self._move(current, reread, parked, origin, restore=True, original_face=face)
            finally:
                self._return_sent = self._move_dispatched
            if current.page != Page.BOARD or current.stage != board.stage:
                current = self._resolve_move_dialogs(current, board.stage, (core, spare))
                if current.page != Page.BOARD or current.stage != board.stage:
                    return current
            else:
                self._return_sent = True
            if not returned(current):
                raise CurrencyWarsActionUnready(f"{board.core}回场后原位、肖像、星级、装备或光环未核实")
        except CurrencyWarsRecoverable as error:
            # 候补肖像尺寸较小。实际已经回原位时，只核对原前台肖像，绝不重发拖动。
            current = self._wait(returned, 4)
            if current is None:
                current = self._recover_move(frame, board, error=error,
                                           blade_returned=returned, blade_parked=parked_ok)
                if current.page != Page.BOARD or current.stage != board.stage:
                    return current
        if not returned(current):
            raise CurrencyWarsUnavailable(f"{board.core}回场后原位、星级、装备或光环未核实，停止出战")
        self._release_move()
        if current.card_equipment(core) == 2:
            item = detached_item(current)
            if not item or not returned(current):
                raise CurrencyWarsUnavailable(f"{board.core}回场后缺一件装备，背包和原卡未核实，停止出战")
            current, remaining = self._read_blade_gear(current, core)
            if (not remaining or Counter(remaining) + Counter((item,)) != Counter(worn)
                    or not returned(current) or detached_item(current) != item):
                raise CurrencyWarsUnavailable(f"{board.core}回场后的两件装备与退回背包的成装不匹配，停止出战")
            current = self._restore_blade_gear(current, board, core, remaining, item, before)
            if not returned(current) or current.card_equipment(core) != 3:
                raise CurrencyWarsUnavailable(f"{board.core}回场后未确认重新穿戴{item}，停止出战")
            self.autonomous_equip_inventory = Counter(n for _, n in self._inventory_equipment(current) if n)
            log.info(f"{board.stage} 千冶·刃强化：已将暂存时退回背包的{item}装回{board.core}")
        aligned = self._wait(lambda f: returned(f) and f.card_equipment(core) == 3 and f.blade_empowered(core), 4)
        log.info(f"{board.stage} 千冶·刃强化：{board.core}原位回场，" +
                 ("已核实三件装备和红色火焰外框" if aligned is not None else "红框暂未确认，保留阵容"))
        if aligned is None and authorization and not authorization.allow_unconfirmed:
            raise CurrencyWarsUnavailable(f"{board.stage} 未确认{board.core}获得千冶·刃强化，停止出战")
        return aligned or current

    def _advance_autonomous_board(self, frame):
        fight = frame.board_advance
        if fight is None or not (fight.text == "出战" or fight.text.startswith("跳过")
                                 or fight.text in cw.NON_COMBAT_ADVANCE):
            raise CurrencyWarsPageBlocked(frame, "自主备战未确认可用的推进按钮，已保留当前现场")
        if fight.text == "出战":
            if self.held_deployment:
                raise CurrencyWarsUnavailable(f"{frame.stage} 暂存角色尚未核实回场，停止出战")
            if not self._front_ready(frame, frame.stage):
                raise CurrencyWarsUnavailable("自主备战前台仍为空，已保留当前现场")
            if self._deployment_blocks_fight(frame):
                raise CurrencyWarsUnavailable("自主备战的部署人数不符合出战条件，已保留当前现场")
            self._report_loadout_transfers(frame.stage)
        try:
            return self._advance_board(frame, fight)
        except CurrencyWarsReceiptTimeout as error:
            # 匿名棋盘由主循环统一复核。其他入口也只读一次迟到的出战转场，不再点击。
            if fight.text == "出战" and self._battle_entry_stage == frame.stage and not self._can_review_field(frame):
                advanced = self._recover_transit(frame, error)
                if advanced is not None:
                    return advanced
            raise

    def _run_autonomous_shop(self, frame, board):
        stage = board.stage
        if not stage or frame.page != Page.BOARD or frame.stage != stage or self.held_deployment:
            raise CurrencyWarsUnavailable(f"{stage} 未核实商店入口所在棋盘")
        deferred = self._autonomous_deferred(stage)
        experience_price = frame.experience_cost
        if "经验" in deferred or board.exp is None and "经验探买" in deferred:
            experience_price = None
        self.shop_catalog = None
        frame = self._open_shop(frame)
        if frame.page != Page.SHOP or frame.stage not in (None, stage):
            return frame
        if self.track_reward_nodes:
            self._observe_reward_node(frame, stage)
        frame = self._settle_shop(frame)
        unavailable_columns = self.autonomous_shop_unavailable.setdefault(stage, set())
        while frame.page == Page.SHOP and frame.stage in (None, stage):
            if self.track_reward_nodes:
                self._observe_reward_node(frame, stage)
            if self.autonomous_steps[stage] >= MAX_AUTONOMOUS_STEPS - 1:
                self.deferred_operations.add((stage, "商店"))
                return self._close_shop(frame)
            refreshes = self.stage_refreshes.get(stage, 0)
            try:
                offers, empty, special, unknown = self._read_shop_batch(frame, stage, refreshes)
            except OSError as error:
                # 读取当前批次失败时，已核实的刷新不能撤销或重发。
                key = (stage, "货架重读")
                if key in self.deferred_operations:
                    raise CurrencyWarsUnavailable(f"{stage} 重读商店仍失败，停止交易：{error}") from error
                self.deferred_operations.add(key)
                log.warning(f"{stage} 读取货架失败，保留已确认的 {refreshes} 次刷新，关店重新读盘：{error}")
                return self._close_shop(frame)
            log.info(f"{stage} [货架] 刷新{refreshes}次，余额{frame.gold}，商品"
                     f"{[(o.column + 1, o.name, o.stars, o.cost) for o in offers]}，"
                     f"空栏{sorted(i+1 for i in empty)}，未知栏{sorted(i+1 for i in unknown)}，特殊栏{special}")
            state = cw.ShopSnapshot(replace(board, gold=frame.gold), frame.shop_refresh_price, offers,
                                    refreshes, experience_price, unavailable_columns=frozenset(unavailable_columns),
                                    unknown_columns=unknown,
                                    free_refresh_visible=self.free_refresh_only and frame.shop_refresh_price == 0 and frame.has(
                                        "免费刷新", area=ui.SHOP_REFRESH),
                                    empty_columns=empty, special_columns=special,
                                    allow_partial=bool(unknown) and self._allow_incomplete_catalog(stage, refreshes),
                                    inventory_items=tuple(self.autonomous_equip_inventory.elements())
                                    if self.autonomous_equip_inventory is not None else (),
                                    worn_gear=self._autonomous_loadouts(board, include_bench=True,
                                                                        include_confirmed=True)[0],
                                    failed_moves=self._failed_moves(board))
            state = self._review_offer_stars(state)
            action = self.autonomous_strategy.decide_shop(state)
            self._run_log.plan("商店", action)
            self._emit_autonomous_trace()
            self._autonomous_step(frame, stage)
            if isinstance(action, cw.BuyShopOfferAction):
                updated, _, confirmed = self._buy_shop_offer(
                    frame, board, action, offers, refreshes, unavailable_columns=unavailable_columns,
                )
                if confirmed is None:
                    frame = updated
                    continue
                if not confirmed:
                    self.deferred_operations.add((stage, "商店"))
                return updated
            if isinstance(action, cw.RefreshShopAction):
                frame, pressed = self._refresh_shop(frame, state.refresh_price, refreshes, stage)
                if frame.page == Page.SHOP and frame.stage in (None, stage):
                    if pressed:
                        # 回执已核对两帧稳定的新货架和余额，直接读取这一帧。
                        unavailable_columns.clear()
                    else:
                        frame = self._settle_shop(frame)
                continue
            if isinstance(action, cw.CloseShopAction):
                self._remember_catalog(frame, stage, offers, refreshes)
                return self._close_shop(frame)
            raise TypeError(f"未知自主商店动作 {action!r}")
        return frame

    def _clear_gear_failure(self, point):
        if failed := self._failed_gear_reads.pop(point, None):
            key, _ = failed
            self.autonomous_equip_failed.discard(key)
            self.deferred_operations.discard((key[1], f"穿戴核对:{point}"))

    def _mark_gear_failure(self, frame, slot):
        self._run_log.issue("装备识别", frame, f"{slot.unit.name}{slot.point} 穿戴未核实")
        key = self._autonomous_sync_key(frame.stage, slot)
        self.autonomous_equip_failed.add(key)
        if self.verify_gear_icons:
            marks = frame.gear_icon_marks(slot, slot.unit.equipment or 0)
            self._failed_gear_reads[slot.point] = key, marks

    def _refresh_gear_failure(self, frame, slot):
        failed = self._failed_gear_reads.get(slot.point)
        if not failed:
            return
        key, previous = failed
        marks = frame.gear_icon_marks(slot, slot.unit.equipment or 0)
        if key != self._autonomous_sync_key(frame.stage, slot) or (
                marks and (not previous or not frame.worn_icons_match(slot, marks, previous))):
            self._clear_gear_failure(slot.point)
            self.autonomous_equip_done.discard(frame.stage)

    def _forget_autonomous_worn(self, point):
        self._clear_gear_failure(point)
        if self.verify_gear_icons:
            self._gear_marks.pop(point, None)
            self._gear_corrections.pop(point, None)
        for key in tuple(self.autonomous_worn_gear):
            if key[0] == point:
                del self.autonomous_worn_gear[key]

    def _remember_autonomous_worn(self, slot, gear):
        if len(gear) != slot.unit.equipment or not all(gear):
            return
        self._forget_autonomous_worn(slot.point)
        self.autonomous_worn_gear[slot.point, slot.unit.name, slot.unit.stars] = tuple(gear)

    def _record_gear_marks(self, frame, observed, gear):
        # 详情件数决定穿戴记录。若卡面多报，还须保留原布局以检查两侧空位。
        point, count = observed.point, observed.unit.equipment
        self._gear_marks[point] = frame.gear_icon_marks(observed, len(gear))
        self._gear_corrections.pop(point, None)
        if count is not None and count != len(gear) and not self._pending_equipment:
            marks = frame.gear_icon_marks(observed, count) if count else ()
            if len(marks) == count:
                self._gear_corrections[point] = self._autonomous_sync_key(frame.stage, observed), marks

    def _gear_count_matches(self, frame, slot, gear):
        count = slot.unit.equipment
        if count == len(gear):
            self._gear_corrections.pop(slot.point, None)
            return True
        correction = self._gear_corrections.get(slot.point)
        if not correction or self._pending_equipment or correction[0] != self._autonomous_sync_key(frame.stage, slot):
            return False
        if count == 0:
            return True  # 实际穿戴的图标仍须通过 _worn_matches。
        marks = frame.gear_icon_marks(slot, count)
        return len(marks) == count and frame.worn_icons_match(slot, marks, correction[1])

    def _worn_matches(self, frame, slot, gear) -> bool:
        if not gear:
            return True
        marks = frame.gear_icon_marks(slot, len(gear))
        previous = self._gear_marks.get(slot.point, ())
        return (len(previous) == len(marks) == len(gear)
                and frame.worn_icons_match(slot, marks, previous))

    def _equipment_progress(self, receipt):
        log.info(f"{receipt.stage} {self._run_log.prefix}配装回执，扣除={receipt.consumed}，"
                 f"获得={receipt.gained}，新增武装箱={receipt.new_box}")
        self.preparation_progress += 1
        self.autonomous_equip_done.discard(receipt.stage)
        self._retry_autonomous_item_actions()
        if record := getattr(self.autonomous_strategy, "record_equipment_progress", None):
            record(receipt)

    def _equipment_facts(self, frame):
        # 暂缓冶炼时仍允许策略评估背包里其他已核实的装备。
        if not self.read_inventory_cells:
            tool = frame.disassembly_tool()
            return dict(wrench_point=tool, wrench_charges=frame.wrench_charges(tool) if tool else None)
        tool = frame.disassembly_tool()
        return dict(inventory_cells=frame.inventory_cells,
                    furnace=frame.smelting_furnace, wrench_point=tool,
                    reforge_charges=frame.reforge_charges if frame.smelting_furnace else None,
                    reforge_deferred=(frame.stage, "冶炼") in self.deferred_operations,
                    wrench_charges=frame.wrench_charges(tool) if tool else None)

    def _move_autonomous_worn(self, source, destination, *, landed_unit=None):
        gear = self.autonomous_worn_gear.get((source.point, source.unit.name, source.unit.stars))
        marks = self._gear_marks.get(source.point)
        self._forget_autonomous_worn(source.point)
        self._forget_autonomous_worn(destination.point)
        if gear is not None:
            # 只有已确认落位的同一角色才迁移记录。下一次读盘仍按新位置比对图标。
            landed = replace(destination, unit=landed_unit or source.unit)
            self._remember_autonomous_worn(landed, gear)
            if marks and len(gear) == landed.unit.equipment:
                self._gear_marks[landed.point] = marks

    def _autonomous_loadouts(self, board, *, include_bench=False, include_confirmed=False, inventory=()):
        worn, unsynced = [], []
        for slot in board.slots if include_bench else board.field:
            unit = slot.unit
            if not unit or slot.blocked or unit.name in cw.NON_CHARACTERS:
                continue
            gear = self.autonomous_worn_gear.get((slot.point, unit.name, unit.stars))
            targeted = self.autonomous_strategy.should_read_equipment(slot, inventory)
            if not targeted and not (include_confirmed and gear):
                continue
            if unit.equipment == 0:
                worn.append((slot.point, ()))
            elif gear is not None and len(gear) == unit.equipment:
                worn.append((slot.point, gear))
            elif targeted and (unit.equipment or 0) > 0:
                unsynced.append(slot)
        return tuple(worn), tuple(unsynced)

    def _unavailable_equipment(self, stage, layout):
        blocked = {("craft", name) for (node, name), attempts in self._recipe_attempts.items()
                   if node == stage and attempts.blocked()}
        blocked.update(key for (node, key), failures in self._unsent_equipment.items()
                       if node == stage and failures >= 2 and key[0] == "equip")
        blocked.update(key for node, key in self._paused_wears if node == stage)
        return frozenset(self.autonomous_equip_failed | blocked)

    def _review_wearer(self, frame, board, action, portrait):
        """未派发后的新证据。详情证明穿戴内容，回场后用连续棋盘帧建立图标比对依据。"""
        slot, worn = action.slot, action.expected_worn
        if not self._same_equipment_owner(frame, board, slot, portrait):
            return frame, self._input_block
        if worn:
            frame, actual = self._inspect_slot_gear(frame, slot)
            if actual is None or Counter(actual) != Counter(worn):
                return frame, f"原穿戴预期{worn}，详情实读{actual}"
        if not self._same_equipment_owner(frame, board, slot, portrait):
            return frame, self._input_block
        if frame.card_equipment(slot) != len(worn):
            return frame, f"原穿戴件数预期{len(worn)}，实读{frame.card_equipment(slot)}"
        marks = frame.gear_icon_marks(slot, len(worn)) if worn else ()
        latest = self._observe()
        if latest is frame:
            return latest, "未取得独立的第二帧棋盘"
        if not self._same_equipment_owner(latest, board, slot, portrait):
            return latest, self._input_block
        if latest.card_equipment(slot) != len(worn):
            return latest, "回场后穿戴件数变化"
        if worn:
            current = latest.gear_icon_marks(slot, len(worn))
            if (len(marks) != len(worn) or len(current) != len(worn)
                    or not latest.worn_icons_match(slot, current, marks)):
                return latest, f"回场后原穿戴{worn}图标未稳定"
            self._remember_autonomous_worn(slot, worn)
            self._record_gear_marks(latest, slot, worn)
        return latest, ""

    def _retry_unsent_wear(self, initial, board, action, error, started):
        """仅对明确未派发的定向穿戴重读。每次失败（含无法重新授权）占用一轮。"""
        stage, slot, key = board.stage, action.slot, action.key
        portrait = initial.slot_mark(slot.point)
        limit = min(action.unsent_reviews, 5)
        round_start = started
        reason = self._input_block or str(error)
        label = f"{stage} {slot.unit.name}{slot.point} 回穿{action.item}"
        last_source = action.source_cell
        frame = self.frame
        if initial is not frame:
            self._run_log.issue("回穿前对照", initial, f"{label}，原穿戴{action.expected_worn}")
        for attempt in range(limit + 1):
            self._run_log.issue("回穿未派发", frame, f"{label}，{reason}", attempt=attempt)
            now = time.monotonic()
            log.warning(f"{label} {'首次' if not attempt else f'重试{attempt}/{limit}'}未派发，{reason}，"
                        f"本轮{now - round_start:.1f}秒，累计{now - started:.1f}秒")
            round_start = now
            if (attempt == limit or frame is None or not self._equipment_board(frame, board)
                    or self.held_deployment or self.deployment_moves or any(self._unsettled_actions())):
                break
            if self.autonomous_steps[stage] >= MAX_AUTONOMOUS_STEPS - 1:
                reason = "剩余备战步数不足"
                break
            if not self._same_equipment_owner(frame, board, slot, portrait):
                # 仅允许在星级暂缺时继续取帧，不能把新角色当作原接收者。
                if not frame.slot_portrait_matches(slot.point, portrait) or self._card_stars(frame, slot) is not None:
                    reason = self._input_block
                    break
            self._autonomous_step(frame, stage)
            self._input_block = ""
            self._run_log.review = attempt + 1
            try:
                frame, reason = self._review_wearer(self._observe(), board, action, portrait)
                if reason:
                    continue
                state, _ = self._inventory_snapshot(frame, board, before_battle=False)
                if action.item not in state.inventory:
                    reason = "未在背包中核实目标装备"
                    if any(c.occupied and not c.item for c in state.inventory_cells):
                        continue
                    self._run_log.issue("回穿原格", frame, f"{label}，{reason}")
                    break
                request = self.autonomous_strategy.decide_inventory_equip(state)
                self._emit_autonomous_trace()
                if (not isinstance(request, cw.EquipInventoryItemAction) or request.key != key
                        or not request.same_owner_refit or request.emblem or request.acceptance is not None
                        or not request.unsent_reviews or Counter(request.expected_worn) != Counter(action.expected_worn)):
                    reason = "策略未再次授权原目标"
                    break
                self._run_log.plan("配装", request)
                last_source = request.source_cell
                updated = self._equip_directed(frame, board, request, dict(state.worn_gear).get(slot.point, ()))
            except (CurrencyWarsActionUnready, CurrencyWarsReadTimeout) as exc:
                if self._pending_equipment:
                    raise
                frame, reason = self.frame, self._input_block or str(exc)
                continue
            now = time.monotonic()
            log.info(f"{label} 重试{attempt + 1}/{limit}已派发，本轮{now - round_start:.1f}秒，累计{now - started:.1f}秒")
            return updated
        self._paused_wears.add((stage, key))
        self._record_transfer_wear(action, reason)
        self._invalidate_operation(stage, "配装")
        log.warning(f"{label}未完成，{reason}，最近来源格{last_source}，已重试{self._run_log.review}/{limit}，"
                    "实际拖动0次，本节点暂停该件，继续原备战流程")
        if frame is None:
            raise error
        return frame

    def _recover_unsent_equipment(self, board, action, error):
        """仅接收已确认没有发出穿戴或拆装拖动的失败。交回备战循环重读棋盘后再决策。"""
        frame, stage, slot = self.frame, board.stage, action.slot
        if (frame is None or not self._equipment_board(frame, board) or self.held_deployment
                or self.deployment_moves or any(self._unsettled_actions())):
            raise error
        wrench = isinstance(action, cw.DisassembleAction)
        key = ("拆装", slot.point, slot.unit.name, slot.unit.stars) if wrench else action.key
        self._unsent_equipment[stage, key] += 1
        if self._unsent_equipment[stage, key] == 1:
            outcome = "回场重读并由策略重新规划（1/1）"
        else:
            if wrench:
                self.deferred_operations.add((stage, f"拆装:{slot.point}"))
            outcome = "本节点仅暂停该动作，继续评估其他操作"
        self._invalidate_operation(stage, "配装")
        reason = self._input_block or str(error)
        self._run_log.issue("配装未派发", frame, f"{key} {reason}", attempt=self._unsent_equipment[stage, key])
        if not wrench:
            self._record_transfer_wear(action, reason)
        log.warning(f"{stage} {self._run_log.prefix}{key}未派发，{reason}，{outcome}")
        return frame

    def _run_disassembly(self, frame, board, action):
        try:
            return self._disassemble_authorized(frame, board, action)
        except (CurrencyWarsActionUnready, CurrencyWarsReadTimeout) as error:
            if self._pending_equipment or (board.stage, f"拆装:{action.slot.point}") in self.deferred_operations:
                raise
            return self._recover_unsent_equipment(board, action, error)

    def _record_transfer_wear(self, action, error=""):
        for transfer in reversed(self._loadout_transfers):
            if transfer.recipient == action.slot.unit.name:
                if error:
                    transfer.interruption = f"{action.item}，{error}"
                elif action.acceptance not in (cw.EquipAcceptance.CHIP, cw.EquipAcceptance.DICE):
                    transfer.equipped += (action.item,)
                break

    def _report_loadout_transfers(self, stage):
        board = self.last_board
        for transfer in self._loadout_transfers:
            targets = [s for s in board.slots if s.unit and s.unit.name == transfer.recipient] if (
                board and board.stage == stage) else []
            count = targets[0].unit.equipment if len(targets) == 1 else None
            log.info(f"{stage} [出战前换装] {transfer.source.unit.name}{transfer.source.point} → {transfer.recipient}，"
                     f"拆下{transfer.removed}，核实返包{transfer.returned}，后续穿戴{transfer.equipped}，"
                     f"最近读盘穿戴{count if count is not None else '未核实'}件，"
                     f"最近中断原因={transfer.interruption or '无'}")

    def _settle_equipment(self, frame):
        """跨页保留原始核验基准。只交付已确认的变化，未认出的产物不得再次提交。"""
        pending = self._pending_equipment
        board, action = pending.board, pending.action
        stage = board.stage
        if frame.page in PREP_OVERLAYS:
            return frame

        def settled(f):
            return f.page in PREP_OVERLAYS or pending.check(f)

        updated = frame if pending.receipt or settled(frame) else self._wait(settled, 6)
        if updated is not None and updated.page in PREP_OVERLAYS:
            return updated
        receipt = pending.receipt
        if not receipt:
            updated = self.frame or frame
            self._run_log.issue("配装回执", updated, f"{type(action).__name__} 已派发但未确认")
            if not self._equipment_board(updated, board) or isinstance(action, cw.DisassembleAction):
                raise CurrencyWarsUnavailable(f"{stage} 未核实装备回执或安全棋盘，停止重复派发")
            if isinstance(action, cw.ReforgeItemAction):
                self.deferred_operations.add((stage, "冶炼"))
                reason = "冶炼"
            else:
                reason = f"合成{action.result}"
                self._recipe_attempts[stage, action.result].pending_receipt = True
                self._run_log.finish_craft(pending.operation, action.result, None)
            self._pending_equipment = None
            self._run_log.unverified.add(f"{reason}产物")
            log.warning(f"{stage} {self._run_log.prefix}{reason}回场复核仍未确认，暂停本节点{reason}，只使用实际库存")
            return updated

        self._pending_equipment = None
        if isinstance(action, cw.DisassembleAction):
            self._run_log.resolve_input(pending.operation)
            self._forget_autonomous_worn(action.slot.point)
            if action.inherit_to:
                required = Counter(pending.transfer)
                if required - Counter(receipt.gained):
                    self._run_log.issue("返包复核", updated, f"{action.slot.point} 待确认{required - Counter(receipt.gained)}")
                    def returned(f):
                        return f.page in PREP_OVERLAYS or (
                            pending.check(f) and not required - Counter(pending.receipt.gained))

                    updated = self._wait(returned, 2) or self.frame or updated
                    if pending.receipt:
                        receipt = pending.receipt
                if required - Counter(receipt.gained):
                    self._run_log.issue("拆装返包", updated, f"{action.slot.point} 缺少{required - Counter(receipt.gained)}")
                    log.warning(f"{stage} 已拆下，返装未核齐，延后向{action.inherit_to}交接")
                elif warning := self.autonomous_strategy.record_disassembly(action.inherit_to, pending.transfer):
                    log.warning(warning)
            if action.inherit_to or action.same_owner_refit:
                returned = tuple((Counter(pending.transfer) & Counter(receipt.gained)).elements())
                self._loadout_transfers.append(_LoadoutTransfer(
                    action.slot, action.inherit_to or action.slot.unit.name, pending.transfer, returned,
                    interruption="返装未核齐" if len(returned) < len(pending.transfer) else ""))
        elif isinstance(action, cw.ReforgeItemAction):
            self._run_log.resolve_input(pending.operation)
            if record := getattr(self.autonomous_strategy, "record_reforge", None):
                record(action.item)
        else:
            self._recipe_attempts.pop((stage, action.result), None)
            self._run_log.finish_craft(pending.operation, action.result, receipt)
        self._equipment_progress(receipt)
        return updated

    def _disassemble_authorized(self, frame, board, action):
        stage = board.stage
        updated = self._drag_disassembly(frame, board, action)
        if self._pending_equipment or updated.page == Page.BOARD:
            self.deferred_operations.add((stage, f"拆装:{action.slot.point}"))
        return self._settle_equipment(updated) if self._pending_equipment else updated

    def _board_pair(self, frame, board, action):
        stage = board.stage
        craft = isinstance(action, cw.CraftEquipmentAction)
        if craft:
            attempts = self._recipe_attempts.setdefault((stage, action.result), _RecipeAttempts())
            if attempts.blocked():
                raise CurrencyWarsUnavailable(f"{stage} {action.result}已暂停，{attempts.reason()}")
        elif (stage, "冶炼") in self.deferred_operations:
            raise CurrencyWarsActionUnready(f"{stage} 冶炼已暂停")
        current = _CraftRound()
        try:
            updated = self._drag_pair(frame, board, action, current)
        except CurrencyWarsActionUnready as error:
            if self._pending_equipment:
                raise
            if not craft:
                raise
            log.warning(f"{stage} 合成未提交，重新读盘规划。{error}")
            updated = self.frame or frame
        finally:
            if craft:
                if current.confirmed:
                    attempts.pending_receipt = True
                elif current.drags:
                    attempts.rounds += 1
                else:
                    attempts.unsent += 1
                if not current.confirmed:
                    log.info(f"{stage} [合成未提交] {action.result}，本轮拖动{current.drags}次，{attempts.reason()}")
        return self._settle_equipment(updated) if self._pending_equipment else updated

    def _equip_directed(self, frame, board, action, worn):
        slot, item, stage = action.slot, action.item, board.stage
        updated, result, evidence = self._wear_from_cell(frame, board, action, worn)
        if action.emblem:
            self.autonomous_strategy.record_emblem_receipt(cw.EmblemReceipt(result, slot, item, stage, (str(evidence),)))
        if result == cw.EmblemResult.UNKNOWN:
            self._run_log.issue("穿戴回执", updated, f"{slot.point} {item} 已派发，{evidence}")
            self._run_log.unverified.add(f"{slot.unit.name}穿戴{item}")
            cause = evidence if isinstance(evidence, BaseException) else None
            raise CurrencyWarsUnavailable(f"{stage} 穿戴已派发，结果未知，停止重复拖动。{evidence}") from cause
        if result != cw.EmblemResult.APPLIED:
            if result == cw.EmblemResult.UNCHANGED:
                self._run_log.issue("穿戴未生效", updated, f"{slot.point} {item}，{evidence}")
            self.autonomous_equip_failed.add(action.key)
            self._record_transfer_wear(action, str(evidence))
            log.warning(f"{stage} {slot.unit.name}穿戴{item}未生效。{evidence}")
            return updated

        self._forget_autonomous_worn(slot.point)
        if (action.acceptance not in (cw.EquipAcceptance.DICE, cw.EquipAcceptance.CHIP)
                and len(worn) == slot.unit.equipment):
            equipped = replace(slot, unit=replace(slot.unit, equipment=len(worn) + 1))
            self._remember_autonomous_worn(equipped, (*worn, item))
            if self.verify_gear_icons:
                self._gear_marks[slot.point] = updated.gear_icon_marks(equipped, len(worn) + 1)
        self.autonomous_strategy.record_equipped(slot.unit.name, item)
        self._record_transfer_wear(action)
        self._equipment_progress(cw.EquipmentReceipt(stage, action, (item,)))
        return updated

    def _retry_autonomous_item_actions(self):
        # 背包变动可让合成或穿戴重试。同一角色的详情识别则按卡位、星级和件数单独限次。
        self.autonomous_equip_failed.intersection_update(
            {key for key in self.autonomous_equip_failed if key[0] == "sync"},
        )

    def _notify_dialog(self, receipt):
        if record := getattr(self.autonomous_strategy, "record_dialog", None):
            record(receipt)
        return receipt

    def _dialog_result(self, state, selected, confirmed, *, departed=True, recruited=(), released=False):
        self._dialog_sequence += 1
        receipt = cw.DialogReceipt(self._dialog_sequence, state.stage, state.page, state.title, tuple(selected),
                                   confirmed, departed, recruited=recruited, released=released)
        return self._notify_dialog(receipt)

    def _expect_recruit(self, state, receipt):
        if any(event.event_id == receipt.event_id for event, _ in self._recruit_events):
            return
        self._record_recruits(state.title, receipt.selected)
        if state.board is not None and receipt.selected:
            self._recruit_events.append((receipt, state.board))

    def _settle_recruits(self, board, *, frame=None):
        # 只比较本批首次完整读盘，按同名卡的等价张数结算。缺星级或接管无基线均不推算。
        pending, self._recruit_events = self._recruit_events, []
        credited = Counter()
        for receipt, before in pending:
            if receipt.page == Page.GARDEN:
                # 花园伙伴不占角色格。只在首次回场补查同节点结果文字，不据选项或转场推断。
                if frame is not None and receipt.stage == board.stage == frame.stage:
                    name = receipt.selected[0]
                    recruited, released = frame.garden_result(name)
                    if recruited or released:
                        self._notify_dialog(replace(receipt, recruited=(name,) if recruited else (), released=released))
                continue
            name = self._card_name(receipt.selected[0])

            def copies(team):
                if any(s.occupied and not s.blocked and not s.unit for s in team.slots):
                    return None
                return self._copy_count(tuple(s.unit.stars for s in team.slots
                                              if s.occupied and not s.blocked and s.unit
                                              and self._card_name(s.unit.name) == name))

            old, actual = copies(before), copies(board)
            if (name and receipt.stage == board.stage and old is not None and actual is not None
                    and actual - old > credited[name]):
                credited[name] += 1
                self._notify_dialog(replace(receipt, recruited=(name,)))

    def _expect_reward_items(self, state, items, *, receipt=None):
        """连续奖励共用领取前的库存，回到棋盘后只认一次实际增量。"""
        expected = Counter(cw.base_equipment_name(item) for item in items if item)
        if not expected or receipt and any(event.event_id == receipt.event_id for event, _ in self._reward_events):
            return
        if not self._pending_reward_items:
            if (self.autonomous_equip_inventory is None and not state.inventory_items
                    and self._supply_assets is None and state.box_source is None):
                log.info(f"{state.stage} [奖励待核实] 缺少领取前的背包记录，预选仅供连续奖励估算")
            else:
                self._reward_inventory_before = Counter(map(cw.base_equipment_name, state.inventory_items))
        self._pending_reward_items.update(expected)
        if receipt:
            self._reward_events.append((receipt, expected))
        log.info(f"{state.stage} [奖励待核实] {state.title} {'、'.join(expected.elements())}")

    def _settle_reward_items(self, stage, inventory):
        events, self._reward_events = self._reward_events, []
        if self._reward_inventory_before is None:
            self._pending_reward_items.clear()
            return
        added = Counter(map(cw.base_equipment_name, inventory)) - self._reward_inventory_before
        received = self._pending_reward_items & added
        missing = self._pending_reward_items - received
        # 结算限定在本批奖励之后的首次背包观察，不把后续购买或合成算到本次选择。
        self._pending_reward_items.clear()
        self._reward_inventory_before = None
        if received:
            self.autonomous_strategy.record_equipment_reward(tuple(received.elements()))
            unassigned = received.copy()
            for receipt, expected in events:
                actual = unassigned & expected
                if actual:
                    self._notify_dialog(replace(receipt, received=tuple(actual.elements())))
                    unassigned -= actual
            log.info(f"{stage} [奖励到账] {'、'.join(received.elements())}")
        if missing:
            self._run_log.issue("奖励入包", self.frame, f"{stage} 未确认净增{missing}")
            self._run_log.unverified.add(f"奖励入包{'、'.join(missing.elements())}")
            log.warning(f"{stage} [奖励待核实] 未观察到{'、'.join(missing.elements())}净增，不计为已获得")

    def _observe_autonomous_inventory(self, stage, inventory, worn_gear, *, frame=None, board=None):
        self._settle_reward_items(stage, inventory)
        previous_frame = self._inventory_frame
        if self.read_inventory_cells and frame is not None:
            self._inventory_frame = frame
            if (previous_frame and previous_frame.stage == stage and stage in self.autonomous_equip_done
                    and any(c.comparable and not frame.same_inventory_item(c.point, previous_frame)
                            for c in frame.inventory_cells if c.occupied)):
                self.autonomous_equip_done.discard(stage)
                self._empty_equip_result = None
        previous_loadout = self._observed_loadout
        # 暂缺星级或件数时只保留上次比较基准，实际通知仍只含本次能核实的装备。
        comparable = dict(worn_gear)
        if board and previous_loadout and previous_loadout[0] == stage:
            for slot in board.slots:
                if (slot.unit and not slot.blocked and slot.point not in comparable
                        and (slot.unit.stars is None or slot.unit.equipment is None)
                        and slot.point in previous_loadout[3]):
                    comparable[slot.point] = previous_loadout[3][slot.point]
        loadout = (stage, tuple(inventory), tuple(sorted(worn_gear)), comparable)
        if previous_loadout and previous_loadout[0] == stage and previous_loadout[3] != comparable:
            self.autonomous_equip_done.discard(stage)
            self._retry_autonomous_item_actions()
            log.info(f"{stage} 棋盘穿戴记录变化，重新评估配装")
        if frame is None or not self.read_inventory_cells or previous_frame is not frame or previous_loadout != loadout:
            self._observed_loadout = loadout
            if observe := getattr(self.autonomous_strategy, "observe_inventory", None):
                observe(inventory, worn_gear)
        stock = Counter(inventory)
        previous = self.autonomous_equip_inventory
        if previous != stock:
            self.autonomous_equip_done.discard(stage)
            self._retry_autonomous_item_actions()
            added = stock if previous is None else stock - previous
            if added:
                log.info(f"{stage} 检测到新装备：{'、'.join(added.elements())}，重新评估背包配装")
        self.autonomous_equip_inventory = stock

    @staticmethod
    def _autonomous_sync_key(stage, slot):
        unit = slot.unit
        return "sync", stage, str(slot.point), unit.name, str(unit.stars), str(unit.equipment)

    @staticmethod
    def _autonomous_detail_gear(frame, stage, name):
        if (frame.page != Page.DETAIL or frame.stage not in (None, stage)
                or ui._employee_name(frame.employee_name(local=True)) != ui._employee_name(name)):
            return None
        gear = frame.equipped_names()
        if name == "赛飞儿" and gear.count(None) == 1 and "翻飞之币" not in gear:
            # 赛飞儿有一格固定装备。扳手回执仍会单独核对可拆装备回包。
            gear = tuple(item or "翻飞之币" for item in gear)
        return gear if all(gear) else None

    def _read_autonomous_detail_gear(self, detail, slot, stage):
        name = slot.unit.name
        previous = self._autonomous_detail_gear(detail, stage, name)
        if previous is not None and len(previous) == slot.unit.equipment:
            return detail, previous

        confirmed = None
        remaining = 5
        self._run_log.issue("穿戴详情重读", detail, f"{name}{slot.point} 预期{slot.unit.equipment}件，实读{previous}")

        def ready(f):
            nonlocal previous, confirmed, remaining
            remaining -= 1
            if f.page != Page.DETAIL:
                return True
            observed = self._autonomous_detail_gear(f, stage, name)
            # 卡面金框计数可能误读。连续两帧同一角色的完整详情可纠正它。
            if observed is not None and (len(observed) == slot.unit.equipment or observed == previous):
                confirmed = observed
                return True
            previous = observed
            return remaining == 0

        settled = self._wait(ready, AUTONOMOUS_DETAIL_SECONDS)
        if confirmed is not None and len(confirmed) != slot.unit.equipment:
            log.info(f"{stage} {name} 卡面显示 {slot.unit.equipment} 件，详情复核确认 {len(confirmed)} 件装备")
        return settled or detail, confirmed

    def _inspect_slot_gear(self, frame, slot):
        detail = self._open_equipment(frame, slot, keep_full_detail=True)
        if detail.page != Page.DETAIL:
            return detail, None
        detail, gear = self._read_autonomous_detail_gear(detail, slot, frame.stage)
        if gear is None or self._run_log.review:
            self._run_log.issue("穿戴详情", detail, f"{slot.unit.name}{slot.point} 详情{gear}")
        return (self._close_detail(detail) if detail.page == Page.DETAIL else detail), gear

    @staticmethod
    def _recommendation_key(stage, slot, item):
        # 同一产物的推荐格可能变化。仅暂停原角色的这件装备，保留其他候选。
        return stage, slot.point, slot.unit.name, slot.unit.stars, item.name

    def _run_recommendations(self, frame, board, request):
        """扫描一轮后仅执行一次授权。材料、卡位或穿戴变化均交回备战重新读盘。"""
        stage, original = board.stage, frame
        visual = self.anonymous_slots
        if (not self._equipment_board(frame, board) or not request.slots or visual and len(request.slots) != 1
                or len({s.point for s in request.slots}) != len(request.slots)
                or any(s not in board.field or not s.unit or s.blocked or s.fixed_partner for s in request.slots)):
            raise CurrencyWarsActionUnready("推荐配装名单与当前棋盘不符")
        self._recommendation_stage = stage
        inventory = frame.inventory_equipment()
        options, skipped = [], []
        for slot in request.slots:
            if not self._equipment_board(frame, board) or frame.inventory_equipment() != inventory:
                return frame
            if not frame.slot_occupied(slot.point) or (frame is not original and not frame.slot_portrait_matches(
                    slot.point, original.slot_mark(slot.point))):
                return frame
            if not visual and (reason := self._equipment_skip_reason(frame, slot)):
                skipped.append((slot, reason))
                continue
            before = frame
            if visual:
                def ready(f):
                    return (self._visual_cards.matches(f, board, slot) and f.inventory_equipment() == inventory)

                if not ready(frame):
                    return frame
                frame = self._open_equipment(frame, slot, ready=ready)
            else:
                frame = self._open_equipment(frame, slot)
            if frame.page != Page.EQUIPMENT:
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                skipped.append((slot, "推荐页不可用"))
                continue
            worn = frame.equipped_names()
            confirmed = (frame.stage in (None, stage) and (visual or frame.employee_name(local=True) == slot.unit.name)
                         and len(worn) == before.card_equipment(slot))
            actions = frame.equipment_actions()
            if not visual and (not actions or frame.equipment_refused()):
                self._remember_equipment(before, slot)
            for button in actions:
                item = frame.equipment_option(button)
                executable = bool(self._recommendation_key(stage, slot, item) not in self._paused_recommendations
                                  and confirmed and all(worn) and recommendation_matches(item, inventory)
                                  and not frame.equipment_refused() and not frame.equipment_full())
                options.append(cw.EquipmentOption(slot, item, worn, executable))
            if visual:
                # 单格授权留在原推荐页完成，不为执行同一个候选再次进入详情。
                break
            frame = self._return_from_equipment(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
        self._log_equipment_skips(stage, {slot.unit.name: reason for slot, reason in skipped})
        state = cw.RecommendedEquipmentSnapshot(board, inventory, tuple(options), tuple(skipped))
        action = self.autonomous_strategy.decide_recommendation(state)
        if action is None:
            if visual and frame.page == Page.EQUIPMENT:
                return self._return_from_equipment(frame)
            if self._equipment_board(frame, board) and frame.inventory_equipment() == inventory:
                self.autonomous_equip_done.add(stage)
            return frame
        if not isinstance(action, cw.EquipRecommendationAction):
            raise CurrencyWarsUnavailable("推荐配装没有具体授权，停止操作")
        self._autonomous_step(frame, stage)
        updated, receipt = self._apply_recommendation(frame, state, action, original)
        self.autonomous_strategy.record_recommendation(receipt)
        slot = action.option.slot
        info = f"{stage} 推荐配装 {slot.unit.name} {action.expected_item} {receipt.result}"
        log.info(info)
        if receipt.result == "待核实":
            self._run_log.unverified.add(info)
            raise CurrencyWarsUnavailable(f"{info}，已派发但没有核实穿戴，停止重复输入")
        if receipt.result == "已穿戴":
            self._forget_autonomous_worn(slot.point)
            self.autonomous_strategy.record_equipped(slot.unit.name, action.expected_item)
            self._equipment_progress(cw.EquipmentReceipt(stage, action))
        return updated

    def _inventory_snapshot(self, frame, board, *, before_battle):
        stage = board.stage
        layout = self._inventory_equipment(frame)
        inventory = tuple(name for _, name in layout if name)
        worn, _ = self._autonomous_loadouts(board, include_bench=True, include_confirmed=True, inventory=inventory)
        self._observe_autonomous_inventory(stage, inventory, worn, frame=frame, board=board)
        state = cw.InventoryEquipSnapshot(
            board, inventory, worn,
            mode=self.mode, fast_mode=cfg.currencywars_fast_mode,
            is_boss_stage=stage in BOSS_STAGES.get(self.mode, ()),
            unavailable_actions=self._unavailable_equipment(stage, layout),
            consumables=getattr(frame, "s2_consumables", ()), deferred_ops=self._autonomous_deferred(stage),
            before_battle=before_battle,
            disassembly_tool_ready=bool(frame.disassembly_tool()),
            deferred_disassembly=frozenset(s.point for s in board.slots if s.unit
                                           and (stage, f"拆装:{s.point}") in self.deferred_operations),
            inventory_columns=tuple(tuple(n for (x, _), n in layout if x == col and n)
                                    for col in dict.fromkeys(p[0] for p, _ in layout)),
            active_bonds=tuple((bond, frame.active_bond_count(bond)) for bond in self.tracked_bonds
                               if any(bond in item for item in inventory)),
            **self._equipment_facts(frame),
            mode_confirmed=self.mode_confirmed,
            acquired_basic_counts=getattr(self.autonomous_strategy, "acquired_basic_counts", ()),
        )
        return state, layout

    def _run_autonomous_inventory_equip(self, frame, board, *, sync_slot=None, before_battle=False):
        if self._pending_equipment:
            return self._settle_equipment(frame)
        stage = board.stage
        inventory = tuple(name for _, name in self._inventory_equipment(frame) if name)
        unsynced = (sync_slot,) if sync_slot is not None else self._autonomous_loadouts(
            board, include_bench=getattr(self.autonomous_strategy, "sync_bench_equipment", False) is True,
            inventory=inventory)[1]
        for slot in unsynced:
            key = self._autonomous_sync_key(stage, slot)
            if sync_slot is None and key in self.autonomous_equip_failed:
                continue
            if self.autonomous_steps[stage] >= MAX_AUTONOMOUS_STEPS - 1:
                return frame
            self._autonomous_step(frame, stage)
            gear = None
            try:
                frame, gear = self._inspect_slot_gear(frame, slot)
            except CurrencyWarsRecoverable:
                frame = self._recover_equipment_menu(stage)
            if (frame.page != Page.BOARD or frame.stage != stage or frame.capacity != (board.used, board.capacity)
                    or not self._same_gear_target(frame, slot)):
                return frame
            if gear is not None:
                confirmed = replace(slot, unit=replace(slot.unit, equipment=len(gear)))
                self._remember_autonomous_worn(confirmed, gear)
                if self.verify_gear_icons:
                    self._record_gear_marks(frame, slot, gear)
                if synced := getattr(self.autonomous_strategy, "record_loadout_sync", None):
                    synced(confirmed)
                board = replace(board, slots=tuple(confirmed if s.point == slot.point else s for s in board.slots))
            else:
                self._mark_gear_failure(frame, slot)
                log.info(f"{stage} {slot.unit.name}的穿戴明细暂未核对，继续评估其他角色")
                if sync_slot is not None:
                    self.deferred_operations.add((stage, f"穿戴核对:{slot.point}"))

        if sync_slot is not None:
            return frame

        replanned = set()
        while self.autonomous_steps[stage] < MAX_AUTONOMOUS_STEPS - 1:
            state, layout = self._inventory_snapshot(frame, board, before_battle=before_battle)
            worn = state.worn_gear
            action = self.autonomous_strategy.decide_inventory_equip(state)
            self._run_log.plan("配装", action)
            self._emit_autonomous_trace()
            if isinstance(action, cw.SkipEquipAction):
                self._empty_equip_result = state
                paused = {name: "确认后到账未核实" if attempts.pending_receipt else attempts.reason()
                          for (node, name), attempts in self._recipe_attempts.items()
                          if node == stage and attempts.blocked()}
                self._inventory_frame = frame
                log.info(f"{stage} [配装结束] 剩余背包{state.inventory}，暂停配方及原因{paused}")
                self.autonomous_equip_done.add(stage)
                return frame

            self._autonomous_step(frame, stage)
            progress = self.preparation_progress
            action_slot = None
            if isinstance(action, cw.UseConsumableAction):
                if action.item != cw.FORTUNE_TOKEN or not action.token_points or action.slot not in board.field:
                    raise CurrencyWarsUnavailable("未获原格令牌与配装对象授权")
                self.last_board = board
                return self._execute_autonomous_prep(frame, board, action)
            if isinstance(action, cw.DisassembleAction):
                return self._run_disassembly(frame, board, action)
            try:
                if isinstance(action, (cw.CraftEquipmentAction, cw.ReforgeItemAction)):
                    frame = self._board_pair(frame, board, action)
                elif isinstance(action, cw.EquipInventoryItemAction):
                    action_slot = action.slot
                    wear_started = time.monotonic()
                    frame = self._equip_directed(frame, board, action, dict(worn).get(action_slot.point, ()))
                else:
                    raise TypeError(f"未知自主背包配装动作 {action!r}")
            except (CurrencyWarsActionUnready, CurrencyWarsReadTimeout) as error:
                if self._pending_equipment:
                    raise
                if isinstance(action, cw.EquipInventoryItemAction):
                    if (action.unsent_reviews > 0 and action.same_owner_refit and not action.emblem
                            and action.acceptance is None and self.verify_gear_icons):
                        try:
                            return self._retry_unsent_wear(frame, board, action, error, wear_started)
                        finally:
                            self._run_log.review = 0
                    latest = self._recover_unsent_equipment(board, action, error)
                    # 只有物品换格、原角色仍吻合时，可以在配装循环内直接交给策略重选。
                    if (self._unsent_equipment[stage, action.key] == 1
                            and self._inventory_equipment(latest) != layout
                            and self._same_equipment_owner(latest, board, action_slot, frame.slot_mark(action_slot.point))
                            and latest.card_equipment(action_slot) == action_slot.unit.equipment):
                        frame = latest
                        continue
                    return latest
                if not isinstance(error, CurrencyWarsActionUnready):
                    raise
                # 仅限尚未派发且原物品格已移动。重新请求策略授权，执行器不能换用另一个同名格。
                latest = self.frame
                if (action.key not in replanned and latest and self._equipment_board(latest, board)
                        and self._inventory_equipment(latest) != layout):
                    log.info(f"{stage} {action.key}拖动前背包格位变化，请策略重新选择原料或装备")
                    replanned.add(action.key)
                    frame = latest
                    continue
                if not isinstance(action, cw.ReforgeItemAction):
                    raise
                self.deferred_operations.add((stage, "冶炼"))
                self._invalidate_operation(stage, "冶炼")
                return self._recover_preparation(stage, "冶炼", error)
            if not self._equipment_board(frame, board) or self._pending_equipment:
                return frame
            if self.preparation_progress == progress:
                if isinstance(action, cw.CraftEquipmentAction):
                    continue
                return frame
            if action_slot:
                unit = action_slot.unit
                gear = self.autonomous_worn_gear.get((action_slot.point, unit.name, unit.stars))
                count = len(gear) if gear is not None else frame.card_equipment(action_slot)
                updated_slot = replace(action_slot, unit=replace(unit, equipment=count))
                board = replace(board, slots=tuple(updated_slot if s == action_slot else s for s in board.slots))
        return frame

    def _run_autonomous_overflow(self, frame, *, optional=False):
        page, stage = frame.page, frame.stage
        if self._pending_move_check:
            raise CurrencyWarsMoveUnconfirmed(f"{stage} 移动回执尚未核实，暂停腾位")
        if page == Page.BENCH_FULL:
            frame = self._settle_board(frame)
            if frame.page != page or frame.stage != stage:
                return frame
        if frame.shop_open:
            return self._close_shop(frame)
        visual = tuple(frame.slots()) if page == Page.BENCH_FULL else ()
        bench_only = (page == Page.BENCH_FULL and (not frame.capacity or (
            not frame.field_count_matches(visual) if self.anonymous_slots else
            sum(s.occupied for s in visual if s.zone != "bench") != frame.capacity[0])))
        frame, board = self._read_board(frame, bench_only=bench_only)
        if frame.page != page or frame.stage != stage:
            return frame
        if board is None:
            self._autonomous_step(frame, stage)
            raise CurrencyWarsReadTimeout("备战席溢出时未确认候补卡位")
        if board.empty_bench:
            if page == Page.BENCH_FULL:
                self._autonomous_step(frame, stage)
                return self._expect(lambda f: f.page in ACTIVE_PAGES - {Page.BENCH_FULL}, 5,
                                    "备战席已有空位，未确认自动安放完成")
            return frame
        protected = self._protected_move_points(board)
        box = self._box_button(frame) if page == Page.BOARD else None
        minerals = (tuple(self._preparation_orbs(frame, opening=stage == "1-1" and not board.used))
                    if page == Page.BOARD else None)
        rewards = self._reward_facts(frame, board, box, minerals=minerals, protected=protected)
        if rewards.can_open_box and self.autonomous_strategy.open_box_for_space(board):
            self._autonomous_step(frame, stage)
            self._run_log.plan("腾位", cw.CollectRewardsAction("box"))
            return self._open_box(frame, box)
        blocked = self._autonomous_sale_blocks(frame, board, allow_equipped=True)
        blocked |= protected
        state = cw.OverflowSnapshot(stage, self._overflow_board(board, protected), visual,
                                    frame.experience_cost,
                                    frozenset(blocked), optional,
                                    self._autonomous_deferred(stage), self._failed_moves(board),
                                    tuple(self.autonomous_equip_inventory.elements())
                                    if self.autonomous_equip_inventory is not None else (),
                                    self._autonomous_loadouts(board, include_bench=True, include_confirmed=True)[0],
                                    star_conflict=bool(self.star_review and self.star_review.conflict),
                                    rewards=rewards, **self._step_budget(stage))
        action = self.autonomous_strategy.decide_overflow(state)
        self._run_log.plan("腾位", action)
        self._emit_autonomous_trace()
        self._autonomous_step(frame, stage)
        if isinstance(action, cw.CollectRewardsAction):
            if action.target != "box" or not rewards.can_open_box:
                raise CurrencyWarsUnavailable(f"{stage} 腾位未确认可开启的武装箱，已保留现场")
            return self._open_box(frame, box)
        if isinstance(action, cw.OverflowMoveAction):
            if action.source.point in protected or action.target.point in protected:
                raise CurrencyWarsUnavailable(f"{stage} 腾位会占用调位中的卡位，保留棋盘")
            move = cw.MoveUnitAction(action.source, action.target)
            return self._deploy_move(frame, board, (action.source, action.target), action=move)
        if isinstance(action, cw.OverflowBuyExpAction):
            try:
                return self._buy_exp(frame, board, state.experience_cost,
                                     action=action)
            except CurrencyWarsRecoverable as error:
                if isinstance(error, CurrencyWarsActionUnready) and stage not in self.autonomous_exp_replanned:
                    self.autonomous_exp_replanned.add(stage)
                else:
                    self.deferred_operations.add((stage, "经验"))
                return self._recover_play_step(frame, error)
        if isinstance(action, cw.OverflowSellAction):
            if action.slot.point in protected:
                raise CurrencyWarsUnavailable(f"{stage} 腾位会出售调位中的角色，保留棋盘")
            if action.slot not in board.slots or action.slot.point in blocked:
                raise CurrencyWarsUnavailable(f"{stage} 腾位未确认可售原格，保留棋盘")
            return self._sell_for_space(frame, action.slot, identified=action.identified,
                                        minimum_price=action.minimum_price,
                                        allow_equipped=action.allow_equipped, inherit_to=action.inherit_to,
                                        as_three_star_spare=action.as_three_star_spare,
                                        board=board if action.minimum_price is not None or action.anonymous else None,
                                        **({"anonymous": action.anonymous} if action.anonymous else {}))
        if isinstance(action, cw.OverflowAbortAction):
            if state.failed_moves:
                raise CurrencyWarsUnavailable(f"{stage} 腾位调位未完成，保留棋盘：{action.reason}")
            if page == Page.BENCH_FULL:
                raise CurrencyWarsPageBlocked(frame, action.reason)
            raise CurrencyWarsBenchBlocked(action.reason)
        raise TypeError(f"未知自主溢出动作 {action!r}")

    @classmethod
    def _autonomous_supply_cards(cls, frame, layout, *, icons=None):
        icons = cls.supply_equipment_icons if icons is None else icons
        if icons:
            return frame.supply_cards(layout, detailed=True, equipment_icons=icons)
        return frame.supply_cards(layout, detailed=True)

    def _dialog_review_deadline(self):
        end = time.monotonic() + DIALOG_REVIEW_SECONDS
        return min(end, self.deadline) if self.deadline is not None else end

    def _read_dialog(self, frame, *, title, read, same_popup, end, reads=0):
        """详情和选择弹窗只在原页面重读，每次都用最新整帧，转场后交还新页面。"""
        reading = read(frame)
        while reading.missing and reads < MAX_DIALOG_REREADS and time.monotonic() < end:
            reads += 1
            self._run_log.issue(title, frame, reading.missing, attempt=reads)
            log.info(f"{frame.action_context[1] or ''} {title}整屏重读 {reads}/{MAX_DIALOG_REREADS}，"
                     f"{reading.missing}，{reading.describe()}")
            try:
                frame = self._observe(until=end)
            except CurrencyWarsReadTimeout:
                self._check_budget()
                reads = MAX_DIALOG_REREADS
                break
            if not same_popup(frame):
                return frame, None, reads
            reading = read(frame)
        if reading.missing:
            self._run_log.issue(title, frame, f"复核结束 {reading.missing}", attempt=reads)
        return frame, reading, reads

    def _review_employee_detail(self, frame, slot, stage):
        if (frame.page != Page.DETAIL or slot.blocked
                or slot.fixed_partner or not frame.review_names):
            return frame
        zone = {"front": "前台", "back": "后台", "bench": "备战席"}[slot.zone]
        title = f"{zone}第{slot.index + 1}格角色详情"

        def read(f):
            nonlocal stage
            stage = stage or f.stage
            if stage and f.stage and f.stage != stage:
                raise CurrencyWarsActionUnready(f"{title}复核时节点变化，取消原卡位操作")
            if slot.zone == "bench" and f.employee_deployment_locked():
                return dialog_cards.Reading(("锁定",))
            name = f.employee_name(local=True)
            return dialog_cards.Reading((name or "",), "" if name and ui.known_employee(name) else "姓名未确认")

        def same_detail(f):
            if f.page != Page.DETAIL:
                return False
            # 对照详情页头像，备战席第九格等位置会被面板遮住，不能只看棋盘。
            point = ui.DETAIL_PORTRAIT
            portrait = frame.slot_mark(point)
            if (cv2.absdiff(f.slot_mark(point), portrait).mean() > 20
                    and not f.slot_portrait_matches(point, portrait)):
                raise CurrencyWarsActionUnready(f"{title}复核时头像变化，取消原卡位操作")
            return True

        current, reading, _ = self._read_dialog(frame, title=title, read=read, same_popup=same_detail,
                                                end=self._dialog_review_deadline())
        if reading and reading.missing:
            # 耗尽后不将疑似自定义名的错字写入身份缓存。
            current.detail_name_unconfirmed = True
            log.warning(f"{stage or ''} {title}复核后姓名仍未确认，保留未知身份，{reading.describe()}")
        return current

    def _reviewed_selection(self, frame, submit, **kwargs):
        """同一批只在输入前复核。重新决策沿用次数和截止时间，不跨帧拼接候选。"""
        if not dialog_cards.applies(frame):
            return submit(frame, **kwargs)
        page, stage, dialog = frame.action_context
        title = dialog or page.value
        end = self._dialog_review_deadline()
        reads = 0
        consumable = self._consumable_reward is not None and self._consumable_reward.matches(frame)

        def read(f):
            nonlocal stage
            stage = stage or f.action_context[1]
            if title == "遭遇节点" and self.autonomous_strategy is not None and self.inline_dialog_review:
                return dialog_cards.encounter(f, extended=True)
            return dialog_cards.read(f, consumable=consumable)

        def same_popup(f):
            current, node, choice = f.action_context
            return current == page and choice == dialog and (not stage or not node or stage == node)

        def check(f):
            if not same_popup(f):
                raise _SelectionChanged("页面或节点变化")
            current = read(f)
            if (current.cards != reading.cards if title == "遭遇节点" else current != reading):
                raise _SelectionChanged(f"候选变化，原={reading.describe()}，当前={current.describe()}")

        for attempt in range(2):
            frame, reading, reads = self._read_dialog(frame, title=title, read=read, same_popup=same_popup,
                                                      end=end, reads=reads)
            if reading is None:
                return frame
            can_leave = (not reading.usable and self.autonomous_strategy is not None
                         and title in ("遭遇节点", "星徽秘典", *dialog_cards.STORIES)
                         and frame.find("离开", "跳过", area=(215, 250, 1720, 1005)) is not None)
            if not reading.usable and not can_leave:
                if consumable or title in ui.S2_REWARD_TOOLS:
                    raise CurrencyWarsPageBlocked(frame, f"「{title}」未稳定识别到任何可选装备，已保留选装界面")
                reason = f"「{title}」没有可安全选择的候选，{reading.describe()}，已保留现场"
                if self.autonomous_strategy is not None:
                    raise CurrencyWarsPageBlocked(frame, reason)
                raise CurrencyWarsUnavailable(reason)
            if reading.missing:
                log.warning(f"{stage or ''} {title}复核结束，{reading.missing}，按当前可确认的信息决策，"
                            f"{reading.describe()}")
            self._selection_check = check
            try:
                return submit(frame, **kwargs)
            except (CurrencyWarsActionUnready, _SelectionChanged, CurrencyWarsReceiptTimeout) as error:
                if self._selection_check is None or isinstance(error, CurrencyWarsReceiptTimeout):
                    raise CurrencyWarsUnavailable(f"「{title}」已输入，回执未确认，不重复提交，保留现场：{error}") from error
                frame = self.frame or frame
                if not same_popup(frame):
                    return frame
                if attempt or time.monotonic() >= end:
                    reason = f"「{title}」未输入，复核后仍无法安全点选，保留现场：{error}"
                    if self.autonomous_strategy is not None:
                        raise CurrencyWarsPageBlocked(frame, reason) from error
                    raise CurrencyWarsUnavailable(reason) from error
                log.info(f"{stage or ''} {title}未输入，重新决策 1/1：{error}")
            finally:
                self._selection_check = None

    def _supply_refresh_control(self, frame):
        if getattr(self.autonomous_strategy, "require_free_supply_button", False) is True:
            if frame.supply_selected() is not False or frame.supply_refresh_remaining == 0:
                return None
            return frame.enabled_button(frame.find("免费刷新", area=(620, 865, 1430, 1030)))
        return frame.supply_refresh_button()

    def _run_supply_refresh(self, frame, stage, layout, *, should_refresh):
        key = stage, "补给刷新"
        blocked = stage, "补给卡面待核对"
        if self.supply_pick is not None or self._supply_confirm(frame):
            return frame
        if blocked in self.deferred_operations:
            raise CurrencyWarsPageBlocked(frame, f"{stage} 补给卡面仍待核对，已保留现场")
        if key in self.deferred_operations:
            return frame

        def same_popup(f):
            return f.page == Page.CHOICE and f.choice == "补给阶段" and f.stage in (None, stage)

        def advanced(f):
            if f.page == Page.CHOICE:
                return bool(f.choice) and not same_popup(f)
            return f.page in ACTIVE_PAGES | REWARD_PAGES

        def read_row(f):
            nonlocal layout
            if not same_popup(f):
                return (), ()
            layout = f.supply_layout or layout
            self.supply_layout = layout
            cards = self._autonomous_supply_cards(f, layout, icons=self.supply_equipment_icons)
            incomplete = getattr(f, "incomplete_supply_columns", ())
            identified = {label.point[0]: (label.text, item) for label, item, _ in cards
                          if label.text and item and label.point[0] not in incomplete}
            if len(cards) != len(layout) or identified.keys() != set(layout):
                return cards, ()
            return cards, tuple((x, *identified[x]) for x in layout)

        def visible_row(f, cards, row):
            # 能确认布局时保留空栏的位置，缺字不等于没有卡。只比较同一帧内的读数。
            if row or not same_popup(f) or f.supply_layout != layout:
                return row
            shown = {label.point[0]: (label.text, item) for label, item, _ in cards}
            return tuple((x, *shown.get(x, ("", ""))) for x in layout)

        def finish_unconfirmed(f, *, sent, stable, reason):
            status = "已发出，回执未确认" if sent else "未发出"
            if stable and same_popup(f):
                log.warning(f"{stage} 补给刷新{status}：{reason}。已核对当前候选，继续选卡")
                return f
            self.deferred_operations.add(blocked)
            raise CurrencyWarsPageBlocked(f, f"{stage} 补给刷新{status}：{reason}。候选未核对，已保留现场")

        def finish_review(reason):
            self.deferred_operations.add(key)
            latest = self.frame or frame
            if advanced(latest):
                return latest
            # 读盘超时只沿用最后一次核对过的同一帧，不能把旧候选套到新画面上。
            if latest is frame and same_popup(frame) and selectable:
                log.info(f"{stage} {reason}，跳过本节点刷新，继续选卡")
                return frame
            return finish_unconfirmed(latest, sent=False, stable=False, reason=reason)

        review_end = self._dialog_review_deadline()
        previous_frame, previous_row, previous_point, previous_remaining = None, (), None, None
        decision = None
        stable = False
        stage_verified = False
        for rereads in range(MAX_DIALOG_REREADS + 1):
            if advanced(frame):
                return frame
            stage_verified = stage_verified or (same_popup(frame) and frame.stage is not None)
            cards, row = read_row(frame)
            selected = frame.supply_selected() if same_popup(frame) else None
            if (same_popup(frame) and (row or frame.supply_layout == layout)
                    and (selected or any(frame.supply_card_selected(x) for x in layout))):
                return frame

            remaining = frame.supply_refresh_remaining if same_popup(frame) else None
            visible = visible_row(frame, cards, row)
            stable = bool(visible) and visible == previous_row
            selectable = stable or (same_popup(frame) and frame.supply_layout == layout)
            partial = bool(visible) and not row
            ready = bool(row) or partial and rereads == MAX_DIALOG_REREADS
            reading = visible, selected, remaining, ready
            if reading != decision:
                wants_refresh = ready and remaining != 0 and should_refresh(frame, cards)
                if decision and row and decision[0] and row != decision[0]:
                    log.info(f"{stage} 补给候选已变化，按新牌面重新决策")
                decision = reading
            if partial and ready and not wants_refresh:
                return finish_review("补给重读后仍有缺项，按当前可见信息无需刷新")
            if not partial and ((remaining == 0 and selectable) or (stable and not wants_refresh)):
                self.deferred_operations.add(key)
                return frame
            point = ui.point(self._supply_refresh_control(frame)) if wants_refresh or partial else None
            if (wants_refresh and stage and stable and point and previous_point and remaining == previous_remaining
                    and frame.same_control(point, previous_frame, previous_point)
                    and time.monotonic() < review_end):
                if partial:
                    log.info(f"{stage} 补给重读后仍有缺项，已核对布局与刷新按钮，按可见候选刷新")
                break

            if not same_popup(frame) or not stage:
                reason = "补给弹层或节点未核对"
            elif not row:
                seen = {label.point[0] for label, item, _ in cards if label.text and item}
                missing = "、".join(str(i) for i, x in enumerate(layout, 1) if x not in seen)
                reason = f"第 {missing} 栏候选角色或装备未读齐" if missing else "候选栏位识别不一致"
            elif not wants_refresh:
                reason = "当前候选无需刷新，复核牌面"
            elif not point:
                reason = "刷新按钮未核对"
            else:
                reason = "候选、余次或刷新控件还未稳定"
            if not row or not stage or wants_refresh and not point:
                self._run_log.issue("补给", frame, reason, attempt=rereads)
            if rereads == MAX_DIALOG_REREADS or time.monotonic() >= review_end:
                return finish_review(reason)

            previous_frame, previous_row, previous_point, previous_remaining = frame, visible, point, remaining
            button_status = point or ("未识别" if wants_refresh else "未检查")
            log.info(f"{stage} 补给整屏重读 {rereads + 1}/{MAX_DIALOG_REREADS}：{reason}，"
                     f"余次={remaining if remaining is not None else '未识别'}，按钮={button_status}")
            try:
                frame = self._observe(until=review_end)
            except CurrencyWarsReadTimeout:
                return finish_review("点击前读盘超时")

        dispatched = False

        def mark_sent(_=None):
            nonlocal dispatched
            dispatched = True
            self.deferred_operations.add(key)

        try:
            with input_wait_limit(review_end - time.monotonic(), deadline=review_end):
                self._tap(frame, point, mark_sent=mark_sent)
        except CurrencyWarsTerminalError:
            raise
        except Exception as error:
            log.warning(f"{stage} 补给刷新{'已发出，等待回执' if dispatched else '未发出'}：{error}")
        if not dispatched:
            self.deferred_operations.add(key)
            return finish_unconfirmed(frame, sent=False, stable=stable, reason="输入未派发")

        before, previous_row = row, ()
        previous_frame = None
        layout_stable = False
        stable = False
        debited = previous_debit = False

        receipt_end = self._dialog_review_deadline()
        reason = "已达到回执复核次数上限，未核对到扣次或稳定的新候选"
        for attempt in range(1, MAX_DIALOG_REREADS + 1):
            started = time.monotonic()
            if started >= receipt_end:
                reason = "刷新后读盘超时"
                break
            prefix = f"{stage} 补给刷新回执 {attempt}/{MAX_DIALOG_REREADS}"
            try:
                f = self._observe(until=receipt_end)
            except CurrencyWarsReadTimeout as error:
                reason = f"刷新后读盘超时，{error}"
                log.warning(f"{prefix}，耗时 {time.monotonic() - started:.2f} 秒，{reason}")
                break
            # 刷新不推进节点。弹层迟读到节点号时，把已发出的刷新沿用到该节点。
            if not stage_verified and f.page == Page.CHOICE and f.choice == "补给阶段" and f.stage is not None:
                stage = self.supply_stage = f.stage
                stage_verified = True
                self.deferred_operations.add((stage, "补给刷新"))
            if advanced(f):
                log.info(f"{prefix}，耗时 {time.monotonic() - started:.2f} 秒，画面已转场")
                return f
            cards, row = read_row(f)
            quota = f.supply_refresh_remaining if same_popup(f) else None
            debit = remaining is not None and quota == remaining - 1
            debited = debited or debit and previous_debit
            previous_debit = debit
            visible = visible_row(f, cards, row)
            stable = bool(visible) and visible == previous_row
            # 文字可能交替漏读。到达复核上限时，仍可凭连续两帧的卡位和控件确认可点击的布局。
            layout_stable = (previous_frame is not None and same_popup(f)
                             and f.supply_layout == previous_frame.supply_layout == layout
                             and all(f.same_control((x, 566), previous_frame, (x, 566)) for x in layout))
            previous_frame = f if same_popup(f) else None
            previous_row = visible
            candidates = "、".join(f"{label.point[0]}:{label.text or '未识别'}/{item or '未识别'}"
                                   for label, item, _ in cards)
            now = time.monotonic()
            log.info(f"{prefix}，耗时 {now - started:.2f} 秒，余次={quota if quota is not None else '未识别'}，"
                     f"稳定={'是' if stable else '否'}，候选={candidates or '未识别'}")
            # 图标匹配在 _observe 返回后才执行，也要计入回执时限。
            if now >= receipt_end:
                reason = "刷新后识别候选超时"
                stable = False
                break
            # 刷新前没读全时，单凭缺失文字重新出现不能证明换了一批牌。
            if stable and row and ((before and row != before) or (not before and debited)):
                log.info(f"{stage} 补给已刷新一次，已核对当前候选")
                return f
            if attempt < MAX_DIALOG_REREADS:
                time.sleep(min(0.35, receipt_end - now))
        latest = self.frame or frame
        if advanced(latest):
            return latest
        # 扣次可能先于翻牌显示。若牌面始终相同，等回执窗口结束再用已稳定的当前候选。
        if debited and stable and latest is previous_frame:
            log.info(f"{stage} 补给刷新已核对扣次，当前候选已稳定")
            return latest
        self._run_log.issue("补给刷新回执", latest, reason)
        return finish_unconfirmed(latest, sent=True, stable=latest is previous_frame and (stable or layout_stable),
                                  reason=reason)

    def _autonomous_dialog_snapshot(self, frame, *, attempted=frozenset(), supply_cards=None):
        if self.track_battle_health:
            self._observe_battle_progress(frame)
        page = frame.page
        title = frame.choice or page.value
        supply_stage = self.supply_stage if title == "补给阶段" else None
        source = self._consumable_reward
        if source is not None and not source.matches(frame):
            source = None
        consumable_reward = source is not None or title in ui.S2_REWARD_TOOLS
        stage = frame.stage or (source.stage if source else None) or supply_stage
        if not stage:
            stage = "1-1" if title == "投资环境" else ""
            if title in ui.INVESTMENT_CHOICES and self.inline_dialog_review:
                stage = self.last_result_stage or ""
        equipment_reward = consumable_reward or title in ui.ITEM_CHOICES or "武装箱" in title or "阿哈" in title
        equipment_context = title in ("补给阶段", "星徽秘典", "4费聘用书", *ui.INVESTMENT_CHOICES) or equipment_reward
        inventory = source.inventory if source else self.autonomous_equip_inventory
        assets = self._supply_assets if self.track_supply and title == "补给阶段" else None
        box_source = None
        if source and source.action:
            assets = tuple(source.inventory.elements()), source.worn
        elif title == ui.FORTUNE_REWARD and self.read_inventory_cells and source is None:
            inventory = Counter(n for _, n in self._inventory_equipment(frame) if n)
        elif self._box_assets and equipment_reward and not consumable_reward:
            node, point, box_assets = self._box_assets
            if frame.stage in (None, node):
                stage, box_source, assets = node, point, box_assets
        board = self.last_board
        if board is not None and not stage:
            board = replace(board, stage="")
        if board is not None and frame.squad_health is not None:
            board = replace(board, hp=frame.squad_health)
        cards = ()
        groups = ()
        selection_count = 1
        refresh = claim = fallback = None
        detail_points = ()
        refresh_remaining = None
        refreshable_groups = ()
        investment_refresh_counts = ()
        confirm = ui.point(frame.choice_confirm())
        skip = frame.find("离开", "跳过", area=(215, 250, 1720, 1005))

        def labels(entries):
            return tuple(cw.DialogCard(i, card.text, point=card.point)
                         for i, card in enumerate(sorted(entries, key=lambda label: label.point)))

        if page == Page.TREASURY:
            claim = ui.point(frame.treasury_claim)
        elif page == Page.DANCE:
            selection_count = 2
            cards = tuple(cw.DialogCard(x, card.text, point=card.point, selected=frame.employee_event_card_selected(x))
                          for card, x in frame.dance_cards)
        elif page == Page.RANGER:
            cards = labels(frame.employee_event_candidates)
            if not cards:
                positions = sorted(label.point[0] for label in frame.employee_event_details) or [973, 1045, 927]
                cards = tuple(cw.DialogCard(i, "候选角色", point=(x, 355)) for i, x in enumerate(positions))
        elif page == Page.SVAROG_MODIFICATION:
            cards = tuple(cw.DialogCard(i, card.text, point=card.point, price=price,
                                        selected=frame.svarog_card_outlined(card))
                          for i, (card, price) in enumerate(frame.svarog_offers))
            fallback = ui.SVAROG_LAST_CARD
        elif page == Page.DRAGON_BOND:
            cards = tuple(cw.DialogCard(i, name, point=card.point, selected=frame.dragon_bond_selected(card),
                                        active_bond=self.anonymous_slots and frame.has(name, area=ui.DRAGON_BOND_SIDEBAR))
                          for i, name in enumerate(ui.DRAGON_BOND_NAMES) if (card := frame.dragon_bond_card(name)))
            if self.anonymous_slots and not cards:
                fallback = ui.DRAGON_BOND_FIRST_CARD
        elif page == Page.DRAGON_CLEANSE:
            cards = labels(frame.dragon_affixes)
        elif page in (Page.GARDEN, Page.HACK):
            cards = tuple(cw.DialogCard(i, card.text, effect, card.point)
                          for i, (card, effect) in enumerate(frame.board_effect_cards))
        elif title == "补给阶段":
            layout = self.supply_layout or frame.supply_layout or ui.SUPPLY_CENTERS
            selected = next((x for x in layout if frame.supply_card_selected(x)), None)
            refresh = ((stage, "补给刷新") not in self.deferred_operations
                       and self.supply_pick is None and selected is None
                       and not frame.supply_selected() and self._supply_refresh_control(frame) is not None)
            entries = supply_cards if supply_cards is not None else self._autonomous_supply_cards(
                frame, layout, icons=self.supply_equipment_icons)
            cards = tuple(
                cw.DialogCard(x, card.text, point=card.point,
                              supply_item=item, supply_front=front,
                              selected=x == selected)
                for card, item, front in entries if (x := min(layout, key=lambda n: abs(n - card.point[0])))
            )
            found = {c.index for c in cards}
            cards += tuple(cw.DialogCard(x, point=(x, 566), selected=x == selected)
                           for x in layout if x not in found)
            if self.track_supply:
                cards = tuple(replace(c, title="角色未辨认") if not c.title and c.supply_item else c for c in cards)
                refresh_remaining = frame.supply_refresh_remaining
                refresh = bool(stage and refresh)
        elif title == "投资环境" or title in ui.INVESTMENT_CHOICES:
            groups = frame.investment_groups
            uncollected = frame.uncollected_investment_columns
            def investment_card(index, group_id):
                texts = frame.investment_card_texts(index)
                label = frame.investment_card_title(index)
                return cw.DialogCard(
                    index, label.text if label else "", "".join(text.text for text in texts),
                    frame.investment_card_point(index), group_id, index in uncollected,
                )

            cards = tuple(investment_card(index, group[0]) for group in groups for index in group)
            if title == "投资环境":
                remaining = frame.environment_refresh_remaining
                refresh_remaining = remaining
                refresh = (remaining is not None and remaining > 0
                           and (stage, "投资环境免费重选") not in self.deferred_operations)
            else:
                investment_refresh_counts = tuple(
                    (group, frame.investment_refresh_count(point))
                    for group, point in zip(groups, frame.investment_refresh_points)
                    if (stage, f"投资刷新{group}") not in self.deferred_operations
                )
                refreshable_groups = tuple(group for group, count in investment_refresh_counts if (count or 0) > 0)
                refresh = bool(refreshable_groups)
        elif title == "遭遇节点":
            reading = dialog_cards.encounter(frame, extended=self.inline_dialog_review)
            cards = reading.encounter_cards
            refresh_remaining = reading.refresh_remaining
            refresh = (len(cards) == 2 and bool(frame.stage) and (refresh_remaining or 0) > 0
                       and (stage, refresh_remaining) not in self._encounter_refreshes)
        elif consumable_reward:
            entries = tuple(ui.reward_equipment_label(card, source.item if source else title)
                            for card in frame.s2_consumable_reward_cards())
            if title == ui.FORTUNE_REWARD:
                entries = tuple(ui.Label(card.text, (card.point[0], 220)) for card in entries)
            cards = labels(entries)
        elif title in ui.RECRUIT_CHOICES or frame.priced_recruitment is not None:
            cards = labels(frame.recruitment_cards)
        elif equipment_reward:
            cards = labels(dialog_cards.reward_labels(frame, title))
            if not cards:
                details = frame.matching(("查看详情",), ui.ITEM_CARD_DETAILS)
                detail_points = tuple((label.point[0], 230) for label in details)
                if (not details and self.inline_dialog_review and title == ui.EQUIPMENT_REWARD
                        and frame.has("请选择1个", "请选择一个", area=ui.ITEM_SELECTION)):
                    fallback = (ui.EQUIPMENT_REWARD_CENTERS[0], 230)
        else:
            cards = tuple(cw.DialogCard(i, label.text, "。".join(l.text for l in texts), label.point)
                          for i, label, texts in dialog_cards.event_columns(frame))
        return cw.DialogSnapshot(
            page=page, title=title, stage=stage, mode=self.mode, board=board, cards=cards, groups=groups,
            catalog_first=cfg.get_value("currencywars_investment_priority", "strategy") == "catalog",
            refresh_available=bool(refresh), selection_count=selection_count, attempted_indices=attempted,
            claim_point=claim, confirm_point=confirm, can_skip=bool(skip), gold=frame.gold, fallback_point=fallback,
            detail_points=detail_points,
            inventory_items=assets[0] if assets else tuple(inventory.elements())
            if equipment_context and inventory is not None else (),
            worn_gear=assets[1] if assets else self._autonomous_loadouts(board, include_bench=True, include_confirmed=True)[0]
            if equipment_context and board is not None else (),
            box_source=box_source, refresh_remaining=refresh_remaining,
            consumable_slot=source.action.slot if source and source.action else None,
            consumable_item=source.item if source else None, consumable_target=source.target if source else None,
            refreshable_groups=refreshable_groups, investment_refresh_counts=investment_refresh_counts,
            acquired_basic_counts=getattr(self.autonomous_strategy, "acquired_basic_counts", ()),
            pending_recruits=tuple(self._pending_recruits.elements()),
            pending_reward_items=tuple(self._pending_reward_items.elements()), hp=frame.squad_health,
            refreshes_used=sum(1 for node, _ in self._encounter_refreshes if node == stage) if title == "遭遇节点" else 0,
            resuming=self.verify_saved_mode and not self.mode_confirmed,
        )

    def _finish_autonomous_consumable_reward(self, frame, item, *, receipt=None, verify_gain=False):
        source, self._consumable_reward = self._consumable_reward, None
        self._retry_autonomous_item_actions()
        self.autonomous_equip_done.clear()
        token = source is not None and source.item == cw.FORTUNE_TOKEN
        if token:
            self._pending_consumables.discard((source.stage, source.item))
            if frame.page != Page.BOARD:
                self.deferred_operations.add((source.stage, source.item))
                log.warning(f"{source.stage} 好运令牌选装后未返回棋盘，本节点暂停使用令牌")
        strict = verify_gain or bool(source and source.action and (not token or source.action.token_points))
        if strict and (source is None or frame.page != Page.BOARD):
            raise CurrencyWarsUnavailable("道具选装后未返回棋盘，无法核实到账")
        if source is None or frame.page != Page.BOARD:
            self._run_log.issue("选装", frame, f"{item} 未核实扣次或入包")
            log.info(f"[选装待核实] {item}已转场，未核实道具扣次和入包，不计为已获得")
            return frame

        if self._pending_reward_items:
            # 道具前的库存是上一批奖励最后可用的结算基准，不能用道具产物抵扣上一批同名待领件。
            self._settle_reward_items(source.stage, source.inventory.elements())
        expected = cw.base_equipment_name(item)
        observed = None

        def received(f):
            nonlocal observed
            if f.page in (Page.UNKNOWN, Page.CONFLICT):
                return False
            if f.page != Page.BOARD or f.stage not in (None, source.stage):
                return True
            if f.stage is None:
                return False
            if source.action and source.action.token_points:
                count = sum(t.name == source.item for t in f.s2_consumables)
                if count != len(source.action.token_points) - 1:
                    return False
            if source.charges is not None:
                counts = [entry.charges for entry in f.s2_consumables if entry.name == source.item
                          and (not source.action or entry.point == source.action.source_point)]
                if not all(counts) or sum(counts) != source.charges - 1:
                    return False
            current = Counter(name for _, name in self._inventory_equipment(f) if name)
            added = tuple(name for name in (current - source.inventory).elements()
                          if cw.base_equipment_name(name) == expected)
            if len(added) != 1:
                return False
            observed = added[0]
            return True

        updated = frame if received(frame) else self._wait(received, 3)
        if observed is None:
            if strict:
                raise CurrencyWarsUnavailable(f"{source.item}扣次或奖励未确认入包，停止重复使用")
            self.deferred_operations.add((source.stage, source.item))
            self._run_log.issue("选装入包", frame, f"{source.item} 未核实{item}")
            log.warning(f"{source.stage} {source.item}已退出选装，但未核实{item}入包，本节点暂停使用该道具")
            return updated or self.frame or frame
        if source.action:
            self._pending_consumables.discard((source.stage, source.item))
            self.autonomous_strategy.record_consumable(source.action)
            self._equipment_progress(cw.EquipmentReceipt(source.stage, source.action, gained=(observed,)))
        if receipt:
            self._notify_dialog(replace(receipt, received=(observed,)))
        if record := getattr(self.autonomous_strategy, "record_equipment_reward", None):
            record((observed,))
        if source.item == cw.PRIVILEGE_CARD and observed == expected:
            log.warning(f"{source.stage} {item}已入包，背包图标仅识别为{expected}，暂无法按特权装备重新配装")
        else:
            log.info(f"{source.stage} {source.item}已确认{observed}入包")
        return updated

    def _run_opening_environment(self, frame):
        stage = frame.stage or "1-1"
        refresh_skipped = (stage, "投资环境跳过刷新")
        columns = ("左", "中", "右")
        review_end = self._dialog_review_deadline()
        rereads = 0
        selected = None

        def same_popup(f):
            return f.page == Page.CHOICE and f.choice == "投资环境" and f.stage in (None, stage)

        def record(f, phase):
            if not same_popup(f):
                log.info(f"{stage} 投资环境{phase}：当前页面为{f.choice or f.page.value}")
                return (None,) * len(columns), None
            titles = f.investment_titles()
            cards = "，".join(f"{column}={name or '未识别'}" for column, name in zip(columns, titles))
            count = f.environment_refresh_remaining
            quota = count if count is not None else "未识别"
            log.info(f"{stage} 投资环境{phase}：{cards}；剩余刷新={quota}")
            return titles, count

        def review(f, phase, expected=None):
            reading = record(f, phase)
            if expected is None or reading == expected or (not same_popup(f) and f.page in ACTIVE_PAGES):
                return
            titles, count = reading
            old_titles, old_count = expected
            if refresh_skipped in self.deferred_operations and titles == old_titles:
                return
            if all(titles) and titles != old_titles:
                log.info(f"{stage} 投资环境牌面已变化，按新牌面重新评分")
            if all(titles) and count is not None and count != old_count and refresh_skipped not in self.deferred_operations:
                log.info(f"{stage} 投资环境剩余刷新次数已变化（{old_count} → {count}），重新决策")
            raise _InvestmentEnvironmentReplan(f, reading)

        titles, remaining = record(frame, "首读")
        while True:
            while (any(not resolve_environment(name or "") for name in titles)
                   or remaining is None and refresh_skipped not in self.deferred_operations):
                missing_columns = "、".join(column for column, name in zip(columns, titles)
                                           if not resolve_environment(name or ""))
                unread = [f"{missing_columns}栏"] if missing_columns else []
                if remaining is None and refresh_skipped not in self.deferred_operations:
                    unread.append("剩余刷新次数")
                missing = "、".join(unread)
                self._run_log.issue("投资环境", frame, missing, attempt=rereads)
                if (rereads < MAX_DIALOG_REREADS and time.monotonic() < review_end
                        and (stage, "投资环境免费重选") not in self.deferred_operations):
                    rereads += 1
                    attempt = f"{rereads}/{MAX_DIALOG_REREADS}"
                    log.info(f"{stage} 投资环境整屏重读 {attempt}：{missing}未识别")
                    try:
                        frame = self._observe(until=review_end)
                    except CurrencyWarsReadTimeout:
                        log.warning(f"{stage} 投资环境复核超时，{missing}未识别")
                    except CurrencyWarsPageBlocked as error:
                        raise CurrencyWarsUnavailable(f"{stage} 投资环境整屏重读 {attempt} 失败：{error}") from error
                    else:
                        titles, remaining = record(frame, f"重读 {attempt} 结果")
                        if not same_popup(frame) and frame.page in ACTIVE_PAGES:
                            return frame
                        continue
                self._check_budget()
                if not same_popup(frame):
                    return frame
                if remaining is None:
                    self.deferred_operations.add(refresh_skipped)
                    log.info(f"{stage} 投资环境重读 {rereads} 次后仍未核对刷新余次，跳过本节点刷新，继续选卡")
                if missing_columns:
                    log.warning(f"{stage} 投资环境{missing_columns}栏未识别，按当前画面可确认的信息决策")
                break

            state = self._autonomous_dialog_snapshot(frame)
            if refresh_skipped in self.deferred_operations:
                state = replace(state, refresh_available=False)
            self._autonomous_step(frame, stage)
            action = self.autonomous_strategy.decide_dialog(state)
            self._emit_autonomous_trace()

            def remember_selection():
                nonlocal selected
                selected = (titles, action.indices)

            try:
                if isinstance(action, cw.RefreshDialogAction):
                    frame = self._refresh_autonomous_investment(frame, state, action, review=review)
                    if not same_popup(frame):
                        return frame
                    titles = frame.investment_titles()
                    remaining = frame.environment_refresh_remaining
                    selected = None
                else:
                    if not isinstance(action, cw.SelectDialogIndicesAction):
                        raise CurrencyWarsUnavailable(f"{stage} 投资环境未确认可选卡牌，已保留当前现场")
                    if self.anonymous_slots and action.fixed_columns:
                        return self._choose_investment(frame, authorization=action)
                    return self._submit_autonomous_investment(
                        frame, state, action, review=review, selected=selected == (titles, action.indices),
                        on_select=remember_selection,
                    )
            except _InvestmentEnvironmentReplan as error:
                frame = error.frame
                titles, remaining = error.reading
            except CurrencyWarsRecoverable as error:
                raise CurrencyWarsUnavailable(f"{stage} 投资环境操作未完成，已保留当前现场：{error}") from error

    def _review_investment_strategy(self, frame, stage, *, names_only=False):
        """只按最后一张整屏的分组与余次决策，避免把不同帧的卡名拼成一组。"""
        review_end = self._dialog_review_deadline()
        title = frame.choice
        resolve = resolve_environment if title == "投资环境" else resolve_investment

        def missing_fields(f):
            if f.page in (Page.UNKNOWN, Page.CONFLICT) or f.page == Page.CHOICE and not f.choice:
                return [f"{title}页面"]
            if f.page != Page.CHOICE or f.choice != title or f.stage not in (None, stage):
                return []
            missing = [f"{column}栏卡名" for column, name in zip("左中右", f.investment_titles())
                       if not resolve(name or "")]
            if names_only:
                return missing
            for group, point in zip(f.investment_groups, f.investment_refresh_points):
                if ((stage, f"投资刷新{group}") not in self.deferred_operations
                        and f.investment_refresh_count(point) is None):
                    columns = "".join("左中右"[i] for i in group)
                    missing.append(f"{columns}栏刷新次数")
            return missing

        rereads = 0
        while missing := missing_fields(frame):
            reason = "、".join(missing) + "未识别"
            self._run_log.issue(title, frame, reason, attempt=rereads)
            if rereads >= MAX_DIALOG_REREADS or time.monotonic() >= review_end:
                break
            rereads += 1
            log.info(f"{stage} {title}整屏重读 {rereads}/{MAX_DIALOG_REREADS}：{reason}")
            try:
                frame = self._observe(until=review_end)
            except CurrencyWarsReadTimeout:
                reason = f"复核超时，{reason}"
                break
        else:
            return frame
        self._check_budget()
        log.warning(f"{stage} {title}复核结束，{reason}，仅使用当前画面可确认的信息")
        return frame

    def _run_autonomous_dialog(self, frame):
        if self.inline_dialog_review:
            # 共舞自身按两次实际选中复核，改装需在点选和确认之间再次核对免费报价。
            if frame.page == Page.DANCE or self.anonymous_slots and frame.page == Page.DRAGON_BOND:
                return self._submit_autonomous_dialog(frame)
            if frame.page == Page.SVAROG_MODIFICATION:
                return self._choose_special_event(frame, select_free=self._select_free_modification)
            if (frame.choice == ui.EQUIPMENT_REWARD and self._consumable_reward is None
                    and frame.has("请选择1个", "请选择一个", area=ui.ITEM_SELECTION)):
                return self._submit_autonomous_dialog(frame)
        return self._reviewed_selection(frame, self._submit_autonomous_dialog)

    def _select_free_modification(self, frame):
        state = self._autonomous_dialog_snapshot(frame)
        action = self.autonomous_strategy.decide_dialog(state)
        if isinstance(action, cw.SelectDialogIndicesAction) and len(action.indices) == 1:
            return next((ui.Label(c.title, c.point) for c in state.cards if c.index == action.indices[0]
                         and c.price == 0 and c.point), None)

    def _refresh_encounter(self, frame, state, action):
        stage, count = state.stage, state.refresh_remaining
        key = stage, count
        if (frame.page != Page.CHOICE or frame.choice != "遭遇节点" or frame.stage != stage
                or action.stage != stage or key in self._encounter_refreshes or not state.refresh_available
                or action.cards != state.cards or tuple(c.index for c in state.cards) != (0, 1)
                or not count or count < 1 or action.refresh_remaining != count):
            raise CurrencyWarsUnavailable("遭遇刷新未核实原节点、左右候选和余次")

        def same(f):
            return f.page == Page.CHOICE and f.choice == state.title and f.stage == stage

        def locate(f):
            if same(f) and key not in self._encounter_refreshes:
                current = dialog_cards.encounter(f, extended=self.inline_dialog_review)
                if current.cards == tuple(c.title for c in state.cards) and current.refresh_remaining == count:
                    return 671, 900

        return self._click_to(
            frame, locate, lambda f: key in self._encounter_refreshes and same(f)
            and f.encounter_refresh_count == count - 1, "遭遇刷新未核实扣减一次",
            attempts=1, seconds=8, before_click=lambda: self._encounter_refreshes.add(key))

    def _submit_autonomous_dialog(self, frame):
        if frame.choice == "投资环境":
            return self._run_opening_environment(frame)
        if frame.page == Page.CHOICE and frame.choice in ui.INVESTMENT_CHOICES:
            stage = frame.stage or ""
            frame = self._review_investment_strategy(frame, stage)
            if (frame.page != Page.CHOICE or frame.choice not in ui.INVESTMENT_CHOICES
                    or frame.stage not in (None, stage)):
                return frame
        if frame.choice == "补给阶段" and frame.stage and self.supply_stage not in (None, frame.stage):
            self._reset_supply()
        state = self._autonomous_dialog_snapshot(frame)
        page, stage, title = state.page, state.stage, state.title
        consumable_reward = state.consumable_item is not None or title in ui.S2_REWARD_TOOLS
        self._autonomous_step(frame, stage)
        policy = self.autonomous_strategy

        def decide(current):
            result = policy.decide_dialog(current)
            self._emit_autonomous_trace()
            return result

        if title == "补给阶段":
            if stage and self.track_reward_nodes:
                self._notify_reward(stage)
            self.supply_stage = stage or None
            self.supply_layout = frame.supply_layout or self.supply_layout or ui.SUPPLY_CENTERS

            def should_refresh(f, cards):
                current = self._autonomous_dialog_snapshot(f, supply_cards=cards)
                return isinstance(decide(replace(current, refresh_available=True)), cw.RefreshDialogAction)

            frame = self._run_supply_refresh(frame, stage, self.supply_layout, should_refresh=should_refresh)
            if frame.page != Page.CHOICE or frame.choice != title or frame.stage not in (None, stage):
                return frame
            state = self._autonomous_dialog_snapshot(frame)
            card = self.supply_pick or next((c for c in state.cards if c.selected), None)
            if card is None and not self._supply_confirm(frame):
                result = decide(replace(state, refresh_available=False))
                if isinstance(result, cw.SelectDialogIndicesAction) and len(result.indices) == 1:
                    card = next((c for c in state.cards if c.index == result.indices[0]), None)
                if card is None:
                    raise CurrencyWarsPageBlocked(frame, "未能定位唯一的补给目标卡")
            confirmed = False

            def mark_confirmed():
                nonlocal confirmed
                confirmed = True

            updated = self._choose_supply(frame, self.supply_layout, card, on_confirm=mark_confirmed)
            if updated.page in ACTIVE_PAGES and updated.choice != title:
                status = "已确认选择，待核实到账" if confirmed else "仅转场待核实"
                label = (card.title or f"未识别格{card.index}") if card else "已选卡位不明"
                log.info(f"{stage} [补给回执] {status}，选择{label}，转至{updated.page.value}")
                self._run_log.selections.append(f"{stage} 补给 {label}（{status}）")
                receipt = self._dialog_result(state, (card.title,) if card and (confirmed or card.selected) else (),
                                              confirmed)
                if confirmed and card:
                    self._expect_recruit(state, receipt)
                    if self.track_supply:
                        self._pending_supply.append((state, card))
                        self._expect_reward_items(state, card.supply_item.split("、"), receipt=receipt)
                self._supply_assets = None
                self._reset_supply()
            return updated

        if page == Page.DRAGON_BOND and self.anonymous_slots:
            # 已有可用确认时由动作直接确认。其余情况按当前帧请求唯一候选，不能重用上次的坐标。
            def select_card(f):
                current = self._autonomous_dialog_snapshot(f)
                result = decide(current)
                if isinstance(result, cw.SelectDialogIndicesAction) and len(result.indices) == 1:
                    return next((ui.Label(c.title, c.point) for c in current.cards if c.index == result.indices[0]), None)
                if (isinstance(result, cw.ClickDialogPointAction) and not current.cards
                        and result.point == current.fallback_point == ui.DRAGON_BOND_FIRST_CARD):
                    return ui.Label("羁绊卡片", result.point)
                return None

            return self._choose_dragon_bond(frame, select_card=select_card)

        if page == Page.DANCE:
            def dance_card(f, attempted):
                current = self._autonomous_dialog_snapshot(f, attempted=attempted)
                result = decide(current)
                if isinstance(result, cw.SelectDialogIndicesAction) and result.indices:
                    return next((entry for entry in f.dance_cards if entry[1] == result.indices[0]), None)
                return None

            return self._dance(frame, select_card=dance_card)

        action = decide(state)
        if isinstance(action, cw.RefreshEncounterAction):
            return self._refresh_encounter(frame, state, action)
        while isinstance(action, cw.RefreshDialogAction):
            if title not in ui.INVESTMENT_CHOICES:
                raise CurrencyWarsUnavailable("当前页面不允许投资刷新")
            frame = self._refresh_autonomous_investment(frame, state, action)
            if frame.page != page or frame.choice != title or frame.stage not in (None, stage):
                return frame
            self._autonomous_step(frame, stage)
            state = self._autonomous_dialog_snapshot(frame)
            action = decide(state)
        if isinstance(action, cw.ClickDialogPointAction) and page == Page.TREASURY:
            return self._claim_treasury(frame)

        reward = consumable_reward or title in ui.ITEM_CHOICES or "武装箱" in title or "阿哈" in title
        selected_item = None
        original_names = tuple(c.title for c in state.cards)

        def same_dialog(f):
            return f.page == page and f.stage in (None, stage) and (f.choice or page.value) == title

        def advanced(f):
            return not same_dialog(f) and f.page in ACTIVE_PAGES

        if isinstance(action, cw.SkipDialogAction):
            if consumable_reward:
                raise CurrencyWarsPageBlocked(frame, f"「{title}」未稳定识别到任何可选装备，已保留选装界面")
            if title in ui.INVESTMENT_CHOICES:
                raise CurrencyWarsPageBlocked(frame, f"「{title}」未确认可选投资或提交回执，无法确认可操作的卡位，已保留当前现场")
            if not state.can_skip:
                raise CurrencyWarsActionUnready(f"「{title}」未读到可安全点选的选项")
            return self._click_to(
                frame, lambda f: ui.point(f.find("离开", "跳过", area=(215, 250, 1720, 1005))),
                advanced, f"跳过「{title}」后未确认转场", seconds=8, attempts=1, same_view=same_dialog,
            )

        if not isinstance(action, (cw.SelectDialogIndicesAction, cw.ClickDialogPointAction)):
            raise TypeError(f"未知自主弹窗动作 {action!r}")

        if title in ui.INVESTMENT_CHOICES:
            if isinstance(action, cw.SelectDialogIndicesAction) and action.fixed_columns:
                return self._choose_investment(frame, authorization=action)
            return self._submit_autonomous_investment(frame, state, action)

        preferred = next((c for c in state.cards if isinstance(action, cw.SelectDialogIndicesAction)
                          and c.index in action.indices), None)
        if page == Page.DRAGON_BOND and preferred is not None:
            if not all(frame.dragon_bond_heading):
                raise CurrencyWarsActionUnready("双龙吟未确认羁绊选择页")
            if self.lineup and preferred.title in ui.DRAGON_BOND_NAMES:
                return self._choose_dragon_bond(frame, target=preferred.title)

        def option(f, _):
            current = self._autonomous_dialog_snapshot(f)
            if reward and (consumable_reward or selected_item) and tuple(c.title for c in current.cards) != original_names:
                return None
            if isinstance(action, cw.ClickDialogPointAction):
                if action.point in (*current.detail_points, current.fallback_point, current.claim_point):
                    return ui.Label(action.description, action.point)
                return None
            if preferred is None:
                return None
            card = next((c for c in current.cards if c.index == preferred.index and c.title == preferred.title
                         and c.effect_text == preferred.effect_text and c.price == preferred.price), None)
            if card is not None and card.point is not None:
                if title == "遭遇节点" and not can_confirm(f, card):
                    return None
                if consumable_reward and (preferred.point is None or abs(card.point[0] - preferred.point[0]) >= 35):
                    return None
                point = ui.SVAROG_LAST_CARD if page == Page.SVAROG_MODIFICATION and card.price is None else card.point
                return ui.Label(card.title, point)
            return None

        def can_confirm(f, selected):
            if title == "遭遇节点":
                if not same_dialog(f):
                    return False
                current = dialog_cards.encounter(f, extended=self.inline_dialog_review)
                return tuple((c.index, c.title) for c in current.encounter_cards) == tuple(
                    (c.index, c.title) for c in state.cards)
            if page == Page.GARDEN:
                return same_dialog(f) and self._autonomous_dialog_snapshot(f).cards == state.cards
            if reward:
                if tuple(c.title for c in self._autonomous_dialog_snapshot(f).cards) != original_names:
                    return False
            if page == Page.SVAROG_MODIFICATION:
                # 报价变化或旧付费卡仍高亮时不能提交。
                intended = 0
                for card, price in f.svarog_offers:
                    match = abs(card.point[0] - selected.point[0]) < 60
                    if match:
                        intended += 1
                        if price != 0:
                            return False
                    if not match and price != 0 and f.svarog_card_outlined(card):
                        return False
                return intended == 1
            if page == Page.DRAGON_BOND:
                label = f.dragon_bond_card(selected.text)
                return label is not None and f.dragon_bond_selected(label)
            return True

        def confirm(f):
            if consumable_reward:
                return ui.point(f.choice_confirm())
            if page == Page.DRAGON_BOND:
                return ui.point(f.dragon_bond_confirm())
            if page == Page.DRAGON_CLEANSE:
                return ui.point(f.dragon_confirm())
            if page in (Page.RANGER, Page.SVAROG_MODIFICATION, Page.GARDEN, Page.HACK):
                area = ui.BOARD_EFFECT_CONFIRM if page in (Page.GARDEN, Page.HACK) else ui.EMPLOYEE_EVENT_CONFIRM
                return ui.point(f.find("确认选择", area=area)) or (
                    ui.SVAROG_CONFIRM_POINT if page == Page.SVAROG_MODIFICATION else (1492, 599))
            area = ui.ENCOUNTER_CONFIRM if title == "遭遇节点" else ui.CHOICE_CONFIRM
            button = f.find("确认", "确认选择", "选定", "选择", area=area)
            return ui.point(button) or ((1083, 900) if title == "遭遇节点" else None)

        confirmed = False

        def mark_confirmation(_frame):
            nonlocal confirmed
            confirmed = True

        def remember_reward_selection(_frame, point):
            nonlocal selected_item
            if preferred is not None and (point == preferred.point or consumable_reward):
                selected_item = preferred.title

        if title in ui.RECRUIT_CHOICES or re.fullmatch(r"[1-5]费聘用书", title):
            return self._choose_recruit(frame, option, confirm, advanced, state)
        if page == Page.DRAGON_CLEANSE:
            return self._submit_dragon_cleanse(
                frame, option, confirm, advanced, f"「{title}」点选并确认后未转场", can_confirm=can_confirm,
            )
        updated = self._choose_single(
            frame, option, confirm, advanced, f"「{title}」点选并确认后未转场",
            can_confirm=can_confirm, on_select=remember_reward_selection if reward or page == Page.GARDEN else None,
            on_confirm=mark_confirmation,
        )
        if (consumable_reward and not selected_item and isinstance(action, cw.SelectDialogIndicesAction)
                and action.verify_inventory_gain):
            raise CurrencyWarsUnavailable(f"{stage} 选装候选未核实，停止重复操作")
        if page == Page.GARDEN:
            recruited = released = False
            if selected_item and confirmed and updated.stage == stage and stage:
                recruited, released = updated.garden_result(selected_item)
            receipt = self._dialog_result(state, (selected_item,) if selected_item else (), confirmed,
                                          recruited=(selected_item,) if recruited else (), released=released)
            if (confirmed and selected_item and stage and updated.stage in (None, stage)
                    and not (recruited or released)):
                self._recruit_events.append((receipt, None))
        elif selected_item:
            receipt = self._dialog_result(state, (selected_item,), confirmed)
            if consumable_reward:
                verify_gain = isinstance(action, cw.SelectDialogIndicesAction) and action.verify_inventory_gain
                if verify_gain:
                    if not confirmed:
                        raise CurrencyWarsUnavailable(f"{stage} 选装未核对确认输入，停止重复操作")
                    if self._consumable_reward is None:
                        # 从已打开的选装页接管，只核实本次所选装备的增量，不推断之前已扣几枚令牌。
                        self._consumable_reward = _ConsumableReward(
                            title, "", stage, None, Counter(state.inventory_items))
                return self._finish_autonomous_consumable_reward(updated, selected_item, receipt=receipt,
                                                                 verify_gain=verify_gain)
            self._expect_reward_items(state, (selected_item,), receipt=receipt)
        return updated

    def _choose_recruit(self, frame, option, confirm, advanced, state):
        """同类聘用书可以连续弹出。候选变动后不再向上一张发出确认或重复点选。"""
        title = frame.choice
        original = tuple(c.text for c in frame.recruitment_cards)
        chosen = previous = None
        confirmed = False

        def mark_confirmation(_frame):
            nonlocal confirmed
            confirmed = True

        def same_cards(f):
            return tuple(c.text for c in f.recruitment_cards) == original

        def remember(f, point):
            nonlocal chosen
            chosen = next((c.text for c in f.recruitment_cards if c.point == point), None)

        def received(f):
            nonlocal previous
            if advanced(f):
                return True
            if not chosen or f.page != Page.CHOICE or f.choice != title:
                previous = None
                return False
            names = tuple(c.text for c in f.recruitment_cards)
            settled = len(names) == len(original) and names != original and names == previous
            previous = names
            return settled

        updated = self._choose_single(
            frame, lambda f, attempt: option(f, attempt) if same_cards(f) else None, confirm, received,
            f"「{title}」选人后未确认转场", can_confirm=lambda f, _: same_cards(f), on_select=remember,
            on_confirm=mark_confirmation,
        )
        receipt = self._dialog_result(state, (chosen,) if chosen else (), confirmed)
        if chosen:
            self._expect_recruit(state, receipt)
        return updated

    def _refresh_autonomous_investment(self, frame, state, action, *, review=None):
        environment = state.title == "投资环境"

        if environment:
            group = tuple(i for g in state.groups for i in g)
            point = ui.ENVIRONMENT_REFRESH

            def remaining(f):
                return f.environment_refresh_remaining
        else:
            points = dict(zip(frame.investment_groups, frame.investment_refresh_points))
            requested = action.groups or state.refreshable_groups
            group = next((g for g in requested if g in state.refreshable_groups and g in points), ())
            point = points.get(group)

            def remaining(f):
                controls = dict(zip(f.investment_groups, f.investment_refresh_points))
                return f.investment_refresh_count(point) if controls.get(group) == point else None

        key = state.stage, "投资环境免费重选" if environment else f"投资刷新{group}"
        if key in self.deferred_operations or not group or point is None:
            raise CurrencyWarsPageBlocked(frame, f"{state.stage} {state.title} 未核对到请求的可刷新选项")
        count = remaining(frame)
        titles = tuple(frame.investment_titles())
        if not environment and state.investment_refresh_counts and dict(state.investment_refresh_counts).get(group) != count:
            raise CurrencyWarsActionUnready("投资刷新余次已变化，取消原授权")
        if not count:
            self.deferred_operations.add(key)
            self._run_log.issue(state.title, frame, f"第{group}组刷新次数未识别")
            log.warning(f"{state.stage} {state.title}组 {group} 刷新次数未核对，停止刷新该组，重新决策")
            return frame

        dispatched = False
        previous = None
        stable_frame = None
        columns = ("左栏", "中栏", "右栏")
        target = "、".join(columns[i] for i in group)
        last_reason = "刷新前未确认原牌面与刷新控件"

        def describe(names):
            return "，".join(f"{column}={name or '未识别'}" for column, name in zip(columns, names))

        if not environment:
            log.info(f"{state.stage} 投资策略刷新前：{describe(titles)}；目标={target}，剩余刷新={count}")

        def same_popup(f):
            return f.page == Page.CHOICE and f.choice == state.title and f.stage in (None, state.stage)

        def available(f):
            if (same_popup(f) and not dispatched and f.investment_groups == frame.investment_groups
                    and tuple(f.investment_titles()) == titles
                    and remaining(f) == count and not f.investment_confirm(enabled_only=True)):
                return point

        def mark_refresh():
            nonlocal dispatched, last_reason
            dispatched = True
            # 未核实扣次前不向同一组重发。其他组的刷新机会独立保留。
            self.deferred_operations.add(key)
            last_reason = "刷新已发出，尚未读取到回执"

        def changed(f):
            nonlocal previous, last_reason, stable_frame
            if not dispatched:
                if review is not None:
                    review(f, "刷新前复核", (titles, count))
                return False
            if review is not None:
                review(f, "刷新回执复核")
            if not same_popup(f):
                previous = stable_frame = None
                advanced = f.page in PLAY_PAGES and (f.page != Page.CHOICE or bool(f.choice))
                if not environment:
                    last_reason = f"当前页面为{f.choice or f.page.value}，节点={f.stage or '未识别'}"
                    log.info(f"{state.stage} 投资策略刷新复核：{last_reason}")
                return advanced
            current = tuple(f.investment_titles())
            quota = remaining(f)
            # 扣次和卡名都稳定才确认刷新。若只是交替漏字，另核实卡位，超时后仅用最新帧决策。
            stable_frame = None
            repeated = False
            if previous is not None:
                older, old_names, old_quota = previous
                if older.investment_groups == f.investment_groups:
                    repeated = old_names == current and old_quota == quota
                    if all(a == b if a and b else f.same_control(
                            f.investment_card_point(i), older, older.investment_card_point(i))
                           for i, (a, b) in enumerate(zip(old_names, current))):
                        stable_frame = f
            previous = f, current, quota
            resolve = resolve_environment if environment else resolve_investment
            issues = [f"{columns[i]}卡名未识别" for i in group if not resolve(current[i] or "")]
            issues.extend(f"未刷新{columns[i]}变化（{before} → {after or '未识别'}）"
                          for i, (before, after) in enumerate(zip(titles, current))
                          if i not in group and before and before != after)
            if quota != count - 1:
                issues.append(f"{target}余次未核对，预期 {count - 1}")
            stable = not issues and repeated and stable_frame is not None
            if not environment:
                progress = 0 if issues else (2 if stable else 1)
                last_reason = "、".join(issues) or ("已确认" if stable else "等待卡名连续两帧一致")
                log.info(f"{state.stage} 投资策略刷新复核：{describe(current)}；"
                         f"{target}余次 {count} → {quota if quota is not None else '未识别'}，"
                         f"稳定 {progress}/2，{last_reason}")
            return stable

        try:
            updated = self._click_to(frame, available, changed, f"未确认{state.title}刷新扣次或卡名稳定",
                                     seconds=DIALOG_REVIEW_SECONDS, attempts=1, before_click=mark_refresh,
                                     same_view=same_popup, receipt_seconds=DIALOG_REVIEW_SECONDS)
        except CurrencyWarsRecoverable as error:
            self.deferred_operations.add(key)
            detail = "" if environment else f"（{target}，{last_reason}）"
            latest = self.frame or frame
            if same_popup(latest) and (not dispatched or latest is stable_frame):
                self._run_log.issue(state.title, latest, f"刷新未确认{detail}，{error}")
                log.warning(f"{state.stage} {state.title}刷新未确认{detail}，暂停该组刷新，按当前牌面重新决策：{error}")
                return latest
            raise CurrencyWarsPageBlocked(latest, f"{state.stage} {state.title}刷新未确认且画面未稳定{detail}：{error}") from error
        if not same_popup(updated):
            log.info(f"{state.stage} {state.title}刷新时页面已切换，按新页面继续")
            return updated
        if not environment:
            self.deferred_operations.discard(key)
        log.info(f"{state.stage} {state.title}免费刷新组 {group}，次数 {count} → {count - 1}")
        return updated

    def _submit_autonomous_investment(self, frame, state, action, *, review=None, selected=False, on_select=None):
        if not isinstance(action, cw.SelectDialogIndicesAction) or not action.indices:
            raise CurrencyWarsActionUnready("未确认可提交的投资组")
        group = action.indices
        original = frame.investment_titles()
        original_count = frame.environment_refresh_remaining if review is not None else None
        submitted = previous_titles = None
        interrupted = False

        def authorized(f, confirming=False):
            if (f.page != state.page or f.choice != state.title or f.stage not in (None, state.stage)
                    or f.investment_groups != state.groups or group not in state.groups):
                return False
            # 缺少高亮不阻止提交，明确选到了另一组则拒绝确认。
            marked = f.investment_selected_column() if confirming else None
            return marked is None or marked in group

        def option(f, _):
            # 普通投资点卡未生效时，只能在原组、原牌面、没有选中标记和可用确认键时重选。
            if (submitted is None and authorized(f) and f.investment_titles() == original
                    and f.investment_groups == frame.investment_groups and group in f.investment_groups
                    and (not selected or (interrupted and review is None and f.investment_selected_column() is None
                                          and not f.investment_confirm(enabled_only=True)))):
                label = f.investment_card_title(group[0])
                if label and all(len(indices) == 1 for indices in state.groups):
                    return label
                return ui.Label(original[group[0]] or "投资卡牌", f.investment_card_point(group[0]))
            return None

        def allow_recheck():
            nonlocal interrupted
            interrupted = True

        def remember_selection(f, _):
            nonlocal selected, interrupted
            interrupted = False
            selected = f.investment_titles() == original
            if selected and on_select is not None:
                on_select()

        def remember_confirmation(f):
            nonlocal submitted
            submitted = f

        def enabled(f):
            if (selected and submitted is None and authorized(f, True) and f.investment_titles() == original
                    and f.investment_groups == state.groups and group in f.investment_groups):
                return f.investment_confirm(enabled_only=True)
            return None

        def advanced(f):
            nonlocal previous_titles
            if review is not None:
                if submitted is None:
                    review(f, "点击前复核", (original, original_count))
                else:
                    review(f, "提交回执复核")
            if f.page not in PLAY_PAGES:
                return False
            if f.page != Page.CHOICE or f.choice != state.title or f.stage not in (None, state.stage):
                return True
            if submitted is None:
                return False
            titles = f.investment_titles()
            changed = sum(bool(old and new and old != new) for old, new in zip(original, titles))
            if changed >= 2 or any(name is not None and name not in original for name in titles) and f.investment_layout_changed(submitted):
                settled = titles == previous_titles
                previous_titles = titles
                return settled
            previous_titles = None
            return False

        updated = self._choose_single(
            frame, option, lambda f: ui.point(enabled(f)), advanced, f"「{state.title}」确认后未转场",
            seconds=10, retry_after=4, ready_confirm=enabled, on_confirm=remember_confirmation,
            on_select=remember_selection, on_select_interrupted=allow_recheck,
        )
        names = "、".join(original[i] if i < len(original) and original[i] else "未识别" for i in group)
        selected_names = tuple(original[i] for i in group if i < len(original) and original[i]) if selected else ()
        self._dialog_result(state, selected_names, submitted is not None)
        if submitted is not None:
            # 本局的投资记录取决于确认回执，与是否采集整批说明文字无关。
            if record := getattr(self.autonomous_strategy, "record_investment", None):
                record(state, group)
            self._run_log.selections.append(f"{state.stage} {state.title} {names}")
            for index in group:
                if index < len(original):
                    self._record_affix_change(original[index])
        else:
            self._run_log.selections.append(f"{state.stage} {state.title} {names}（转场待核实）")
            self._run_log.issue("投资回执", self.frame, f"{names} 仅确认转场")
            log.warning(f"{state.stage} [投资回执] 仅转场，{names}待核实，不计入已获得投资")
        log.info(f"{state.stage} [投资回执] {names}，可读{sum(bool(t) for t in original)}/{len(original)}，"
                 f"选中={selected}，提交确认={submitted is not None}，当前页面={updated.page.value}")
        return updated

    @staticmethod
    def _intro_affix_status(slots):
        position = slots.index("吸星魔王")
        missing = [i + 1 for i, name in enumerate(slots) if i > position and name is None]
        total = len(ui.absorber_active_affixes(slots))
        detail = (f"吸星魔王位于第{position + 1}位，忽略左侧{len(slots) - total}条词缀，"
                  f"生效词缀识别{total - len(missing)}/{total}")
        if missing:
            detail += "，" + "、".join(f"第{i}位" for i in missing) + "未识别"
        return detail

    def _review_intro_affixes(self, frame):
        """只保留单帧结果。左侧漏读时须连续两帧核实吸星魔王的位置和完整的生效清单。"""
        expected = self.enemy_affixes.expected
        end = self._dialog_review_deadline()
        settle_at = time.monotonic() + INTRO_AFFIX_SETTLE_SECONDS
        best = ()
        best_slots = None
        active = previous_active = None
        previous = None
        reason = "达到重读上限"
        for attempt in range(MAX_DIALOG_REREADS + 1):
            progress = ""
            if frame.page == Page.REVEAL and frame.reveal_kind == "开局预览":
                names, slots = frame.reviewed_intro_affixes(expected) if expected != 0 else ((), None)
                candidate = None
                if expected and "吸星魔王" in names:
                    if slots is None:
                        progress = "吸星魔王位置未核实"
                    else:
                        progress = self._intro_affix_status(slots)
                        effective = ui.absorber_active_affixes(slots)
                        if None not in effective:
                            # 左侧侵蚀仍生效，不能再用生效清单长度推断吸星魔王的位置。
                            candidate = slots.index("吸星魔王"), effective
                            if len(names) == expected or candidate == previous_active:
                                best, best_slots, active = names, slots, effective
                                break
                            progress += "，等待下一帧确认"
                elif len(names) == expected:
                    best, best_slots, active = names, None, names
                    break
                previous_active = candidate
                if len(names) >= len(best):
                    best, best_slots = names, slots if "吸星魔王" in names else None
                if expected is None and names and names == previous == best and time.monotonic() >= settle_at:
                    reason = "数量未知，连续两帧一致"
                    break
                previous = names
            elif frame.page in (Page.UNKNOWN, Page.CONFLICT):
                previous = previous_active = None
            else:
                reason = "已离开开局预览"
                break
            if attempt == MAX_DIALOG_REREADS:
                break
            remaining = end - time.monotonic()
            if remaining <= INTRO_AFFIX_INTERVAL:
                reason = "复核超时"
                break
            progress = progress or f"已读{len(best)}条"
            if not best or expected is not None and len(best) < expected:
                self._run_log.issue("开局词缀", frame, progress, attempt=attempt)
            log.info(f"[开局词缀] {progress}，整屏重读 {attempt + 1}/{MAX_DIALOG_REREADS}")
            time.sleep(INTRO_AFFIX_INTERVAL)
            try:
                frame = self._observe(until=end)
            except CurrencyWarsReadTimeout:
                self._check_budget()
                reason = "复核超时"
                break

        self.enemy_affixes = EnemyAffixes(expected, best, active)
        count = expected if expected is not None else "未知"
        summary = f"[开局词缀] 名称识别={len(best)}/{count}"
        if best_slots:
            titles = " ".join(f"第{i}位={name or '未知'}" for i, name in enumerate(best_slots, 1))
            summary += f"，{titles}，{self._intro_affix_status(best_slots)}"
        else:
            titles = "、".join(best) or ("无" if expected == 0 else "未识别")
            summary += f"，从左到右={titles}"
        if active is not None:
            if not self.enemy_affixes.complete:
                summary += "，连续两帧一致"
            log.info(summary + (f"，当前生效={'、'.join(active)}" if best_slots else ""))
        else:
            self._run_log.issue("开局词缀", frame, f"{summary} {reason}")
            log.warning(f"{summary}，{reason}，生效清单未核全，仅保留已识别名称")
        self._decide_opening_restart(active)
        return frame

    def _advance_reveal(self, frame):
        previous = frame.reveal_kind
        if (previous == "开局预览" and self.enemy_affixes.opening is None
                and (self.track_enemy_affixes or self._dangerous_affixes)):
            frame = self._review_intro_affixes(frame)
            if frame.page != Page.REVEAL or frame.reveal_kind != previous:
                return frame
        return self._click_to(
            frame, lambda f: ui.point(f.reveal_button()),
            lambda f: f.page in PLAY_PAGES and (f.page != Page.REVEAL or f.reveal_kind != previous),
            f"{previous}未确认转场", seconds=16,
        )

    def _play_step(self, frame):
        page = frame.page
        if page != Page.TEA and page in ACTIVE_PAGES:
            self.tea_menu_fallback = None
        if page == Page.MODES:
            if self.verify_saved_mode and frame.unfinished_match and frame.menu_mode not in ui.MODE_NAMES:
                raise CurrencyWarsUnavailable("未确认未完成对局的博弈模式，已保留原存档")
            expected_mode = self.mode if self.mode_confirmed else None
            if (frame.unfinished_match and frame.menu_mode is not None
                    and (expected_mode is None or frame.menu_mode == expected_mode)):
                return self._resume_saved_match(frame, expected_mode=expected_mode)
            return self._go_back(frame, Page.HOME)
        if page == Page.END_MATCH_CONFIRM:
            return self._cancel_end_match(frame)
        if page == Page.RANK:
            return self._go_back(frame, Page.MODES)
        if page in (Page.REWARD_RECEIPT, Page.REWARD_LIMIT):
            return self._homepage(frame)
        if page == Page.BOARD:
            return self._prepare(frame)
        if page == Page.EMPTY_FRONT:
            return self._click_to(
                frame, lambda f: ui.point(f.empty_front_confirm()),
                lambda f: f.page in PLAY_PAGES - {Page.EMPTY_FRONT},
                "未确认返回棋盘重新部署前台", seconds=5, attempts=2,
            )
        if page == Page.BENCH_FULL:
            return self._free_reward_slot(frame)
        if page == Page.SHOP:
            # 奖励节点有时自动展开商店，先回棋盘重新读阵容和余额。稳定的商品先记下，备战时不必再开一次。
            frame = self._remember_open_shop(frame)
            if frame.page != Page.SHOP:
                return frame
            return self._close_shop(frame)
        if page == Page.TIMED_SHOP:
            return self._expect(lambda f: f.page in PLAY_PAGES - {Page.TIMED_SHOP}, 65,
                                "限时商店结束后未确认货币战争页面")
        if page == Page.RAIL_SHOP:
            return self._rail_shop(frame)
        if page == Page.BLACK_MARKET:
            return self._dismiss_event_overlay(
                frame, lambda f: (12, 12), lambda f: f.page in PREP_OVERLAYS - {page} or f.page == Page.BOARD,
                "关闭黑市商店后未确认返回备战",
            )
        if page in (Page.DETAIL, Page.PARTNER_DETAIL):
            return self._close_detail(frame)
        if page == Page.EQUIPMENT:
            return self._close_equipment(frame)
        if page == Page.INVENTORY_CRAFT:
            if self._pending_equipment:
                raise CurrencyWarsUnavailable("合成已有待核实输入，保留现场")
            return self._close_inventory_craft(frame)
        if page == Page.BATTLE:
            return self._watch_battle(frame)
        if page == Page.CHOICE:
            return self._choose(frame)
        if page == Page.TREASURY:
            return self._claim_treasury(frame)
        if page == Page.DANCE:
            return self._dance(frame)
        if page == Page.RANGER:
            return self._appoint_ranger(frame)
        if page == Page.SVAROG_MODIFICATION:
            return self._choose_special_event(frame)
        if page == Page.DRAGON_CLEANSE:
            return self._choose_dragon_cleanse(frame)
        if page == Page.DRAGON_BOND:
            return self._choose_dragon_bond(frame)
        if page == Page.PREP_COLLAPSED:
            return self._click_to(
                frame, lambda f: ui.point(f.collapsed_preparation) if f.stage == frame.stage else None,
                lambda f: f.page in PREP_OVERLAYS - {page} and f.stage in (None, frame.stage),
                "未确认展开待选择的备战弹层", seconds=8, attempts=1,
            )
        if page in (Page.GARDEN, Page.HACK):
            return self._choose_board_effect(frame)
        if page == Page.HALO_TIP:
            return self._click_to(
                frame, lambda f: (125, 170) if f.page == Page.HALO_TIP else None,
                lambda f: f.page in PLAY_PAGES - {Page.HALO_TIP},
                "未确认重选主角光环提示的转场", seconds=10, attempts=2,
            )
        if page == Page.HALO_INFO:
            tip_area = (640, 164, 1360, 260)
            if frame.has("前往重选", area=tip_area, contains=True):
                return self._click_to(
                    frame, lambda f: ui.point(f.find("前往重选", area=tip_area, contains=True)),
                    lambda f: f.page == Page.HALO_INFO and not f.has("前往重选", area=tip_area, contains=True)
                    or f.page == Page.BOARD,
                    "未确认关闭光环详情内的教学文字", seconds=10, attempts=2,
                )
            return self._click_to(
                frame, lambda f: (1862, 65) if f.page == Page.HALO_INFO else None,
                lambda f: f.page == Page.BOARD or f.page in PREP_OVERLAYS - {Page.HALO_INFO},
                "未从主角光环与奇遇详情返回备战", seconds=10, attempts=2,
            )
        if page == Page.HALO:
            return self._halo(frame)
        if page == Page.HALO_DETAIL:
            return self._close_halo_detail(frame)
        if page == Page.HALO_REPLACE:
            return self._cancel_halo_replacement(frame)
        if page == Page.HALO_MENTOR:
            return self._halo_mentor(frame)
        if page == Page.TEA:
            return self._tea(frame)
        if page in (Page.NODE_RESULT, Page.MATCH_RESULT):
            return self._result_page(frame)
        if page == Page.CONFIRM_FIGHT:
            if (self.held_deployment or self._held_layout is not None or self._move_dialog_slots
                    or self._pending_move_check or self.deployment_moves):
                raise CurrencyWarsUnavailable("调位尚未核实，停止确认出战并保留现场")
            return self._click_to(
                frame, lambda f: ui.point(f.find("确认", area=(780, 605, 1280, 830)))
                if f.page == Page.CONFIRM_FIGHT else None,
                lambda f: f.page in (Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT),
                "出战确认后未进入战斗", seconds=22, before_click=self._mark_battle_entry,
            )
        if page == Page.REVEAL:
            return self._advance_reveal(frame)
        recoverable = PLAY_PAGES | {Page.HOME, Page.CONFIRM_FIGHT, Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT}
        return self._expect(lambda f: f.page in recoverable, 20, f"货币战争页面未确认（{page.value}）")

    def get_reward(self, frame):
        """按红点检测进入积分奖励页并通过游戏自带「一键领取」领奖，完成后返回首页并核对积分。"""
        log.info("开始领取奖励")
        claimed = False
        opened_weekly = frame.page == Page.WEEKLY
        try:
            if not opened_weekly:
                if frame.page != Page.HOME:
                    frame = self._homepage(frame)
                if self.find_control(
                    RED_EXCLAMATION_MARK, "image", 0.9,
                    crop=HOME_REWARD_CROP, max_retries=3, retry_delay=0.5,
                ):
                    if self.click_control("积分", "text", crop=HOME_REWARD_CROP, include=True):
                        time.sleep(0.5)
                        opened_weekly = True
                    else:
                        self._run_log.issue("领奖入口", frame, "有积分红点但未能进入")
                        log.warning("检测到积分红点，但未能点击进入积分奖励页")
            if opened_weekly:
                claimed = claim_weekly_reward(
                    on_receipt=lambda image: self._notify("货币战争奖励已领取", NotificationLevel.ALL, image),
                    on_issue=lambda reason, image: self._run_log.issue("周期领奖", None, reason, image=image),
                )
        except (CurrencyWarsTerminalError, *FATAL_GAME_ERRORS):
            raise
        except Exception as error:
            self._run_log.issue("周期奖励", self.frame, error)
            log.warning(f"货币战争周期奖励待核对：{error}")
            frame = self.frame or frame
        if opened_weekly or frame.page != Page.HOME:
            try:
                frame = self._homepage(self._observe())
            except (CurrencyWarsTerminalError, *FATAL_GAME_ERRORS):
                raise
            except Exception as error:
                self._run_log.issue("领奖返回", self.frame, error)
                log.warning(f"领奖后返回货币战争首页待核对：{error}")
                frame = self.frame or frame
        score = self._read_weekly_score(frame)
        return frame, score, claimed

    def _read_weekly_score(self, frame):
        """在首页读取本周积分；达到上限且未跨周时记录完成时间。"""
        observed_at = datetime.now().timestamp()
        score = None
        if frame.page == Page.HOME:
            score = frame.ratio(ui.HOME_POINTS)
            if score is None:
                self._run_log.issue("首页积分", frame, "整屏未识别积分，复核积分区域")
                raw = self.read_score_text(HOME_SCORE_CROP)
                if isinstance(raw, str) and raw:
                    parts = raw.replace("／", "/").replace(" ", "").split("/")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        left, right = int(parts[0]), int(parts[1])
                        if 0 <= left <= right and right > 0:
                            score = (left, right)
        elif frame.page == Page.WEEKLY:
            score = frame.ratio(ui.WEEKLY_SCORE)
        self.weekly_score = score
        if score is None:
            self._run_log.issue("周积分", frame, "未识别到积分")
            log.warning("未识别到货币战争积分")
            return None
        log.info(f"货币战争积分：{score[0]}/{score[1]}")
        if score[0] == score[1] and not Date.is_next_mon_x_am(observed_at, cfg.refresh_hour):
            try:
                cfg.save_timestamp("currencywars_timestamp")
            except OSError as error:
                log.warning(f"货币战争周积分已达标，写入完成时间失败：{error}")
        return score

    def _check_weekly_reward(self, frame):
        """领取可用周期奖励并检查本周积分；局部领奖异常不阻断积分记录与后续任务。"""
        self.weekly_score = None
        self._check_budget()
        try:
            return self.get_reward(frame)
        except (CurrencyWarsTerminalError, *FATAL_GAME_ERRORS):
            raise
        except Exception as error:
            log.warning(f"货币战争周期奖励待核对：{error}")
            return self.frame or frame, self.weekly_score, False

    def _set_strategy_for_mode(self, mode, *, confirmed=None):
        selected = self.configured_strategy
        if selected is None:
            return
        if mode not in ui.MODE_NAMES:
            raise CurrencyWarsUnavailable("博弈模式未确认，停止绑定策略并保留当前对局")
        configured = load_strategy(selected)
        self.verify_saved_mode = getattr(configured, "VERIFY_SAVED_MODE", False) is True
        if confirmed is None:
            confirmed = self.mode_confirmed and mode == self.mode
        binding = cw.StrategyBinding(selected, self.requested_mode or mode, mode if confirmed else None,
                                     confirmed, self._match_id)
        previous = self.binding
        changed = previous and (previous.strategy_id, previous.mode) != (selected, mode)
        if self._guide_capabilities is not None:
            if previous and not changed and previous.match_id == self._match_id:
                self.binding = binding
                return selected
            for name, value in self._guide_capabilities.items():
                setattr(self, name, value)
            self._guide_capabilities = None
        if changed:
            if self.autonomous_strategy is not None:
                self.autonomous_strategy.reset_match()
            self._clear_match_evidence()
        profile = getattr(configured, "MODE_PROFILES", {}).get(mode)
        factory = getattr(configured, "AUTONOMOUS_STRATEGY", None)
        if changed or self.autonomous_strategy is None or self.autonomous_strategy.strategy_id != selected:
            if factory is None:
                self.autonomous_strategy = None
            elif getattr(configured, "MODE_AWARE", False):
                self.autonomous_strategy = factory(binding)
            else:
                self.autonomous_strategy = factory()
        if self.requires_autonomous_strategy and self.autonomous_strategy is None:
            raise CurrencyWarsUnavailable(f"策略 {selected} 缺少自主决策实例，已停止绑定")
        self.binding = binding
        if options := getattr(configured, "MODE_FRAME_OPTIONS", None):
            self.frame_options = options.get(mode, type(self).frame_options)
            for name in ("review_names", "verify_gear_icons", "read_inventory_cells", "verify_opening_cards"):
                value = getattr(self.frame_options, name, None)
                setattr(self, name, getattr(type(self), name) if value is None else value)
            for name in ("track_battle_health", "allow_partial_shop", "track_supply"):
                setattr(self, name, getattr(self.autonomous_strategy, name, getattr(type(self), name)))
        if profile is None:
            self.lineup = getattr(configured, "LINEUP", None)
            self.equipment_focus = getattr(configured, "EQUIPMENT_FOCUS", None)
        else:
            title, lineup, focus = profile
            if self.lineup is not lineup:
                log.info(f"{configured.DISPLAY_NAME} 在此模式使用「{title}」")
            self.lineup, self.equipment_focus = lineup, focus
        return selected

    def start(self, *, weekly=False, resume=False, loop=False):
        """开始或接管一局，或在同一个总时限内处理本周积分奖励。循环入口跨调用保留局号。"""
        configured = cfg.get_value("currencywars_strategy", registry.DEFAULT_STRATEGY)
        try:
            selected = registry.resolve_strategy(configured)
        except ValueError as exc:
            raise CurrencyWarsError(str(exc)) from exc
        if get_ui_profile(cfg).name != "pc_1080":
            raise CurrencyWarsError("货币战争 S2 目前需要简体中文 PC 游戏界面")
        mode = cfg.currencywars_type
        if mode not in ("normal", "overclock") or cfg.currencywars_rank_difficulty not in (
                "lowest", "current", "highest", registry.PROMOTION_CAP_DIFFICULTY):
            raise CurrencyWarsError("货币战争模式或职级难度配置无效")
        if configured in registry.LEGACY_STRATEGIES:
            label = registry.STRATEGY_NAMES[selected]
            try:
                cfg.set_value("currencywars_strategy", selected)
            except Exception as error:
                log.warning(f"货币战争旧策略 {configured} 保存失败，本次使用「{label}」（{selected}）。{error}")
            else:
                log.info(f"货币战争旧策略 {configured} 已自动迁移为「{label}」（{selected}）")
        self.configured_strategy = selected
        self.lowest_difficulty = cfg.currencywars_rank_difficulty == "lowest"
        self.requested_mode = mode
        # 同一实例再次接管时，等存档实读后再决定是否丢弃此前已确认的运营历史。
        existing = self.binding
        retain = (existing and existing.strategy_id == selected and existing.confirmed
                  and self.result is None and self.verify_saved_mode)
        active_strategy = self._set_strategy_for_mode(existing.mode if retain else mode, confirmed=bool(retain))
        log.hr(f"准备货币战争·入画奇航 ({active_strategy})", "0")
        started = time.monotonic()
        self._begin_run_log(selected, mode, weekly, resume, loop)
        limit = task_limit_seconds(cfg.get_value("currencywars_time_limit"))
        self.deadline = None if limit is None else started + limit
        log.info("货币战争总时限：不限" if limit is None else f"货币战争总时限：{limit // 60} 分钟")
        self.weekly_score = None
        self.mode = mode
        self.mode_confirmed = False
        if self.autonomous_strategy is not None:
            self._start_match_sent = False
            if self.result is not None:
                self._reset_match_state()
        self.result = None
        self.screenshot = None
        matches = 0
        claimed = False
        try:
            with screenshot_retry_timeout(CAPTURE_SECONDS):
                frame = self._observe()
                if (resume and self.verify_saved_mode
                        and (frame.page in (Page.BOARD, Page.INVENTORY_CRAFT, Page.HALO, Page.SHOP, Page.PREP_COLLAPSED)
                             or self._can_resume_reward(frame)
                             or self._saved_reveal_ready(frame)
                             or self._choice_board_return(frame) is not None
                             or self._garden_board_return(frame) is not None
                             or self._node_result_ready(frame)
                             or self._native_exit_prompt(frame))):
                    frame = self._resume_from_live_board(frame)
                score = None
                if weekly and not self._can_take_over(frame, resume=resume):
                    frame = self._enter_with_recovery(frame, resume=resume, weekly_entry=True, loop=loop)
                    if frame is None:
                        self._save_failure("暂未确认可进入的货币战争对局，保留当前游戏画面")
                        return False
                    if frame.page in (Page.HOME, Page.WEEKLY) and self.result is None:
                        frame, score, claimed = self._check_weekly_reward(frame)
                while matches < (MAX_WEEKLY_MATCHES if weekly else 1):
                    if weekly:
                        if score is None and matches or score is not None and score[0] == score[1]:
                            break
                    if matches:
                        self._begin_run_log(selected, mode, weekly, resume, loop)
                    previous_result = self.result, self.screenshot
                    if matches:
                        self.result = self.screenshot = None
                        self.mode = mode
                        self.mode_confirmed = False
                        self._start_match_sent = False
                        self._reset_match_state()
                        self._set_strategy_for_mode(mode)
                    took_over = self._can_take_over(frame, resume=resume)
                    if took_over:
                        if self.verify_saved_mode and not self.mode_confirmed:
                            raise CurrencyWarsUnavailable("当前局内画面无法确认博弈模式，已保留现场，请从存档入口继续")
                        log.info(f"从「{frame.choice or frame.page.value}」接管当前货币战争对局")
                    elif self.result is None:
                        match_number = (self._loop_matches if loop else matches) + 1
                        log.info(f"货币战争第 {match_number} 局")
                        entered = None
                        try:
                            entered = self._enter_with_recovery(frame, resume=resume, loop=loop)
                        finally:
                            if entered is None and self.result is None:
                                self.result, self.screenshot = previous_result
                        if entered is None:
                            if loop:
                                raise CurrencyWarsUnavailable("未确认进入货币战争对局，已停止循环并保留现场")
                            self._save_failure("暂未确认可进入的货币战争对局，保留当前游戏画面")
                            break
                        frame = entered
                    if self.verify_saved_mode:
                        if not self.mode_confirmed or self.mode not in ui.MODE_NAMES:
                            raise CurrencyWarsUnavailable("未确认当前对局的博弈模式，已保留当前画面")
                        self._set_strategy_for_mode(self.mode, confirmed=True)
                    matches += 1
                    if loop:
                        self._loop_matches += 1
                    # 对局内读推荐攻略（配置开关启用时）：推荐攻略只在「对局内书本图标」面板里，
                    # 按当前阵容动态推荐。首页「攻略大全」是另一个面板（只有热门榜），读不到推荐。
                    # 开新局时挂 pending，等 _play 第一次进入备战页(1-1，还没买卡)时读并覆盖阵容。
                    # 接管/续局阵容已成型，不换攻略。
                    # 用 _start_match_sent 而非 took_over：从首页/模式菜单恢复 1-1 存档时
                    # took_over 还是 False，但 _enter_with_recovery 走的是 _resume_saved_match，
                    # 只有真点「开始对局」才会置 _start_match_sent=True。
                    self._inmatch_guide_pending = self._inmatch_guide_enabled() and self._start_match_sent
                    source = "直接接管" if took_over else "新开局" if self._start_match_sent else "继续存档"
                    state = "沿用本实例已确认记录" if self.autonomous_strategy and not self._start_match_sent else "重置"
                    self._run_log.entry = f"{source}，策略={self.configured_strategy}，模式={self.mode}，局内状态={state}"
                    log.info(f"[对局初始化] {self._run_log.entry}")
                    frame = self._play_with_restarts(frame)
                    if self.result is None:
                        self._run_log.issue("对局结算", frame, "胜负未确认")
                        if loop:
                            raise CurrencyWarsUnavailable("已离开货币战争对局，整局胜负未确认，已停止循环并保留现场")
                        log.warning("已离开对局，整局胜负仍待核对")
                    self._run_log.finish({True: "胜利", False: "战败", None: "胜负待核对"}[self.result])
                    frame, latest_score, just_claimed = self._check_weekly_reward(frame)
                    claimed = claimed or just_claimed
                    if weekly and latest_score is not None and score == latest_score and latest_score[0] < latest_score[1]:
                        log.warning("对局已结算但周积分未增加")
                        break
                    score = latest_score
                success = self.result is True
                if weekly:
                    success = score is not None and score[0] == score[1]
                if claimed and cfg.currencywars_bonus_enable:
                    self._check_budget()
                    try:
                        self.process_ornament()
                    except Exception as error:
                        log.warning(f"货币战争已结算，饰品快速提取未完成：{error}")
                if matches:
                    message = "货币战争已完成" if success else "货币战争未完成"
                    self._notify(
                        message, NotificationLevel.ALL if success or self.result is True else NotificationLevel.ERROR,
                        self.screenshot,
                    )
                return success
        except CurrencyWarsTerminalError as exc:
            self._record_terminal_failure(exc)
            raise
        except RunStopRequested:
            self._run_log.finish("用户主动停止")
            raise
        except FATAL_GAME_ERRORS as exc:
            self._run_log.finish(f"游戏异常 {type(exc).__name__} {exc}")
            raise
        except Exception as exc:
            if loop:
                error = CurrencyWarsUnavailable(f"货币战争运行异常，已停止循环并保留现场：{exc}")
                self._record_terminal_failure(error)
                raise error from exc
            self._run_log.finish(f"{type(exc).__name__} {exc}")
            log.warning(f"货币战争暂未完成：{exc}")
            self._save_failure(str(exc))
            return False
        finally:
            self._run_log.finish("运行中断或未进入对局" if not self._run_log.stage else "对局未完成")
            log.info(f"货币战争已尝试 {matches} 局，耗时 {time.monotonic() - started:.0f} 秒")
            self.deadline = None
            self.frame = None
            self.screenshot = None

    def _record_terminal_failure(self, error):
        if (not getattr(error, "observation_failed", False) and not isinstance(error, CurrencyWarsBudgetExceeded)):
            self._run_log.issue("任务终止", getattr(error, "frame", None) or self.frame, error)
        self._run_log.finish(f"{type(error).__name__} {error}")
        log.warning(f"货币战争本次运行结束：{error}")
        if error.screenshot is None:
            error.screenshot = self._save_failure(str(error))

    def _save_failure(self, error):
        try:
            with screenshot_retry_timeout(0):
                return save_error_screenshot(log, error=error)
        except Exception as error:
            log.warning(f"货币战争错误截图无法写入：{error}")

    @staticmethod
    def _notify(message, level, screenshot):
        try:
            Base.send_notification_with_screenshot(message, level, screenshot)
        except Exception as exc:
            log.warning(f"货币战争通知发送失败：{exc}")

    def process_ornament(self):
        instance_name = cfg.instance_names["饰品提取"]
        # 使用培养目标的副本配置（如果启用）
        try:
            if cfg.build_target_enable:
                from tasks.daily.buildtarget import BuildTarget
                target_instances = BuildTarget.get_target_instances()

                for target_type, target_name in target_instances:
                    # 精确匹配副本类型
                    if target_type == "饰品提取":
                        log.info(f"使用培养目标副本: {target_name}")
                        instance_name = target_name
                        break
        except Exception as e:
            log.error(f"获取培养目标副本失败: {e}")

        log.hr(f"开始位面饰品快速提取 - {instance_name}", 2)
        screen.change_to("guide3")

        instance_type_crop = (262.0 / 1920, 289.0 / 1080, 422.0 / 1920, 624.0 / 1080)
        if not self.click_control("饰品提取", "text", crop=instance_type_crop):
            log.info("前往饰品提取失败，结束任务")
            return False
        time.sleep(1)

        extract_crop = (691 / 1920, 285 / 1080, 970 / 1920, 139 / 1080)
        if not self.click_control("前往提取", "text", crop=extract_crop):
            log.info("前往饰品提取失败，结束任务")
            return False
        time.sleep(1)

        instance_name_crop = (616 / 1920, 418 / 1080, 889 / 1920, 416 / 1080)
        has_found = False
        max_drags = 5
        for page in range(max_drags + 1):
            if self.click_control(("提取"), "min_distance_text", crop=instance_name_crop, include=True, source=instance_name, source_type="text", position="right"):
                has_found = True
                break
            if page == max_drags:
                break
            if not self.drag_list((1100 / 1920, 770 / 1080), (1100 / 1920, 470 / 1080), crop=instance_name_crop, duration=1.0):
                return False
            # 等待界面完全停止
            time.sleep(1)
        if not has_found:
            log.info("未找到指定副本，结束任务")
            self._press_key("esc")
            return False

        result = self.find_control("./assets/images/share/power/trailblaze_power/button.png", "image", 0.9, max_retries=10)
        if result and self.mouse_action(result, action="down"):
            try:
                time.sleep(0.5)
                target = self.find_control("./assets/images/share/power/trailblaze_power/plus.png", "image", 0.9)
                moved = bool(target and self.mouse_action(target, action="move"))
                if moved:
                    time.sleep(0.5)
            finally:
                # 清理已按下的按钮，不经过会因停止指令抛出的输入卡点。
                try:
                    released = self.release_mouse()
                except Exception as error:
                    log.warning(f"饰品提取滑块释放失败：{error}")
                    released = False
            if moved and released and self.click_control(
                    "./assets/images/zh_CN/base/confirm.png", "image", 0.9, max_retries=10):
                log.info("饰品提取完成，返回主界面")
                time.sleep(1)
                self._press_key("esc")
                time.sleep(1)
                self._press_key("esc")
                if screen.check_screen("guide3"):
                    return True

        log.info("饰品提取失败，返回主界面")
        time.sleep(1)
        self._press_key("esc")
        time.sleep(1)
        self._press_key("esc")
        return False
