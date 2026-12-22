"""货币战争 S2 流萤击破队。用已经观察到的棋盘计算决策，实际操作交给对局执行器。"""

from __future__ import annotations
from collections import Counter
from enum import Enum
from functools import cached_property
from PIL import Image
from dataclasses import replace, dataclass
from itertools import combinations, product
import re
import cv2
import numpy as np
import time
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_driver import (
    DEFENSE, Equipment, EquipmentOption, OPENING, SPEED,
    BACK_LEAD, Board as UpstreamBoard, COMBO_SUPPORT, CORE, COSTS, EVERNIGHT, HEALERS,
    HIGH_HEALERS, HIGH_SUSTAIN, Lineup, Move, Offer, Point, S2_SUPPLY_COSTS as SUPPLY_COST, SPECIAL, SUSTAIN, Slot, Unit,
    PROJECTORS, Zone, _copies_short, _merge_ready, _owned, _progress,
)
from tasks.weekly.currency_wars_strategies._facts import empty_slot as _empty
from tasks.weekly.currency_wars_strategies._autonomous import AutonomousRunner
from tasks.weekly.currency_wars_strategies._run_log import ShopReceipt, measured
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_catalog import (
    DEFAULT_STRATEGY, HIGH_FIREFLY, LEGACY_STRATEGIES, PROMOTION_CAP_DIFFICULTY, STRATEGY_NAMES,
    resolve_strategy,
)
from tasks.weekly.currency_wars_driver import EQUIPMENT_SPREAD_HP
from tasks.weekly.currency_wars_s2_card_catalog import resolve_environment, resolve_halo, resolve_investment
from logging import DEBUG
from tasks.base.task_steps import FATAL_GAME_ERRORS
from module.notification.notification import NotificationLevel
from module.config import cfg
from utils.game_options import game_option_enabled
from module.config.platform import get_ui_profile
from module.logger import log
from utils.pause import RunStopRequested
from time import perf_counter
from module.screen import screen
from module.automation.automation import screenshot_retry_timeout
from tasks.weekly.currency_wars_ui import (
    AHA_EQUIPMENT_REWARD, Area, CARD_COST_PALETTE, DETAIL_NAME, DETAIL_ROLE, EMPLOYEE_NAME, EQUIPMENT_REWARD,
    EXPANDED_INVENTORY_COLUMNS as INVENTORY_COLUMNS, HALO_RISKS, Label, Page,
    EQUIPMENT_BASIC, OBSERVED_ITEMS, WEAPON_BOXES,
)
from tasks.weekly.currency_wars_strategies._workflow import (
    StrategyRunner as SharedExecutor, ACTION_POLL, AUTO_RETRY_SECONDS, BATTLE_SECONDS, BOARD_PAGES, BOSS_STAGES, BOX_HOLD, CAPTURE_SECONDS, CurrencyWarsActionUnready,
    CurrencyWarsBenchBlocked, CurrencyWarsDuplicateUnit, CurrencyWarsEquipmentReplan,
    CurrencyWarsError, CurrencyWarsPageBlocked,
    CurrencyWarsReadTimeout, CurrencyWarsReceiptTimeout, CurrencyWarsRecoverable,
    CurrencyWarsTerminalError, CurrencyWarsUnavailable, DangerousOpening,
    DANCE_CARD_SECONDS, DANCE_CONFIRM_SECONDS, DANCE_SECONDS, DEFAULT_HALO_REFRESHES,
    DEFAULT_OPENING_RECRUITMENT, EMBLEM_PREFERENCES, EVENT_RISKS, EXPERIENCE_LATE_SECONDS, EXPERIENCE_PER_PURCHASE, HALO_EXIT_PAGES,
    HALO_FOLLOWUP_SECONDS, IDENTITY_PORTRAIT_SCORE, IDENTITY_SETTLE_SECONDS, IDENTITY_STABLE_DIFF,
    INVESTMENT_BLACKLIST, INVESTMENT_RESTRICTIONS, INVESTMENT_WHITELIST, investment_text,
    MATCH_UNIDENTIFIED_SECONDS, MAX_AUTO_ATTEMPTS,
    MAX_CAPTURE_ATTEMPTS, MAX_SETTLEMENT_PAGES, MAX_WEEKLY_MATCHES, MOVE_INTERRUPTS, NEUTRAL_ENVIRONMENTS, PLAY_PAGES,
    POINTER_REST, POINTER_SETTLE_SECONDS, PROMOTION_CAP_ENEMY_RANK, PurchasedCard,
    REWARD_CHOICES, REWARD_PAGES, ReserveSaleAttempt, SAFE_BENEFITS, SHOP_FORCED_REFRESH_SECONDS,
    SUPPLY_ITEMS, SlotIdentity, task_limit_seconds,
)


FIREFLY_HEALERS = HIGH_HEALERS - {EVERNIGHT}
FIREFLY_SUSTAIN = HIGH_SUSTAIN - {EVERNIGHT}


@dataclass(frozen=True)
class Board(UpstreamBoard):
    first_boss: str = "1-9"
    break_formation_established: bool = False
    recent_loss: int = 0
    firefly_core_gear_ready: bool = False
    firefly_full_set: bool = False
    cheer_active: bool = False
    xueyi_has_storm: bool = False
    needs_survival_gear: bool = False
    consecutive_losses: int = 0
    sold_transition: frozenset[str] = frozenset()
    xueyi_storm_count: int = 0
    firefly_worn_goals: tuple[str, ...] = ()

    @property
    def core(self) -> str:
        return self.lineup.core if self.lineup else CORE

    @property
    def healers(self):
        if self.core == "流萤":
            return FIREFLY_HEALERS
        return HIGH_HEALERS if self.lineup else HEALERS

    @property
    def sustain(self):
        if self.core == "流萤":
            return FIREFLY_SUSTAIN
        return HIGH_SUSTAIN if self.lineup else SUSTAIN

    @property
    def units(self) -> tuple[Unit, ...]:
        return tuple(slot.unit for slot in self.slots if slot.unit is not None)

    @property
    def field(self) -> tuple[Slot, ...]:
        return tuple(slot for slot in self.slots if slot.zone != "bench" and slot.occupied)

    @property
    def core_ready(self) -> bool:
        return any(slot.zone == "front" and slot.unit and slot.unit.name == self.core
                   and (slot.unit.stars or 0) >= 2 for slot in self.field)

    @property
    def core_upgraded(self) -> bool:
        return any(slot.unit and not slot.blocked and slot.unit.name == self.core
                   and (slot.unit.stars or 0) >= 2 for slot in self.slots)

    @property
    def front_count(self) -> int:
        return sum(slot.occupied for slot in self.slots if slot.zone == "front")

    @property
    def front_output_count(self) -> int:
        return sum(slot.zone == "front" and slot.unit is not None and (slot.unit.is_output or slot.unit.name == self.core)
                   for slot in self.field)

    @property
    def empty_bench(self) -> tuple[Slot, ...]:
        return tuple(slot for slot in self.slots if slot.zone == "bench" and not slot.occupied and not slot.blocked)

    @property
    def has_bench_space(self) -> bool:
        return bool(self.empty_bench)


def _can_use_zone(unit: Unit, zone: Zone, core=CORE) -> bool:
    if zone == "front":
        return unit.front
    return zone == "back" and unit.back and unit.name != core


def _prefers_back(board: Board, name: str) -> bool:
    return name == EVERNIGHT and board.core == CORE


def _can_deploy_to(board: Board, unit: Unit, zone: Zone) -> bool:
    # 策略偏好只用于自动布阵。实际能否放下仍由 can_move 和拖动后的新画面复核。
    return _zone_allowed(board, unit, zone) and (zone != "front" or not _prefers_back(board, unit.name))


def _zone_allowed(board: Board, unit: Unit, zone: Zone) -> bool:
    """卡面标记是游戏推荐的站位，多数角色照推荐站；攻略有特殊要求的角色（lineup.guide_front）也能站前台。"""
    if _can_use_zone(unit, zone, board.core):
        return True
    return zone == "front" and board.lineup is not None and unit.name in board.lineup.guide_front


def _guards_front(board: Board) -> bool:
    return board.lineup is not None and board.core_ready and not _first_plane(board)


def _front_competitor(board: Board, unit: Unit) -> bool:
    return (_guards_front(board) and unit.is_output and unit.name != board.core
            and unit.name not in board.lineup.compatible_front and unit.name not in board.sustain | SPECIAL)


def can_move(board: Board, source: Slot, target: Slot, *, replacing_same_name=False, allow_halo_retirement=False) -> bool:
    unit = source.unit
    if (not source.occupied or source.blocked or unit is None or unit.name in SPECIAL
            or target.occupied or target.blocked):
        return False
    if target.zone == "bench":
        if board.core == "流萤" and not replacing_same_name:
            if unit.name in {"流萤", "花火"}:
                return False
            if unit.name == "波提欧":
                dancers = _owned(board, "花火")
                if any(s.zone != "bench" for s in dancers) or not any(s.unit.front for s in dancers):
                    return False
        return source.zone != "bench" and (not unit.has_halo or replacing_same_name or allow_halo_retirement)
    if not _zone_allowed(board, unit, target.zone):
        return False
    if source.zone == "bench":
        return board.used < board.capacity and all(
            slot.unit is None or slot.unit.name != unit.name for slot in board.field
        )
    if source.zone == "front" and target.zone == "back":
        return board.front_count > 1 and (not (unit.is_output or unit.name == board.core) or board.front_output_count > 1)
    return True


def experience_purchases(experience: tuple[int, int] | None) -> int:
    if experience is None:
        return 0
    current, required = experience
    if not 0 <= current < required:
        return 0
    return (required - current + 3) // 4


def one_loss_from_exit(board: Board) -> bool:
    return (board.core == "流萤" and _progress(board)[0] >= 2 and board.hp is not None
            and board.hp <= max(10, board.recent_loss))


# 顺序对应正式服图鉴和推荐面板的图标模板。
BASE_RECIPES = {frozenset(parts): name for parts, name in {
    ("轮滑鞋", "轮滑鞋"): "反重力皮靴",
    ("折叠小刀", "轮滑鞋"): "火力风暴潮",
    ("和平手枪", "轮滑鞋"): "电磁弹射器",
    ("生命之花", "轮滑鞋"): "反螺旋舞步",
    ("以太钻头", "轮滑鞋"): "光速螺旋桨",
    ("光能电池", "轮滑鞋"): "星航履",
    ("幸运星", "轮滑鞋"): "追逐星辰",
    ("量产型装甲", "轮滑鞋"): "流星飞翼",
    ("光能电池", "和平手枪"): "蓄能帆",
    ("以太钻头", "光能电池"): "行星钻地弹",
    ("以太钻头", "以太钻头"): "虫洞掘进钻头",
    ("和平手枪", "生命之花"): "掩体生成枪",
    ("生命之花", "光能电池"): "绝对热量",
    ("量产型装甲", "以太钻头"): "闪光手榴弹",
    ("生命之花", "生命之花"): "生命之环",
    ("生命之花", "量产型装甲"): "痛觉阻断芯片",
    ("折叠小刀", "量产型装甲"): "信心注入器",
    ("幸运星", "折叠小刀"): "高周波电锯",
    ("和平手枪", "折叠小刀"): "武器大师",
    ("幸运星", "幸运星"): "随便骰子",
    ("幸运星", "以太钻头"): "胜利之旗",
    ("幸运星", "量产型装甲"): "幻造巨铠",
    ("幸运星", "和平手枪"): "反卫星狙击枪",
}.items()}
DAMAGE = {"高周波电锯", "火力风暴潮", "光速螺旋桨", "追逐星辰", "反卫星狙击枪", "折叠小刀", "杀红眼"}


RECIPE_PARTS = {name: parts for parts, name in BASE_RECIPES.items()}
SKATE_RECIPES = frozenset(item for parts, item in BASE_RECIPES.items() if "轮滑鞋" in parts)


STRATEGY_ID = "s2_firefly_hanya"
DISPLAY_NAME = "流萤击破（高难）"
ORDER = 30
BOARD_TYPE = Board
EQUIPMENT_FOCUS = frozenset(("流萤", "寒鸦"))
XUEYI_STORM = "火力风暴潮"
XUEYI_SAW = "高周波电锯"
KINETIC_SWORD = "动能激发剑"
RECIPES = {**BASE_RECIPES,
           frozenset(("和平手枪",)): "天基轨道炮",
           frozenset(("折叠小刀", "以太钻头")): KINETIC_SWORD,
           frozenset(("折叠小刀", "生命之花")): "杀红眼",
           frozenset(("以太钻头", "和平手枪")): "斩首行动",
           frozenset(("量产型装甲",)): "很硬的甲"}
XUEYI_REPLACEMENTS = frozenset(("乱破",))
BREAK_SUPPORTS = frozenset(("大丽花", "忘归人"))


FIREFLY_BREAK = frozenset(("流萤", "波提欧", "忘归人", "大丽花", "乱破", "雪衣"))
CLOUD_QUINTET = frozenset(("景元", "白露", "镜流", "刃", "丹恒·饮月"))
OPENING_BONDS = (
    ("云上五骁", 2, CLOUD_QUINTET),
    ("幻月游戏", 3, frozenset(("真珠", "火花", "绯英", "星期日", "银狼LV.999", "千冶·刃", "不死途"))),
    ("群攻", 2, frozenset(("瓦尔特", "灵砂", "大黑塔", "赛飞儿", "黄泉", "千冶·刃", "翡翠"))),
    ("连击", 2, frozenset(("那刻夏", "刻律德菈", "白露", "星期日", "镜流", "寒鸦", "阿格莱雅"))),
    ("开拓银轨", 2, frozenset(("瓦尔特", "三月七", "星期日", "开拓者", "姬子", "丹恒·饮月"))),
    ("持续伤害", 3, frozenset(("桂乃芬", "黑天鹅", "海瑟音", "娜塔莎", "椒丘", "希露瓦", "卡芙卡"))),
    ("仙舟舰队", 2, frozenset(("雪衣", "寒鸦", "椒丘", "飞霄", "云璃", "桂乃芬", "灵砂"))),
    ("奇兽花园", 3, frozenset(("阿格莱雅", "风堇", "赛飞儿", "万敌", "海瑟音", "那刻夏", "长夜月"))),
    ("击破", 2, FIREFLY_BREAK),
)

# 只在流萤分配星徽时排除原生羁绊，不改变开局过渡羁绊的评分与人数。
NATIVE_EMBLEM_MEMBERS = {
    **{bond + "星徽": members for bond, _, members in OPENING_BONDS},
    "星间旅人星徽": {"波提欧", "忘归人", "娜塔莎", "大黑塔", "罗刹", "砂金", "克拉拉"},
    "星核猎手星徽": {"流萤", "银狼LV.999", "开拓者", "千冶·刃", "卡芙卡"},
    "小小巨人星徽": {"刻律德菈", "花火", "符玄", "藿藿", "缇宝"},
    "梦境交织星徽": {"长夜月", "黑天鹅", "花火", "大丽花", "黄泉"},
    "黄金大饭店星徽": {"万敌", "遐蝶", "昔涟"},
    "追击星徽": {"三月七", "托帕&账账", "知更鸟", "飞霄", "砂金", "缇宝", "不死途"},
    "召唤星徽": {"景元", "长夜月", "知更鸟·晴歌", "遐蝶", "昔涟", "风堇"},
    "欢愉星徽": {"火花", "花火", "银狼LV.999", "爻光", "砂金·戏浪"},
    "反击星徽": {"万敌", "云璃", "符玄", "刃", "克拉拉"},
    "能量星徽": {"知更鸟·晴歌", "绯英", "开拓者", "姬子", "藿藿"},
    "治疗星徽": {"灵砂", "白露", "娜塔莎", "罗刹", "藿藿", "风堇"},
    "守护星徽": {"真珠", "符玄", "砂金"},
}
NATIVE_EMBLEM_MEMBERS["开拓银轨星徽"] |= {"帕姆王"}
EMBLEM_WEARER_ALIASES = {
    "三月七·巡猎": "三月七", "开拓者·欢愉": "开拓者", "无名氏": "开拓者", "姬子·启行": "姬子",
}


class EmblemReceipt(Enum):
    APPLIED = "已穿戴"
    REFUSED = "游戏明确拒绝"
    UNCHANGED = "复核星徽仍在原格、角色未穿戴"


class FireflyEmblems:
    """流萤独立决定星徽候选。普通失败仅限制当前节点的该名队员，游戏明确拒绝才记到局末。"""

    def __init__(self):
        self.conflicts = set()
        self.failed = set()

    def eligible(self, stage, slot, item, worn):
        name = EMBLEM_WEARER_ALIASES.get(slot.unit.name, slot.unit.name)
        return (name not in NATIVE_EMBLEM_MEMBERS.get(item, ()) and item not in worn
                and (name, item) not in self.conflicts
                and (stage, name, item) not in self.failed)

    def exclude(self, stage, slot, item, result):
        name = EMBLEM_WEARER_ALIASES.get(slot.unit.name, slot.unit.name)
        if result == EmblemReceipt.REFUSED:
            self.conflicts.add((name, item))
        elif result == EmblemReceipt.UNCHANGED:
            self.failed.add((stage, name, item))


OPENING_CARRIES = frozenset(("瓦尔特", "那刻夏", "波提欧", "云璃", "景元", "流萤", "雪衣", "大黑塔",
                           "希露瓦", "镜流", "黄泉", "乱破", "飞霄", "阿格莱雅", "卡芙卡"))

LINEUP = Lineup(("流萤",), ("流萤", "波提欧", "雪衣", "花火", "大丽花"),
               ("大丽花", "忘归人", "乱破", "翡翠", "千冶·刃", "寒鸦", "风堇", "白露", "藿藿", "灵砂", "缇宝"),
               (("流萤", 3), ("波提欧", 2), ("忘归人", 2), ("大丽花", 3), ("乱破", 2)),
               frozenset(("波提欧", "雪衣", "花火", "大丽花", "椒丘")), level_from=(1, 2), three_star_level=6,
               combo=FIREFLY_BREAK, combo_goal=2, key_supports=("波提欧", "忘归人", "大丽花", "雪衣", "乱破"),
               emblems=("击破星徽", "治疗星徽"), dancers=("流萤", "波提欧"))


def firefly_sustain_optional(stage: str | None) -> bool:
    return stage in {"1-1", "1-2", "1-3", "1-4", "1-5", "1-6"}


def best_sustain(board: Board) -> Slot | None:
    candidates = (s for s in board.slots if s.occupied and not s.blocked and s.unit
                  and s.unit.name in board.sustain and (s.unit.front or s.unit.back))
    return max(candidates, key=lambda s: (sustain_priority(s.unit.name), s.zone != "bench",
               s.unit.stars or 0, s.unit.removable_equipment or 0, -s.index), default=None)


def surplus_sustain_bench(board: Board) -> tuple[Slot, ...]:
    active = {s.unit.name for s in board.field if s.unit and not s.blocked} & board.sustain
    if not active:
        return ()
    rank = max(map(sustain_priority, active))
    return tuple(s for s in board.slots if s.zone == "bench" and s.occupied and not s.blocked and s.unit
                 and s.unit.name in board.sustain - active and sustain_priority(s.unit.name) <= rank
                 and s.unit.stars and not s.unit.has_halo)


def firefly_needs_sustain(board: Board) -> bool:
    return board.core == "流萤"


def sustain_priority(name):
    return 2 if name == "风堇" else int(name == "白露")


def _sustain_limit_reached(board: Board, field_names: set[str]) -> bool:
    return (board.core == "流萤" and bool(field_names & board.sustain))


def _first_plane(board: Board) -> bool:
    return board.core == "流萤" and board.stage.startswith("1-")


def improves_opening_bonds(field: set[str], name: str) -> bool:
    active = set(opening_bonds(field)) - {"击破"}
    if set(opening_bonds(field | {name})) - {"击破"} - active:
        return True
    return name in CLOUD_QUINTET - field and len(field & CLOUD_QUINTET) == 2


def opening_bonds(names) -> tuple[str, ...]:
    names = set(names)
    return tuple(label for label, minimum, members in OPENING_BONDS if len(names & members) >= minimum
                 and (label != "连击" or bool(names & members & OPENING_CARRIES)))


def first_firefly_member(board: Board, name: str) -> bool:
    return (board.core == "流萤" and name in FIREFLY_BREAK
            and all(u.name != name for u in board.units))


def equipped_support_copy(board, field_unit, reserve_unit):
    return (board.core == LINEUP.core and field_unit.name == reserve_unit.name
            and field_unit.name in LINEUP.preferences and field_unit.name not in {LINEUP.core, "雪衣"}
            and not field_unit.has_halo and field_unit.equipment == 0
            and field_unit.stars == reserve_unit.stars and bool(reserve_unit.equipment))


def can_finish_six_break(board, field, *, planning_ninth=False):
    late_seat = (_progress(board)[0] == 3 and (board.capacity >= 9
                 or planning_ninth and board.level == board.used == board.capacity == 8))
    if (board.used == board.capacity and "翡翠" in field and "乱破" not in field
            and field <= FIREFLY_BREAK | board.sustain | {"花火", "寒鸦", "翡翠"}
            and not (planning_ninth and board.level == 8)):
        return False
    return (board.core == "流萤" and board.stage is not None and board.capacity >= 8
            and (late_seat or board.stage == board.final_node and "寒鸦" in field)
            and len(field & board.sustain) == 1
            and FIREFLY_BREAK - {"乱破"} <= field)


def snow_replaces_rappa(board):
    field = {s.unit.name for s in board.field if s.unit and not s.blocked}
    return (board.core == "流萤" and board.used == board.capacity
            and {"流萤", "雪衣", "大丽花", "忘归人"} <= field and not can_finish_six_break(board, field))


def final_reserve_aha(board, slot):
    unit = slot.unit
    return (board is not None and board.core == "流萤" and board.stage == board.final_node
            and board.used == board.capacity and slot.zone == "bench" and slot.occupied and not slot.blocked
            and unit is not None and unit.name == "星神★阿哈" and unit.stars in (1, None)
            and unit.equipment == 0 and not unit.has_halo)


def retired_firefly_carries(board: Board) -> tuple[Slot, ...]:
    field = {s.unit.name for s in board.field if s.unit}
    ready = (board.core == "流萤" and board.used == board.capacity
             and any(s.zone == "front" and s.unit and s.unit.name == board.core for s in board.field)
             and len(field & FIREFLY_BREAK) >= 2)
    retired = set()
    keep = None
    if snow_replaces_rappa(board):
        retired.update(XUEYI_REPLACEMENTS - field)
        if can_finish_six_break(board, field, planning_ninth=True):
            # 五名击破已经上场，留一张实际持有的乱破给第九人，重复牌仍可回收。
            keep = max((s for s in board.slots if s.zone == "bench" and not s.blocked
                        and s.unit and s.unit.name == "乱破"),
                       key=lambda s: (s.unit.stars or 0, s.unit.equipment or 0), default=None)
    retired.update(s.unit.name for s in surplus_sustain_bench(board))
    if ready and not _transition(board):
        retired.update(("那刻夏", "大黑塔", EVERNIGHT))
    return tuple(s for s in board.slots if final_reserve_aha(board, s) or (
        s.zone == "bench" and s != keep and not s.blocked and s.unit and s.unit.name in retired
        and s.unit.stars and not s.unit.has_halo and s.unit.equipment is not None))


def has_four_breakers(board: Board) -> bool:
    return board.core == "流萤" and len({s.unit.name for s in board.slots if s.unit and s.occupied and not s.blocked} & FIREFLY_BREAK) >= 4


def _transition(board: Board) -> bool:
    return (_first_plane(board) and board.stage != board.first_boss
            and not board.break_formation_established and not has_four_breakers(board))


def firefly_supply_need(board: Board | None, name: str) -> int:
    if board is None:
        return 3 if name == "流萤" else 2 if name in FIREFLY_BREAK else int(name in LINEUP.preferences)
    copies = _owned(board, name)
    field = {s.unit.name for s in board.field if s.unit}
    owned = {u.name for u in board.units}
    if name == board.core and not any(u.unit.stars == 3 for u in copies):
        return 9 if not board.core_upgraded else 6
    if name == "大丽花" and (count := _dahlia_count(board)) is not None:
        if count in (2, 8):
            return 9
        if count < 3:
            return 8
        return 5 if count < 9 else 0
    if name in board.sustain:
        own = owned & board.sustain
        if not own:
            return 8 + sustain_priority(name)
        if sustain_priority(name) > max(map(sustain_priority, own)):
            return 7 + sustain_priority(name)
        best = best_sustain(board)
        return 5 if copies and _merge_ready(copies) and best and best.unit.name == name else 0
    if not copies and (name in FIREFLY_BREAK or name == "花火"):
        return 8
    if copies:
        return 5 if name in board.lineup.preferences and _merge_ready(copies) else 0
    if _transition(board):
        if improves_opening_bonds(field, name):
            return 5
        if not board.front_output_count and name in OPENING_CARRIES:
            return 3
    return int(name in board.lineup.preferences and name not in board.sustain)


def _opening_strength(board: Board, field) -> int:
    field = tuple(field)
    names = {u.name for u, _ in field}
    carries = [(u, z) for u, z in field if u.is_output or u.name in OPENING_CARRIES]
    other_bonds = set(opening_bonds(names)) - {"击破"}
    breakers = len(names & FIREFLY_BREAK)
    firefly = next((u for u, z in field if u.name == board.core and z == "front"), None)
    has_firefly = firefly is not None
    sustain = len(names & board.sustain)
    # 两个击破成员可以在候补等成型。四击破能直接开档；二连击、二群攻和三持续各自提供过渡战力。
    bond_score = 42 * bool(other_bonds) + 16 * max(0, len(other_bonds)-1)
    if other_bonds & {"仙舟舰队", "奇兽花园", "持续伤害", "云上五骁"}:
        bond_score += 15
    if "持续伤害" in other_bonds:
        bond_score += 30
    if {"仙舟舰队", "开拓银轨"} <= other_bonds:
        bond_score += 20
    if board.recent_loss > 0 and other_bonds == {"开拓银轨"}:
        # 单开银轨提供商店。上一战掉血后，有现成的战斗羁绊时先补战力。
        bond_score -= 30
    # 五骁连携在三人档提高速度、群攻倍率及每次全队增伤。保住可直接上场的第三名。
    if len(names & CLOUD_QUINTET) >= 3:
        bond_score += 42
    if breakers >= 2:
        bond_score += 22 if has_firefly else 15
    break_supports = len(names & {"忘归人", "大丽花"})
    if breakers >= 4:
        bond_score += 140
        if has_firefly:
            bond_score += 22 * break_supports
    elif firefly and (firefly.stars or 0) >= 2:
        # 击破辅助的技能在两击破时已经生效，成档的过渡伤害仍有更高权重。
        bond_score += 7 * break_supports
    front_carry = any(z == "front" for _, z in carries)
    optional = firefly_sustain_optional(board.stage)
    damage_ready = front_carry and (other_bonds or breakers >= 4 and has_firefly)
    missing_sustain_cost = 32 if optional and damage_ready else 350
    return (32 * bool(carries) + 20 * front_carry
            + bond_score + 23 * has_firefly
            - missing_sustain_cost * (not sustain) + (5 if optional else 120) * ("风堇" in names)
            - 180 * max(0, sustain-1) + 3 * len(carries)
            + 3 * ("风堇" in names)
            + sum(4 * (u.stars or 1) + 2 * (u.removable_equipment or 0) for u, _ in field))


def allowed_xueyi_exchange(board, incoming, outgoing, field):
    if outgoing == "波提欧" and incoming != "花火":
        return False
    if incoming in {"波提欧", "乱破"} and outgoing in {"花火", "寒鸦", "翡翠"}:
        return False
    if incoming == "波提欧" and outgoing == "乱破" and "花火" in field:
        return False
    if outgoing == "寒鸦" and "乱破" in field and can_finish_six_break(board, field):
        return False
    if incoming == "雪衣":
        return outgoing in XUEYI_REPLACEMENTS
    if "雪衣" in field:
        if incoming in XUEYI_REPLACEMENTS:
            return can_finish_six_break(board, field) and outgoing not in FIREFLY_BREAK | board.sustain | {"寒鸦"}
        if outgoing in BREAK_SUPPORTS | {"雪衣"} and incoming not in BREAK_SUPPORTS:
            return False
    return True


def _opening_exchanges(board: Board, candidates):
    spare = next(iter(board.empty_bench), None)
    empty = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    for source in candidates:
        if board.used < board.capacity:
            for target in empty:
                if _can_deploy_to(board, source.unit, target.zone) and can_move(board, source, target):
                    yield ((source, target),)
        elif spare:
            for old in board.field:
                if not can_move(board, old, spare) or not allowed_xueyi_exchange(
                        board, source.unit.name, old.unit.name, {s.unit.name for s in board.field if s.unit}):
                    continue
                for target in (_empty(old), *empty):
                    if not _can_deploy_to(board, source.unit, target.zone):
                        continue
                    if old.zone == "front" and board.front_count == 1 and target.zone != "front":
                        continue
                    yield ((old, spare), (source, target))


def _opening_after(board, moves):
    changes = {}
    used = board.used
    for source, target in moves:
        changes[source.point] = _empty(source)
        changes[target.point] = replace(target, occupied=True, unit=source.unit)
        used += (source.zone == "bench") - (target.zone == "bench")
    return replace(board, used=used, slots=tuple(changes.get(s.point, s) for s in board.slots))


def _opening_deployment(board: Board, candidates) -> tuple[Move, ...]:

    def strength(b):
        healers = {s.unit.name for s in b.field if s.unit and s.unit.name in b.sustain}
        rank = max(map(sustain_priority, healers), default=-1)
        return (len(healers) <= 1, len(healers) == 1, rank,
                _opening_strength(b, ((s.unit, s.zone) for s in b.field if s.unit)))

    current = {s.unit.name for s in board.field if s.unit}
    reserves = {s.unit.name for s in candidates}
    tiers = [(need, members) for _, need, members in OPENING_BONDS] + [(4, FIREFLY_BREAK)]
    pair_tiers = [members for need, members in tiers
                  if len(current & members) == need-2 and len(reserves & members) >= 2 and board.capacity >= need]
    best_score, best = strength(board), ()
    first_steps = []
    for moves in _opening_exchanges(board, candidates):
        after = _opening_after(board, moves)
        score = strength(after)
        if score > best_score:
            best_score, best = score, moves
        joined = moves[-1][0].unit.name
        partners = set().union(*(members for members in pair_tiers if joined in members)) & reserves - {joined}
        if partners:
            first_steps.append((moves, after, partners))

    # 只有两步后的完成阵容严格优于所有一步方案才承担中间换位。下一次读盘重新校验后半步。
    for first, after, partners in first_steps:
        for second in _opening_exchanges(after, (s for s in _bench_candidates(after) if s.unit.name in partners)):
            final = _opening_after(after, second)
            score = strength(final)
            if score > best_score:
                best_score, best = score, first
    return best


def _opening_offer_fits(board: Board, unit: Unit) -> bool:
    if not board.empty_bench:
        return False
    seat = board.empty_bench[0]
    new = replace(seat, occupied=True, unit=unit)
    after = replace(board, slots=tuple(new if s == seat else s for s in board.slots))
    return bool(_opening_deployment(after, (new,)))


def _firefly_late_support(board: Board) -> bool:
    return board.capacity >= 8 and len({s.unit.name for s in board.field if s.unit} & FIREFLY_BREAK) >= 4


def _cipher_transition(board: Board) -> bool:
    if board.core != "流萤" or not board.stage.startswith("3-") or not _firefly_late_support(board):
        return False
    names = {s.unit.name for s in board.field if s.unit}
    return "灵砂" in names and names.isdisjoint({"翡翠", "千冶·刃"})


def _firefly_weak_opening(board: Board) -> bool:
    plane, node, _ = _progress(board)
    if board.core != "流萤" or board.level not in (5, 6) or plane != 1 or node < 3:
        return False
    available = {s.unit.name for s in board.slots if s.occupied and not s.blocked and s.unit}
    return board.core not in available and len(available & FIREFLY_BREAK) < 2


def _firefly_six_reserve(board: Board) -> int:
    if board.stage == "1-7" and board.level == board.used == board.capacity == 5 and board.consecutive_losses >= 2:
        field = {s.unit.name for s in board.field if s.unit and not s.blocked}
        open_rows = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
        if (len(field & FIREFLY_BREAK) >= 4 and field & board.sustain
                and any(s.unit.name in {"花火", "寒鸦"} - field
                        and any(_can_deploy_to(board, s.unit, zone) for zone in open_rows)
                        for s in _bench_candidates(board))):
            return 20
    missing = _copies_short(board, board.core, 2)
    return 20 + (6 + COSTS[board.core] * missing if missing else 0)


def _buy_firefly_shop_six(board: Board, price: int | None) -> bool:
    if (board.core != "流萤" or board.level != 5 or price != 4 or board.gold is None
            or board.stage == board.final_node or not board.front_count
            or _first_plane(board) and _progress(board)[:2] < (1, 7) and board.stage != board.first_boss):
        return False
    purchases = experience_purchases(board.exp)
    return (purchases > 0 and board.gold >= purchases * price + (_firefly_six_reserve(board) if board.stage == "1-7" else 10)
            and not any(u.name == board.core and u.stars == 3 for u in board.units))


def _firefly_roll_target(board: Board) -> int:
    # 标准博弈只在 1-7 为第三星集中刷新，其后保底二星。
    return 3 if board.stage == "1-7" else 2


def _level_six_firefly(board: Board) -> bool:
    return (board.core == "流萤" and board.level == 6 and board.stage != board.final_node
            and not any(s.unit.stars is not None and s.unit.stars >= _firefly_roll_target(board)
                        for s in _owned(board, board.core)))


def firefly_holds_level(board: Board) -> bool:
    return (board.core == "流萤" and board.level is not None and board.level >= 5 and _first_plane(board)
            and _progress(board)[:2] < (1, 7) and board.stage != board.first_boss)


def firefly_copy_count(board: Board, name: str) -> int | None:
    copies = _owned(board, name)
    if any(s.unit.stars not in (1, 2, 3) for s in copies):
        return None
    return sum(3 ** (s.unit.stars - 1) for s in copies)


def _dahlia_count(board: Board) -> int | None:
    """流萤至少二星后才专门追大丽花。锁定或星级未明时不推算缺口。"""
    if board.core != "流萤" or not board.core_upgraded:
        return None
    if any(s.blocked and s.unit and s.unit.name == "大丽花" for s in board.slots):
        return None
    return firefly_copy_count(board, "大丽花")


def firefly_tool_target(board: Board, kind: str) -> Slot | None:

    if board.core != "流萤":
        return None
    final = board.stage == board.final_node
    choices = []
    for s in board.field:
        u = s.unit
        if s.blocked or not u or u.name in SPECIAL or u.stars not in (1, 2, 3):
            continue
        core = u.name == board.core
        if kind == "好运令牌":
            if u.equipment is None or u.equipment >= 3:
                continue
            score = (core, u.name in FIREFLY_BREAK, slot_priority(board, u, s.zone), -u.equipment)
        else:
            if _first_plane(board) and not core:
                continue
            finish_dahlia = u.name == "大丽花" and _dahlia_count(board) == 8
            target = 3 if u.name in {board.core, "雪衣"} or finish_dahlia else 2
            if u.stars >= target or (u.name not in FIREFLY_BREAK and not final and u.name not in board.lineup.preferences):
                continue
            cost = u.cost
            if cost is None:
                cost = {"流萤": 2, "波提欧": 1, "忘归人": 1, "乱破": 3, "大丽花": 3}.get(u.name)
            if kind == "员工投影仪" and (cost is None or cost > 3):
                continue
            copies = _owned(board, u.name)
            if not board.has_bench_space and not _merge_ready(copies):
                continue
            count = firefly_copy_count(board, u.name)
            if count is None or any(other.unit.stars > u.stars for other in copies):
                continue
            missing = 3 ** u.stars - count
            if missing < 1 or not (missing == 1 or core and (kind == "员工投影仪" or u.stars == 1) or final):
                continue
            score = (core and kind == "员工投影仪" and (u.stars == 1 or _level_six_firefly(board)), missing == 1, core,
                     u.name in FIREFLY_BREAK, -missing, cost or 0, slot_priority(board, u, s.zone))
        choices.append((score, s))
    return max(choices, key=lambda choice: choice[0])[1] if choices else None


def _firefly_saving_copies(board: Board) -> bool:
    return (board.core == "流萤" and board.level in (6, 7) and board.core_ready
            and (board.gold or 0) >= 32 and len(board.empty_bench) >= 2
            and len({s.unit.name for s in board.field if s.unit} & FIREFLY_BREAK) >= 2)


# 数值是本队选牌权重。动态条件与桌面攻略一致，未知卡名不能授权覆盖已有光环。
FIREFLY_HALO_POINTS = {
    "伤痕击破者": 98,
    "灵魂打击者": 95,
    "双数跃迁": 90,
    "速度专家": 90,
    "心灵激励师": 88,
    "如履添翼": 87,
    "双数成阵": 86,
    "飞速进场": 85,
    "星狩誓言": 83,
    "涡轮增压": 82,
    "脆弱杀手": 81,
    "战场学者·精英": 80,
    "战场学者": 79,
    "与死神赛跑": 79,
    "疾行派对客": 78,
    "遇强则强": 77,
    "逐日": 76,
    "前台专家": 75,
    "高傲巨人": 74,
    "闪耀蓝星": 73,
    "全阶共鸣": 72,
    "囤金勇者": 72,
    "纳米改件": 70,
    "仰卧起坐": 69,
    "毒药专家": 68,
    "虚弱猎手": 68,
    "黑洞引力": 67,
    "集气勇者": 66,
    "终结火铳": 64,
    "收割者": 63,
    "终结精英": 62, "战技精英": 62,
    "天可汗": 61,
    "富翁的梦泡": 60,
    "命定主角": 59,
    "蚁群效应": 58,
    "炼金术": 57,
    "光环辐射": 56,
    "全勤底薪": 55, "刷新视界·进阶": 55, "刷新视界": 55,
    "自我拷贝·过载": 54, "自我拷贝": 54, "未来增援": 54,
    "狂热连胜": 52,
    "社交大师": 50,
    "重甲护卫": 48,
    "普攻精英": 47,
    "追忆回唤者": 45,
    "三项冠军": 44,
    "领猎人": 42, "邀请函": 42, "苦战寻宝": 42,
    "天才医师": 41, "花团锦簇": 41, "守阵者": 41,
    "五冕之王": 40, "天选幸运儿": 40, "幸运勇者": 40, "弑君王储": 40,
    "从师": 36,
    "社交达人": 30,
    "一瞬提拔": 0, "四维狂潮": 0, "连携追击": 0, "后台专家": 0, "信心激励": 0, "强化激素": 0, "渐冻寒潮": 0,
    "风眼骑士": 0, "枯海行者": 0, "乱披风拳法": 0,
    "闭关": 0, "意志传承": 0, "替罪羊": 0, "薪火相传": 0, "救世主": 0,
    "共生战衣": 0, "靴履收藏家": 0, "刀具收藏家": 0, "枪炮收藏家": 0, "战技点奖池": 0,
}


def firefly_halo_score(title, holder, board=None, *, two_cost_stars=0, one_cost_stacks=None):

    score = FIREFLY_HALO_POINTS.get(title)
    if score is None or not score:
        return score
    field = [s.unit for s in board.field if s.unit and not s.blocked] if board else []
    if board:
        two_cost_stars = sum(u.stars or 0 for u in field if (u.cost or SUPPLY_COST.get(u.name)) == 2)
        one_cost_stacks = sum(1 + (u.stars == 3) for u in field if (u.cost or SUPPLY_COST.get(u.name)) == 1)
    stars, gear = holder.stars, holder.equipment
    if title == "双数跃迁":
        return {1: 99, 2: 92}.get(stars, 0)
    if title == "双数成阵":
        return min(90, 56 + 6 * two_cost_stars)
    if title == "三项冠军":
        return 22 * ((stars == 3) + (gear == 3))
    if title == "速度专家":
        return 94 if board and board.firefly_core_gear_ready else 84
    if title == "星狩誓言":
        others = [s.unit for s in board.field if s.zone == "front" and s.unit and s.unit.name != holder.name] if board else []
        return min(91, 45 + 7 * sum({1: 1, 2: 2, 3: 4, 4: 8}.get(u.stars, 0) for u in others))
    if title == "与死神赛跑":
        lost = max(0, 100 - board.hp) if board and board.hp is not None else 0
        return min(94, 35 + 10 * (lost // 10))
    if title == "高傲巨人":
        return score if board and board.used < board.capacity else 0
    if title == "全阶共鸣":
        return score + 5 * ({1, 2, 3, 4, 5} <= {u.cost or SUPPLY_COST.get(u.name) for u in field})
    if title in ("囤金勇者", "富翁的梦泡"):
        gold = board.gold if board and board.gold is not None else 0
        return (44 + min(60, gold) // 2 if title == "囤金勇者" else 30 + min(60, gold) // 2)
    if title == "纳米改件":
        return score if board and board.firefly_core_gear_ready else 43 if gear else 0
    if title == "集气勇者":
        return min(76, 35 + 7 * len({u.name for u in field} & FIREFLY_BREAK))
    if title == "蚁群效应":
        return min(76, 35 + 12 * one_cost_stacks) if one_cost_stacks else 0
    if title == "炼金术":
        return score if board and board.gold is not None and board.gold >= 20 and not should_buy_exp(board, 4) else 0
    if title.startswith("战场学者"):
        before_nine = bool(board and board.level and board.level < 9)
        return (86 if before_nine else 74) if title.endswith("精英") else (79 if before_nine else 73)
    if title in ("未来增援", "自我拷贝", "自我拷贝·过载"):
        return score if stars in (1, 2) else 0
    if title == "狂热连胜" and board and board.recent_loss:
        return 32
    return score


def firefly_halo_upgrade(old, candidate, net_score, holder, board):
    previous = firefly_halo_score(old, holder, board)
    return (previous is not None and candidate in FIREFLY_HALO_POINTS and old != candidate
            and net_score >= max(65, previous + 10))


def retired_gear_holders(board: Board) -> tuple[Slot, ...]:
    """布阵完成后回收闲置装备。生存备份和流萤备份保留配装。"""
    if board.core != "流萤" or board.used != board.capacity or not board.lineup:
        return ()
    roster = board.lineup.preferences
    candidates = []
    for slot in board.slots:
        unit = slot.unit
        if slot.zone != "bench" or slot.blocked or not unit or not unit.removable_equipment or not unit.stars or unit.name in SPECIAL:
            continue
        if (unit.name in BREAK_SUPPORTS | {"雪衣"} and any(u.name == "雪衣" for u in board.units)
                and not any(s.unit and s.unit.name == unit.name for s in board.field)):
            continue
        if board.stage == board.final_node:
            candidates.append(slot)
            continue
        if unit.name == board.core or unit.name in board.sustain:
            continue
        stronger_on_field = any(s.unit and s.unit.name == unit.name and (s.unit.stars or 0) > unit.stars
                                for s in board.field)
        if unit.name not in roster or stronger_on_field:
            candidates.append(slot)
    return tuple(sorted(candidates, key=lambda s: (-s.unit.removable_equipment, s.index)))


def surplus_support_copies(board: Board) -> tuple[Slot, ...]:
    if board.core != "流萤" or not board.lineup:
        return ()
    capped = {s.unit.name for s in board.field if s.unit and (s.unit.stars or 0) >= 2 and not s.blocked}
    capped.intersection_update(board.lineup.preferences)
    capped.difference_update(SPECIAL | {"流萤", "雪衣"})
    # 终战不再从四五张起步追九张，回收无法兑现的一星副本。
    retire_dahlia = board.stage == board.final_node and _dahlia_count(board) in (4, 5)
    if not retire_dahlia and not any(s.unit.stars == 3 for s in _owned(board, "大丽花")):
        capped.discard("大丽花")
    return tuple(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                 and s.unit.name in capped and s.unit.stars == 1 and s.unit.equipment == 0 and not s.unit.has_halo)


HACKER_CHIP = "破解芯片"


def hacker_chip_holder(board):
    return next((s for s in board.field if s.unit and not s.blocked and s.unit.name == "银狼LV.999"), None)


FIREFLY_GOAL_GEAR = ("反重力皮靴", "光速螺旋桨", "火力风暴潮", "反螺旋舞步", "星航履", "杀红眼")
FIREFLY_CORE_GEAR = frozenset(("反重力皮靴", "光速螺旋桨"))
DIAMOND_MATERIALS = (ui.RED_DIAMOND, ui.BLUE_DIAMOND)
FIREFLY_MATERIALS = frozenset(("轮滑鞋", "以太钻头"))
SURVIVAL_GEAR = ("绝对热量", "闪光手榴弹", "痛觉阻断芯片", "很硬的甲", "掩体生成枪", "生命之环")
SURVIVAL_PARTS = frozenset(("生命之花", "和平手枪", "量产型装甲", "光能电池"))


def spare_drill_pair(inventory, worn, *, reserve_grenade=False):
    """留下螺旋桨和首件生存装的材料，仅用多出来的实物给流萤做过渡钻头。"""
    drills = [entry for entry in inventory if entry[1] == "以太钻头"]
    if len(drills) < 2 or worn is not None and "虫洞掘进钻头" in worn:
        return None
    keep = int(worn is not None and "光速螺旋桨" not in worn)
    if reserve_grenade and any(name == "量产型装甲" for _, name in inventory):
        keep += 1
    if len(drills) < 2 + keep or drills[0][0] == drills[1][0]:
        return None
    return drills[0], drills[1]


def available_firefly_goals(inventory):
    """背包中的目标成装，以及用两个不同实物格可以合成的目标件。"""
    materials = [name for _, name in inventory if name in EQUIPMENT_BASIC]
    ready = {name for _, name in inventory if name in FIREFLY_GOAL_GEAR}
    for pair in combinations(materials, 2):
        item = RECIPES.get(frozenset(pair))
        if item in {"反重力皮靴", "光速螺旋桨"}:
            ready.add(item)
    return ready


def firefly_gear_quality(names):
    """先拿一双反重力皮靴，再补螺旋桨与第二双皮靴，星航履可临时补位。"""
    boot_count = min(2, names.count("反重力皮靴"))
    return (boot_count > 0, "光速螺旋桨" in names, boot_count, "火力风暴潮" in names, "反螺旋舞步" in names,
            "星航履" in names, "杀红眼" in names)


def firefly_refit_improves(worn, goals, *, temporary=False):
    """未读出的图标可能已经是核心件。只有各种可能下都能提升时才消耗扳手。"""
    if not goals:
        return False
    unknown = [i for i, name in enumerate(worn) if name is None]
    possibilities = (None,) if temporary else (None, *FIREFLY_GOAL_GEAR)
    for values in product(possibilities, repeat=len(unknown)):
        known = list(worn)
        for i, value in zip(unknown, values):
            known[i] = value
        current = firefly_gear_quality(known)
        if not any(firefly_gear_quality((*known[:i], *known[i+1:], goal)) > current
                   for i in range(len(known)) for goal in goals):
            return False
    return True


def ally_inventory(inventory, board):
    """按实物预留流萤仍缺的成品和散件，返回这次能花在队友身上的格子。"""
    boots, prop = "反重力皮靴", "光速螺旋桨"
    worn = Counter(board.firefly_worn_goals)
    used_boots = max(worn[boots], 2 if board.firefly_full_set else int(board.firefly_core_gear_ready))
    used_prop = max(worn[prop], int(board.firefly_full_set or board.firefly_core_gear_ready))
    wanted = Counter({boots: max(0, 2 - used_boots), prop: max(0, 1 - used_prop)})
    free = []
    for entry in inventory:
        name = entry[1]
        if wanted[name] > 0:
            wanted[name] -= 1
        else:
            free.append(entry)
    parts = Counter({"轮滑鞋": 2 * wanted[boots] + wanted[prop], "以太钻头": wanted[prop]})
    # 终战奖励已收齐，单只散鞋合不出第二双皮靴，留给队友凑成装。
    if (board.stage and board.stage == board.final_node and board.firefly_core_gear_ready
            and wanted[boots] == 1 and not wanted[prop] and sum(n == "轮滑鞋" for _, n in free) == 1):
        parts["轮滑鞋"] = 0
    spare = []
    for entry in free:
        if parts[entry[1]] > 0:
            parts[entry[1]] -= 1
        else:
            spare.append(entry)
    return tuple(spare)


def survival_recipe(inventory, board, recipients):
    materials = [(point, name) for point, name in ally_inventory(inventory, board) if name in EQUIPMENT_BASIC]
    choices = []
    for a, b in combinations(materials, 2):
        pair = frozenset((a[1], b[1]))
        name = RECIPES.get(pair)
        if name not in SURVIVAL_GEAR or not any(survival_recipient(board, slot, name) for slot in recipients):
            continue
        choices.append((SURVIVAL_GEAR.index(name), name, a, b))
    return min(choices)[1:] if choices else None


def surplus_for_reforge(inventory, *, needs_survival, seek_drill=False, seek_second_boot=False):
    materials = [(point, n) for point, n in inventory if n in EQUIPMENT_BASIC]
    counts = Counter(n for _, n in materials)
    if seek_drill:
        if not counts["轮滑鞋"] or counts["以太钻头"]:
            return None
    elif len(materials) < (2 if seek_second_boot else 3) or counts["轮滑鞋"] >= 3:
        return None
    protect = {"以太钻头": int(needs_survival or not seek_second_boot)}
    if needs_survival:
        protect.update({n: 1 for n in SURVIVAL_PARTS})
    options = [(counts[n] - protect.get(n, 0), n not in SURVIVAL_PARTS, pt, n)
               for pt, n in materials if n != "轮滑鞋" and counts[n] > protect.get(n, 0)]
    return max(options)[2:] if options else None


def survival_recipient(board, slot, name):
    if not slot.unit or slot.zone == "bench" or slot.unit.name == board.core:
        return False
    if (name == "很硬的甲" and slot.zone == "front" and slot.unit.name == "波提欧"
            and board.stage.startswith(("2-", "3-")) and board.firefly_core_gear_ready):
        return any(s.unit and s.unit.name in board.sustain and s.unit.equipment for s in board.field)
    if name in ("痛觉阻断芯片", "很硬的甲"):
        return slot.unit.name in board.sustain
    return name in SURVIVAL_GEAR


def reserved_for_firefly(action: Equipment) -> bool:
    if not action.ingredients:
        return action.name in FIREFLY_CORE_GEAR | FIREFLY_MATERIALS
    if FIREFLY_MATERIALS.intersection(action.ingredients):
        return True
    known_recipe = RECIPE_PARTS.get(action.name)
    if known_recipe is not None:
        return not FIREFLY_MATERIALS.isdisjoint(known_recipe)
    return any(part not in EQUIPMENT_BASIC for part in action.ingredients) or len(action.ingredients) != 2


def uses_second_boot_material(action: Equipment, spare_skates: int | None) -> bool:
    if spare_skates is None:
        return False
    if not action.ingredients:
        return action.name == "反重力皮靴" or action.name == "轮滑鞋" and not spare_skates
    required = action.ingredients.count("轮滑鞋")
    if action.name in SKATE_RECIPES:
        required = max(required, 2 if action.name == "反重力皮靴" else 1)
    elif not action.name and any(part not in EQUIPMENT_BASIC for part in action.ingredients):
        required += sum(part not in EQUIPMENT_BASIC for part in action.ingredients)
    return required > spare_skates


def xueyi_handoff_items(board, snow, worn, offered):
    # 只接有输出收益的成装，普通材料、生存装和其他岗位的专用装留给原来的分配规则。
    order = (XUEYI_STORM, XUEYI_SAW, "斩首行动", "虫洞掘进钻头", "行星钻地弹", "杀红眼",
             "追逐星辰", "反卫星狙击枪", "光速螺旋桨", "反重力皮靴", "星航履")
    return tuple(n for n in order if n in offered and worn.count(n) < (2 if n == XUEYI_STORM else 1)
                 and (n != XUEYI_SAW or snow.zone == "front")
                 and (n not in FIREFLY_CORE_GEAR or board.firefly_full_set))


def equipment_override(board, option, *, core, imminent, sustain):
    unit = option.slot.unit
    item = option.action.name
    worn = set(option.worn)
    if core and item and item.endswith("星徽"):
        return 0
    if item == "财富宝钻":
        if core or unit.name not in FIREFLY_BREAK or option.slot.zone == "bench":
            return 0
        return 190 if unit.name in {"忘归人", "大丽花", "乱破"} else 180
    if item == XUEYI_STORM and board.xueyi_storm_count < 2 and any(
            s.unit and not s.blocked and s.unit.name == "雪衣" for s in board.slots):
        if unit.name != "雪衣" or option.worn.count(item) >= 2:
            return 0
        if not board.firefly_core_gear_ready and reserved_for_firefly(option.action):
            return 0
        return 205
    if board.needs_survival_gear:
        if item in SURVIVAL_GEAR:
            if (not survival_recipient(board, option.slot, item) or item in worn
                    or not board.firefly_core_gear_ready and reserved_for_firefly(option.action)):
                return 0
            return 242 - 8 * SURVIVAL_GEAR.index(item) + (4 if sustain else 0)
        if item in SURVIVAL_PARTS or SURVIVAL_PARTS.intersection(option.action.ingredients):
            return 0
    if item == "很硬的甲":
        if unit.name == "波提欧" and item not in worn and survival_recipient(board, option.slot, item):
            return 185
        return 135 if sustain and not core and item not in worn else 0
    if item == "痛觉阻断芯片" and sustain and not core and item not in worn and board.firefly_core_gear_ready:
        return 180
    if (item in SURVIVAL_GEAR and unit.name == "风堇" and not option.action.ingredients
            and item not in worn):
        return 174 - SURVIVAL_GEAR.index(item)
    if item == "胜利之旗" and not core:
        return 118 + 6 * (unit.name in {"寒鸦", "千冶·刃", "忘归人", "大丽花"}) if item not in worn else 72
    if item == "随便骰子":
        return 42 if not core and not option.worn and unit.name != "雪衣" and not sustain else 0
    if item == "虫洞掘进钻头":
        if item in worn or not core and option.action.ingredients and not board.firefly_core_gear_ready:
            return 0
        if core:
            return 130
        return {"雪衣": 142, "乱破": 136, "波提欧": 124, "忘归人": 105, "大丽花": 97}.get(unit.name, 0)
    if item == "高周波电锯":
        if option.slot.zone != "front":
            return 0
        if unit.name == "雪衣":
            return 204 if item not in worn else 0
        if core:
            return 115 if item not in worn else 72
        # 席位即将变化，等部署到账再把前台专用成装交给队友。
        if deployment(board):
            return 0
        return 78 if unit.is_output else 52
    if item == "天基轨道炮":
        if option.slot.zone != "back" or unit.name not in ("乱破", "雪衣") or item in worn:
            return 0
        return 124 if (unit.stars or 0) >= 2 else 96
    if item == "永动机":
        if item in worn or option.slot.zone == "bench":
            return 0
        if unit.name == "大丽花" and option.slot.zone == "back":
            return 155
        return 143 if unit.name == "花火" else 0
    if item == "杀红眼" and not core and unit.name in {"雪衣", "乱破", "波提欧"}:
        if item in worn or any(s.unit and s.unit.name == board.core and s.unit.equipment in (0, 1, 2)
                               for s in board.field):
            return 0
        return 108 if unit.name == "雪衣" else 94
    if item == "斩首行动":
        if item in worn:
            return 0
        return {board.core: 136, "雪衣": 144, "乱破": 133, "波提欧": 121}.get(unit.name, 0)
    if item == KINETIC_SWORD:
        if option.slot.zone != "front" or item in worn:
            return 0
        return 120 if core else 95 if unit.name in {"雪衣", "乱破", "波提欧"} else 62 if unit.name in FIREFLY_BREAK else 0
    if item == "幻造巨铠":
        if option.slot.zone != "front" or item in worn:
            return 0
        return 80 + 10 * unit.is_output + 4 * (unit.name in FIREFLY_BREAK)
    if item == "行星钻地弹":
        if core or item in worn or (option.action.ingredients and not board.firefly_core_gear_ready):
            return 0
        return {"忘归人": 151, "大丽花": 146, "翡翠": 144, "雪衣": 143, "乱破": 140,
                "波提欧": 129, "千冶·刃": 126}.get(unit.name, 0)
    if item == "信心注入器" and unit.name in {"花火", "星期日", "布洛妮娅", "刻律德菈", "昔涟", "娜塔莎"}:
        return 132 if item not in worn else 44
    uses_skates = bool(option.action.ingredients) and (
        "轮滑鞋" in option.action.ingredients or item in SKATE_RECIPES)
    if (not core and unit.is_output and item in (DAMAGE | {"反重力皮靴", "光速螺旋桨", "星航履"})
            and any(s.zone == "front" and s.unit and s.unit.name == board.core
                    and s.unit.equipment in (0, 1, 2) for s in board.field)):
        return 0
    if not core and not board.firefly_core_gear_ready and reserved_for_firefly(option.action):
        return 0
    if (core and uses_skates and item not in {"反重力皮靴", "光速螺旋桨"}
            and board.stage != board.final_node
            and (option.worn.count("反重力皮靴") < 2 or "光速螺旋桨" not in worn)):
        return 0
    if core and item == "光速螺旋桨":
        return 165 if item not in worn else 75
    if item == "反重力皮靴":
        if core:
            if item not in worn:
                return 172
            has_room = len(option.worn) < 2 or "光速螺旋桨" in worn
            if option.worn.count(item) >= 2 or not has_room:
                return 0
            return 159
        if unit.name == "寒鸦":
            return 141
        if not imminent:
            return 0
    if core and item == "星航履" and item not in worn:
        return 152 if len(option.worn) < 2 or "光速螺旋桨" in worn else 0
    if core and item == "火力风暴潮":
        return 155 if item not in worn else 65
    if core and item == "反螺旋舞步":
        return 153 if item not in worn else 65
    return None


def reroll_opening_environments(titles):
    weak = {"召唤邀请", "反击邀请", "轮岗", "联席决策", "深井角斗场"}
    return len(titles) == 3 and all(name in weak for name in titles)


def investment_cost_text(effect):
    # 免疫致命伤害后的恢复值不是选择卡牌的代价。保留同栏、同组选项中的其他代价。
    if "藏一手" in effect and "免疫" in effect:
        return re.sub(r"生命值变为(?=\d)", "生命值恢复至", effect)
    return effect


def investment_fit(effect, stage, board, boss_stages):
    if "前段发力" in effect and "行动提前" in effect and "强度提高" in effect:
        pressured = (board is not None and stage.startswith(("2-", "3-")) and board.hp is not None
                     and board.recent_loss > 0 and board.hp <= board.recent_loss)
        return (40 if pressured else 10), "全队开战时行动提前并提高前后台强度，强度随行动值衰减"
    if "爆仓" in effect and "敌方目标" in effect and "斩杀" in effect:
        threshold = re.search(r"生命(?:值)?百分比(?:少于|低于)([1-9]\d?)%", effect)
        if threshold:
            percent = int(threshold[1])
            return min(38, 2 * percent), f"我方攻击后斩杀生命低于 {percent}% 的敌方目标，适合限时战收尾"
    if "全武行" in effect and "武器大师" in effect:
        return 8, "立刻获得一件武器大师，额外增益要求实际有人佩戴"
    if "藏一手" in effect:
        hp = board.hp if board else None
        if hp is not None and (hp <= 40 or hp <= board.recent_loss):
            value = 85
        elif board and (board.consecutive_losses >= 2 or hp is not None and hp <= 65):
            value = 55
        else:
            value = 22
        return value, f"当前生命 {hp if hp is not None else '未知'}，致命伤害时免疫并恢复到40，届时获得30经验和80金"
    if "入职礼包" in effect:
        eligible = [s.unit for s in board.field if not s.blocked and s.unit and s.unit.equipment == 2] if board else []
        count = min(4, len(eligible))
        return 8 * count + 8 * any(u.name == "流萤" for u in eligible), f"当前 {count} 名上阵角色可得到随机推荐装备"
    if re.search(r"好运令牌[·•・]彩", effect):
        plane, node = map(int, stage.split("-"))
        remaining = max(0, sum(int(boss.split("-")[1]) for boss in boss_stages[plane-1:]) - node)
        tokens = 1 + remaining // 4
        return 10 + 4 * (tokens - 1), f"立即获得1个令牌，到终战最多可领 {tokens} 个"

    if "人才引进" in effect:
        return 19, "开局得到一个随机四费，可上场过渡或出售回款"
    if "彩虹时代" in effect:
        return 12, "后续投资均为棱彩，兑现取决于拿到的选项，高品质投资还会提高敌人难度"
    if "战力提升" in effect or "战力飙升" in effect:
        return (26 if "战力飙升" in effect else 25), "直接获得一个二星角色过渡，新节点成长只计在本人身上"
    if "击破邀请" in effect:
        return 15, "获得击破星徽，可交给非原生击破队友补羁绊"
    invitation = re.match(r"^([\u4e00-\u9fff]{1,8})邀请(?:获得|$)", effect)
    if invitation and ("星徽" in effect or invitation[1] in {"召唤", "反击"}):
        bond = invitation[1]
        opening = {name for name, _, _ in OPENING_BONDS}
        return (5 if bond in opening else -5), f"只发一枚{bond}星徽，按本队可用的过渡羁绊计"
    if "轮岗" in effect:
        return 1, "每节点随机提高一个费用的出现率，无法指定流萤的费用档"
    if "联席决策" in effect:
        return 9, "到达2-6可额外三选一，不需要改阵或花金币触发"
    if "追击概念股" in effect:
        return 24, "开局的轮滑鞋可直接保留给流萤，过渡后照常转击破"
    if "高效决策" in effect:
        return -45, "限时商店尚未执行限时购牌，不能把免费刷新计为收益"
    evolves = "进化算法" in effect
    if evolves or "打通上下游" in effect or ("每个节点" in effect and "速度增幅额外提高" in effect):
        plane, node = map(int, stage.split("-"))
        ends = [int(boss.split("-")[1]) for boss in boss_stages]
        remaining = max(0, sum(ends[plane-1:]) - node)
        if evolves:
            return 10 + min(26, 2 * remaining), f"每个新节点场上角色叠加4%前后台强度和2%减伤，预计还有 {remaining} 个节点"
        return 9 + min(20, remaining), f"全队获得速度，每过新节点继续叠加，预计还有 {remaining} 个节点"
    if "和平手枪祝福" in effect:
        return 2, "获得手枪、后台强度和初始能量，开战即享受"
    if "健康充值" in effect or "成本控制" in effect:
        hp = board.hp if board else None
        low = hp is not None and hp < 85
        value = 20 if low else 10
        if "成本控制" in effect and int(stage[0]) < 3:
            value += 6
        return value, f"当前生命 {hp if hp is not None else '未知'}，即时生命与上限有助于保住结算评级"
    if "人身意外险" in effect:
        return 12, "每个首领前自动多一次补给，按缺少的核心、击破成员和装备选择"
    if "三三三" in effect or ("3星" in effect and "3费" in effect and "穿戴3件" in effect and "叠加" in effect):
        main = allies = 0
        for slot in board.field if board else ():
            unit = slot.unit
            if not unit or slot.blocked or unit.name in SPECIAL:
                continue
            stacks = sum((unit.stars == 3, (unit.cost or COSTS.get(unit.name)) == 3, unit.equipment == 3))
            if unit.name == "流萤":
                main = max(main, stacks)
            else:
                allies += stacks
        return 12 * main + min(6, 2 * allies), f"流萤可吃 {main} 层，速度 +{main*10}%、强度 +{main*25}%；其他上阵角色共 {allies} 层"
    if "四费晋升" in effect:
        wants_four = board and any((u.cost or COSTS.get(u.name)) == 4 and u.stars == 1
                                   and u.name in (board.lineup or LINEUP).preferences for u in board.units)
        return (9 if wants_four else 4), "即时金币可用，下张四费优先正常阵容所需角色"
    if "打人就打脸" in effect:
        return 5, "幸运一击可施加易伤，按可用的全队增益计"
    if "应援团" in effect or ("后排至少有4个" in effect and "速度" in effect):
        back = sum(s.zone == "back" for s in board.field) if board else 0
        return (32 if back >= 4 else -7), f"已上阵 {back} 名后台，四名可触发全队速度增幅"
    if "返利" in effect or ("购买3个5费" in effect and "金币" in effect):
        upfront = "返利+" in effect or "立刻获得6" in effect
        return (1 if upfront else -6), "只计已知即时收益，流萤路线不会专门购买五费刷返利"
    if "片场解散" in effect or "主角光环全部失效" in effect:
        return -35, "会失去已选的主角光环"
    if "装备方案A" in effect or ("反重力皮靴" in effect and "光速螺旋桨" in effect):
        return 30, "直接获得流萤双核心装备"
    if "二手市场" in effect or "员工投影仪" in effect and re.search(r"刷新.{0,10}20次|20次.{0,8}刷新", effect):
        return -9, "需要累计刷新二十次才到账，按存钱与速本路线折价"
    if "小复制" in effect or "员工投影仪" in effect:
        missing = firefly_copy_count(board, "流萤") if board else 0
        wanted = missing is not None and missing < 9
        return (18 if wanted else 3), "可用投影仪补流萤" if wanted else "流萤已成型或张数未确认"
    if "扩编筹备" in effect or ("财富宝钻" in effect and "3个新节点" in effect):
        plane, node = map(int, stage.split("-"))
        final = (board.final_node if board else None) or boss_stages[-1]
        time_left = plane < 3 or int(final.split("-")[1]) - node >= 3
        return (11 if time_left else -9), "三个节点后自动发宝钻，交给击破队友" if time_left else "宝钻赶不上终战"
    if "公司军火更新" in effect:
        return -19, "每节点转化库存，可能换走留给流萤的轮滑鞋和钻头"
    if "刷刷刷" in effect:
        return 16, "各位面开始获2/3/4次免费刷新，留给普通节点搜主力"
    if "长期主义" in effect:
        plane, node = map(int, stage.split("-"))
        ends = [int(boss.split("-")[1]) for boss in boss_stages]
        steps = max(0, sum(ends[plane-1:]) - node)
        amount = 9 if "+" in effect or "＋" in effect or "9金币" in effect else 7
        immediate = "现在" in effect or "立即" in effect or "立刻" in effect
        payments = min(3, steps) + int(immediate)
        payout = amount * payments
        if board and board.level and board.exp and board.level < 9 and board.gold is not None:
            xp_cost = 4 * ((max(0, board.exp[1] - board.exp[0]) + 3) // 4)
            if board.hp is not None and board.hp <= 30 and (not immediate or board.gold + amount < xp_cost):
                return 2, "生命紧张且首笔收入不能买完本级，优先即时战力"
            bonus = 8 if board.gold < xp_cost <= board.gold + payout else 0
            return min(35, payout) + bonus, f"终战前可领 {payments} 笔，共 {payout} 金；本级还需 {xp_cost} 金"
        return min(14, payout // 2), f"按终战前能到账的 {payout} 金计"
    if "创伤小组" in effect:
        return -12, "减轻行动值惩罚需要先受到致命攻击，生命上限降低30%，仅计即时15%增伤"
    if "幸运星祝福" in effect:
        return 14, "全队立即获得5%速度和15%幸运一击率，幸运星可装备或重铸"
    if "经验到账" in effect:
        if board and board.level == 6 and board.exp and board.exp[1] - board.exp[0] <= 10 and stage.startswith("1-") and not board.core_upgraded:
            return -5, "可能越过六级找二星流萤的窗口"
        return (17 if board and board.level is not None and board.level < 9 else 3), "直接获得十经验，缩短下个等级的买经验支出"
    if "招财狗" in effect:
        losing = board and (board.recent_loss > 0 or board.consecutive_losses > 0)
        return (-3 if losing else 4), "只有战斗获胜且未损失小队生命时才发金币"
    if "伙伴总动员" in effect:
        early = board is not None and board.level is not None and board.level < 6
        over_six = (board is not None and board.level == 6 and board.exp
                    and board.exp[1] - board.exp[0] <= 12 and firefly_copy_count(board, "流萤") != 9)
        return (-18 if over_six else 8 if early else 1), "按即时12经验估值，不为召唤力另凑阵容"
    if "阿哈大悦" in effect:
        return -3, "击破队只计简易武装箱，不计欢愉伤害"
    if "火药味" in effect:
        return 28, "开局拿两个武装箱，选流萤材料"
    if "自由市场" in effect:
        if "简易装备" in effect and any(word in effect for word in ("武装箱", "集装箱")):
            return 40, "说明确认简易装备可转装备箱，补流萤所缺材料"
        return 0, "未读到装备转换条件"
    if "击破概念股" in effect:
        return 52, "开局补击破角色和材料，提高击破角色刷新概率"
    if "群攻概念股" in effect:
        return 21, "开局群攻过渡并获得以太钻头，可留给流萤"
    if "蓝钻贵族" in effect:
        return 22, "开局蓝钻加一个自选基础装备箱"
    if "增发货币" in effect:
        return 18, "分位面收取晶矿，支持买牌和升级"
    if "银·金·彩" in effect:
        return 7, "固定投资提供银、金、彩三种品质，按可用效果选择；开局没有即时战力"
    if "过剩经费" in effect:
        return 32, "每次补给多带一件装备，两件都检查轮滑鞋"
    if "深井角斗场" in effect:
        return -18, "需五连胜才获得宝钻，不计为开局经济"
    if "光环采购" in effect:
        return 20, "两次主角节点能实际使用免费刷新，保留可用光环换另一侧"
    if "经济过热" in effect:
        return 7, "奖励节点改为扑满，按可打倒的目标领取战利品"
    if "蓝海" in effect:
        return 4, "只计开局额外六金，随机环境尚未确定"
    return 0, ""


ITEM_PRIORITIES = ("反重力皮靴", "光速螺旋桨", "火力风暴潮", "轮滑鞋", "星航履", "以太钻头", "反螺旋舞步",
                 "光能电池", "折叠小刀", "生命之花")


def _eight_ready(board: Board) -> bool:
    names = {s.unit.name for s in board.slots if s.occupied and not s.blocked and s.unit}
    return (board.core in names and len(names & FIREFLY_BREAK) >= 4 and bool(names & board.sustain)
            and bool(names & {"寒鸦", "翡翠", "千冶·刃"})
            and (board.used >= 8 or board.used + _open_field_count(board) >= 8))


def _ninth_ready(board: Board) -> bool:
    """只统计能上阵的不同名队员，额外人口、重复卡和第二名生存不凑数。"""
    if board.core != "流萤" or board.level != 8 or board.used != board.capacity:
        return False
    field = {s.unit.name for s in board.field if s.unit and not s.blocked}
    candidates = _bench_candidates(board)
    names = field | {s.unit.name for s in candidates}
    if (board.core not in names or not names & board.sustain
            or len((names & set(board.lineup.preferences)) - board.sustain) < 8):
        return False
    expanded = replace(board, capacity=board.capacity + 1)
    empty = [s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked]
    front = [s for s in board.field if s.zone == "front"]
    for source in candidates:
        if source.unit.name in board.sustain:
            if field & board.sustain:
                continue
        elif source.unit.name not in board.lineup.preferences:
            continue
        if any(can_move(expanded, source, dest) for dest in empty):
            return True
        if source.unit.front and any(_front_yielders(expanded, front, dest) for dest in empty if dest.zone == "back"):
            return True
    return False


def _level_nine_after_loss(board: Board) -> bool:
    return (board.recent_loss > 0 or board.consecutive_losses > 0) and _ninth_ready(board)


def can_expand(board: Board, price: int | None) -> bool:

    if board.level is None or board.level >= 9:
        return False
    if board.level == 8 and not (_eight_ready(board) or _ninth_ready(board)):
        return False
    if board.lineup and _progress(board)[:2] < board.lineup.level_from:
        return False
    if firefly_holds_level(board):
        return False
    if _buy_firefly_shop_six(board, price):
        return True
    if not (price == 4 and board.level is not None and board.level < 10
            and board.front_count > 0):
        return False
    if _progress(board)[0] >= 2 and board.level < 9:
        return True
    if board.used != board.capacity:
        return False
    if _level_six_firefly(board) and _progress(board)[0] == 1:
        return False
    if (board.core_ready and _progress(board)[:2] > (1, 7)
            and board.level in (6, 7, 8) and board.stage != board.final_node):
        return True
    if board.exp and _progress(board)[0] <= 2 and not _progress(board)[2]:
        total = price * experience_purchases(board.exp)
        field = {s.unit.name for s in board.field if s.unit}
        if (board.core in field and len(field & FIREFLY_BREAK) >= 2 and total >= 16
                and board.gold is not None and board.gold - total < 50):
            vacancies = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
            useful = set(board.lineup.preferences) - field
            if board.capacity < 7:
                useful -= {"翡翠", "千冶·刃"}
            if field.isdisjoint(board.sustain):
                useful |= board.sustain
            if not any(s.unit.name in useful and any(_can_deploy_to(board, s.unit, z) for z in vacancies)
                       for s in _bench_candidates(board)):
                return False
        if ((board.level == 6 or _firefly_weak_opening(board)) and not board.core_ready
                and total >= 16 and (board.gold or 0) < total + 30):
            needed = (FIREFLY_BREAK - field) | (board.sustain if field.isdisjoint(board.sustain) else set())
            if not any(s.unit.name in needed
                       for s in _bench_candidates(board)):
                return False
    # 攻略停搜后直接升人口，新开的位置再找关键辅助补上；其余情况要有能上场的候补才升。
    return _open_field_count(board) > 0 or search_settled(board)


def observed_shop_level(level, stage, capacity, exp, previous):
    if (level is None and previous and previous.stage == stage and previous.capacity == capacity
            and exp and previous.exp and exp[1] == previous.exp[1] and exp[0] >= previous.exp[0]):
        return previous.level
    return level


def midgame_attack_reserve(board):
    field = {s.unit.name for s in board.field if s.unit and not s.blocked}
    # 第二首领前若再掉上场的血就会跌过搜牌线，八人齐场时先在本级补寒鸦和升星。
    boss_loss = (board.recent_loss if board.level == board.used == board.capacity == 8
                 and any((board.first_boss, board.stage) == bosses[:2] for bosses in BOSS_STAGES.values()) else 0)
    if (board.hp is not None and board.hp - boss_loss <= 65 and board.level in (7, 8)
            and board.core_ready and len(field & FIREFLY_BREAK) >= 4
            and field & board.sustain and not _owned(board, "寒鸦")):
        return 20
    return 50


def experience_reserve(board: Board) -> int | None:

    plane, node, _ = _progress(board)
    if (plane == 1 and 3 <= node <= 6 and board.level == 4 and board.recent_loss > 0
            and board.used == board.capacity and _open_field_count(board)):
        return COSTS[board.core]
    if plane >= 2 and board.level in (6, 7, 8):
        if _level_nine_after_loss(board):
            return 0
        if (board.level == board.used == board.capacity == 7
                and (plane >= 3 or any((board.first_boss, board.stage) == bosses[:2]
                                       for bosses in BOSS_STAGES.values()))
                and _eight_ready(board)):
            # 第八人已经到手，首领前把整级预算用于实际出战人数。
            return 0
        if (plane == 3 and board.stage != board.final_node and board.level == board.used == board.capacity == 8
                and one_loss_from_exit(board)):
            # 八人已就位，升九只多一张无装的一星辅助。给场上已有的对子留出买第三张的钱。
            ninth = _bench_candidates(board)
            if ninth and all(s.unit.name in {"翡翠", "千冶·刃"} and s.unit.stars == 1
                             and s.unit.equipment == 0 for s in ninth):
                pairs = {s.unit.name for s in board.field if s.unit and s.unit.stars == 1
                         and s.unit.name in LINEUP.preferences and _merge_ready(_owned(board, s.unit.name))}
                if len(pairs) >= 2:
                    return sum(SUPPLY_COST[name] for name in pairs)
        if (board.hp is not None and board.hp <= 35 or one_loss_from_exit(board)
                or board.level == 6 and _progress(board)[:2] >= (2, 5)):
            return 0
        if plane == 2 and board.level == board.used == board.capacity == 6 and board.core_ready:
            field = {s.unit.name for s in board.field if s.unit and not s.blocked}
            if field & board.sustain and len(field & FIREFLY_BREAK) == 3:
                vacancies = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
                if any(s.unit.name in FIREFLY_BREAK - field and any(_can_deploy_to(board, s.unit, z) for z in vacancies)
                       for s in _bench_candidates(board)):
                    return 40
        return midgame_attack_reserve(board)
    if plane >= 2 and (board.level or 0) < 6:
        return 0
    if board.level == 5 and board.stage == "1-7":
        return _firefly_six_reserve(board)
    if board.hp is not None and board.hp > 55 and board.recent_loss < 10:
        if _first_plane(board) and board.stage != board.first_boss and (board.level or 0) >= 4:
            return 50
        if board.stage == board.first_boss and board.core_ready:
            names = {s.unit.name for s in board.field if s.unit}
            count = len(names & FIREFLY_BREAK)
            if count >= 2 and (board.exp is None or experience_purchases(board.exp) > 2):
                vacancies = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
                incoming = {s.unit.name for s in _bench_candidates(board)
                            if any(_can_deploy_to(board, s.unit, z) for z in vacancies)}
                if board.level == board.used == board.capacity == 5 and count < 4 and incoming & (FIREFLY_BREAK - names):
                    return 10
                new_tier = count in (3, 5) and bool(incoming & FIREFLY_BREAK)
                first_sustain = not names & board.sustain and bool(incoming & board.sustain)
                if not (new_tier or first_sustain or "大丽花" in incoming):
                    return 50
    return None


def xueyi_deployment(board, candidates, field_names):
    snow = next((s for s in candidates if s.unit.name == "雪衣"), None)
    if not snow and "雪衣" not in field_names:
        return ()
    spare = next(iter(board.empty_bench), None)
    # 续局可能只完成了旧换位的第一步。先恢复已拥有的两名击破辅助，再考虑雪衣。
    if not _first_plane(board) or board.stage == board.first_boss:
        supports = [s for s in candidates if s.unit.name in BREAK_SUPPORTS - field_names]
        options = [moves for moves in _opening_exchanges(board, supports)
                   if len(moves) == 1 or moves[0][0].unit.name in XUEYI_REPLACEMENTS | {"雪衣"}]
        if options:
            return min(options, key=lambda moves: (len(moves), moves[0][0].unit.name == "雪衣"))
    if snow is None:
        return ()
    if board.used < board.capacity:
        return next(_opening_exchanges(board, (snow,)), ())
    if spare is None:
        return ()
    donors = sorted((s for s in board.field if s.unit and s.unit.name in XUEYI_REPLACEMENTS
                     and can_move(board, s, spare, allow_halo_retirement=True)),
                   key=lambda s: s.unit.has_halo)
    for donor in donors:
        first = (donor, spare)
        after = _opening_after(board, (first,))
        seats = sorted((s for s in after.slots if s.zone != "bench" and not s.occupied and not s.blocked),
                       key=lambda s: (s.zone != "front", s.point != donor.point))
        for seat in seats:
            if can_move(after, snow, seat):
                return first, (snow, seat)
        for seat in seats:
            for shift in after.field:
                if shift.zone == seat.zone or not can_move(after, shift, seat):
                    continue
                shifted = _opening_after(after, ((shift, seat),))
                if can_move(shifted, snow, _empty(shift)):
                    return first, (shift, seat), (snow, _empty(shift))
    return ()


def _sparkle_deployment(board, front, rear, spare, candidates, field_names):
    """花火给流萤拉条。能调前后台就调位，满员时允许牺牲六击破。"""
    sparkle = next((s for s in candidates if s.unit.name == "花火" and s.unit.front), None)
    if not sparkle or board.core not in field_names:
        return ()
    if board.used < board.capacity:
        direct = next((s for s in front if can_move(board, sparkle, s)), None)
        if direct:
            return ((sparkle, direct),)
        empty = next((s for s in rear if not s.occupied and not s.blocked), None)
        if empty:
            shift = max(_front_yielders(board, front, empty),
                        key=lambda s: slot_priority(board, s.unit, "back") - slot_priority(board, s.unit, "front"),
                        default=None)
            if shift:
                return ((shift, empty), (sparkle, _empty(shift)))
    if not spare:
        return ()
    options = []
    for victim in board.field:
        if not victim.unit or not can_move(board, victim, spare):
            continue
        name = victim.unit.name
        if name in board.sustain | BREAK_SUPPORTS | {"雪衣", "寒鸦"}:
            continue
        moves = ((victim, spare),)
        if victim.zone == "front":
            seat = _empty(victim)
        else:
            shift = next(iter(_front_yielders(board, front, _empty(victim))), None)
            if not shift:
                continue
            moves += ((shift, _empty(victim)),)
            seat = _empty(shift)
        # 过渡位先让。正式成员中优先用波提欧、乱破换回花火，能保四击破就保四。
        keep_four = len((field_names - {name}) & FIREFLY_BREAK) >= 4
        score = (keep_four, name not in board.lineup.preferences, name in {"波提欧", "乱破"},
                 -len(moves), -(victim.unit.stars or 0), -(victim.unit.equipment or 0))
        options.append((score, (*moves, (sparkle, seat))))
    return max(options, key=lambda option: option[0])[1] if options else ()


def priority_deployment(board, front, rear, spare, candidates, field_names):

    field_sustain = field_names & board.sustain

    if snow_replaces_rappa(board):
        if field_names & XUEYI_REPLACEMENTS:
            need_sustain = not field_sustain
            replacement_names = board.sustain if need_sustain else {"寒鸦", "翡翠"}
            incoming = [s for s in candidates if s.unit.name in replacement_names]
            swaps = (moves for moves in _opening_exchanges(board, incoming)
                     if moves[0][0].unit.name in XUEYI_REPLACEMENTS)
            swap = max(swaps, key=lambda moves: (sustain_priority(moves[-1][0].unit.name),
                       slot_priority(board, moves[-1][0].unit, moves[-1][1].zone)), default=None)
            if swap:
                return swap
    active_rank = min((sustain_priority(n) for n in field_sustain), default=-1)
    if len(field_sustain) <= 1 and (field_sustain or not _transition(board)):
        healers = [s for s in candidates if s.unit.name in board.sustain
                   and sustain_priority(s.unit.name) > active_rank]
        options = []
        for moves in _opening_exchanges(board, healers):
            incoming = moves[-1][0].unit
            if field_sustain and len(moves) == 1:
                # 人口尚有空格时，先腾出现役低顺位治疗的席位，再上新的单生存。
                old = min((s for s in board.field if s.unit and s.unit.name in field_sustain and spare
                           and can_move(board, s, spare)), key=lambda s: sustain_priority(s.unit.name), default=None)
                if not old:
                    continue
                moves = ((old, spare), *moves)
            if len(moves) > 1:
                victim = moves[0][0].unit
                if (victim.name == board.core or field_sustain and (victim.name not in board.sustain
                        or sustain_priority(victim.name) >= sustain_priority(incoming.name))):
                    continue
            after = _opening_after(board, moves)
            if not after.front_count:
                continue
            names = {s.unit.name for s in after.field if s.unit}
            options.append(((sustain_priority(incoming.name),
                             len(names & FIREFLY_BREAK) >= 4, len(names & {"大丽花", "忘归人"}),
                             sum(slot_priority(board, s.unit, s.zone) for s in after.field if s.unit)), moves))
        if options:
            return max(options, key=lambda option: option[0])[1]
    if spare and len(field_sustain) > 1 and not _transition(board):
        healers = [s for s in board.field if s.unit and s.unit.name in board.sustain]
        keep = max(healers, key=lambda s: (sustain_priority(s.unit.name), s.unit.stars or 0,
                                           s.unit.equipment or 0, -s.index))
        retired = [s for s in healers if s != keep and can_move(board, s, spare)
                   and not (s.zone == "front" and board.front_count == 1)]
        if retired:
            old = min(retired, key=lambda s: (sustain_priority(s.unit.name), s.unit.stars or 0, s.index))
            return ((old, spare),)
    if moves := _sparkle_deployment(board, front, rear, spare, candidates, field_names):
        return moves
    # 五击破加翡翠优先于六击破。加人口或换人中断后，先把翡翠补到后台空位。
    if FIREFLY_BREAK - {"乱破"} <= field_names:
        jade = next((s for s in candidates if s.unit.name == "翡翠" and s.unit.back), None)
        if jade:
            if board.used < board.capacity:
                seat = next((s for s in rear if can_move(board, jade, s)), None)
                if seat:
                    return ((jade, seat),)
            elif spare:
                rappa = next((s for s in rear if s.unit and s.unit.name == "乱破"
                              and can_move(board, s, spare, allow_halo_retirement=True)), None)
                if rappa:
                    return ((rappa, spare), (jade, _empty(rappa)))
    boothill = next((s for s in candidates if s.unit.name == "波提欧"), None)
    if boothill:
        protected = {board.core, "雪衣", "花火", "寒鸦"} | field_sustain | BREAK_SUPPORTS
        moves = (m for m in _opening_exchanges(board, (boothill,)) if m[-1][1].zone == "front"
                 and (len(m) == 1 or m[0][0].unit.name not in protected))
        plan = min(moves, key=lambda m: (len(m), slot_priority(board, m[0][0].unit, m[0][0].zone)),
                   default=None)
        if plan:
            return plan
    return xueyi_deployment(board, candidates, field_names)


def _dahlia_has_space(board: Board, count: int) -> bool:
    """非即时合成至少留一格调位。流萤已有两个二星时，给两人各留到合成前一张。"""
    if count in (2, 5, 8):
        return True
    free = len(board.empty_bench)
    if free < (3 if count in (3, 4) else 2):
        return False
    # 八级后还没拿到寒鸦，先给她留一格，再考虑第四张大丽花。
    if count == 3 and free == 3 and (board.level or 0) >= 8 and not _owned(board, "寒鸦"):
        return False
    fly = firefly_copy_count(board, board.core)
    if count >= 3 and fly in (6, 7):
        dahlia_slots = 2 if count in (3, 6) else 1
        return free >= (8 - fly) + dahlia_slots
    return True


def _dahlia_roll_budget(board: Board) -> int | None:
    """只为二星或最后三张主动搜牌，预留从当前张数补齐目标的最低买价。"""
    count = _dahlia_count(board)
    if count not in (0, 1, 2, 6, 7, 8) or not _dahlia_has_space(board, count):
        return None
    return (3 - count if count < 3 else 9 - count) * SUPPLY_COST["大丽花"]


def _last_upgrade_cost(board: Board) -> int:
    if firefly_copy_count(board, board.core) == 8:
        return COSTS[board.core]
    return SUPPLY_COST["大丽花"] if _dahlia_count(board) in (2, 8) else 0


def _search_dahlia(board, price, refreshes, experience_price):
    if not board.core_ready or (board.level or 0) < 6 or board.used < board.capacity:
        return False
    if _first_plane(board) and board.stage not in ("1-7", board.first_boss):
        return False
    budget = _dahlia_roll_budget(board)
    if budget is None or not any(s.unit and s.unit.name in board.sustain for s in board.field):
        return False
    if should_buy_exp(board, experience_price) or should_probe_exp(board, experience_price):
        return False
    if price == 0:
        return refreshes < 12 and board.gold >= budget
    reserve = 30 if board.stage == "1-7" else 50
    return refreshes < 3 and board.gold >= reserve + price + budget


def refresh_override(board, price, refreshes, experience_price):

    plane, node, final = _progress(board)
    if board.stage in ("1-1", "1-2") or (
            board.first_boss == "1-9" and board.stage in ("1-8", "2-6", "3-6")):
        return False
    if price > 0 and _buy_firefly_shop_six(board, experience_price):
        return False
    if _level_nine_after_loss(board) and should_buy_exp(board, experience_price):
        return False
    if (not board.has_bench_space and _dahlia_count(board) == 6
            and not any(_merge_ready(_owned(board, name)) for name in board.lineup.preferences)):
        # 满席可以直接买货架上的二星大丽花，不专门刷新等二星商品。
        return False
    if final:
        if not (board.has_bench_space or has_merge_pair(board)):
            return False
        if price == 0:
            return refreshes < 32
        if should_buy_exp(board, experience_price) and (board.level == 8 or _open_field_count(board)):
            return False
        return board.gold >= price + _last_upgrade_cost(board)
    if board.stage == "3-5" and board.final_node in (None, "3-7"):
        # 遭遇前集中搜主队。
        if (board.level or 0) < 9 and should_buy_exp(board, experience_price):
            return False
        if not board.has_bench_space and not has_merge_pair(board):
            return False
        carry = any((n := firefly_copy_count(board, name)) is not None and n < 9 for name in ("流萤", "雪衣"))
        allies = any(s.unit and s.unit.stars == 1 and s.unit.name in LINEUP.preferences for s in board.field)
        missing = any(not _owned(board, name) for name in ("寒鸦", "翡翠"))
        buy_budget = _last_upgrade_cost(board) or (5 if carry or allies or missing else _dahlia_roll_budget(board))
        if not buy_budget:
            return False
        if price == 0:
            return refreshes < 32 and board.gold >= buy_budget
        return board.gold >= price + buy_budget
    if _search_dahlia(board, price, refreshes, experience_price):
        return True
    danger = one_loss_from_exit(board)
    if not board.has_bench_space and not (danger and has_merge_pair(board)):
        if not ((plane >= 2 or board.stage == "1-7") and _merge_ready(_owned(board, board.core))):
            return False
    urgent = board.hp is not None and board.hp <= 55
    lacks_sustain = (firefly_needs_sustain(board) and (plane >= 2 and node >= 4 or board.consecutive_losses >= 2)
                     and not any(u.name in board.sustain for u in board.units))
    reserve = midgame_attack_reserve(board)
    if plane >= 2 and board.level == 8 and (not _eight_ready(board) or reserve == 20):
        if danger or (board.hp is not None and board.hp <= 35 and board.used < board.capacity
                      and not _open_field_count(board)):
            reserve = 0
        return refreshes < 32 and board.gold >= reserve + price + 5
    if (plane >= 2 and (board.level or 0) < 9
            and should_buy_exp(board, experience_price)):
        return False
    if (plane >= 2 and (board.level or 0) < 9 and price > 0
            and not danger and not lacks_sustain):
        # 严重战损时可为第四名击破短搜。能升整级、队内已有第四人或预算不足时继续速本。
        if (plane != 2 or board.hp is None or refreshes >= 3 or not board.empty_bench
                or experience_price != 4 or not board.exp):
            return False
        upgrade = experience_purchases(board.exp) * experience_price
        field = {s.unit.name for s in board.field if s.unit and not s.blocked} & FIREFLY_BREAK
        owned = {u.name for u in board.units} & FIREFLY_BREAK
        if board.core not in field or len(field) != 3 or field != owned or upgrade <= board.gold:
            return False
        if board.recent_loss < 10 or board.hp >= 3 * board.recent_loss:
            return False
        fourth_cost = min(SUPPLY_COST[name] for name in FIREFLY_BREAK - owned)
        return board.gold >= 20 + price + fourth_cost
    if _progress(board)[:2] >= (1, 7):
        target = _firefly_roll_target(board)
        if not any((s.unit.stars or 0) >= target for s in _owned(board, board.core)):
            if not price:
                return refreshes < 32 and board.gold >= COSTS[board.core]
            if plane == 1 and not board.core_upgraded:
                emergency = not board.front_output_count or board.hp is not None and board.hp <= max(10, board.recent_loss)
                if board.stage in ("1-7", board.first_boss):
                    copies = firefly_copy_count(board, board.core)
                    if copies is None:
                        return False
                    needed = max(0, 3 - copies)
                    return needed > 0 and board.gold >= price + needed * COSTS[board.core]
                reserve = 0 if emergency else 20
                limit = 32 if emergency else 3
            else:
                reserve = 30 if board.core_upgraded else 0
                limit = 3 if board.core_upgraded else 32
            return refreshes < limit and board.gold >= reserve + price + COSTS[board.core]
        if board.stage == "1-7":
            return False
    if _first_plane(board):
        field = {s.unit.name for s in board.field if s.unit}
        has_damage = any(s.unit and (s.unit.is_output or s.unit.name in OPENING_CARRIES) for s in board.field)
        if board.stage == board.first_boss:
            owned_breakers = {u.name for u in board.units} & FIREFLY_BREAK
            if not board.core_upgraded or len(owned_breakers) < 2:
                return refreshes < 32 and board.gold >= price + 3
            if len(owned_breakers) != 3:
                return False
            fourth_cost = min((SUPPLY_COST[n] for n in FIREFLY_BREAK - owned_breakers
                               if SUPPLY_COST.get(n, 5) <= 3), default=None)
            reserve = 10 if urgent or board.recent_loss >= 10 else 20
            unarmed_core = any(s.zone == "front" and s.unit and s.unit.name == board.core
                               and s.unit.equipment == 0 and (s.unit.stars or 0) >= 2 for s in board.field)
            limit = 6 if board.hp is not None and board.hp <= 50 and unarmed_core else 3
            return fourth_cost is not None and refreshes < limit and board.gold >= reserve + price + fourth_cost
        if price == 0:
            return refreshes < 2
        if has_four_breakers(board):
            return False
        weak = urgent or board.recent_loss >= 10 or not has_damage
        damage = set(opening_bonds(field)) - {"击破"}
        one_short = not damage and any(label != "击破" and len(field & members) == minimum - 1
                                       for label, minimum, members in OPENING_BONDS)
        if not weak and board.recent_loss <= 0 and node < 7 and (board.core in field or damage):
            # 有前台输出且最近未净掉血，补过渡羁绊要先留足利息。
            return one_short and refreshes < 1 and board.gold >= 50 + price + 3
        return (weak or one_short) and refreshes < (2 if weak else 1) and board.gold >= price + 3 + (5 if weak else 15)
    if (lacks_sustain and not final and price > 0 and refreshes < 3 and board.gold >= 30 + price + 5
            and (board.used < board.capacity or len(board.empty_bench) >= 2)):
        return True
    if (price > 0 and not final and not urgent and board.recent_loss < 10
            and board.core_ready and board.gold < 50 + price + COSTS[board.core]):
        return False
    if (plane >= 2 and board.core_ready and not urgent and board.recent_loss < 10
            and board.level in (6, 7, 8) and not lacks_sustain and board.used == board.capacity):
        return price == 0 and refreshes < 12 and not should_buy_exp(board, experience_price)
    return None


def emergency_opening_pair(board, offer, offers, unit, field, active):
    if not active or board.recent_loss < 15 or offer.cost > 2 or len(board.empty_bench) < 2:
        return False
    pool = {o.name: _potential_offer(board, o) for o in offers
            if o.name != offer.name and 0 < o.cost <= 2 and board.gold >= o.cost + offer.cost}
    reserves = {s.unit.name: s.unit for s in board.slots if s.zone == "bench" and s.unit and not s.blocked}
    pool.update(reserves)
    for name, partner in pool.items():
        if name in field or name == unit.name or not any(
                bond not in active and bond != "击破" and {name, unit.name} <= members
                and len(field & members) == need - 2 for bond, need, members in OPENING_BONDS):
            continue
        additions = (unit,) if name in reserves else (unit, partner)
        seats = dict(zip((s.point for s in board.empty_bench), additions))
        projected = replace(board, slots=tuple(replace(s, unit=seats[s.point], occupied=True)
                                               if s.point in seats else s for s in board.slots))
        for _ in range(2):
            moves = _opening_deployment(projected, _bench_candidates(projected))
            if not moves:
                break
            projected = _opening_after(projected, moves)
            deployed = {s.unit.name for s in projected.field if s.unit}
            if ({unit.name, name} <= deployed
                    and len(set(opening_bonds(deployed)) - {"击破"}) > len(active)):
                return True
    return False


def opening_offer(board, offer, offers, unit, field, open_bench, target_sustain):

    name = offer.name
    active = set(opening_bonds(field)) - {"击破"}
    completes = improves_opening_bonds(field, name)
    current = bool(opening_bonds(field))
    partners = {s.unit.name for s in board.slots if s.zone == "bench" and s.unit and not s.blocked}
    partners.update(o.name for o in offers if o.name != name and 0 < o.cost <= 2
                    and board.gold >= o.cost + offer.cost)
    pair = (not active and offer.cost <= 2 and open_bench >= 2 and any(
        set(opening_bonds(field | {name, partner})) - set(opening_bonds(field | {partner}))
        - {"击破"} for partner in partners if name != partner))
    missing_carry = not any(s.unit and (s.unit.is_output or s.unit.name in OPENING_CARRIES)
                            for s in board.field)
    if completes and offer.cost <= 3:
        value = 126
    elif (board.capacity >= 4 and current and name in board.sustain and offer.cost <= 2
          and (name == target_sustain or not any(u.name in board.sustain for u in board.units))):
        value = 119
    elif pair or emergency_opening_pair(board, offer, offers, unit, field, active):
        pair = True
        value = 112
    elif missing_carry and name in OPENING_CARRIES and offer.cost <= 3:
        value = 120
    elif (board.used + _open_field_count(board) < board.capacity
          and offer.cost <= 2 and name in OPENING_CARRIES):
        value = 85
    else:
        return None, "过渡期只买能补伤害、激活羁绊或转流萤队的首张牌"
    if (name not in FIREFLY_BREAK and not _opening_offer_fits(board, unit)
            and not (pair or completes and offer.cost <= 2 and open_bench >= 2)):
        return None, "当前站位无法用这张牌补强"
    return value, None


def first_high_cost(offer, copies):
    fee = SUPPLY_COST.get(offer.name, offer.cost if offer.stars == 1 else None)
    return not copies and fee in (4, 5)


def _dahlia_offer(board, offer, offers, copies, level_budget):
    count = _dahlia_count(board)
    if count is None:
        return None, "大丽花有锁定卡或星级未确认"
    if count + 3 ** (offer.stars - 1) > 9:
        return None, "大丽花已够三星或购买后会超出九张"
    merging = merge_purchase(board, offer)
    if not board.has_bench_space and not merging:
        return None, "备战席已满且买入无法立即合成"
    pair = same_shop_merge(board, offer, offers, copies)
    # 第六张只会多出一个二星。第三、九张才会提高场上星级。
    finish = (offer.stars == 2 and (count < 3 or count == 6)
              or count in (2, 8) and merging or count in (1, 7) and pair)
    if finish:
        return 159, None
    if not count:
        return 149, None
    if not pair and not _dahlia_has_space(board, count):
        return None, "保留调位和流萤合星需要的备战席"
    if level_budget is not None and board.gold >= level_budget > board.gold - offer.cost:
        return None, "保留本轮整级经验预算"
    if count < 3:
        if board.gold < 2 * offer.cost:
            return None, "留足合成二星大丽花的购卡金"
        return 114, None

    # 第二个二星用余钱攒，已有两个二星才集中补最后三张。
    if count < 6:
        reserve = 20 if (board.level or 0) >= 9 or (board.stage.startswith("3-") and merging) else 50
        # 攒第四、五张前，先算上补完三星流萤和第二个二星大丽花的卡钱。
        if count < 5:
            reserve += _copies_short(board, board.core, 3) * COSTS[board.core]
        purchase = max(offer.cost, (6 - count) * SUPPLY_COST["大丽花"])
        if board.stage == board.final_node or board.gold < reserve + purchase:
            return None, "暂不动用升本或终战资金攒第二个二星大丽花"
        return 72, None
    if board.gold < (9 - count) * SUPPLY_COST["大丽花"]:
        return None, "剩余金币不足以补齐三星大丽花"
    return 114, None


def natural_offer(board, offer, copies, field, experience_price):
    """给自然货架上的核心牌定价，也可返回这张牌应跳过的原因。"""
    plane, _, _ = _progress(board)
    name = offer.name
    open_bench = bool(board.empty_bench)
    if name == "花火" and not copies and open_bench:
        return 152, None
    if (name == "翡翠" and not copies and FIREFLY_BREAK - {"乱破"} <= field
            and open_bench and (board.used < board.capacity or len(board.empty_bench) >= 2)):
        return 125, None
    if name == "缇宝" and not copies:
        seats = [s for s in board.slots if s.zone == "back" and not s.occupied and not s.blocked]
        purchases = experience_purchases(board.exp)
        xp_price = 4 if experience_price is None else experience_price
        next_seat = (board.stage == board.first_boss and board.used == board.capacity
                     and board.core_ready and field & board.sustain and open_bench and purchases
                     and (board.level or 0) in (5, 6, 7, 8)
                     and board.gold - offer.cost >= max(50, purchases * xp_price))
        expanded = replace(board, capacity=board.capacity + 1) if next_seat else board
        bench_fills = any(s.zone == "bench" and s.unit and s.unit.name not in field
                          and not (s.unit.name in board.sustain and _sustain_limit_reached(board, field))
                          and any(can_move(expanded, s, seat) for seat in seats) for s in board.slots)
        if next_seat and len(field & FIREFLY_BREAK) >= 4 and seats and not bench_fills:
            return 103, None
        if (plane < 2 or len(field & FIREFLY_BREAK) < 4 or board.used >= board.capacity or not seats
                or bench_fills):
            return None, "后台无需自然补位或本轮优先升级"
    if name in {"流萤", "雪衣"}:
        count = firefly_copy_count(board, name)
        if any(s.blocked and s.unit and s.unit.name == name for s in board.slots):
            return None, "同名卡位被锁定"
        if count is None:
            unknown = "、".join(f"{s.zone}第{s.index + 1}格" for s in copies if s.unit.stars not in (1, 2, 3))
            return None, f"已有{name}星级未核实（{unknown}）"
        if count >= 9:
            return None, f"已有{name}折合{count}张，已够三星"
        if open_bench or offer.stars == 1 and _merge_ready(copies):
            if name == board.core and count + 3 ** (offer.stars - 1) == 9:
                return 160, None
            return (158 if name == board.core else 150), None
        return None, "备战席已满且买入无法立即合成"
    if plane == 1 and open_bench and board.capacity >= 4 and first_firefly_member(board, name):
        owned = {s.unit.name for s in board.slots if s.unit and s.occupied and not s.blocked}
        if len(owned & FIREFLY_BREAK) == 3:
            return 146, None
    if (name in {"千冶·刃", "寒鸦", "翡翠"} and first_high_cost(offer, copies) and _transition(board)):
        if open_bench:
            return 108, None
        return None, "备战席已满，无法保留首张高费辅助"
    if name in board.sustain:
        best = best_sustain(board)
        rank = sustain_priority(name)
        if best and name != best.unit.name and rank <= sustain_priority(best.unit.name):
            return None, "只保留一名生存，已有同顺位或更高顺位角色"
        if not copies:
            if not open_bench:
                return None, "备战席已满，无法买入新的生存"
            return (161 if best is None else 145) + rank, None
        if (plane >= 2 and name in {"白露", "风堇"} and name in field and best and best.unit.name == name
                and offer.stars == 1 and all(slot.unit.stars == 1 for slot in copies)):
            if _merge_ready(copies) or (len(copies) == 1 and len(board.empty_bench) >= 2
                                        and board.gold - offer.cost >= 20):
                return 115, None
    if (plane >= 2 and name == "花火" and offer.stars == 1
            and any(s.zone == "front" and s.unit and not s.blocked and s.unit.name == name for s in board.field)
            and copies and all(not s.blocked and s.unit.stars == 1 for s in copies)):
        # 前台花火要扛伤害。宽裕时留自然货架的第二张，第三张直接升星。
        if _merge_ready(copies) or (len(copies) == 1 and len(board.empty_bench) >= 2
                                    and board.gold - offer.cost >= 50):
            return 104, None
    if (board.stage == "3-5" and board.final_node in (None, "3-7") and name in field and name in LINEUP.preferences
            and copies and all(s.unit.stars == 1 for s in copies) and len(copies) == 1
            and len(board.empty_bench) >= 2 and board.gold >= 2 * offer.cost + 2):
        return 91, None
    if (plane == 1 and name == "波提欧" and name in field and field & board.sustain
            and offer.stars == offer.cost == 1 and copies and all(slot.unit.stars == 1 for slot in copies)):
        if _merge_ready(copies) or (len(copies) == 1 and len(board.empty_bench) >= 2
                                    and board.gold >= 3 and (board.gold > 50 or board.gold % 10)):
            return 112, None
    if _first_plane(board) and name != board.core and any(u.name == name for u in board.units):
        return None, "第一位面暂缓这张重复牌，保留金币"
    return None, None


def upgrade_budget_skip_reason(board, offer, copies, field, visible_pair, level_budget):
    plane, _, final = _progress(board)
    name = offer.name
    deployed_healer = bool(field & board.healers)
    open_bench = len(board.empty_bench)
    target_sustain = "风堇"
    expand = level_budget is not None and board.gold >= level_budget
    best_star = max((s.unit.stars or 0 for s in copies), default=0)
    merging = offer.stars == 1 and _merge_ready(copies)
    one_on_hand = sum(s.unit.stars == 1 for s in copies) == 1
    buy_boothill_pair = (plane >= 2 and name == "波提欧" and offer.cost == 1
                         and (board.gold > 50 or board.gold % 10 != 0))
    keep_pair = ((buy_boothill_pair or plane == 2 and name in {"大丽花", "忘归人"})
                 and name in field and best_star == 1 and one_on_hand and open_bench >= 2)
    if first_high_cost(offer, copies):
        return None
    if keep_pair and expand and board.gold - offer.cost < level_budget and not (merging or visible_pair):
        return "购入对子会用掉本轮整级经验预算"
    if (plane >= 2 and (board.level or 0) < 9 and not final
            and not one_loss_from_exit(board) and copies and not keep_pair
            and not (merging or visible_pair or offer.stars > best_star)
            and name not in ({"流萤", "雪衣"} | (board.sustain if not deployed_healer else set()))):
        return "升九前保留人口资金，等待货架能直接合星"
    if (plane >= 2 and board.level == 8 and expand
            and board.gold - offer.cost < level_budget and not one_loss_from_exit(board)
            and not (merging or visible_pair or first_firefly_member(board, name)
                     or offer.stars > 1 and offer.stars > best_star
                     or name in board.sustain and (not deployed_healer
                         or name == target_sustain or not field & board.sustain))):
        return "先保整级升九，升级后重新检查这张自然货架"
    return None


def same_shop_merge(board, offer, offers, copies):
    name = offer.name
    one_on_hand = sum(s.unit.stars == 1 for s in copies) == 1
    matching_columns = {o.column for o in offers if o.name == name and o.stars == 1 and o.cost == offer.cost}
    return one_on_hand and offer.stars == 1 and board.gold >= 2 * offer.cost and len(matching_columns) >= 2


def ally_priority_bonus(board, name, field):
    value = 0
    plane, _, _ = _progress(board)
    if name in {"翡翠", "千冶·刃"}:
        value += 19 if _firefly_late_support(board) else -30
    if name in FIREFLY_BREAK:
        # 先买未持有的击破队员，凑新档位优先于购买普通辅助。
        value += 32 if len(field & FIREFLY_BREAK) < 4 else 18
        if plane == 1 and name == "大丽花":
            value += 16
    return value


def _default_fits(source: Slot, zone: Zone) -> bool:
    return zone == "front" and source.unit.front or zone == "back" and source.unit.back


def _front_rank(board: Board, unit: Unit) -> tuple[int, int]:
    """补前台时的先后：前台优先级高的先上，同分时后台优先级低的先上。"""
    return slot_priority(board, unit, "front"), -slot_priority(board, unit, "back")


def _front_vacancy_source(board: Board, rear: tuple[Slot, ...]) -> Slot | None:
    """按卡面前台标记与站位优先级选择补位角色。"""
    options = (slot for slot in rear if slot.occupied and slot.unit and not slot.blocked
               and _front_fill_candidate(slot.unit))
    return max(options, key=lambda slot: (_front_rank(board, slot.unit), slot.unit.stars or 0), default=None)


def _lead_holds_front(board: Board) -> bool:
    """攻略要求刻律德菈前期站前台，开局给那刻夏挂军功。攻略前台顺序里排在她前面的场上角色能坐满前台时，她再回后台
    一号位，四连击在那里新增连击地格。只按攻略顺序比，不看星级和装备：二星、穿了装备的她也排在一星的星期日后面。"""
    lineup = board.lineup
    if lineup is None or BACK_LEAD not in lineup.guide_front:
        return False
    if not any(slot.unit and slot.unit.name == BACK_LEAD for slot in (*board.field, *_bench_candidates(board))):
        return False
    order = lineup.front[:lineup.front.index(BACK_LEAD)] if BACK_LEAD in lineup.front else lineup.front
    seats = sum(slot.zone == "front" and not slot.blocked for slot in board.slots)
    ahead = sum(1 for slot in board.field if slot.unit and slot.unit.name in order
                and _can_deploy_to(board, slot.unit, "front"))
    return ahead < seats


def _needs_copy(board: Board, name: str, target: int, copies: tuple[Slot, ...]) -> bool:
    return _copy_block_reason(board, name, target, copies) is None


def _spare_to_sell(board: Board) -> bool:
    return any(slot.unit.equipment == 0 for slot in disposable_bench(board))


def _valuable_expansion(board: Board) -> bool:
    options = (slot_priority(board, slot.unit, target.zone)
               for slot in _bench_candidates(board) for target in board.slots
               if target.zone != "bench" and not target.occupied and not target.blocked
               and _can_deploy_to(board, slot.unit, target.zone))
    return max(options, default=0) >= 60


def default_bench(board: Board) -> tuple[Slot, ...]:
    return tuple(sorted((slot for slot in board.slots if slot.zone == "bench" and not slot.blocked
                         and slot.unit and (slot.unit.front or slot.unit.back)),
                        key=default_priority, reverse=True))


def default_front_offer(board: Board, offers: tuple[Offer, ...]) -> Offer | None:
    if board.gold is None or board.front_count or not board.has_bench_space:
        return None
    return min(
        (offer for offer in offers if offer.front and offer.name not in SPECIAL and 0 < offer.cost <= board.gold),
        key=lambda offer: (offer.cost, -offer.stars, offer.column), default=None,
    )


def default_priority(slot: Slot) -> tuple[int, int]:
    return slot.unit.cost or 1, slot.unit.stars or 1


def slot_priority(board: Board, unit: Unit, zone: Zone) -> int:
    lineup = board.lineup
    if lineup is None:
        # 默认策略的棋盘按卡位命名，只比较星级。
        return 10 + 5 * (unit.stars or 1)
    if unit.name == lineup.core:
        if lineup.core == "希露瓦" and (unit.stars or 0) < 2:
            return 124 if zone == "front" else 0
        return 155 if zone == "front" else 0
    preferred = lineup.front if zone == "front" else lineup.back
    quality = 16 * ((unit.stars or 1) - 1)
    if unit.name in preferred:
        base = 96 - 5 * preferred.index(unit.name)
    else:
        base = 26 if zone == "front" and unit.is_output else 20
    if board.core == "流萤" and unit.name in FIREFLY_BREAK and unit.name in preferred:
        base += 28
    if (board.cheer_active and zone == "back" and unit.name in lineup.back and unit.name not in lineup.compatible_front
            and sum(s.zone == "back" for s in board.field) <= 4):
        base += 6
    if zone == "back" and unit.name == "寒鸦" and _firefly_late_support(board):
        if board.stage.startswith("3-") and board.core_ready:
            base += 35
        elif (unit.stars or 0) >= 2:
            base += 23
    if board.core == "流萤" and zone == "back" and unit.name in {"翡翠", "千冶·刃"}:
        base += 23 if _firefly_late_support(board) else -30
        if (unit.name == "千冶·刃" and board.stage.startswith("3-") and one_loss_from_exit(board)
                and board.core_ready and any(s.unit and s.unit.name == "寒鸦" for s in board.field)):
            # 仍由寒鸦提速，濒危时让同星无装的两个辅助位优先开流萤的双星核猎手。
            base += 6
    if zone == "back" and unit.name == "赛飞儿" and _cipher_transition(board):
        base = 60
    if zone == "back" and unit.name == "风堇":
        base += 10
    if zone == "back" and unit.name in lineup.dot and unit.name in preferred:
        base += 12
    if zone == "back" and unit.name == "星期日" and lineup.core == CORE:
        base += 8
    return base + quality + 4 * (unit.equipment or 0)


def _front_fill_candidate(unit: Unit) -> bool:
    return unit.name not in SPECIAL and unit.front


def _front_vacancy_move(board: Board, front: tuple[Slot, ...], rear: tuple[Slot, ...],
                        overflow=False) -> tuple[Move, ...]:
    """把后台能站前台的角色移到可用空格，满人口时同样补位。"""
    if overflow or board.lineup is None:
        return ()
    target = next((slot for slot in front if not slot.occupied and not slot.blocked), None)
    source = _front_vacancy_source(board, rear) if target is not None else None
    return ((source, target),) if source is not None and can_move(board, source, target) else ()


def _front_yielders(board: Board, front: tuple[Slot, ...], seat: Slot) -> tuple[Slot, ...]:
    """前台坐满时可以退到后台 seat 的角色：核心以外、卡面推荐也能站后台的角色。"""
    if board.lineup is None:
        return ()
    return tuple(slot for slot in front if slot.unit and not slot.blocked and slot.unit.name != board.core
                 and slot.unit.name not in SPECIAL and _can_deploy_to(board, slot.unit, "back")
                 and can_move(board, slot, seat))


def _bench_candidates(board: Board) -> tuple[Slot, ...]:
    deployed = {slot.unit.name for slot in board.field if slot.unit}
    available = {}
    for slot in board.slots:
        unit = slot.unit
        if (slot.zone != "bench" or not slot.occupied or slot.blocked or not unit
                or unit.name in SPECIAL or unit.name in deployed
                or not (_can_deploy_to(board, unit, "front") or _can_deploy_to(board, unit, "back"))):
            continue
        if (board.core == "流萤" and "雪衣" in deployed and unit.name in XUEYI_REPLACEMENTS
                and (board.used >= board.capacity or not BREAK_SUPPORTS <= deployed)
                and not can_finish_six_break(board, deployed)):
            continue
        previous = available.get(unit.name)
        if (previous is None or (unit.stars or 0) > (previous.unit.stars or 0)
                or equipped_support_copy(board, previous.unit, unit)):
            available[unit.name] = slot
    return tuple(available.values())


def _open_field_count(board: Board) -> int:
    front = sum(slot.zone == "front" and not slot.occupied and not slot.blocked for slot in board.slots)
    back = sum(slot.zone == "back" and not slot.occupied and not slot.blocked for slot in board.slots)
    candidates = _bench_candidates(board)
    front_only = back_only = flexible = 0
    at_sustain_limit = _sustain_limit_reached(board, {s.unit.name for s in board.field if s.unit})
    for slot in candidates:
        if at_sustain_limit and slot.unit.name in board.sustain:
            continue
        can_front = _can_deploy_to(board, slot.unit, "front") and not (
            board.core == "流萤" and _front_competitor(board, slot.unit))
        can_back = _can_deploy_to(board, slot.unit, "back")
        front_only += can_front and not can_back
        back_only += can_back and not can_front
        flexible += can_front and can_back
    fixed = min(front, front_only) + min(back, back_only)
    return fixed + min(front + back - fixed, flexible)


def default_deployment(board: Board, copies: dict[Slot, Slot], skipped: set[tuple[Point, Zone]],
                       *, overflow=False) -> Move | None:
    """先补空位，再按费用和星级换掉较弱且没有装备的角色。"""
    candidates = default_bench(board)
    empty = {zone: next((slot for slot in board.slots if slot.zone == zone and not slot.occupied
                         and not slot.blocked), None) for zone in ("front", "back")}

    def fits(source, target):
        return (_default_fits(source, target.zone) and (source.point, target.zone) not in skipped
                and (target.zone == "front" or board.front_count > 0))

    if board.used < board.capacity:
        deployable = [slot for slot in candidates if slot not in copies]
        for source in deployable:
            choices = [target for target in empty.values() if target is not None and fits(source, target)]
            if choices:
                # 双站位卡给单站位候补留一个可用的空位。
                target = min(choices, key=lambda target: sum(
                    _default_fits(other, target.zone) and not (other.unit.front and other.unit.back)
                    for other in deployable if other != source
                ))
                return source, target
        if (overflow and board.stage == "1-1" and not board.front_count and board.used + 1 < board.capacity
                and (target := empty["back"]) is not None):
            # 开局腾备战位时可以先上一个后台角色，留出一个名额给前台。
            source = next((s for s in deployable if s.unit.back and (s.point, "back") not in skipped), None)
            if source is not None:
                return source, target
    if overflow or board.used > board.capacity:
        return None
    if not board.front_count and empty["front"] is not None:
        for source in sorted((slot for slot in board.field if slot.unit), key=default_priority, reverse=True):
            if fits(source, empty["front"]):
                return source, empty["front"]
    weaker = sorted((slot for slot in board.field if slot.unit
                     and slot.unit.equipment == 0 and not slot.unit.has_halo),
                    key=default_priority)
    for source in candidates:
        for target in weaker:
            copy = copies.get(source)
            better = ((source.unit.stars or 1) > (target.unit.stars or 1) if copy == target
                      else default_priority(source) > default_priority(target))
            if better and (copy is None or copy == target) and fits(source, target):
                return source, target
    return None


def default_surplus(board: Board, copies: dict[Slot, Slot], *, make_space=False) -> tuple[Slot, ...]:
    open_zones = {slot.zone for slot in board.slots if slot.zone != "bench" and not slot.occupied and not slot.blocked}
    can_expand = board.used < board.capacity or board.capacity < 10
    saleable = tuple(sorted((slot for slot in default_bench(board) if slot.unit.equipment == 0), key=default_priority))

    def surplus(slot):
        if deployed := copies.get(slot):
            return (slot.unit.stars or 1) <= (deployed.unit.stars or 1)
        return not (can_expand and any(_default_fits(slot, zone) for zone in open_zones))

    extras = tuple(slot for slot in saleable if surplus(slot))
    return (*extras, *(slot for slot in saleable if slot not in extras)) if make_space else extras


def stronger_bench_copy(board: Board, deployed: Slot, *, preserve_gear=True) -> Slot | None:
    unit = deployed.unit
    if unit is None or deployed.blocked or unit.name in SPECIAL or unit.stars is None or unit.equipment is None:
        return None
    return max(
        (slot for slot in board.slots if slot.zone == "bench" and slot.occupied and not slot.blocked and slot.unit
         and slot.unit.name == unit.name and _can_deploy_to(board, slot.unit, deployed.zone)
         and slot.unit.stars is not None and (slot.unit.stars > unit.stars
              or equipped_support_copy(board, unit, slot.unit))
         and slot.unit.equipment is not None
         and (not preserve_gear or slot.unit.equipment >= unit.equipment)),
        key=lambda slot: (slot.unit.stars, slot.unit.equipment), default=None,
    )


def _front_lead_moves(board: Board, front: tuple[Slot, ...], spare: Slot | None) -> tuple[Move, ...]:
    if board.lineup is None or not front:
        return ()
    first = front[0]
    core = next((slot for slot in front[1:] if slot.unit and slot.unit.name == board.core), None)
    if core is None or not can_move(board, core, _empty(first)):
        return ()
    if not first.occupied:
        return ((core, first),)
    if (spare is None or first.unit is None or not can_move(board, first, spare)
            or not _can_deploy_to(board, first.unit, "front")):
        return ()
    stored = replace(spare, occupied=True, unit=first.unit)
    return ((first, spare), (core, _empty(first)), (stored, _empty(core)))


def _back_lead_moves(board: Board, rear: tuple[Slot, ...], spare: Slot | None,
                     candidates: tuple[Slot, ...]) -> tuple[Move, ...]:
    if not rear or board.core == "流萤":
        return ()
    lead = next((s for s in (*board.field, *candidates) if s.unit and s.unit.name == BACK_LEAD), None)
    first = rear[0]
    if lead is None or lead == first or not can_move(board, lead, _empty(first)):
        return ()
    if _lead_holds_front(board) and (lead.zone == "front" or any(
            slot.zone == "front" and not slot.occupied and not slot.blocked for slot in board.slots)):
        # 攻略让她前期站前台：已在前台就留着；前台有空位时由 _front_vacancy_move 把她挪上去。
        return ()
    if lead.zone == "bench" and board.front_count == 0 and board.used == board.capacity - 1:
        return ()
    if not first.occupied:
        return ((lead, first),)
    if first.unit is None or first.unit.name in SPECIAL:
        return ()
    empty_rear = next((slot for slot in rear[1:] if not slot.occupied and not slot.blocked), None)
    if empty_rear and _can_deploy_to(board, first.unit, "back"):
        return ((first, empty_rear), (lead, _empty(first)))
    # 满后台使用空备战位暂存首格角色，原队员在位置变更后回到空出的合法格。
    if spare is None or lead.zone == "bench":
        return ()
    stored = replace(spare, occupied=True, unit=first.unit)
    start = ((first, spare), (lead, _empty(first)))
    if _can_deploy_to(board, first.unit, lead.zone):
        return (*start, (stored, _empty(lead)))
    if lead.zone != "front":
        return ()
    flex = min(
        (s for s in rear[1:] if s.unit and s.unit.name not in SPECIAL and _can_deploy_to(board, s.unit, "front")),
        key=lambda s: slot_priority(board, s.unit, "back") - slot_priority(board, s.unit, "front"), default=None,
    )
    return (*start, (flex, _empty(lead)), (stored, _empty(flex))) if flex else ()


def deployment(board: Board, *, overflow=False) -> tuple[Move, ...]:
    """返回逐步执行的移动方案，每一步都须用最新棋盘核验。"""
    front = tuple(sorted((slot for slot in board.slots if slot.zone == "front"), key=lambda slot: slot.index))
    rear = tuple(sorted((slot for slot in board.slots if slot.zone == "back"), key=lambda slot: slot.index))
    spare = next(iter(board.empty_bench), None)
    candidates = _bench_candidates(board)
    rows = (("front", front), ("back", rear))
    front_output = board.front_output_count
    def front_damage(unit):
        return unit.front and (unit.is_output or unit.name == board.core)

    bench_outputs = {s for s in candidates if _can_deploy_to(board, s.unit, "front") and front_damage(s.unit)}
    need_output = not front_output and bool(bench_outputs)
    field_names = {slot.unit.name for slot in board.field if slot.unit}
    combo_members = FIREFLY_BREAK if board.core == "流萤" else {*COMBO_SUPPORT, "镜流", "阿格莱雅", CORE}
    combo_count = len(field_names & combo_members)
    def is_competitor(unit):
        return not overflow and _front_competitor(board, unit)
    competitors = tuple(s for s in front if s.unit and (
        is_competitor(s.unit) or not overflow and _prefers_back(board, s.unit.name)
    ))
    preserve_sustain = firefly_needs_sustain(board)
    target_sustain = "风堇"
    field_sustain = len(field_names & board.sustain)
    at_sustain_limit = _sustain_limit_reached(board, field_names)

    if not overflow and board.core == LINEUP.core:
        priority = priority_deployment(board, front, rear, spare, candidates, field_names)
        if priority:
            return priority
    if not overflow and spare is not None:
        for deployed in sorted(board.field, key=lambda s: s.unit is not None and s.unit.name == board.core,
                               reverse=True):
            if incoming := stronger_bench_copy(board, deployed):
                if can_move(board, deployed, spare, replacing_same_name=True):
                    return ((deployed, spare), (incoming, _empty(deployed)))
    if not overflow and (_transition(board) or _first_plane(board) and has_four_breakers(board) and board.stage != board.first_boss):
        return _opening_deployment(board, candidates) or _front_vacancy_move(board, front, rear)
    if not overflow and (positioning := _front_lead_moves(board, front, spare)):
        return positioning
    if board.lineup and not overflow and board.used == board.capacity and spare is not None and front:
        main = next((s for s in candidates if s.unit.name == board.core), None)
        first = front[0]
        if (main is not None and main.unit.front and not first.blocked and first.unit
                and first.unit.name not in board.sustain | SPECIAL
                and can_move(board, first, spare)
                and (first.unit.equipment == 0 or not board.front_output_count)):
            # 用核心直接替换前台首位，避免先腾后台再转移两个前台角色。
            return ((first, spare), (main, _empty(first)))
    if not overflow and not front_output and not need_output:
        target = next((slot for slot in front if not slot.occupied and not slot.blocked), None)
        if target is not None:
            source = next((slot for slot in rear if slot.unit and _can_deploy_to(board, slot.unit, "front")
                           and front_damage(slot.unit)
                           and can_move(board, slot, target)), None)
            if source is not None:
                return ((source, target),)
    positioning = () if overflow else _back_lead_moves(board, rear, spare, candidates)
    if positioning and not need_output:
        return positioning
    # 前台有空位时，部署最后会把后台里最该上前台的角色挪上去（_front_vacancy_move）。新上场的角色排得比它靠前，
    # 就直接放前台，省一次拖动。
    front_open = not overflow and board.lineup is not None and any(
        not slot.occupied and not slot.blocked for slot in front)
    vacancy_pick = _front_vacancy_source(board, rear) if front_open else None

    def straight_to_front(unit):
        if (board.core == "流萤" and unit.name == "大丽花"
                and any(not s.occupied and not s.blocked for s in rear)):
            return False
        return front_open and _front_fill_candidate(unit) and (
            vacancy_pick is None or _front_rank(board, unit) > _front_rank(board, vacancy_pick.unit))

    def shift_value(shifted):
        return slot_priority(board, shifted.unit, "back") - slot_priority(board, shifted.unit, "front")

    fillings = []
    if board.used < board.capacity:
        empty_rear = next((s for s in rear if not s.occupied and not s.blocked), None)
        for source in candidates:
            if at_sustain_limit and source.unit.name in board.sustain:
                continue
            for zone, row in rows:
                target = next((s for s in row if not s.occupied and not s.blocked), None)
                if (not _can_deploy_to(board, source.unit, zone)
                        or zone == "front" and is_competitor(source.unit) and not overflow):
                    continue
                if zone == "back" and (not board.front_count and board.used == board.capacity - 1
                                       or straight_to_front(source.unit)):
                    continue
                score = slot_priority(board, source.unit, zone)
                if (_first_plane(board) and not overflow and source.unit.name not in board.lineup.preferences
                        and improves_opening_bonds(field_names, source.unit.name)):
                    score += 12
                if preserve_sustain and not field_sustain and source.unit.name in board.sustain:
                    score += 100
                if zone == "front":
                    score += 100 if board.front_count == 0 else 18 if board.front_count == 1 and board.capacity >= 4 else 0
                    if need_output and source in bench_outputs:
                        score += 120
                if target is not None:
                    fillings.append((score, source.unit.stars or 0, ((source, target),)))
                elif zone == "front" and not overflow and empty_rear is not None:
                    # 前台坐满时，让前台里更适合后台的角色退到后台空位，新角色补上它的前台位。
                    fillings.extend((score + shift_value(shifted), source.unit.stars or 0,
                                     ((shifted, empty_rear), (source, _empty(shifted))))
                                    for shifted in _front_yielders(board, front, empty_rear))
    if fillings:
        return max(fillings, key=lambda option: option[:2])[2]
    if overflow or spare is None:
        return positioning or _front_vacancy_move(board, front, rear, overflow)

    # 小队掉血来自限定行动内没打完怪物，看的是阵容战斗力，治疗多一个影响不大：不再为凑生存角色换人，
    # 也不护着场上最后一名治疗或生存角色。
    preferred = board.lineup.preferences if board.lineup else ()
    if _cipher_transition(board):
        preferred = (*preferred, "赛飞儿")
    replacements = []
    for source in candidates:
        fills_output = need_output and source in bench_outputs
        fills_sustain = preserve_sustain and not field_sustain and source.unit.name in board.sustain
        if not fills_output and not fills_sustain and source.unit.name not in preferred:
            continue
        for zone, row in rows:
            if (not _can_deploy_to(board, source.unit, zone) or zone == "front" and is_competitor(source.unit)
                    or zone == "back" and straight_to_front(source.unit)):
                continue
            adds_output = zone == "front" and front_damage(source.unit)
            incoming = slot_priority(board, source.unit, zone) + (120 if need_output and adds_output else 0)
            if fills_sustain:
                incoming += 100
            empty = next((s for s in row if not s.occupied and not s.blocked), None)
            for victim in board.field:
                unit = victim.unit
                if (unit is None or unit.name == board.core or (unit.name == BACK_LEAD and board.core != "流萤")
                        or not can_move(board, victim, spare)):
                    continue
                if board.core == "流萤" and not allowed_xueyi_exchange(board, source.unit.name, unit.name, field_names):
                    continue
                if at_sustain_limit and source.unit.name in board.sustain and (
                        unit.name not in board.sustain or sustain_priority(source.unit.name) <= sustain_priority(unit.name)):
                    continue
                if (board.core == "流萤" and source.unit.name in {"翡翠", "千冶·刃"} and zone == "back"
                        and combo_count >= 4 and victim.zone == "front" and unit.name in board.lineup.front[:4]):
                    continue
                if (preserve_sustain and field_sustain <= 1 and unit.name in board.sustain
                        and source.unit.name not in board.sustain):
                    continue
                if (source.unit.name == target_sustain and field_sustain >= 1 and unit.name not in board.sustain):
                    continue
                if unit.name == target_sustain:
                    continue
                if source.unit.name == "灵砂" and target_sustain in field_names and unit.name not in board.sustain and not fills_sustain:
                    continue
                shifts = (None,)
                if empty is None and victim.zone != zone:
                    # 前台坐满时也可以换下后台角色：前台里更适合后台的角色退到那一格，新角色补上它的前台位。
                    if zone != "front" or victim.zone != "back":
                        continue
                    shifts = _front_yielders(board, front, _empty(victim))
                if board.front_count - (victim.zone == "front") + (zone == "front") == 0:
                    continue
                if victim.zone == "front" and front_damage(unit) and front_output == 1 and not adds_output:
                    continue
                combo_delta = 0
                if board.lineup:
                    if unit.name in board.lineup.dot and source.unit.name not in board.lineup.dot:
                        if len(field_names & board.lineup.dot) <= 3:
                            continue
                    after_combo = combo_count + (source.unit.name in combo_members) - (unit.name in combo_members)
                    if after_combo // 2 < combo_count // 2:
                        continue
                    combo_delta = 42 * (after_combo // 2 > combo_count // 2)
                    # 换下后连击人数仍够阵容要求，就不护着多出来的连击角色：攻略在寒鸦、风堇到场后让白露退场，
                    # 给昔涟等关键辅助让位。
                    spare_member = board.lineup.combo_goal and after_combo >= board.lineup.combo_goal
                    if unit.name in combo_members and source.unit.name not in combo_members and not spare_member:
                        combo_delta -= 30
                    if board.core != "流萤" and source.unit.name == "寒鸦" and unit.name not in combo_members:
                        combo_delta += 12
                equipped_loss = 16 * (unit.equipment or 0) if board.lineup else 0
                gain = (incoming - slot_priority(board, unit, victim.zone) + combo_delta
                        + 35 * (victim in competitors) - equipped_loss)
                incoming_priority = incoming
                if source.unit.name == target_sustain and unit.name in board.sustain:
                    # 已经能合法接替生存位时，一星风堇也可换下带装的过渡治疗。
                    gain = max(1, gain)
                for shifted in shifts:
                    if shifted is None:
                        moves = ((victim, spare), (source, empty or _empty(victim)))
                    else:
                        moves = ((victim, spare), (shifted, _empty(victim)), (source, _empty(shifted)))
                    net_gain = gain + (shift_value(shifted) if shifted else 0)
                    if board.core == "流萤" and not overflow and victim.zone == "front" and zone == "back":
                        # 换下前台后要有人补位。按补位后的真实站位比较两套阵容。
                        after = _opening_after(board, moves)
                        refill = _front_vacancy_move(after, (_empty(victim),),
                                                     tuple(s for s in after.field if s.zone == "back"))
                        if refill:
                            net_gain -= shift_value(refill[0][0])
                            moves += refill
                    if (source.unit.name == "乱破" and can_finish_six_break(board, field_names)
                            and _opening_after(board, moves).front_count >= board.front_count):
                        net_gain = max(net_gain, 1)
                    if net_gain > 0:
                        replacements.append((incoming_priority, net_gain, moves))
    if replacements:
        return max(replacements, key=lambda option: option[:2])[2]
    return positioning or _front_vacancy_move(board, front, rear, overflow)


def shop_purchase(board: Board, offers: tuple[Offer, ...], *, experience_price: int | None = None,
                  skipped: dict[Offer, str] | None = None) -> Offer | None:
    if board.gold is None:
        if skipped is not None:
            skipped.update((offer, "金币未确认") for offer in offers)
        return None
    if board.lineup is None:
        return None
    return _high_purchase(board, offers, experience_price, skipped)


def should_refresh(board: Board, price: int, refreshes: int, *, experience_price=None) -> bool:
    if board.lineup is None:
        return False
    return _high_refresh(board, price, refreshes, experience_price)


def _can_expand(board: Board, price: int | None) -> bool:
    if board.core == LINEUP.core:
        return can_expand(board, price)
    if board.lineup and _progress(board)[:2] < board.lineup.level_from:
        return False
    if not (price == 4 and board.level is not None and board.level < 10
            and board.front_count > 0 and board.used == board.capacity):
        return False
    return _open_field_count(board) > 0 or search_settled(board)


def _experience_reserve(board: Board) -> int:
    if board.lineup is None:
        return 0
    plane, _, final = _progress(board)
    if final:
        return 0
    if board.core == LINEUP.core:
        reserve = experience_reserve(board)
        if reserve is not None:
            return reserve
    pressure = _quality_pressure(board)
    if board.hp is not None and board.hp <= 45:
        return 2 if pressure >= 3 else 0
    return (4 if plane == 1 else 2) if pressure else 0


def _upgrade_budget(board: Board, price: int | None) -> int | None:
    purchases = experience_purchases(board.exp)
    if not purchases or not _can_expand(board, price):
        return None
    return purchases * price + _experience_reserve(board)


def should_buy_exp(board: Board, price: int | None) -> bool:
    budget = _upgrade_budget(board, price)
    return budget is not None and board.gold is not None and board.gold >= budget


def should_probe_exp(board: Board, price: int | None) -> bool:
    return (board.exp is None and _can_expand(board, price) and board.gold is not None
            and board.gold >= price + _experience_reserve(board))


def merge_purchase(board: Board, offer: Offer) -> bool:
    if not board.lineup:
        return False
    copies = _owned(board, offer.name)
    if offer.name == "大丽花" and offer.stars == 2:
        return sum(s.unit.stars == 2 for s in copies) == 2
    return offer.stars == 1 and _merge_ready(copies)


def has_merge_pair(board: Board) -> bool:
    lineup = board.lineup
    if lineup is None:
        return False
    # 按攻略停搜的阵容对没设星级目标的阵容角色也补能立即合成的第三张。
    names = lineup.preferences if lineup.combo_goal else tuple(name for name, _ in lineup.stars)
    return _dahlia_count(board) == 6 or any(_merge_ready(_owned(board, name)) for name in names)


def _high_target(board: Board, name: str, stars: int, copies: tuple[Slot, ...]) -> int:
    plane, node, _ = _progress(board)
    lineup = board.lineup
    urgent = board.hp is not None and board.hp <= 55
    if name == "大丽花" and board.core == "流萤":
        if board.core_upgraded:
            return stars
        return 1 if plane == 1 else min(stars, 2)
    if _first_plane(board) and name != board.core:
        return 1
    if name == "流萤" and board.core == name and stars >= 3 and (board.level or 0) < 8 and not _progress(board)[2]:
        if board.stage == "1-7" or board.level == 6 or _firefly_saving_copies(board) or _copies_short(board, name, 3) <= (2 if one_loss_from_exit(board) else 1):
            return 3
        return 2
    if stars >= 3 and lineup is not None and lineup.three_star_level is not None and not urgent:
        # 追三星排在上人口之后：人口等级到了才收第三星的同名卡。小队扛不住时按位面照常补强。
        return 3 if (board.level or 0) >= lineup.three_star_level else 2
    if stars >= 3 and (plane > 1 or name == board.core and (node >= 5 or _merge_ready(copies))):
        return 3
    return min(stars, 2)


def _copy_block_reason(board: Board, name: str, target: int, copies: tuple[Slot, ...]) -> str | None:
    if any(slot.blocked and slot.unit and slot.unit.name == name for slot in board.slots):
        return "已有同名卡锁定"
    if not copies:
        return None
    if any(slot.unit.stars is None for slot in copies):
        return "已有同名卡星级未确认"
    if max(slot.unit.stars for slot in copies) >= _high_target(board, name, target, copies):
        return "已达到当前阶段星级目标"
    return None


def _quality_pressure(board: Board) -> int:
    if not board.core_ready:
        return 3
    field = {slot.unit.name: slot.unit for slot in board.field if slot.unit}
    plane, node, _ = _progress(board)
    core = field.get(board.core)
    if (plane >= 2 or node >= 6) and core and (core.stars or 0) < 3 and _high_target(board, board.core, 3, ()) >= 3:
        copies = _owned(board, board.core)
        if (board.hp is not None and board.hp <= 65) or any(slot.unit.stars == 2 and slot.zone == "bench"
                                                           for slot in copies):
            return 3
    supports = FIREFLY_BREAK - {board.core} if board.core == "流萤" else {"白露", BACK_LEAD, "寒鸦", "星期日"}
    if any(unit.name in supports
           and unit.stars == 1 and _merge_ready(_owned(board, unit.name)) for unit in field.values()):
        return 2
    if any(_needs_copy(board, name, stars, _owned(board, name))
           for name, stars in board.lineup.stars):
        return 1
    return 0


def _potential_offer(board: Board, offer: Offer) -> Unit:
    lineup = board.lineup
    return Unit(offer.name, offer.front or offer.name in lineup.front,
                offer.back if offer.back is not None else offer.name in lineup.back or not offer.front, 1)


def _field_star_targets(board: Board) -> dict[str, int]:
    targets = dict(board.lineup.stars)
    if board.core == "流萤" and _progress(board)[0] == 3:
        supports = {"雪衣", "风堇"}
        if (board.level or 0) >= 9:
            supports.update(("寒鸦", "花火", "千冶·刃", "翡翠"))
        elif one_loss_from_exit(board):
            supports.update(("寒鸦", "花火"))
        for slot in board.field:
            if slot.unit and slot.unit.name in supports:
                targets[slot.unit.name] = max(2, targets.get(slot.unit.name, 0))
    return targets


def _late_copy_skip_reason(board, offer, offers, copies, final, last_cost):
    """末段先保留一次刷新和最后一张的买价，同页就能升星的牌仍可买。"""
    name = offer.name
    if not copies:
        return None
    if name in {"流萤", "雪衣", "大丽花"} and any(s.zone != "bench" for s in copies):
        count = firefly_copy_count(board, name)
        if count is None:
            return None
        needed = (3 if count < 3 else 9) - count
        if final and board.used == board.capacity and board.gold < needed * SUPPLY_COST[name]:
            return "终战剩余金币不足以让场上角色升星"
        # 第六张只合出第二个二星。第三、九张才能让场上角色升星。
        if needed <= 3 ** (offer.stars - 1) or needed == 2 and same_shop_merge(board, offer, offers, copies):
            return None
        cost = offer.cost
    elif (name not in {board.core, "大丽花"} and offer.stars == 1
          and not _merge_ready(copies) and not same_shop_merge(board, offer, offers, copies)):
        cost = 2 * offer.cost
    else:
        return None
    if last_cost and board.gold < cost + 2 + last_cost:
        return "保留刷新和补齐流萤或大丽花最后一张的金币"
    return None


def _high_purchase(board: Board, offers: tuple[Offer, ...], experience_price: int | None,
                   skipped: dict[Offer, str] | None) -> Offer | None:
    def skip(offer: Offer, reason: str):
        if skipped is not None:
            skipped[offer] = reason

    lineup = board.lineup
    plane, _, final = _progress(board)
    field = {slot.unit.name for slot in board.field if slot.unit}
    deployed_healer = bool(field & board.healers)
    target_sustain = "风堇"
    urgent = board.hp is not None and board.hp <= 55
    open_bench = len(board.empty_bench)
    can_deploy = board.used < board.capacity or open_bench >= 2
    targets = _field_star_targets(board)
    preferences = lineup.preferences
    level_budget = _upgrade_budget(board, experience_price)
    expand = level_budget is not None and board.gold >= level_budget
    economy = 0 if urgent or final else 2 if plane == 1 else 4
    if expand and (_valuable_expansion(board) or _quality_pressure(board) < 3):
        economy = max(economy, level_budget)
    # 两人一起追三星时，副本不算作待上场的候补，避免因此跳过首张寒鸦。实际空位仍由 open_bench 检查。
    dahlia = _dahlia_count(board)
    chasing = {"大丽花"} if dahlia else set()
    if dahlia and dahlia >= 6:
        chasing.add(board.core)
    chasing.intersection_update(field)
    holds = sum(slot.zone == "bench" and slot.unit is not None and not slot.blocked
                and slot.unit.name not in chasing for slot in board.slots)
    last_cost = _last_upgrade_cost(board) if final or board.stage == "3-5" else 0
    choices = []
    for offer in offers:
        name = offer.name
        if name in XUEYI_REPLACEMENTS and snow_replaces_rappa(board) and name not in field:
            skip(offer, "四击破已成型，雪衣已接替该副输出")
            continue
        if name == "乱破" and name in field and name in board.sold_transition:
            skip(offer, "本节点已出售这张副输出备份，为扩人口腾出资金")
            continue
        base_cost = SUPPLY_COST.get(name) if board.core == "流萤" and name in {"流萤", "雪衣", "大丽花"} else COSTS.get(name)
        expected = base_cost * 3 if base_cost is not None and offer.stars == 2 else base_cost
        front_support = (name == "椒丘" and board.core == "流萤" and plane >= 2 and (board.level or 0) >= 7
                         and (board.hp is not None and 0 < board.hp < 2 * board.recent_loss
                              or board.level >= 8 and board.gold - offer.cost >= 50)
                         and board.used < board.capacity and len(field & FIREFLY_BREAK) >= 4
                         and bool(field & board.sustain) and board.core in field and open_bench
                         and not _owned(board, name) and name not in board.sold_transition
                         and any(s.zone == "front" and not s.blocked and not s.occupied for s in board.slots)
                         and not _open_field_count(board))
        dance_support = (name == "黑天鹅" and offer.cost == 1 and board.core == "流萤" and plane >= 2
                         and board.used < board.capacity and {"花火", "大丽花", "流萤"} <= field
                         and bool(field & board.sustain) and len(field & FIREFLY_BREAK) >= 4
                         and "长夜月" not in field and "黄泉" not in field and not _owned(board, name)
                         and name not in board.sold_transition and open_bench and not _open_field_count(board)
                         and any(s.zone == "back" and not s.occupied and not s.blocked for s in board.slots))
        if (board.core == "流萤" and name not in board.sustain and name not in lineup.preferences
                and not (front_support or dance_support) and (has_four_breakers(board) or name in board.sold_transition)):
            skip(offer, "四击破已齐或本节点已卖出这张过渡牌")
            continue
        if name in SPECIAL:
            skip(offer, "特殊角色")
            continue
        if expected is not None and offer.cost != expected or offer.cost <= 0:
            skip(offer, "报价不符合购买规则")
            continue
        if offer.cost > board.gold:
            skip(offer, "金币不足")
            continue
        copies = _owned(board, name)
        if final or last_cost:
            if reason := _late_copy_skip_reason(board, offer, offers, copies, final, last_cost):
                skip(offer, reason)
                continue
        if front_support or dance_support:
            choices.append((48, False, -offer.cost, -offer.column, offer))
            continue
        if board.core == LINEUP.core:
            if name == "大丽花" and board.core_upgraded:
                priority, reason = _dahlia_offer(board, offer, offers, copies, level_budget)
            else:
                priority, reason = natural_offer(board, offer, copies, field, experience_price)
            if reason:
                skip(offer, reason)
                continue
            if priority is not None:
                choices.append((priority, False, -offer.cost, -offer.column, offer))
                continue
        merging = offer.stars == 1 and _merge_ready(copies)
        # 同页两张可给在手的一星直接合二星。第二次买入会自动合成，只需一个候补位。
        visible_pair = board.core == LINEUP.core and same_shop_merge(board, offer, offers, copies)
        best_star = max((slot.unit.stars or 0 for slot in copies), default=0)
        if not open_bench and not merging:
            skip(offer, "备战席已满且买入无法立即合成")
            continue
        preferred = name in preferences
        unit = _potential_offer(board, offer)
        if (name in board.sustain and board.core == "流萤" and not copies
                and not any(u.name in board.sustain for u in board.units)):
            value = 165 if name == target_sustain else 161
        elif first_firefly_member(board, name):
            # 可以占用最后一个合法候补位，等出售过渡角色或增加人口再上阵。
            value = 145 if name == board.core else 115 + (len(field & FIREFLY_BREAK) in (1, 3, 5))
        elif offer.stars > 1 and offer.stars > best_star and can_deploy and (name == board.core or preferred):
            value = 139 if name == board.core else 105
        elif copies:
            if name in targets:
                target = targets[name]
            elif not preferred:
                # 阵容外的卡会立即出售，不为它们买同名卡。
                skip(offer, "阵容外角色不买同名卡")
                continue
            elif lineup.combo_goal:
                # 按攻略停搜的阵容不为没设星级目标的角色囤同名卡，只补能立即合成的第三张。
                if not (merging or visible_pair or final and _final_pair(board, name, copies)):
                    skip(offer, "未设追星目标，只在能立即合成时补买")
                    continue
                target = 2
            else:
                target = 2 if name in field else 1
            if reason := _copy_block_reason(board, name, target, copies):
                skip(offer, reason)
                continue
            core_two = name == board.core and not board.core_upgraded
            chase_six = name == board.core and _level_six_firefly(board)
            can_hold = chase_six and (any(s.unit.stars == 1 for s in copies) or _spare_to_sell(board))
            if not (merging or visible_pair or can_hold) and open_bench < 2 and not (core_two and _spare_to_sell(board)):
                skip(offer, "保留最后一格供调位，买入无法立即合成")
                continue
            if final and not (merging or visible_pair) and not (board.gold >= 2 * offer.cost and _final_pair(board, name, copies)):
                skip(offer, "终局暂缓购入不能立即合成的同名卡")
                continue
            if offer.cost >= 4 and not (merging or visible_pair) and (plane == 1 or name not in field and not board.core_ready):
                skip(offer, "当前阶段暂缓购入不能立即合成的高费同名卡")
                continue
            # 最优先核对能立即到账的升星。高费辅助的对子和单张仍留出人口预算。
            if merging or visible_pair:
                value = 118 if core_two or name == board.core else 100 if name in field else 83
            else:
                value = 110 if chase_six else 94 if core_two else 80 if name == board.core else 58 if name in field else 43
        else:
            if not can_deploy and not (name == target_sustain and open_bench == 1 and _spare_to_sell(board)):
                skip(offer, "已满编，留一格供调位")
                continue
            first_output = (not board.front_output_count and _can_deploy_to(board, unit, "front")
                            and (offer.front or name == board.core))
            if name == "赛飞儿" and _cipher_transition(board):
                value = 62
            elif _transition(board) and name != board.core:
                value, reason = opening_offer(board, offer, offers, unit, field, open_bench, target_sustain)
                if reason:
                    skip(offer, reason)
                    continue
            elif name == board.core or first_output:
                value = 145 if name == board.core else 111
                if name == "希露瓦" and plane == 1 and deployed_healer and board.front_output_count:
                    value = 89
            elif name == target_sustain:
                value = 110
            elif firefly_needs_sustain(board) and name in board.sustain and not any(
                    u.name in board.sustain for u in board.units):
                value = 108
            elif preferred:
                key = name in lineup.key_supports
                urgent_hanya = (name == "寒鸦" and one_loss_from_exit(board)
                                and board.gold >= offer.cost + 2 + last_cost)
                if holds >= 5 and board.used == board.capacity and name not in targets and not key and not urgent_hanya:
                    skip(offer, "已满编且候补较多，暂缓未设追星目标的角色")
                    continue
                if offer.cost >= 4 and not board.core_ready and board.level is not None and board.level < 5:
                    skip(offer, "主力未成型且人口等级较低，暂缓高费角色")
                    continue
                value = 78 - preferences.index(name)
                if name in lineup.dot and len(field & lineup.dot) < 3:
                    value += 19
                if board.core == LINEUP.core:
                    value += ally_priority_bonus(board, name, field)
                elif name in COMBO_SUPPORT and len(field & set(COMBO_SUPPORT)) < 4:
                    value += 12
                if key and search_settled(board):
                    # 攻略九人口的关键辅助：停搜后见到就买，换下白露、缇宝等过渡位。仍为升人口留钱。
                    value = max(value, 88)
            elif board.used + _open_field_count(board) < board.capacity and offer.cost <= 3:
                # 优先用可上场的过渡位补人数，避免反复占用已满的一侧。前台由核心把守时部署不放阵容外的输出，
                # 商店卡看不出是不是输出，只按后台空位补，免得买下就卖。
                guarded = _guards_front(board) and name not in lineup.compatible_front and name not in board.sustain
                if not any(not slot.occupied and not slot.blocked and _can_deploy_to(board, unit, slot.zone)
                           and not (guarded and slot.zone == "front")
                           for slot in board.slots if slot.zone != "bench"):
                    skip(offer, "过渡角色没有可部署的空位")
                    continue
                value = 34
            else:
                skip(offer, "本轮无需该角色补阵")
                continue
        if board.core == LINEUP.core:
            reason = upgrade_budget_skip_reason(board, offer, copies, field, visible_pair, level_budget)
            if reason:
                skip(offer, reason)
                continue
        first_high = board.core == LINEUP.core and first_high_cost(offer, copies)
        reserve = 0 if value >= 90 or first_high else economy
        if offer.cost <= board.gold - reserve:
            choices.append((value, name == target_sustain, -offer.cost, -offer.column, offer))
        else:
            skip(offer, f"需预留 {reserve} 金币")
    chosen = max(choices, key=lambda option: option[:-1])[-1] if choices else None
    if skipped is not None:
        skipped.update((offer, "本轮优先购买另一张牌") for *_, offer in choices if offer != chosen)
    return chosen


def search_settled(board: Board) -> bool:
    """攻略「那刻夏二星、花火、四连击都到位且能过战斗，就停搜升级」。核心迟迟升不了二星时，第二位面起一星在场也算；
    小队血量吃紧时不算到位。"""
    lineup = board.lineup
    if lineup is None or not lineup.combo_goal:
        return False
    core_on_front = any(slot.zone == "front" and slot.unit and slot.unit.name == board.core for slot in board.field)
    if not (board.core_ready or core_on_front and _progress(board)[0] >= 2):
        return False
    if board.hp is not None and board.hp <= 55:
        return False
    field = {slot.unit.name for slot in board.field if slot.unit}
    goal = 4 if board.core == "流萤" and board.capacity >= 6 else lineup.combo_goal
    return set(lineup.settle_with) <= field and len(field & lineup.combo) >= goal


def _final_pair(board: Board, name: str, copies: tuple[Slot, ...]) -> bool:
    if board.core != "流萤" or name not in board.lineup.preferences:
        return False
    field_stars = max((s.unit.stars or 0 for s in copies if s.zone != "bench"), default=0)
    return field_stars in (1, 2) and _copies_short(board, name, field_stars + 1) == 2


def _search_targets(board: Board) -> tuple[tuple[str, int], ...]:
    """刷新商店要找的角色和目标星级。"""
    lineup = board.lineup
    if board.core == "流萤" and _progress(board)[2]:
        targets = _field_star_targets(board)
        for name in lineup.key_supports:
            targets.setdefault(name, 1)
        return tuple(targets.items())
    if not lineup.combo_goal or board.hp is not None and board.hp <= 55:
        return tuple(_field_star_targets(board).items())
    near_three = _firefly_saving_copies(board) and _copies_short(board, board.core, 3) <= 2
    if not search_settled(board):
        # 开局只搜二星核心、花火和四连击。
        field = {slot.unit.name for slot in board.field if slot.unit}
        wanted = [(lineup.core, 3 if near_three else 2), *((name, 1) for name in lineup.settle_with)]
        if board.core == "流萤" or len(field & lineup.combo) < lineup.combo_goal:
            wanted.extend((name, 1) for name in lineup.preferences if name in lineup.combo and name != lineup.core)
        return tuple(wanted)
    # 停搜升级：新开了人口位才为还没有的关键辅助刷新；人口到三星等级后再按星级目标追星。
    owned = {slot.unit.name for slot in board.slots if slot.occupied and not slot.blocked and slot.unit}
    wanted = [(board.core, 3)] if near_three else []
    if board.used < board.capacity:
        wanted.extend((name, 1) for name in lineup.key_supports if name not in owned)
    if lineup.three_star_level is not None and (board.level or 0) >= lineup.three_star_level:
        # 三星要九张一星卡，后期商店很少再出那刻夏、刻律德菈这类一费卡：差两张以内才为三星刷新，否则只补到二星。
        wanted.extend((name, stars if stars < 3 or _copies_short(board, name, stars) <= 2 else 2)
                      for name, stars in lineup.stars)
    return tuple(wanted)


def _high_refresh(board: Board, price: int, refreshes: int, experience_price: int | None) -> bool:
    if board.gold is None or price < 0:
        return False
    plane, node, final = _progress(board)
    danger = one_loss_from_exit(board)
    urgent = board.hp is not None and board.hp <= 55
    if board.core == LINEUP.core:
        decision = refresh_override(board, price, refreshes, experience_price)
        if decision is not None:
            return decision
    elif not board.has_bench_space and not (danger and has_merge_pair(board)):
        return False
    pressure = _quality_pressure(board)
    open_bench = len(board.empty_bench)
    needed = []
    targets = dict(_search_targets(board))
    lost_health = board.core == "流萤" and plane == 3 and board.recent_loss >= 10
    if board.core == "流萤" and not final:
        targets[board.core] = _firefly_roll_target(board)
        # 健康时已按大丽花的次数和预算判断过，不能在通用逻辑里再为她付费刷新。
        if board.core_upgraded and price > 0 and not danger:
            targets.pop("大丽花", None)
        elif targets.get("大丽花") == 3 and not (danger and _dahlia_count(board) == 8):
            targets["大丽花"] = 2
        if danger:
            if _copies_short(board, board.core, 3) <= 2:
                targets[board.core] = 3
            for name in ("雪衣", "寒鸦", "风堇"):
                targets.setdefault(name, 1)
    for name, stars in targets.items():
        copies = _owned(board, name)
        can_buy = (open_bench >= 2 or _merge_ready(copies) or not copies and board.used < board.capacity
                   or name == board.core and not board.core_upgraded and _spare_to_sell(board))
        if can_buy and _needs_copy(board, name, stars, copies):
            needed.append((name, copies))
    if final:
        needed = [(name, copies) for name, copies in needed
                  if not copies or _merge_ready(copies) or _final_pair(board, name, copies)]
    if not needed:
        return False
    if danger and not final:
        # 不能再承受上一场的伤害。已经先看过本页、人口和免费刷新，只为有位置的有效牌留出买价。
        budget = min(SUPPLY_COST.get(name, 5) for name, _ in needed)
        field = {s.unit.name for s in board.field if s.unit}
        if plane == 3 and board.used >= board.capacity and len(field & FIREFLY_BREAK) >= 4 and field & board.sustain:
            budget = min((SUPPLY_COST.get(name, 5) for name, copies in needed
                          if name in field and _merge_ready(copies)), default=budget)
        return refreshes < 32 and (price == 0 or board.gold >= price + budget)
    core_missing_quality = any(name == board.core for name, _ in needed)
    late_critical = plane == 3 and urgent and pressure >= 2 or lost_health
    limit = 4 if plane >= 2 or node >= 5 else 3
    if final:
        limit = 8
    elif late_critical:
        limit = 8
    elif urgent or core_missing_quality and node >= 5:
        limit = 6
    if board.lineup.combo_goal and not urgent and not _owned(board, board.core) and not (final and board.core == "流萤"):
        limit = min(limit, 2)
    if board.core == "流萤" and price > 0 and not final and (board.level or 0) < 8:
        copies = _owned(board, board.core)
        core_pair = not board.core_upgraded and _merge_ready(copies)
        critical = board.hp is not None and board.hp <= 35
        # 先买当前可见的牌，再决定是否付费换店。有人能立刻补位时，把升人口预算留给经验。
        if should_buy_exp(board, experience_price) and (_open_field_count(board) or board.level == 4):
            return False
        # 低等级刷四费寒鸦的命中率低。只为找第一张主力、凑二星或救急花钱。
        missing_break = len({u.name for u in board.units} & FIREFLY_BREAK) < 2
        falling = board.hp is not None and board.hp <= 75
        midgame = plane == 2 and board.level in (6, 7) and board.gold >= 30 + price + COSTS[board.core]
        if midgame and not board.core_upgraded:
            limit = 5 if falling else 3
        else:
            if not (not copies or core_pair or critical or missing_break):
                return False
            limit = min(limit, 3 if critical else 2 if core_pair else 1)
            if board.gold - price < (4 if critical else 10):
                return False
    if refreshes >= limit:
        return False
    if price == 0:
        return True
    if node == 1 and plane == 1 and not urgent:
        return False
    purchase_budget = min(COSTS.get(name, 2) for name, _ in needed)
    reserve = 7 if plane == 1 else 5
    if core_missing_quality:
        reserve = min(reserve, 4)
    if urgent or final:
        reserve = 0 if final else 2
    reserve += purchase_budget
    if lost_health and not final and not urgent:
        reserve = max(reserve, 20 + purchase_budget)
    expand = _upgrade_budget(board, experience_price)
    immediate_merge = any(_merge_ready(copies) and any(s.zone != "bench" for s in copies)
                          for _, copies in needed)
    if expand is not None and board.gold >= expand and (pressure < 3 or _valuable_expansion(board)):
        if not (late_critical and immediate_merge):
            reserve = max(reserve, expand)
    return board.gold >= price + reserve


def off_roster_bench(board: Board, *, expansion_price: int | None = None) -> tuple[Slot, ...]:
    """阵容外的备战席角色立即出售，不占备战位。部署已先用它们补满空位；第一位面再留一张最能补位的，供升级后上场。
    特殊对象、带装备或星级未读清的卡不在此出售。"""
    if board.lineup is None:
        return ()
    roster = set(board.lineup.preferences)
    selected_sustain = best_sustain(board)
    outsiders = [slot for slot in board.slots
                 if slot.zone == "bench" and not slot.blocked and slot.unit and slot.unit.name not in roster
                 and slot != selected_sustain and slot.unit.name not in SPECIAL and slot.unit.stars is not None
                 and (slot.unit.equipment == 0 or slot.unit.name == "赛飞儿" and not slot.unit.has_halo
                      and slot.unit.removable_equipment == 0 and has_four_breakers(board))]
    # 只差一笔即可升本时，不要把唯一能填新席位的辅助卖掉，却留下无法上场的副输出重复牌。
    if (len(outsiders) == 1 and outsiders[0].unit.name == "椒丘" and board.core == "流萤"
            and board.stage.startswith(("2-", "3-")) and board.level in (7, 8) and board.hp is not None
            and board.hp <= 25 and board.used == board.capacity and board.gold is not None
            and expansion_price and _open_field_count(board) == 1
            and any(s.zone == "front" and not s.occupied and not s.blocked for s in board.slots)):
        cost = _upgrade_budget(board, expansion_price)
        copies = _owned(board, "乱破")
        spare = next((s for s in copies if s.zone == "bench" and not s.blocked and s.unit.stars == 1
                      and s.unit.equipment == 0 and not s.unit.has_halo), None)
        if (cost and 0 < cost - board.gold <= SUPPLY_COST["乱破"] and len(copies) == 2 and spare
                and any(s.zone != "bench" and s.unit.stars == 1 for s in copies)):
            return (spare,)
    if (outsiders and board.core == "流萤" and board.used == board.capacity and expansion_price
            and should_buy_exp(board, expansion_price)):
        # 本轮能买足经验。优先留不同名的可部署候补，升完补位后再清理。
        if _first_plane(board):
            field = {s.unit.name for s in board.field if s.unit}
            candidates = set(_bench_candidates(board))
            return tuple(s for s in outsiders if s not in candidates
                         or s.unit.name in board.sustain and _sustain_limit_reached(board, field))
        return ()
    if outsiders and _progress(board)[0] == 1 and not has_four_breakers(board):
        def filler_value(slot):
            names = {s.unit.name for s in board.field if s.unit}
            completes = _transition(board) and improves_opening_bonds(names, slot.unit.name)
            return completes, max((slot_priority(board, slot.unit, zone) for zone in ("front", "back")
                        if _can_deploy_to(board, slot.unit, zone)), default=0), -slot.index

        outsiders.remove(max(outsiders, key=filler_value))
    return tuple(outsiders)


def disposable_bench(board: Board, *, kept: dict[Slot, str] | None = None) -> tuple[Slot, ...]:
    if board.lineup is None:
        return ()
    preferred = set(board.lineup.preferences)
    special = SPECIAL | {"昔涟", "砂金·戏浪"}
    selected_sustain = best_sustain(board)
    reserve = []
    for slot in board.slots:
        if slot.zone != "bench":
            continue
        unit = slot.unit
        if slot.blocked:
            reason = "卡位不可用"
        elif unit is None:
            if not slot.occupied:
                continue
            reason = "占用对象未确认"
        elif unit.stars != 1:
            reason = "星级未确认" if unit.stars is None else "常规清理仅考虑一星卡"
        elif slot == selected_sustain:
            reason = "保留将上场的唯一生存"
        elif unit.name in preferred:
            reason = "阵容偏好保护"
        elif unit.name in special:
            reason = "特殊角色保护"
        else:
            reserve.append(slot)
            continue
        if kept is not None:
            kept[slot] = reason
    return tuple(reserve)


def overflow_reserves(board: Board) -> tuple[Slot, ...]:
    selected_sustain = best_sustain(board)
    deployed = {slot.unit.name for slot in board.slots if slot.zone != "bench" and slot.unit}
    protected = SPECIAL | {board.core, "昔涟", "砂金·戏浪"}
    if board.lineup:
        protected |= {name for name, target in board.lineup.stars if name not in deployed
                      or _needs_copy(board, name, target, _owned(board, name))}
    choices = [
        slot for slot in board.slots
        if (slot.zone == "bench" and not slot.blocked and slot.unit
            and slot != selected_sustain and slot.unit.stars in (1, 2) and slot.unit.name not in protected)
    ]
    return tuple(sorted(choices, key=lambda slot: (
        slot.unit.name not in deployed, slot_priority(board, slot.unit, "back"), slot.unit.stars, slot.index
    )))


SUPPORT = {"信心注入器", "武器大师", "胜利之旗", "掩体生成枪", "电磁弹射器"}

def equipment_score(board: Board, option: EquipmentOption) -> int:
    unit = option.slot.unit
    item = option.action.name
    worn = set(option.worn)
    if item in worn and item == "蓄能帆":
        return 0
    imminent = board.hp is not None and board.hp <= 60 or board.stage == board.final_node
    core = option.slot.zone == "front" and unit.name == board.core
    main_support = unit.name in {"寒鸦", "白露", "星期日", "刻律德菈", "雪衣"}
    sustain = unit.name in board.sustain
    if board.core == "流萤":
        specific = equipment_override(board, option, core=core, imminent=imminent, sustain=sustain)
        if specific is not None:
            return specific
    score = 8
    if core:
        if item in DAMAGE:
            score = max(score, 115 if not worn & DAMAGE else 72)
        if board.core == "那刻夏" and item in {"火力风暴潮", "反螺旋舞步"}:
            score = max(score, 126 if item not in worn else 91)
        if item in SPEED | OPENING:
            score = max(score, 106 if not worn & (SPEED | OPENING) else 67)
        if item in DEFENSE:
            score = max(score, 109 if imminent and not worn & DEFENSE else 69)
        if board.core == "希露瓦" and item in {"火力风暴潮", "反螺旋舞步", "蓄能帆", "星航履", "光速螺旋桨"}:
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
    if item in EQUIPMENT_BASIC:
        score = min(score, 35)
    if item in worn and item in {"生命之环", "掩体生成枪", "反重力皮靴"}:
        score //= 2
    if not option.action.ingredients:
        score += 8
    return score


def equipment_order(board: Board, options: tuple[EquipmentOption, ...], **_) -> tuple[EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    ranks = [(equipment_score(board, option), option) for option in options]
    choices = []
    for score, option in ranks:
        if not score:
            continue
        materials = Counter(part for part in option.action.ingredients if part)
        conflict = max(
            (other_score for other_score, other in ranks if other.slot != option.slot
             and materials.keys() & set(other.action.ingredients)), default=0,
        )
        # 有冲突时给缺少功能的角色优先。收益相近时优先穿现成装备，保留材料组合。
        marginal = score - max(0, conflict - score + 8) // 2
        choices.append((marginal, score, option))
    choices.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(option for _, _, option in choices)


PREP_OVERLAYS = frozenset((Page.SHOP, Page.TIMED_SHOP, Page.RAIL_SHOP, Page.BLACK_MARKET, Page.REVEAL, Page.CHOICE,
                           Page.DANCE, Page.RANGER, Page.SVAROG_MODIFICATION, Page.DRAGON_CLEANSE, Page.DRAGON_BOND,
                           Page.GARDEN, Page.HACK, Page.TREASURY,
                           Page.BENCH_FULL, Page.HALO_TIP, Page.HALO_INFO, Page.HALO_MENTOR, Page.EMPTY_FRONT))

ACTIVE_PAGES = PLAY_PAGES | {Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT, Page.CONFIRM_FIGHT}

FIREFLY_ITEMS = ITEM_PRIORITIES

class FireflyMoveUnconfirmed(CurrencyWarsReceiptTimeout):
    """拖动可能落在其他格，只能根据新棋盘重新部署。"""


class FireflyAssetChanged(Exception):
    """一次有回执的实物操作已完成，交回备战循环。"""

    def __init__(self, frame):
        self.frame = frame

WEEKLY_TITLE = (55, 302, 260, 364)







def synthesis_drop_point(point):
    """按住基础件时每列展开合成结果栏，右列不动，左边各列间距变宽。"""
    x, y = point
    if x not in INVENTORY_COLUMNS:
        return point
    return INVENTORY_COLUMNS[0] - INVENTORY_COLUMNS.index(x) * 121, y


ITEM_CHOICES = (*WEAPON_BOXES, *(f"阿哈·{box}" for box in WEAPON_BOXES),
                "星徽秘典", "阿哈", "好运令牌", EQUIPMENT_REWARD, AHA_EQUIPMENT_REWARD)


def normalized(text: str) -> str:
    return re.sub(r'[\s「」『』【】]', '', text).replace("／", "/").replace("－", "-").replace("•", "·")





def firefly_supply_cards(frame, centers=None) -> tuple[tuple[Label, str, bool], ...]:
    cards = []
    for label, equipment, front in frame.supply_cards(centers, detailed=True, equipment_icons=("轮滑鞋",)):
        if label.text:
            cards.append((label, equipment, front))
        elif "轮滑鞋" in equipment.split("、"):
            cards.append((replace(label, text="角色未辨认"), equipment, front))
    return tuple(cards)


def choose_halo_effect(frame, *, max_difficulty=0, allow_support=False, allowed=(0, 1), preferred=(),
                break_dps=False, firefly_holder=None, one_cost_stacks=None, two_cost_stars=0, safe_break_field=False,
                halo_board=None):
    labels = {index: frame.halo_title_label(index) for index in allowed}
    result = _rank_halos(((i, label.text) for i, label in labels.items() if label), frame.halo_gold,
                         max_difficulty, allow_support, preferred, break_dps, firefly_holder, one_cost_stacks,
                         two_cost_stars, safe_break_field, halo_board)
    if result:
        score, index, title = result
        return score, index, replace(labels[index], text=title)


def _rank_halos(titles, gold, max_difficulty, allow_support, preferred, break_dps, firefly_holder,
                one_cost_stacks, two_cost_stars, safe_break_field, halo_board):
    ranked = []
    for index, raw in titles:
        entry = resolve_halo(raw)
        if not entry:
            continue
        title = entry.name
        text = re.sub(r"\s|[*＊]", "", f"{entry.name}。{entry.effect}")
        if any(risk in text for risk in HALO_RISKS):
            continue
        if title == "高傲巨人" and (not halo_board or halo_board.used >= halo_board.capacity):
            continue
        if title == "炼金术" and (gold is None or gold < 20):
            continue
        if break_dps and title in ("共生战衣", "乱披风拳法"):
            continue
        if firefly_holder and title == "强化激素" and firefly_holder.name == "波提欧":
            # 需要佩戴者主动拉条。队友施放拉条技能不能触发佩戴者的光环。
            continue
        difficulty = entry.difficulty_delta
        limit = max_difficulty
        if break_dps and safe_break_field and title == "双数成阵":
            limit = max(limit, 3)
        if difficulty > limit:
            continue
        if break_dps and firefly_holder and firefly_holder.name == "流萤":
            points = firefly_halo_score(title, firefly_holder, halo_board,
                                        two_cost_stars=two_cost_stars, one_cost_stacks=one_cost_stacks)
            if points:
                ranked.append((points - 3 * difficulty, index, title))
            continue
        if firefly_holder and firefly_holder.name == "雪衣":
            if title in {"双数跃迁", "双数成阵", "一瞬提拔", "四维狂潮", "共生战衣", "枯海行者",
                              "乱披风拳法", "替罪羊", "风眼骑士", "意志传承"}:
                continue
            specialist = {"伤痕击破者": 100, "灵魂打击者": 97, "五冕之王": 90, "心灵激励师": 86,
                          "脆弱杀手": 84, "虚弱猎手": 83, "速度专家": 80, "如履添翼": 80}
            if title in specialist:
                ranked.append((specialist[title] * 10 - difficulty, index, title))
                continue
        bonuses = ("前台强度", "前/后台强度", "伤害增幅", "施放战技", "暴击", "恢复能量",
                   "速度增幅", "额外伤害", "真实伤害", "幸运一击率", "幸运一击伤害")
        resources = ("商店内概率刷出2星", "必定出现1个与该角色任一羁绊相同", "获得自身的一个复制")
        score = 2 * sum(bonus in text for bonus in bonuses) + sum(bonus in text for bonus in resources)
        if break_dps:
            score += 8 * any(word in text for word in ("击破效率", "削韧", "击破伤害", "超击破", "弱点击破效率"))
            score += 4 * any(word in text for word in ("速度增幅", "额外行动", "行动提前"))
        if firefly_holder:
            if title == "一瞬提拔":
                if (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) != 1 or firefly_holder.stars not in (1, 2, 3):
                    continue
                score = 8
            if title == "三项冠军":
                count = sum((firefly_holder.stars == 3, firefly_holder.equipment == 3,
                             (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) == 3))
                if not count:
                    continue
                score = 3 * count * (2 if count == 3 else 1)
            if title == "双数成阵":
                two_cost_holder = (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) == 2
                score = 5 * two_cost_holder + min(12, 2 * two_cost_stars)
            if title == "五冕之王" and (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) != 5:
                score = 2
            if title == "蚁群效应" and one_cost_stacks is not None:
                if not one_cost_stacks:
                    continue
                score = min(16, 3 * one_cost_stacks)
            if title == "从师":
                score = max(score, 2)
            if title == "虚弱猎手":
                # 在场即降低敌方伤害，独立于另需脆弱状态的增伤。
                score += 5
            if (title == "双数跃迁" and firefly_holder.name == "流萤"
                    and firefly_holder.stars in (1, 2)):
                score += 11
        score += bool(re.search(r"获得\d*金币", text))
        if allow_support and not score:
            healing = "获得" in text and "治疗强度" in text and "分摊" not in text
            shielding = "获得" in text and "护盾强度" in text and "分摊" not in text
            extending_battle = "倒计时延后" in text and "行动值" in text and "终结技" in text
            score = int(healing or shielding or extending_battle)
        # 策略首选的光环遇到就选，排在其它增益之前。
        if score or title in preferred:
            ranked.append((score * 10 - difficulty + 1000 * (title in preferred), index, title))
    return max(ranked, key=lambda option: option[0], default=None)


class Frame(ui.Frame):
    synthesis_preview_on_board = True
    encounter_icons_only = True
    equipment_option_recipes = BASE_RECIPES

    @classmethod
    def from_ocr(cls, image: Image.Image, results):
        sx, sy = 1920 / image.width, 1080 / image.height
        return cls(image, tuple(
            Label(normalized(value), (round(sum(p[0] for p in box) * sx / len(box)),
                                      round(sum(p[1] for p in box) * sy / len(box))), confidence, value)
            for box, (value, confidence) in results if box is not None and len(box) and confidence >= 0.52
        ))

    normalize_local_text = staticmethod(normalized)

    def number(self, area: Area, upper: int, *, local=False, badge=False) -> int | None:
        pattern = r"\d{1,7}"
        if badge:
            pattern = rf"(?:{pattern}|\[{pattern}\])"
        value = self.value(pattern, area)
        if value is None and local:
            value = self.read_local(area)
        if not value or not re.fullmatch(pattern, value):
            return None
        number = int(value.strip("[]"))
        return number if number <= upper else None

    def card_cost(self, slot: Slot) -> int | None:
        # 五档费用沿用灰、绿、蓝、紫、金底边。避开中心星标，左右两侧共同确认同一行。
        x, y = slot.point
        # 上抬、高亮时底边会升高，优先扫描常态底边再找上抬处。
        for top, bottom in ((y + 50, y + 58), (y + 38, y + 50)):
            left = np.median(self.crop((x - 40, top, x - 24, bottom)), axis=1).astype(np.int16)
            right = np.median(self.crop((x + 23, top, x + 38, bottom)), axis=1).astype(np.int16)
            left_distance = np.abs(left[:, None] - CARD_COST_PALETTE).sum(axis=2)
            right_distance = np.abs(right[:, None] - CARD_COST_PALETTE).sum(axis=2)
            hits = np.count_nonzero((left_distance <= 38) & (right_distance <= 38), axis=0)
            if hits.max() >= 2 and np.count_nonzero(hits == hits.max()) == 1:
                return int(hits.argmax()) + 1
        return None


@dataclass(frozen=True)
class HaloSelection:
    stage: str
    cards: tuple[tuple[Slot, np.ndarray], ...]
    selected_face: np.ndarray | None = None
    rear_points: tuple = ()
    chosen_title: str | None = None
    replaces: str | None = None

    def same_face(self, frame):
        return (self.selected_face is not None
                and cv2.absdiff(frame.crop(ui.HALO_TARGET_FACE), self.selected_face).mean() <= 20)


class FireflyExecutor(SharedExecutor):
    catalog_halos = True
    track_enemy_affixes = True
    # 「藏一手」由 investment_cost_text 单独识别免死效果，仍要核对同栏是否有出售等额外代价。
    investment_whitelist = SharedExecutor.investment_whitelist - {"藏一手"}

    def __init__(self):
        super().__init__()
        self.deadline = None
        self.frame = None
        self.checking_firefly_assets = False
        self.last_bag_input = None
        self.in_match = False
        self.unidentified_since = None
        self.mode = None
        self.mode_confirmed = False
        self._abandon_pending = False
        self._last_match_page = None
        self._battle_entry_stage = None
        self._escaped_pages = set()
        self.screenshot = None
        self.result = None
        self._loop_matches = 0
        self.default_strategy = False
        self.lineup = None
        self.last_board = None
        self.supply_for_sale = set()
        self.last_combat_health = None
        self.combat_losses: list[int] = []
        self.break_formation_established = False
        self.last_result_stage = None
        self.firefly_investments = set()
        self.slot_cache = {}
        # 本节点拖动后按回执画面记下的卡位。回执可能取在落位动画中，卡面稳定后据此更新而不必重读详情。
        self.moved_identities = {}
        # 因备战席已满没能收下的晶矿位置，按节点记录。满席时先收其余晶矿并腾位，不再反复扫它。
        self.blocked_orbs = {}
        self.equipment_checks = {}
        self.firefly_emblems = FireflyEmblems()
        self.firefly_equipment_state = None
        self.equipment_economy_stage = None
        self.priority_gear_reads = {}
        # 核心穿满三件前只给这些角色配装。None 表示不限。
        self.equipment_focus = None
        # 最近一次开始备战前移开指针的节点。
        self.pointer_parked_stage = None
        self.shop_catalog = None
        # 刚买下的卡，以及本局读过详情的角色是否算输出。下次读盘只多出这一张时按商店的姓名记下，不再打开详情。
        self.purchased_card = None
        self.unit_outputs: dict[str, bool] = {}
        self.halo_candidate = None
        self.firefly_halo = None
        self.halo_refresh_spending = {}
        self.halo_identity_retries: dict[str, int] = {}
        self.halo_excluded = set()
        self.last_halo_holder = None
        self.stage_refreshes = {}
        self.firefly_worn_check = None
        self.supply_finishing_items = frozenset()
        self.survival_refresh_start = {}
        self.deployment_stage = None
        self.deployment_moves = ()
        self.deployment_history = set()
        self.held_deployment = None
        self.preparation_progress = 0
        self.experience_probes = set()
        self.experience_top_ups = set()
        self.experience_paid_prices = {}
        self.disassembly_attempted = set()
        self.consumable_attempted = set()
        self.firefly_temporary_gear = False
        self.survival_holder = None
        self.box_materials = ()
        self.box_wants_drill = False
        self.equipment_deferred_stage = None
        self.default_equipment_attempted = set()
        self.default_deployment_skips = set()
        self.default_sale_skips = set()
        self.reserve_sales = {}
        self.sold_transition = set()
        self.battle_auto_attempts = 0
        self.battle_auto_retry_at = None
        self.deferred_operations = set()
        self.weekly_score = None
        self._start_match_sent = False
        self.supply_attempted: dict[int, tuple[int, int] | None] = {}
        self._reset_supply()

    def _reset_supply(self):
        self.supply_required = None
        self._supply_picks = set()
        self.supply_attempted.clear()
        self.supply_stage = None
        self.supply_layout = None

    def _capture(self):
        return self._capture_frame(Frame)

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
            try:
                with screenshot_retry_timeout(remaining):
                    frame = self._capture()
                page = frame.page
            except CurrencyWarsTerminalError:
                raise
            except Exception as error:
                check_time()
                if attempts == MAX_CAPTURE_ATTEMPTS:
                    raise CurrencyWarsUnavailable(f"连续无法获取或识别游戏画面：{error}") from error
                log.warning(f"货币战争截图或识别暂时失败，重新获取：{error}")
            else:
                check_time()
                if page == Page.DISCONNECTED:
                    if not confirming_disconnect:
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
                                or self._battle_entry_stage and frame.stage and frame.stage != self._battle_entry_stage):
                            self._battle_entry_stage = None
                    elif self.in_match and page == Page.CONFLICT and frame.combat_buttons:
                        # 矛盾帧里的战斗控件足以阻止后续对不可读画面盲按 ESC。
                        self._last_match_page = Page.BATTLE
                    if page == Page.MATCH_RESULT and self.result is None and (self.in_match or self.mode_confirmed):
                        # 结算动画可能在当前操作确认前翻页。结束旧存档时尚未发出开局或续局请求。
                        self._record_match_result(frame)
                    return frame
                else:
                    log.debug(f"货币战争暂未确认页面（{page.value}），重新获取")
            if attempts < MAX_CAPTURE_ATTEMPTS:
                time.sleep(0.5 if until is None else max(0, min(0.5, until - time.monotonic())))
        raise CurrencyWarsUnavailable("多次复核后仍未确认云游戏连接恢复，请检查连接后继续对局")

    def _park_pointer(self, stage):
        """每个节点第一次备战前把指针移到左上角。节点结算、节点说明等按钮落在备战席卡片上，
        指针停留会让卡面抬起，影响读卡和配装判断。只移动不点击，移不开时照常备战。后台模式会在每次操作后归还
        用户光标；仅当游戏本身在前台且光标原本落在游戏范围内时留在左上角，否则商店卡、棋盘卡会一直按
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
        screen.change_to("currency_wars_homepage", max_recursion=0, autotry=autotry,
                         on_timeout=self._recover_homepage_entry)
        return self._expect(lambda f: f.page == Page.HOME, 10, "未识别到「货币战争·入画奇航」首页")

    def _select_rank(self, frame, difficulty=None):
        difficulty = difficulty or cfg.currencywars_rank_difficulty
        promotion_cap = difficulty == PROMOTION_CAP_DIFFICULTY and self.mode == "overclock"

        def rank_page(f):
            return f.page == Page.RANK and f.rank_mode == self.mode

        strict_highest = difficulty == "highest" and self.lineup and self.lineup.core == "流萤"
        if strict_highest:
            previous_rank = None

            def stable_rank(f):
                nonlocal previous_rank
                rank = (f.enemy_rank, bool(f.find("返回最高职级", area=ui.RANK_RETURN))) if (
                        rank_page(f) and f.enemy_rank is not None and f.find("开始对局", area=ui.BOTTOM_RIGHT)) else None
                settled = rank is not None and rank == previous_rank
                previous_rank = rank
                return settled

            frame = self._expect(stable_rank, 8, "等待最高职级选择页稳定")
        elif not rank_page(frame) or frame.enemy_rank is None:
            frame = self._expect(lambda f: rank_page(f) and f.enemy_rank is not None,
                                 8, "未确认同模式的职级页和敌人难度")
        return_to_highest = difficulty == "highest" or (
            promotion_cap and frame.enemy_rank < PROMOTION_CAP_ENEMY_RANK
        )
        if return_to_highest and (promotion_cap or frame.find("返回最高职级", area=ui.RANK_RETURN)):
            previous = None

            def at_highest(f):
                nonlocal previous
                candidate = f.enemy_rank if rank_page(f) and not f.find("返回最高职级", area=ui.RANK_RETURN) else None
                settled = candidate is not None and candidate == previous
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
        log.info(f"已确认{ui.MODE_NAMES[self.mode]}，敌人难度 {frame.enemy_rank}")
        if strict_highest:
            tier = frame.rank_tier
            title = " ".join(label.text for label in frame.texts(ui.RANK_TIER))
            log.info(f"已核对当前可选最高职级{f' A{tier}' if tier is not None else ''}"
                     + (f"（{title}）" if title else ""))
        return frame

    def _select_lowest_rank(self, frame, rank_page):
        stalled = False
        for _ in range(3):
            level = frame.enemy_rank
            if level == 1:
                return frame
            previous = None

            def locate(f):
                if not rank_page(f) or f.enemy_rank in (None, 1):
                    return None
                point = f.match("screen/currency_wars/level_down.png", ui.RANK_DOWN, 0.85)
                return (point,) if point is not None else None

            def send(f, point, *, mark_sent):
                return self._tap_rank_batch(f, point, f.enemy_rank + 2, mark_sent=mark_sent)

            def lowered(f):
                nonlocal previous
                candidate = f.enemy_rank if rank_page(f) else None
                stable = candidate is not None and candidate == previous and candidate < level
                previous = candidate
                return stable

            try:
                frame = self._action(frame, locate, send, lowered, "连续降级后未确认敌人难度下降",
                                     seconds=8, attempts=1)
                stalled = False
            except CurrencyWarsRecoverable:
                # 降级不消耗资源。同模式重新看到箭头时，允许一个无进展批次。
                frame = self._expect(lambda f: rank_page(f) and f.enemy_rank is not None, 5,
                                     "无法重新确认职级页")
                if frame.enemy_rank == level and stalled:
                    raise
                stalled = frame.enemy_rank == level
        if frame.enemy_rank == 1:
            return frame
        raise CurrencyWarsReadTimeout("达到最低职级选择上限，仍未确认敌人难度 1")

    def _select_promotion_rank(self, frame, rank_page):
        target = PROMOTION_CAP_ENEMY_RANK
        for _ in range(12):
            level = frame.enemy_rank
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

    def _resume_saved_match(self, frame, *, expected_mode=None):
        def resume_button(f, mode):
            if f.page == Page.MODES and f.menu_mode is not None and (mode is None or f.menu_mode == mode):
                return f.find(*ui.CONTINUE_MATCH, area=ui.BOTTOM_RIGHT)

        if resume_button(frame, expected_mode) is None:
            frame = self._expect(
                lambda f: resume_button(f, expected_mode) is not None, 10,
                "入画奇航模式菜单没有可确认的续局入口，保留对局",
            )
        mode = frame.menu_mode

        def continue_match():
            self.mode = mode
            self.mode_confirmed = True
            log.info(f"继续{ui.MODE_NAMES[mode]}存档，使用当前配置的阵容策略")
        return self._click_to(
            frame, lambda f: ui.point(resume_button(f, mode)),
            lambda f: self.mode_confirmed and self._accept_recovered_match(f),
            "未确认恢复入画奇航对局", seconds=25, attempts=3, before_click=continue_match,
        )

    def _launch(self, frame, resume):
        if frame.page == Page.END_MATCH_CONFIRM:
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
            action = cfg.get_value("currencywars_unfinished_match", "restart")
            if action != "restart":
                if action != "resume":
                    log.warning("未完成对局设置无法识别，继续当前存档")
                return self._resume_saved_match(frame)
            frame = self._rank_page(self._settle_saved_match(frame))
            if frame.page != Page.RANK:
                raise CurrencyWarsUnavailable("旧对局结算后仍有未完成进度，保留当前现场")
        strict_highest = cfg.currencywars_rank_difficulty == "highest" and self.lineup and self.lineup.core == "流萤"
        frame = self._select_rank(frame)
        level = frame.enemy_rank

        def start_button(f):
            if (f.enemy_rank == level and f.rank_mode == self.mode
                    and not (strict_highest and f.find("返回最高职级", area=ui.RANK_RETURN))):
                button = f.find("开始对局", area=ui.BOTTOM_RIGHT)
                if button is not None:
                    return button.point
            return None

        def entered(f):
            if self._start_match_sent and f.page == Page.MATCH_RESULT:
                return self._accept_recovered_match(f)
            return f.page in PLAY_PAGES - {Page.MATCH_RESULT, Page.NODE_RESULT, Page.BATTLE}

        frame = self._click_to(
            frame, start_button, entered, "未确认开局。请检查是否存在未完成对局",
            seconds=24, attempts=3, retry_after=5, before_click=self._start_match_callback(frame),
        )

        log.info("货币战争新局已进入")
        return frame

    def _settle_identities(self, frame, slots, *, front_only=False, bench_only=False):
        """认过的卡位暂时对不上时先看新画面。收起商店等转场结束后，同一张卡不必重开详情。"""
        stale = [slot for slot in slots
                 if slot.occupied and not slot.blocked and (slot.zone, slot.index) in self.slot_cache
                 and (not front_only or self._halo_scan_slot(slot) and not frame.assigned_halo(slot.point))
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

    def _halo_scan_slot(self, slot):
        return slot.zone == "front" or (slot.zone == "back" and self.lineup and self.lineup.core == "流萤")

    @measured("读盘")
    def _read_board(self, frame, *, front_only=False, bench_only=False):
        frame, slots = self._board_layout(frame, bench_only=bench_only)
        if not slots:
            return frame, None
        frame, slots = self._settle_identities(frame, slots, front_only=front_only, bench_only=bench_only)
        bought = None if front_only else self._purchased_slot(frame, slots)
        occupied, capacity = frame.capacity
        board_page = frame.page
        scanned = []
        sources = Counter()
        for slot in slots:
            if front_only and (not self._halo_scan_slot(slot) or frame.assigned_halo(slot.point)):
                scanned.append(slot)
                continue
            if slot.blocked or not slot.occupied:
                self.slot_cache.pop((slot.zone, slot.index), None)
                scanned.append(slot)
                continue
            key = slot.zone, slot.index
            mark = frame.slot_mark(slot.point)
            portrait = cv2.resize(mark, (12, 12)).astype(np.int16)
            previous = self._cached_identity(frame, slot)
            front, back = frame.card_role(slot)
            stars = self._card_stars(frame, slot)
            output = False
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
            elif front or back:
                sources["详情"] += 1
                detail = self._open_detail(frame, slot)
                if detail.page == Page.PARTNER_DETAIL:
                    frame = self._close_detail(detail)
                    if frame.page != board_page:
                        return frame, None
                    self.slot_cache[key] = SlotIdentity(portrait, None, False, mark.copy())
                    scanned.append(slot)
                    continue
                if detail.page != Page.DETAIL:
                    return detail, None
                if slot.zone == "bench" and detail.employee_deployment_locked():
                    slot = replace(slot, blocked=True)
                    self.slot_cache.pop(key, None)
                name = detail.employee_name(local=True) if not slot.blocked else None
                if role := detail.find("前台", "后台", "前后台", area=ui.DETAIL_ROLE):
                    front, back = "前" in role.text, "后" in role.text
                if name:
                    output = detail.employee_output(allow_dual=True) if self.lineup else detail.employee_output()
                    self.unit_outputs[name] = output
                frame = self._close_detail(detail)
                if frame.page != board_page:
                    return frame, None
                if not slot.blocked and frame.slot_occupied(slot.point):
                    # 未读出姓名也记住肖像，持牌冲突时仅复核未知格。
                    current = frame.slot_mark(slot.point)
                    self.slot_cache[key] = SlotIdentity(cv2.resize(current, (12, 12)).astype(np.int16),
                                                        name, output, current.copy())
                    if name and self.lineup:
                        stars = self._card_stars(frame, slot)
            else:
                name = None
            if not name:
                scanned.append(slot)
                continue
            equipped = frame.card_equipment(slot) if self.lineup or name == CORE else None
            cost = frame.card_cost(slot) if self.lineup and self.lineup.core == "流萤" else None
            unit = Unit(name, front, back, stars, output, equipment=equipped, cost=cost)
            scanned.append(replace(slot, unit=unit))
        # 读详情会多次切换画面，统一从返回棋盘后的同一帧确认光环。
        scanned = [replace(slot, unit=replace(slot.unit, has_halo=True))
                   if self._halo_scan_slot(slot) and slot.unit and frame.assigned_halo(slot.point) else slot
                   for slot in scanned]
        hp = frame.squad_health if self.lineup else frame.number(ui.BOARD_HP, 150)
        previous = self.last_board
        exp = frame.experience
        level = observed_shop_level(frame.level, frame.stage, capacity, exp, previous)
        if not front_only and not bench_only:
            field = {s.unit.name for s in scanned if s.zone != "bench" and s.occupied and not s.blocked and s.unit}
            if "流萤" in field and len(field & FIREFLY_BREAK) >= 4:
                self.break_formation_established = True
        board = Board(
            frame.stage, frame.gold, hp, occupied, capacity,
            level, exp, tuple(scanned), self.lineup,
            BOSS_STAGES[self.mode][-1] if self.lineup else None,
            break_formation_established=self.break_formation_established,
            first_boss=BOSS_STAGES[self.mode][0] if self.lineup else "1-9", recent_loss=self.combat_losses[-1] if self.combat_losses else 0, cheer_active="应援团" in self.firefly_investments,
            consecutive_losses=len(self.combat_losses),
            sold_transition=frozenset(n for stage, n in self.sold_transition if stage == frame.stage),
        )
        if not front_only and not bench_only:
            if board.core == "流萤" and frame.page == Page.BOARD:
                frame, board = self._verify_board_stars(frame, board)
                if board is None:
                    return frame, None
            self.last_board = board
            self._run_log.board(board, sources)
        return frame, board

    def _move(self, frame, board, source, destination, *, restore=False, replacement=None, named=True, refresh_blade=False, original_face=None):
        self._move_dispatched = False
        sends_to_bench = destination.zone == "bench"
        held = self.held_deployment
        restores_halo = bool(held and source.zone == "bench" and destination.zone != "bench"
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
        if named and not self.default_strategy and landed is not None and landed[0] == board.stage:
            settled = self._landed_card(frame, source)
            if settled.page != frame.page and settled.page in MOVE_INTERRUPTS:
                # 共舞等节点可能在落位动画结束时弹出。第一步尚未拖动，回棋盘后按实况重排。
                if self.held_deployment == (source, destination):
                    self._release_move()
                    self.deployment_moves = ()
                return settled
            frame = settled
        upgrade = stronger_bench_copy(board, source) if sends_to_bench and not self.default_strategy else None
        next_move = self.deployment_moves[1:2]
        replacing_same_name = bool(upgrade and next_move and next_move[0][0] == upgrade
                                   and next_move[0][1].point == source.point)
        retiring_rappa = bool(sends_to_bench and board.core == "流萤" and source.unit
                              and source.unit.name == "乱破" and self.deployment_moves
                              and self.deployment_moves[0] == (source, destination)
                              and self.deployment_moves[-1][0].unit
                              and self.deployment_moves[-1][0].unit.name in {"雪衣", "翡翠"})
        blade_roundtrip = bool(refresh_blade and sends_to_bench and board.core == "流萤"
                               and source.unit and source.unit.name == board.core and source.unit.equipment == 3
                               and any(s.unit and s.unit.name == "千冶·刃" for s in board.field))
        keep_same = replacing_same_name or blade_roundtrip
        if (frame.stage != board.stage or frame.capacity != (board.used, board.capacity)
                or not can_move(board, source, destination, replacing_same_name=keep_same,
                                         allow_halo_retirement=retiring_rappa)
                or not source_ready(frame) or not destination_free(frame)):
            raise CurrencyWarsActionUnready("角色移动前的卡位或部署人数已变化")
        wanted = board.used + int(source.zone == "bench") - int(destination.zone == "bench")
        portrait = frame.slot_mark(source.point)
        self._move_face = portrait
        if self.held_deployment == (source, destination):
            self._held_face = portrait.copy()
        core = source.unit.name == board.core
        if sends_to_bench and (core or (board.lineup and upgrade is not None)) and not keep_same and not retiring_rappa:
            raise CurrencyWarsActionUnready("移出角色前未核对高星同名替换计划")
        upgrade_portrait = frame.slot_mark(upgrade.point) if upgrade else None
        replacement_portrait = frame.slot_mark(replacement.point) if replacement else None
        # 默认阵容的棋盘按卡位命名，不和读过详情的姓名缓存比对，移动后只作废两端的缓存。
        for employee, mark in ((source, portrait), (upgrade, upgrade_portrait)) if named else ():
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
            self.default_strategy or (core or board.lineup is not None) and any(
                unit.name == source.unit.name and unit.stars is not None and unit.stars != source.unit.stars
                for unit in board.units)
        )
        overflow_deploy = frame.page == Page.BENCH_FULL and source.zone == "bench" and destination.zone != "bench"
        sent = False

        def available(f):
            if blade_roundtrip and (f.card_equipment(source) != 3 or self._card_stars(f, source) != source.unit.stars):
                return None
            if self.default_strategy and (f.preparation_banner or f.shop_open):
                return None
            if (sends_to_bench and self._halo_scan_slot(source) and not keep_same and not retiring_rappa
                    and f.assigned_halo(source.point)):
                return None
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
            if (f.capacity != (board.used, board.capacity) or not source_ready(f) or not destination_free(f)
                    or cv2.absdiff(f.slot_mark(source.point), portrait).mean() > 20):
                return None
            if verify_stars or source.unit.local_stars is not None or original_face is not None:
                stars = self._card_stars(f, source)
                if stars != source.unit.move_stars and not (self.default_strategy and stars is None and not sent):
                    return None
            return source.point, destination.point

        def moved(f):
            if f.page in MOVE_INTERRUPTS - {frame.page}:
                return True
            board_visible = f.page == Page.BOARD or overflow_deploy and f.page == Page.BENCH_FULL
            if (not board_visible or f.stage != board.stage or f.capacity != (wanted, board.capacity)
                    or not f.slot_occupied(destination.point)):
                return False
            if restores_halo and not f.assigned_halo(destination.point):
                return False
            if original_face is not None:
                return (not f.slot_occupied(source.point) and f.card_equipment(destination) == source.unit.equipment
                        and self._card_stars(f, destination) == source.unit.stars
                        and f.slot_portrait_score(destination.point, original_face) >= IDENTITY_PORTRAIT_SCORE)
            if not f.slot_occupied(source.point):
                return not (restore or restores_halo) or self._return_matches(f, source, destination, portrait, board)
            if source.zone != "bench" or cv2.absdiff(f.slot_mark(source.point), portrait).mean() <= 27:
                return False
            # 原备战位可能马上被候补角色或占位图案填入。普通棋盘还要复核目标格的肖像。
            return (overflow_deploy or f.slot_portrait_matches(destination.point, portrait)
                    or self.default_strategy and wanted != board.used and source.unit.stars is not None
                    and self._card_stars(f, destination) == source.unit.stars)

        message = f"角色移动未确认（{source.unit.name}，{source.zone} → {destination.zone}）"
        if self.default_strategy:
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

            updated = self._action(frame, available, drag,
                                   lambda f: moved(f) or sent and rejected(f), message,
                                   seconds=3, attempts=2, track_control=False)
            if sent and rejected(updated) and not moved(updated):
                raise CurrencyWarsDuplicateUnit(f"{source.unit.name}已存在同名在阵角色")
        else:
            try:
                updated = self._drag_to(frame, available, moved, message, attempts=1,
                                        before_drag=self._mark_move_dispatched)
            except CurrencyWarsReceiptTimeout as error:
                raise FireflyMoveUnconfirmed(str(error)) from error
        if updated.page not in (Page.BOARD, frame.page):
            return updated
        if not self.default_strategy:
            self.slot_cache.pop((source.zone, source.index), None)
            before = cv2.resize(frame.slot_mark(source.point), (12, 12)).astype(np.int16)
            after = cv2.resize(updated.slot_mark(destination.point), (12, 12)).astype(np.int16)
            key = destination.zone, destination.index
            self.slot_cache.pop(key, None)
            # 原位已空而目标格新占用，落下的就是拖动的这张卡。备战席和场上卡面大小不同，不必再比肖像。
            if named and (not updated.slot_occupied(source.point) or np.abs(before - after).mean() < 32
                          or updated.slot_portrait_matches(destination.point, portrait)):
                entry = SlotIdentity(after, source.unit.name, source.unit.output,
                                     updated.slot_mark(destination.point).copy(), source.unit.stars)
                self.slot_cache[key] = entry
                self.moved_identities[key] = board.stage, entry
                self._record_landing(source, destination)
        if overflow_deploy:
            self.preparation_progress += 1
        self._run_log.count("调位")
        log.info(f"{source.unit.name}已移动到{destination.zone}第 {destination.index + 1} 格，"
                 f"原位{source.zone}{source.index + 1}，{source.point} → {destination.point}")
        return updated

    def _open_box(self, frame, box):
        frame, box = self._settled_box(frame, box)
        if box is None:
            # 先到了其它备战弹层或节点已变化，交回主流程按新画面处理。
            return frame
        self.box_wants_drill = False
        if self.lineup and self.lineup.core == "流萤":
            self.box_materials = tuple(name for _, name in frame.visible_inventory_equipment() if name)
            if ("轮滑鞋" in self.box_materials and "以太钻头" not in self.box_materials
                    and "光速螺旋桨" not in self.box_materials and self.last_board):
                fly = next((s for s in self.last_board.field if s.zone == "front" and not s.blocked and s.unit
                            and s.unit.name == "流萤"), None)
                if fly and frame.card_equipment(fly) in (1, 2, 3):
                    stage = frame.stage
                    detail = self._open_detail(frame, fly, check_portrait=True)
                    worn = detail.equipped_names() if detail.page == Page.DETAIL and detail.employee_name(local=True) == "流萤" else ()
                    frame = self._return_from_equipment(detail)
                    if frame.page != Page.BOARD or frame.stage != stage or not (box := self._box_button(frame)):
                        return frame
                    self.box_wants_drill = (len(worn) == frame.card_equipment(fly) and all(worn)
                                            and "反重力皮靴" in worn and "光速螺旋桨" not in worn)
        x = box.point[0]
        area = (x - 46, ui.BENCH_BOX[1], x + 46, ui.BENCH_BOX[3])
        slot = min(frame.bench_slots(), key=lambda s: abs(s.point[0] - x))
        portrait = frame.slot_mark(slot.point)
        updated = self._click_to(
            frame, lambda f: ui.point(f.find("开启", area=area))
            if cv2.absdiff(f.slot_mark(slot.point), portrait).mean() <= 16 else None,
            # 其它备战弹层可能先到。交回主流程，回棋盘后再按实际箱位决定是否开启。
            lambda f: f.page in PREP_OVERLAYS or f.page == Page.BOARD and f.stage == frame.stage
            and not f.has("开启", area=area)
            and cv2.absdiff(f.slot_mark(slot.point), portrait).mean() > 16,
            "备战席开启后未确认奖励界面或物品变化", seconds=12, attempts=1, hold=BOX_HOLD,
        )
        evidence = "原箱位已变化" if updated.page == Page.BOARD else f"出现{updated.page.value}，回场再核对箱位"
        log.info(f"{frame.stage} [武装箱回执] 备战席第{slot.index + 1}格，{evidence}")
        return updated

    def _free_reward_slot(self, frame, *, optional=False, minimum_free=1):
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
        protected = self._protected_move_points(board)
        moves = deployment(self._overflow_board(board, protected), overflow=True)
        if moves:
            source, target = moves[0]
            if protected and (len(moves) > 1 or source.point in protected or target.point in protected):
                raise CurrencyWarsUnavailable(f"{stage} 弹窗腾位无法安全完成，保留棋盘")
            if (source.point, target.point) in self._failed_moves(board):
                raise CurrencyWarsUnavailable(f"{stage} {source.unit.name}腾位调位未完成，保留棋盘")
            if not overflow:
                return self._deploy_move(frame, board, moves[0])
            try:
                return self._move(frame, board, source, target)
            except CurrencyWarsRecoverable as error:
                self._reject_move(self._deployment_layout(board), moves[0], str(error))
                return self._stable_preparation(stage, "部署")
        price = frame.experience_cost
        if not optional and (board.stage, "经验") not in self.deferred_operations and self._can_buy_exp(board, price):
            return self._buy_exp(frame, board, price)
        kept = {} if board.lineup and log.logger.isEnabledFor(DEBUG) else None
        usual = disposable_bench(board, kept=kept)
        if board.lineup and board.stage == board.final_node and board.front_count > 0:
            # 终局已满编时，不能上阵的无装候补可以释放格子给强制安放。
            if board.used == board.capacity:
                keep = best_sustain(board)
                leftovers = tuple(slot for slot in board.slots if slot.zone == "bench" and not slot.blocked
                                  and slot != keep and slot.unit and slot.unit.stars == 1 and slot.unit.equipment == 0
                                  and slot.unit.name not in SPECIAL | {board.core, "大丽花", "昔涟", "砂金·戏浪"})
                usual = (*usual, *(slot for slot in leftovers if slot not in usual))
        reserves = overflow_reserves(board) if overflow else ()
        candidates = (*usual, *(slot for slot in reserves if slot not in usual))
        candidates = tuple(slot for slot in candidates if slot.point not in protected)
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

        raise CurrencyWarsBenchBlocked("备战席已满且没有可安全出售的过渡角色，保留晶矿奖励")

    def _sell_for_space(self, frame, slot, *, identified=False, retire_carry=False):
        stage, page = frame.stage, frame.page
        key = stage, slot.point
        previous = self.reserve_sales.get(key)
        if retire_carry:
            frame, sold = self._sell_reserve(frame, slot, identified=True, retire_carry=True)
        else:
            frame, sold = self._sell_reserve(frame, slot, identified=identified)
        if not sold and self.reserve_sales.get(key) is previous and frame.page == page and frame.stage == stage:
            self.default_sale_skips.add(key)
        return frame

    def _reward_points(self, frame):
        found = frame.reward_orbs(include_large=True)
        if not found and frame.stage == "1-1" and (self.default_strategy or self.lineup and self.lineup.core == "流萤"):
            return frame.opening_orbs(verify_glow=True)
        return found

    def _visible_reward_pickups(self, frame):
        stage = frame.stage
        return ((stage, "武装箱") not in self.deferred_operations and self._box_button(frame)
                or (stage, "晶矿") not in self.deferred_operations and self._reward_points(frame))

    @measured("领取奖励")
    def _gather(self, frame):
        opening = self.default_strategy and frame.stage == "1-1" and frame.capacity and frame.capacity[0] == 0
        stage = frame.stage
        reward_orbs = self._reward_points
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
            if not blocked_orbs or any(not slot.occupied and not slot.blocked for slot in f.bench_slots()):
                return found
            return tuple(point for point in found if not near_blocked(point))

        for _ in range(18):
            orbs = reward_orbs(frame)
            if not orbs:
                return frame
            if not collectable(frame):
                log.debug(f"{stage}备战席已满，被挡下的晶矿等腾出格子后再收")
                frame, finished = self._free_slot_for_orbs(frame, stage)
                if finished or frame.page != Page.BOARD:
                    return frame
                continue
            gold = frame.gold
            items = len(frame.inventory_items())
            bench = sum(slot.occupied for slot in frame.bench_slots())
            boxes = self._box_count(frame)
            swept = None
            upper_orbs = frame.top_gold_orbs() if any(y < 202 for _, y in orbs) else ()
            if upper_orbs:
                log.info(f"{stage} 发现顶部金色晶矿 {upper_orbs}，按最新球心收取")

            def sweep(f):
                nonlocal swept
                if found := collectable(f):
                    # 球体会漂移，每次横扫都使用最新的坐标。
                    swept = x, y = found[0]
                    start_x = x if swept in f.large_gold_orbs else max(1275, x - 86)
                    return (start_x, y), (min(1638, x + 88), y)
                return None

            def blocked(f):
                return f.has("备战席已满", area=(440, 275, 1480, 327), contains=True)

            evidence = "变化待核对"

            def collected(f):
                nonlocal evidence
                evidence = self._reward_change(f, stage, blocked, PREP_OVERLAYS, reward_orbs,
                                               len(orbs), gold, items, bench, boxes)
                return bool(evidence)

            log.info(f"{stage} [奖励核对] 晶矿{len(orbs)}，武装箱{boxes}，备战席占用{bench}，"
                     f"金币{gold}，可见物品{items}")
            frame = self._drag_to(frame, sweep, collected, "拖动后未确认收集节点奖励",
                                  seconds=4, attempts=1, track_control=False)
            log.info(f"{stage} [晶矿回执] 目标{swept}，页面={frame.page.value}，{evidence}")
            if blocked(frame) and frame.page not in PREP_OVERLAYS:
                if swept is not None and not near_blocked(swept):
                    blocked_orbs.append(swept)
                frame = self._expect(lambda f: f.page in PREP_OVERLAYS or
                                     f.page == Page.BOARD and f.stage == stage and not blocked(f),
                                     7, "备战席满提示后未识别备战界面")
                if frame.page != Page.BOARD:
                    return frame
                frame, finished = self._free_slot_for_orbs(frame, stage)
                if finished:
                    return frame
            elif swept is not None:
                from_upper = any(abs(x - swept[0]) < 40 and abs(y - swept[1]) < 40 for x, y in upper_orbs)
                if from_upper and frame.page == Page.BOARD and not any(
                        abs(x - swept[0]) < 40 and abs(y - swept[1]) < 40 for x, y in frame.top_gold_orbs()):
                    log.info(f"{stage} 顶部金色晶矿已收取，原位置 {swept} 的金球已消失")
                elif from_upper and frame.page in (Page.CHOICE, Page.REWARD_RECEIPT):
                    log.info(f"{stage} 扫过顶部金色晶矿后出现{frame.page.value}")
                if frame.page == Page.BOARD and frame.stage == stage and len(reward_orbs(frame)) < len(orbs):
                    log.info(f"{stage} 奖励球拾取，已识别球数 {len(orbs)} → {len(reward_orbs(frame))}")
                blocked_orbs[:] = [(x, y) for x, y in blocked_orbs if abs(swept[0] - x) > 40 or abs(swept[1] - y) > 40]
            if frame.page != Page.BOARD:
                return frame
        raise CurrencyWarsReadTimeout("棋盘奖励收集达到操作上限")

    def _refresh_shop(self, before, price, refreshes, stage):
        firefly_shop = self.lineup and self.lineup.core == "流萤"
        if firefly_shop and before.active_reward_node:
            return before, False
        minimum_gold = before.gold - price
        previous = None
        pressed = False
        confirmed = False
        labels = ("免费刷新",) if self.default_strategy else ui.SHOP_REFRESH_LABELS

        def current_shop(f):
            return f.page == Page.SHOP and f.stage in (None, stage)

        def refresh_button(f):
            if firefly_shop and f.active_reward_node:
                return None
            if f.gold == before.gold and f.shop_refresh_price == price and not f.shop_catalog_changed(before):
                if label := f.find(*labels, area=ui.SHOP_REFRESH):
                    return label.point
            return None

        def mark_refresh():
            nonlocal pressed
            pressed = True

        def refreshed(f):
            nonlocal previous
            if f.page in PREP_OVERLAYS - {Page.SHOP}:
                return True
            # 稳定的新商品确认刷新，余额下限限制扣费，返还和额外收益随局内效果变化。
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
            )
            confirmed = frame.page == Page.SHOP
        finally:
            if pressed and not confirmed:
                self.deferred_operations.add((stage, "商店"))
            if pressed:
                self.stage_refreshes[stage] = refreshes + 1
        if confirmed:
            self._run_log.count("免费刷新" if price == 0 else "付费刷新")
            log.info(f"商店已刷新，报价 {price} 金，金币 {before.gold} → {frame.gold}")
        return frame, pressed

    def _remember_open_shop(self, frame):
        """自动展开的商店等商品稳定后记下，备战时按当前阵容复算是否还要打开。"""
        if self.default_strategy or not frame.stage:
            return frame
        stage = frame.stage
        frame = self._settle_shop(frame)
        if frame.page == Page.SHOP and frame.stage == stage:
            previous = self.shop_catalog
            refreshes = self.stage_refreshes.get(stage, 0)
            self._remember_catalog(frame, stage, self._shop_offers(frame, stage, refreshes), refreshes)
            if self.lineup and self.lineup.core == "流萤" and self.shop_catalog and self.shop_catalog != previous:
                visible = "、".join(f"{c.column + 1}栏{c.name}({c.cost}金)" for c in self.shop_catalog.offers)
                log.info(f"{stage} 自动展开货架：{visible or '空'}")
        return frame

    def _shop(self, frame, board, refreshes, *, experience_price=None, natural_only=False, survival_only=False):
        self.shop_catalog = None
        natural_only = natural_only or (board.core == "流萤" and frame.active_reward_node)
        initial_refreshes = self.survival_refresh_start.setdefault(board.stage, refreshes) if survival_only else refreshes
        frame = self._open_shop(frame)
        while frame.page == Page.SHOP:
            frame = self._settle_shop(frame)
            if frame.page != Page.SHOP or frame.stage not in (None, board.stage):
                break
            if board.core == "流萤" and frame.active_reward_node:
                natural_only = True
            shop_board = replace(board, gold=frame.gold)
            offers = self._shop_offers(frame, board.stage, refreshes)
            if survival_only:
                offers = tuple(o for o in offers if o.name in board.sustain)
            if self.default_strategy:
                offer = default_front_offer(shop_board, offers)
            else:
                audit_shop = board.core == "流萤"
                skipped = {} if board.lineup and (audit_shop or log.logger.isEnabledFor(DEBUG)) else None
                offer = shop_purchase(shop_board, offers, experience_price=experience_price, skipped=skipped)
                if skipped is not None:
                    selected = f"本轮选中{offer.name}（第 {offer.column + 1} 栏）" if offer else "本轮没有购买计划"
                    details = [f"第 {card.column + 1} 栏 {card.name}（{card.stars} 星，{card.cost} 金）{skipped[card]}"
                               for card in offers if card in skipped]
                    if not offers:
                        details.append("未识别到商品")
                    mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
                    report = log.info if audit_shop else log.debug
                    report(f"货币战争 {mode_name} {board.stage} 商店，" + "；".join([selected, *details]))
            if offer:
                before = frame
                minimum_gold = before.gold - offer.cost
                merge_pair = merge_purchase(shop_board, offer)
                pressed = False
                # 终战偶有合星点击未生效。只有余额买不起第二张、原来两张卡都还在时才允许重按一次。
                pair = [s for s in _owned(shop_board, offer.name) if s.unit.stars == offer.stars] if merge_pair else []
                retry_merge = board.stage == board.final_node and len(pair) == 2 and before.gold < 2 * offer.cost
                # 普通购买必须有可核对的空格。整个等待期间货架、金币、空格均未变才可补点。
                retry_purchase = before.stage == board.stage and (retry_merge or (
                    board.core == "流萤" and not merge_pair and offer.cost > 0 and board.has_bench_space
                    and all(not before.slot_occupied(s.point) for s in board.empty_bench)))

                def same_offer(f):
                    cards = self._shop_offers(f, board.stage, refreshes, receipt=receipt if pressed else None)
                    return next((card for card in cards if (card.name, card.cost, card.column)
                                 == (offer.name, offer.cost, offer.column) and card.stars == offer.stars), None)

                def locate(f):
                    if pressed and not retry_purchase:
                        return None
                    return self._shop_purchase_target(f, before, offer, same_offer)

                def mark_purchase():
                    nonlocal pressed
                    if pressed:
                        log.info(f"{board.stage} 金币、商品和卡位持续未变，重新购买{offer.name}一次")
                    pressed = True
                    if self.default_strategy:
                        self.deferred_operations.add((board.stage, DEFAULT_OPENING_RECRUITMENT))

                def buy(f, point, *, mark_sent):
                    return self._tap(f, point, mark_sent=mark_sent, before_click=mark_purchase)

                arrival = None

                def sold(f):
                    nonlocal arrival, retry_purchase
                    if pressed and retry_purchase:
                        # 扣过款、换过商品或合星卡位有任何变化，即使后续又读到原值也不再重发。
                        retry_purchase = (f.page == Page.SHOP and f.stage == board.stage and f.gold == before.gold
                                       and same_offer(f) is not None and not f.shop_catalog_changed(before)
                                       and all(f.slot_occupied(s.point) and f.slot_portrait_score(
                                           s.point, before.slot_mark(s.point)) >= IDENTITY_PORTRAIT_SCORE for s in pair)
                                       and not any(f.slot_occupied(s.point) for s in board.empty_bench))
                    if not pressed or f.page != Page.SHOP:
                        return False
                    if f.shop_changed(before, offer.column) and same_offer(f) is None:
                        return f.gold == minimum_gold or f.shop_slot_empty(offer.column)
                    # 实机曾在购入灵砂后原栏仍有同名商品。精确扣款且唯一空格变有卡时核对实物。
                    if (merge_pair or f.gold != minimum_gold or f.stage != board.stage
                            or same_offer(f) is None):
                        return False
                    fresh = [s for s in board.empty_bench if not before.slot_occupied(s.point)
                             and f.slot_occupied(s.point)]
                    if len(fresh) == 1:
                        arrival = fresh[0]
                        return True
                    return False

                with ShopReceipt(self._run_log, board.stage, refreshes, offer.column) as receipt:
                    frame = self._action(
                        frame, locate, buy,
                        lambda f: f.page in PREP_OVERLAYS - {Page.SHOP} or sold(f),
                        f"购买{offer.name}后未确认扣费和商店卡位变化", seconds=8,
                        attempts=2 if retry_purchase else 1, retry_after=4,
                    )
                    if frame.page != Page.SHOP:
                        if pressed:
                            self.deferred_operations.add((board.stage, "商店"))
                        return frame, refreshes, False
                    balance = frame.gold
                    frame = self._close_shop(frame)
                    if arrival is not None:
                        if (frame.page != Page.BOARD or frame.stage != board.stage or frame.gold != minimum_gold
                                or not frame.slot_occupied(arrival.point) or self._card_stars(frame, arrival) != offer.stars):
                            raise CurrencyWarsUnavailable(f"购买{offer.name}后原栏仍有同名卡，扣款或新卡星级未确认，停止购买")
                        detail = self._open_detail(frame, arrival, check_portrait=True)
                        if detail.page != Page.DETAIL or detail.employee_name(local=True) != offer.name:
                            raise CurrencyWarsUnavailable(f"已扣费，但备战席第 {arrival.index + 1} 格未确认是{offer.name}，停止购买")
                        frame = self._close_detail(detail)
                        log.info(f"{board.stage} 原栏仍有同名卡，已核对扣费和备战席新增的{offer.name}")
                    frame, balance = self._shop_purchase_balance(frame, balance, minimum_gold, offer, board.stage)
                    confirmed = balance is not None and balance >= minimum_gold
                    receipt.confirmed = confirmed
                if confirmed:
                    stars = f"{offer.stars} 星" if offer.stars > 1 else ""
                    self._run_log.count(f"购买{offer.name}")
                    log.info(f"已购买{stars}{offer.name}，金币 {before.gold} → {balance}，第{offer.column + 1}栏")
                    self._record_purchase(shop_board, offer)
                    # 买走的一栏变空，其余商品不变。下次是否还要打开商店由剩余商品复算。
                    if arrival is None:
                        self._remember_catalog(before, board.stage, offers, refreshes, sold=offer)
                    if natural_only:
                        log.info(f"{board.stage} 奖励节点自然货架买入{offer.name}，未刷新")
                    if not merge_pair and not self.default_strategy:
                        self.purchased_card = PurchasedCard(board.stage, offer.name,
                                                            frozenset(slot.index for slot in board.empty_bench))
                if confirmed and merge_pair and frame.page == Page.BOARD:
                    frame = self._verify_merge(board, offer.name)
                return frame, refreshes, confirmed
            if natural_only:
                self._remember_catalog(frame, board.stage, offers, refreshes)
                break
            price = frame.shop_refresh_price
            if self.default_strategy:
                if refreshes or price != 0 or not frame.has("免费刷新", area=ui.SHOP_REFRESH):
                    break
            else:
                if survival_only:
                    refresh = (price is not None and price >= 0 and refreshes - initial_refreshes < 8
                               and board.has_bench_space and (frame.gold or 0) >= price + 1)
                else:
                    refresh = price is not None and should_refresh(shop_board, price, refreshes,
                                                                           experience_price=experience_price)
                if not refresh:
                    self._remember_catalog(frame, board.stage, offers, refreshes)
                    break
            frame, pressed = self._refresh_shop(frame, price, refreshes, board.stage)
            refreshes += int(pressed)
            if board.core == "流萤":
                if pressed and frame.page == Page.SHOP:
                    frame = self._settle_shop(frame)
                    if frame.page == Page.SHOP:
                        self._remember_catalog(frame, board.stage, self._shop_offers(frame, board.stage, refreshes),
                                               refreshes)
                        frame = self._close_shop(frame)
                        if frame.page == Page.BOARD and frame.stage == board.stage:
                            self.equipment_economy_stage = board.stage
                return frame, refreshes, bool(pressed)
        if frame.page == Page.SHOP:
            frame = self._close_shop(frame)
        return frame, refreshes, False

    def _can_buy_exp(self, board, price):
        paid_price = self.experience_paid_prices.get((board.stage, price))
        if paid_price is not None and board.gold is not None:
            remaining = experience_purchases(board.exp) if board.exp is not None else 1
            board = replace(board, gold=board.gold - remaining * (paid_price - price))
        return should_buy_exp(board, price) or (
            board.stage not in self.experience_probes and should_probe_exp(board, price)
        )

    def _buy_exp(self, frame, board, price, *, defer_at_node=False):
        if firefly_holds_level(board):
            raise CurrencyWarsActionUnready(f"{board.stage} 首位面保留金币，1-7 前不购买五升六经验")
        overlays = PREP_OVERLAYS - {frame.page}
        population = board.used, board.capacity
        probe = board.exp is None
        purchases = 1 if probe else experience_purchases(board.exp)
        budget_price = self.experience_paid_prices.get((board.stage, price), price)
        if not purchases or price is None or board.gold is None or board.gold < purchases * budget_price:
            raise CurrencyWarsActionUnready("未确认本批经验的预算")
        if board.core == "流萤" and not defer_at_node:
            purchases = 1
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
            if defer_at_node:
                self.deferred_operations.add((board.stage, "经验"))

        def send(f, *, mark_sent):
            nonlocal notice_cleared
            notice_cleared = not f.experience_gain
            for _ in range(purchases):
                if self._press_key("f", mark_sent=mark_sent, before_input=mark_purchase) is False:
                    return False
            return True

        def exact_extra_charge(f):
            if (not same_board(f) or board.core != "流萤" or board.level != 8 or not board.exp or sent != 1
                    or not price or f.gold != board.gold - price - 1 or not f.experience
                    or f.experience_cost != price):
                return False
            amount, limit = board.exp
            earned = amount + EXPERIENCE_PER_PURCHASE
            if earned < limit:
                return f.level == 8 and f.capacity == population and f.experience == (earned, limit)
            return f.level == 9 and f.experience[0] == earned - limit and f.experience[1] != limit

        def in_budget(f):
            return (same_board(f) and f.capacity is not None and f.gold is not None
                    and (f.gold >= board.gold - sent * price or exact_extra_charge(f)))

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
            if self.frame is None or not sent:
                raise
            if probe:
                if not in_budget(self.frame):
                    raise
                self._check_budget()
                log.warning("本节点已尝试一次重读经验，保留当前棋盘继续")
                return self.frame
            if (board.core != "流萤" or board.level != 8 or purchases != 1 or sent != 1 or not price
                    or board.stage in self.experience_top_ups or not should_buy_exp(board, price)):
                raise

            def button_if_unchanged(f):
                if f.level == board.level and not f.experience_gain and locate(f) == ():
                    return ui.point(f.find("购买经验", area=ui.BOARD_XP))

            if not button_if_unchanged(self.frame) or self._wait(
                    lambda f: not button_if_unchanged(f), EXPERIENCE_LATE_SECONDS) is not None:
                raise
            self.experience_top_ups.add(board.stage)
            log.info(f"{board.stage} 八升九按键后账面未变，核对按钮补点一次")
            updated = self._click_to(
                self.frame, button_if_unchanged,
                lambda f: receipt(f) and (f.page in overlays or f.gold == board.gold - price or exact_extra_charge(f)),
                "补点购买经验后未核实扣费与经验", attempts=1, seconds=8)
        top_up = bool(sent and credited and not batch_confirmed and board.stage not in self.experience_top_ups
                      and self._lost_experience_presses(board, updated, price, sent))
        if top_up:
            # 账面恰好少到账整数次且没有扣费：漏掉的按键没有生效。再等一会儿确认不是迟到的回执。
            def changed(f):
                return f.page != updated.page or (f.gold, f.experience, f.capacity) != (
                    updated.gold, updated.experience, updated.capacity)

            later = self._wait(changed, EXPERIENCE_LATE_SECONDS)
            if later is None:
                self.experience_top_ups.add(board.stage)
                updated = self.frame or updated
            else:
                top_up = False
                updated = later
        if sent and not batch_confirmed and not top_up:
            # 部分经验是实际进展，剩余按键的回执仍可能迟到。
            self.deferred_operations.add((board.stage, "经验"))
        if credited:
            if exact_extra_charge(updated):
                self.experience_paid_prices[board.stage, price] = price + 1
            self.preparation_progress += 1
            if batch_confirmed:
                self._run_log.count("经验到账", sent)
                if updated.gold is not None and updated.gold < board.gold:
                    self._run_log.count("经验扣金", board.gold - updated.gold)
                status = "经验批次已到账"
            elif top_up:
                status = "部分按键未生效且没有扣费，本节点按现场经验补买一次"
            else:
                status = "已确认部分经验到账，本节点暂缓再次购买"
            log.info(f"{board.stage} [经验回执] 计划{purchases}次，{status}，按 F {sent} 次，金币 {board.gold} → {updated.gold}，"
                     f"经验 {board.exp} → {updated.experience}")
        if (credited and board.core == "流萤" and updated.page == Page.BOARD
                and updated.stage == board.stage and updated.capacity == (board.used, board.capacity)):
            self.equipment_economy_stage = board.stage
        return updated

    def _equip(self, frame, board):
        if self.equipment_deferred_stage == board.stage:
            return frame
        return self._equip_board(frame, board)

    def _equip_board(self, frame, board):
        if cfg.currencywars_fast_mode and board.core != "流萤":
            if board.lineup and not self.mode_confirmed:
                # 直接接管高难对局时，配置的模式可能与当前对局不同。
                boss = any(board.stage in stages for stages in BOSS_STAGES.values())
            else:
                boss = board.stage in BOSS_STAGES[self.mode]
            if not boss:
                return frame
        if board.lineup:
            if board.core == "流萤":
                frame = self._equip_firefly_core(frame, board)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
                if any(s.unit and s.unit.name == "雪衣" for s in board.field):
                    frame, board = self._check_firefly_materials(frame, board)
                    if frame.page != Page.BOARD or frame.stage != board.stage:
                        return frame
                    frame = self._handoff_xueyi_gear(frame, board)
                    if frame.page != Page.BOARD or frame.stage != board.stage:
                        return frame
                frame, board = self._prepare_priority_gear(frame, board)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
                frame, board = self._check_firefly_materials(frame, board)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
                frame = self._equip_firefly_allies(frame, board)
                if frame.page == Page.BOARD and frame.stage == board.stage and frame.smelting_furnace:
                    return self._reforge_surplus(frame, board)
                return frame
            return self._equip_team(frame, board)
        if not self.default_strategy:
            return frame
        # 默认策略按费用和星级逐个尝试游戏推荐的配装，每格每节点一次。
        deployed = sorted((s for s in board.slots if s.unit and s.zone != "bench"),
                          key=default_priority, reverse=True)
        for slot in deployed:
            if not frame.inventory_items():
                return frame
            key = board.stage, slot.point
            if key in self.default_equipment_attempted or (slot.unit.equipment or 0) >= 3:
                continue
            self.default_equipment_attempted.add(key)
            frame, _ = self._equip_once(frame, slot)
            if frame.page != Page.BOARD or frame.stage != board.stage or self.equipment_deferred_stage == board.stage:
                return frame
        return frame

    def _equipment_waiting(self, frame, board, slot):
        """那刻夏策略先给核心和后台主力配装，其余上阵角色留到最终节点或小队生命值偏低时再配。"""
        if board.needs_survival_gear and slot.unit.name != board.core:
            return None
        if self.equipment_focus is None or slot.unit.name in self.equipment_focus:
            return None
        threshold = EQUIPMENT_SPREAD_HP
        if board.stage == board.final_node or board.hp is not None and board.hp < threshold:
            # 不再等核心穿满：她的推荐页可能整局配不上第三件，物品栏里的装备会一直闲置。
            return None
        core = next((s for s in board.field if s.unit and s.unit.name == board.core), None)
        if core is None or frame.card_equipment(core) != 3:
            return f"{board.core}未配满"
        return f"留到最终节点或生命值低于 {threshold} 再配"

    def _use_firefly_consumable(self, frame, board):
        for kind, origin in frame.consumable_positions.items():
            key = (board.stage, kind)
            if key in self.consumable_attempted:
                continue
            target = firefly_tool_target(board, kind)
            if target is None:
                continue
            if kind not in PROJECTORS:
                self.consumable_attempted.add(key)
            return self._apply_firefly_consumable(frame, board, kind, origin, target)
        return None

    def _apply_firefly_consumable(self, frame, board, kind, origin, target):
        unit = target.unit
        face = frame.slot_mark(target.point)
        before = firefly_copy_count(board, unit.name)
        token = kind == "好运令牌"
        worn = ()
        if token and unit.equipment:
            detail = self._open_detail(frame, target, check_portrait=True)
            if detail.page != Page.DETAIL:
                return self._close_detail(detail) if detail.page == Page.PARTNER_DETAIL else detail
            identity = detail.employee_name(local=True)
            worn = detail.equipped_names()
            frame = self._close_detail(detail)
            if frame.page != Page.BOARD or frame.stage != board.stage or identity != unit.name:
                return frame
            log.info(f"{board.stage} 好运令牌核对{unit.name}已穿戴：" + "、".join(name or "未识别" for name in worn))
        sent = False
        x, y = origin
        badge = (x + 7, y + 11, x + 34, y + 36)
        occupied = tuple(s.occupied for s in frame.bench_slots())
        replan = (board.stage, kind) in self._projector_replans
        charges = None
        unreadable = 0

        def charges_match(f, point):
            # 只利用拖动前已有的稳定性复核帧，不为重规划另开截图循环。
            nonlocal charges, unreadable
            current = f._projector_charges(point)
            if not current:
                unreadable += 1
                if unreadable >= 3:
                    raise CurrencyWarsActionUnready(f"重新规划时未能确认{kind}次数")
                return False
            if charges is None:
                charges = current
            return current == charges

        def locate(f):
            point = f.consumable_positions.get(kind)
            if (point and max(abs(a - b) for a, b in zip(point, origin)) <= 5
                    and f.capacity == (board.used, board.capacity) and f.stage == board.stage
                    and (not replan or sent or charges_match(f, point))
                    and f.slot_occupied(target.point) and f.slot_portrait_matches(target.point, face)
                    and self._card_stars(f, target) == unit.stars
                    and (not token or f.card_equipment(target) == unit.equipment)):
                return point, target.point

        def drag(f, start, end, *, mark_sent):
            def dispatched():
                nonlocal sent
                sent = True
                self.consumable_attempted.add((board.stage, kind))
            return self._drag(f, start, end, mark_sent=mark_sent, before_drag=dispatched)

        def changed(f):
            if not sent:
                return False
            if f.page == Page.CHOICE:
                return True
            if token or f.page != Page.BOARD or f.stage != board.stage:
                return False
            return (kind not in f.consumable_positions or self._card_stars(f, target) != unit.stars
                    or tuple(s.occupied for s in f.bench_slots()) != occupied
                    or not np.array_equal(frame.crop(badge), f.crop(badge)))

        try:
            fresh = self._action(frame, locate, drag, changed, f"{kind}给{unit.name}后没有识别到回执",
                                 seconds=6, attempts=1, track_control=False)
        except CurrencyWarsRecoverable as error:
            if kind not in PROJECTORS:
                raise
            if sent:
                self._star_history.pop(self._card_name(unit.name), None)
                if isinstance(error, CurrencyWarsActionUnready):
                    error = CurrencyWarsReceiptTimeout(f"{kind}拖动后回执中断：{error}")
            return self._recover_projector(board.stage, kind, error, self.consumable_attempted)
        if token:
            if fresh.page == Page.CHOICE and fresh.choice in ITEM_CHOICES:
                log.info(f"{board.stage} 已对{unit.name}使用好运令牌，进入「{fresh.choice}」")
                fresh = self._choose(fresh, token_loadout=(board, target, worn))
                if fresh.page == Page.BOARD and fresh.stage == board.stage:
                    log.info(f"{board.stage} {unit.name}的好运令牌选装已返回棋盘")
                    if (fresh.consumable_positions.get(kind) != origin or
                            fresh.slot_portrait_matches(target.point, face) and fresh.card_equipment(target) != unit.equipment
                            or not np.array_equal(frame.crop(badge), fresh.crop(badge))):
                        self.consumable_attempted.discard((board.stage, kind))
            return fresh
        if fresh.page == Page.BOARD and fresh.stage == board.stage:
            fresh = self._settle_board(fresh)
            if fresh.page == Page.BOARD and fresh.stage == board.stage:
                # 道具变化不能代替复制到账。按完整棋盘核实副本或合星。
                self._star_history.pop(self._card_name(unit.name), None)
                fresh, updated = self._read_board(fresh)
                after = firefly_copy_count(updated, unit.name) if updated and updated.stage == board.stage else None
                if before is not None and after == before + 1:
                    self.consumable_attempted.discard((board.stage, kind))
                    log.info(f"{board.stage} {kind}已用于{unit.name}，一星等价张数 {before} → {after}")
                else:
                    log.info(f"{board.stage} {kind}给{unit.name}后读到一星等价张数 {before} → {after}，本节点不再重复拖动")
        return fresh

    def _keep_core_wrench(self, frame, board, tool):
        if board.core != "流萤":
            return False
        core = next((s for s in board.field if s.unit and s.unit.name == board.core), None)
        if core is None:
            return False
        bag = frame.visible_inventory_equipment()
        needed = core.unit.equipment == 3 and bool(available_firefly_goals(bag))
        if board.stage != board.final_node:
            needed = needed or self.firefly_temporary_gear or (core.unit.equipment in (0, 1, 2)
                     and any(n not in FIREFLY_GOAL_GEAR and self._spare_finished_item(frame, p, n) for p, n in bag))
        return needed and (frame.wrench_charges(tool) or 1) <= 1

    def _disassemble_for_upgrade(self, frame, board):
        tool_origin = frame.disassembly_tool() if board.has_bench_space else None
        if tool_origin is None:
            return None
        for source in board.field:
            unit = source.unit
            if unit is None or not unit.removable_equipment or (board.stage, unit.name) in self.disassembly_attempted:
                continue
            if unit.name != board.core and self._keep_core_wrench(frame, board, tool_origin):
                continue
            # 正式服同名换卡可继承主角光环，装备仍需先卸回物品栏。
            target = stronger_bench_copy(board, source, preserve_gear=False)
            if target is None or target.unit.equipment >= unit.equipment:
                continue
            return self._remove_worn_equipment(frame, board, source, target, tool_origin)
        return None

    def _reclaim_bench_gear(self, frame, board):
        saleable = set(retired_firefly_carries(board))
        holders = tuple(s for s in retired_gear_holders(board) if s not in saleable)
        tool = frame.disassembly_tool()
        if tool and (frame.wrench_charges(tool) or 0) == float("inf") and board.lineup:
            field = {s.unit.name for s in board.field if s.unit}
            if field & board.sustain:
                holders += tuple(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                                 and s.unit.name in board.sustain and s.unit.name not in board.lineup.preferences
                                 and s.unit.stars == 1 and not s.unit.has_halo and s.unit.removable_equipment
                                 and s not in holders)
        source = next((s for s in holders if (board.stage, s.unit.name) not in self.disassembly_attempted), None)
        if not tool:
            return frame
        if source is None:
            return frame
        if self._keep_core_wrench(frame, board, tool):
            return frame
        receivers = [s for s in board.field if s.unit and s.unit.stars and not s.blocked and s.unit.name not in SPECIAL
                     and s.unit.equipment is not None and s.unit.equipment < 3]
        if board.stage != board.final_node and (frame.wrench_charges(tool) or 0) < 2:
            receivers = [s for s in receivers if s.unit.name == board.core]
        if not receivers:
            return frame
        target = max(receivers, key=lambda s: (s.unit.name == board.core, slot_priority(board, s.unit, s.zone)))
        return self._remove_worn_equipment(frame, board, source, target, tool)

    def _remove_worn_equipment(self, frame, board, source, target, tool_origin, *, refit=False, storm=False, snow_refit=False):
        unit = source.unit
        if unit is None or not unit.removable_equipment:
            return frame
        retained = unit.equipment - unit.removable_equipment
        reserve = source.zone == "bench"
        x, y = tool_origin
        tool_area = (x - 24, y - 24, x + 28, y + 36)
        source_face = frame.slot_mark(source.point)
        target_face = frame.slot_mark(target.point)
        sent_frame = None
        if refit:
            initial_bag = frame.visible_inventory_equipment()
            expected = Counter(n for _, n in initial_bag if n)
            marks = self._gear_icon_marks(frame, source, unit.equipment)
            worn = self._cached_firefly_gear(frame, source, unit.equipment, marks)
            expected.update(n for n in worn or () if n)

        def loadout_unchanged(f, before, equipped):
            target_equipment = f.card_equipment(target)
            return (equipped > 0 and equipped == before.card_equipment(source)
                    and target_equipment is not None and target_equipment == before.card_equipment(target)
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
                    and f.slot_occupied(source.point) and f.slot_occupied(target.point)
                    and source.point not in f.locked_bench_slots | f.black_hole_slots
                    and target.point not in f.locked_bench_slots | f.black_hole_slots
                    and (equipped == unit.equipment and f.card_equipment(target) == target.unit.equipment if storm or snow_refit else
                         equipped == 3 if refit else
                         equipped == unit.equipment and f.card_equipment(target) == target.unit.equipment
                         if reserve else equipped > target.unit.equipment)
                    and self._card_stars(f, source) == unit.stars
                    and self._card_stars(f, target) == target.unit.stars
                    and f.slot_portrait_matches(source.point, source_face)
                    and f.slot_portrait_matches(target.point, target_face)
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
            if f.page in PREP_OVERLAYS:
                return True
            if (sent_frame is None or f.page != Page.BOARD or f.stage != board.stage
                    or not f.slot_portrait_matches(source.point, source_face) or f.card_equipment(source) != retained):
                return False
            if refit:
                # 扳手先清空卡面，随后三件装备分批入包。下一次合成必须从到齐的背包起算。
                bag = f.visible_inventory_equipment()
                return (len(bag) == len(initial_bag) + unit.removable_equipment
                        and expected <= Counter(n for _, n in bag if n))
            return (len(f.inventory_items()) > len(sent_frame.inventory_items())
                    or self._equipment_inventory_changed(sent_frame, f))

        try:
            # 卡面动画会改变中心像素，连续两帧核对工具位置、星级和肖像后即可拖动。
            updated = self._action(frame, positions, disassemble, transferred,
                                   f"未确认取下{unit.name}的装备", seconds=8, attempts=1 if reserve or refit or storm or snow_refit else 2,
                                   retry_after=4, track_control=False)
        except CurrencyWarsRecoverable:
            if sent_frame is None:
                raise
            self._check_budget()
            current = self.frame
            if (current is None or current.page != Page.BOARD or current.stage != board.stage
                    or current.capacity != (board.used, board.capacity)
                    or not current.slot_portrait_matches(source.point, source_face)
                    or not current.slot_portrait_matches(target.point, target_face)
                    or not loadout_unchanged(current, sent_frame, current.card_equipment(source) or 0)
                    or not tool_unchanged(current)):
                raise
            log.warning(f"{unit.name}拆装未生效，保留原装备和阵容")
            return current
        if updated.page == Page.BOARD:
            if snow_refit:
                log.info(f"{board.stage} 已从{unit.name}回收装备，优先给雪衣补双火力风暴潮和高周波电锯")
            elif storm:
                log.info(f"{board.stage} 已从{unit.name}回收装备，优先把火力风暴潮交给雪衣")
            elif refit:
                log.info(f"{board.stage} 已用扳手拆回流萤的三件装备，优先重新穿戴目标成装")
            elif reserve:
                log.info(f"已从备战席{unit.name}回收 {unit.removable_equipment} 件装备，按上阵阵容重新配装")
            else:
                log.info(f"{unit.name}低星版本的装备已返回物品栏，重新规划上阵")
        if updated.page == Page.BOARD and self.checking_firefly_assets:
            if refit:
                self.firefly_temporary_gear = False
                self.disassembly_attempted.discard((board.stage, unit.name))
            raise FireflyAssetChanged(updated)
        return updated

    @staticmethod
    def _gear_icon_marks(frame, slot, count):
        x, y = slot.point
        center = x + (x - 960) * 0.04
        marks = []
        for i in range(count):
            cx = round(center + (i - (count - 1) / 2) * 41.5)
            # 避开外框、叠层数字和两件装备间的棋盘动画，只比图标内容。
            tile = frame.crop((cx - 15, y + 67, cx + 15, y + 93))
            marks.append(cv2.resize(tile, (16, 12)).astype(np.int16))
        return marks

    @staticmethod
    def _same_gear_marks(current, previous, flame=False):
        if len(current) != len(previous):
            return False
        for a, b in zip(current, previous):
            delta = np.abs(a - b)
            if delta.mean() <= 3:
                continue
            # 火焰覆盖装备图标上边。限定已识别红框，中央图案仍需与原装一致。
            if not flame or delta.mean() > 45:
                return False
            cropped_a = a[3:, 2:-2].astype(np.float32)
            cropped_b = b[3:, 2:-2].astype(np.float32)
            if min(cropped_a.std(axis=(0, 1)).max(), cropped_b.std(axis=(0, 1)).max()) < 10:
                return False
            score = cv2.matchTemplate(cropped_a, cropped_b, cv2.TM_CCOEFF_NORMED)[0, 0]
            if score >= .87:
                continue
            # 共舞光束横穿装备的一角。整体轮廓尚在且另一角有清晰相同的纹理才沿用读数。
            if score < .60:
                return False
            for y, x in ((0, 0), (0, 6), (3, 0), (3, 6)):
                lhs, rhs = cropped_a[y:y + 6, x:x + 6], cropped_b[y:y + 6, x:x + 6]
                if (min(lhs.std(axis=(0, 1)).max(), rhs.std(axis=(0, 1)).max()) >= 20
                        and np.abs(lhs - rhs).mean() <= 10
                        and cv2.matchTemplate(lhs, rhs, cv2.TM_CCOEFF_NORMED)[0, 0] >= .95):
                    break
            else:
                return False
        return True

    def _cached_firefly_gear(self, frame, fly, count, marks):
        cached = self.firefly_worn_check
        key = (frame.stage, fly.point, fly.unit.name, fly.unit.stars, count)
        if not cached or cached[0] != key:
            return None
        return cached[2] if self._worn_icons_match(frame, fly, marks, cached[1], cached[2]) else None

    @staticmethod
    def _dance_beam(frame, slot):
        # 共舞连线可能斜穿卡片左侧，也可能从装备正下方通往后台。避开装备图标本身。
        x, y = slot.point
        red, green, blue = frame.crop((x-140, y+55, x+85, y+160)).astype(np.int16).transpose(2, 0, 1)
        beam = (red > 125) & (blue > 185) & (red-green > 16) & (blue-green > 35)
        if np.count_nonzero(beam[:, :65].sum(axis=0) >= 3) >= 35:
            return True
        below = beam[52:, 55:]
        return slot.zone == "front" and np.count_nonzero(below.sum(axis=1) >= 2) >= 45

    def _worn_icons_match(self, frame, slot, marks, previous, names):
        if self._same_gear_marks(marks, previous, frame.blade_empowered(slot)):
            return True
        if (not names or not all(names) or len(names) != len(marks) or len(previous) != len(marks)
                or not self.last_board or not any(s.unit.name == "花火" for s in self.last_board.field if s.unit)):
            return False
        if not self._dance_beam(frame, slot):
            return False
        visible = frame.field_equipment(slot)
        if len(visible) != len(marks):
            return False
        for name, old, current, prior in zip(visible, names, marks, previous):
            if name is not None:
                if name != old:
                    return False
            elif not self._same_gear_marks((current,), (prior,), flame=True):
                return False
        return True

    def _read_firefly_gear(self, frame, fly):
        count = frame.card_equipment(fly)
        if not count:
            return frame, () if count == 0 else None
        marks = self._gear_icon_marks(frame, fly, count)
        cached = self._cached_firefly_gear(frame, fly, count, marks)
        if cached:
            return frame, cached
        self.firefly_worn_check = None
        stage = frame.stage
        worn = frame.field_equipment(fly)
        if len(worn) != count or not all(worn):
            detail = self._open_detail(frame, fly, check_portrait=False)
            worn = (detail.equipped_names() if detail.page == Page.DETAIL
                    and detail.employee_name(local=True) == fly.unit.name else None)
            frame = self._return_from_equipment(detail)
        if (frame.page == Page.BOARD and frame.stage == stage and worn and len(worn) == count
                and all(worn) and all(mark.std(axis=(0, 1)).max() >= 12 for mark in marks)):
            self.firefly_worn_check = (stage, fly.point, fly.unit.name, fly.unit.stars, count), marks, worn
        return frame, worn

    def _check_firefly_materials(self, frame, board):
        """核实前台流萤两种核心件的实际穿戴后，才解锁队友合成材料。"""
        if board.core != "流萤" or not any(s.unit and s.unit.name != board.core for s in board.field):
            return frame, board
        board = replace(board, firefly_core_gear_ready=False, firefly_full_set=False, firefly_worn_goals=())
        fly = next((s for s in board.field if s.zone == "front" and not s.blocked and s.unit
                    and s.unit.name == board.core), None)
        if fly is None or frame.card_equipment(fly) not in (1, 2, 3):
            return frame, board
        previous = self.firefly_worn_check
        frame, worn = self._read_firefly_gear(frame, fly)
        if frame.page != Page.BOARD or worn is None or (frame.stage and frame.stage != board.stage):
            return frame, board
        board = replace(board, firefly_worn_goals=tuple(n for n in worn if n in FIREFLY_CORE_GEAR))
        ready = FIREFLY_CORE_GEAR.issubset(worn)
        full = ready and worn.count("反重力皮靴") == 2
        if len(worn) == frame.card_equipment(fly) and all(worn):
            self.firefly_temporary_gear = any(n not in FIREFLY_CORE_GEAR for n in worn)
        if previous is not None and previous is self.firefly_worn_check:
            return frame, replace(board, firefly_core_gear_ready=ready, firefly_full_set=full)
        reserve_boot = (ready and not full and board.stage != board.final_node
                        and (len(worn) == 2 or self.firefly_temporary_gear and frame.disassembly_tool() is not None))
        note = "双核心齐备，为第二双反重力皮靴留鞋" if reserve_boot else (
            "双核心齐备，允许队友使用材料" if ready else "为流萤保留轮滑鞋与以太钻头")
        log.info(f"{board.stage} 流萤材料核对：{'、'.join(n or '未辨认' for n in worn)}，"
                 f"{note}")
        return frame, replace(board, firefly_core_gear_ready=ready, firefly_full_set=full)

    def _spare_skates(self, frame, board, inventory):
        if not board.firefly_core_gear_ready or board.stage == board.final_node:
            return None
        fly = next((s for s in board.field if s.zone == "front" and not s.blocked and s.unit
                    and s.unit.name == board.core), None)
        if fly and (frame.card_equipment(fly) == 2 or self.firefly_temporary_gear
                    and frame.card_equipment(fly) == 3 and frame.disassembly_tool() is not None):
            return max(0, sum(name == "轮滑鞋" for _, name in inventory) - 2)
        return None

    def _equip_team(self, frame, board, *, only=None):
        if not only and frame.inventory_equipment():
            frame, board = self._check_firefly_materials(frame, board)
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame
        started = perf_counter()
        rounds = opened_menus = confirmed = 0
        skipped = {}
        try:
            candidates = ([only] if only else
                          [slot for slot in board.field if slot.unit and slot.unit.name not in SPECIAL])
            candidates.sort(key=lambda slot: slot_priority(board, slot.unit, slot.zone), reverse=True)
            for _ in range(12):
                inventory = frame.inventory_equipment()
                if not inventory:
                    break
                # 单独的简易材料留给后续奖励配对。终局交给游戏推荐的可穿戴项。
                if (board.stage != board.final_node and len(inventory) == 1 and inventory[0][1] in EQUIPMENT_BASIC):
                    break
                rounds += 1
                spare_skates = self._spare_skates(frame, board, inventory)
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
                    for button in actions:
                        action = frame.equipment_option(button)
                        if slot.unit.name != board.core and uses_second_boot_material(action, spare_skates):
                            continue
                        options.append(EquipmentOption(slot, action, worn))
                    last = tried is None and actions and not self._equipment_ahead(original, board, candidates[index + 1:])
                    best = equipment_order(board, tuple(options))[:1] if last else ()
                    if best and best[0].slot == slot:
                        # 后面没有要看的角色，这一页正是本轮首选：就地配装，不必关页再重开。
                        log.debug(f"{board.stage}{slot.unit.name}的推荐页正是本轮首选，就地配装")
                        tried = best[0]
                        frame, applied = self._equip_on_page(frame, original, slot, preferred=tried.action)
                        confirmed += int(applied)
                        if applied and board.needs_survival_gear and tried.action.name in SURVIVAL_GEAR:
                            self.survival_holder = slot.unit.name
                            board = replace(board, needs_survival_gear=False)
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
                    if applied and board.needs_survival_gear and choice.action.name in SURVIVAL_GEAR:
                        self.survival_holder = choice.slot.unit.name
                        board = replace(board, needs_survival_gear=False)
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

    def _read_priority_gear(self, frame, slot, *, check_portrait=False):
        count = frame.card_equipment(slot)
        if not count:
            return frame, ()
        marks = self._gear_icon_marks(frame, slot, count)
        key = (slot.zone, slot.index)
        identity = (frame.stage, slot.point, slot.unit.name, slot.unit.stars, count)
        cached = self.priority_gear_reads.get(key)
        if cached and cached[0] == identity and self._worn_icons_match(frame, slot, marks, cached[1], cached[2]):
            return frame, cached[2]
        detail = (self._open_detail(frame, slot, check_portrait=True) if check_portrait
                  else self._open_detail(frame, slot))
        names = None
        if detail.page == Page.DETAIL and detail.employee_name(local=True) == slot.unit.name:
            names = detail.equipped_names()
            self.priority_gear_reads[key] = (identity, marks, names)
        return self._return_from_equipment(detail), names

    def _handoff_xueyi_gear(self, frame, board):
        snow = next((s for s in board.field if s.unit and s.unit.name == "雪衣" and not s.blocked), None)
        if snow is None or snow.unit.equipment is None:
            return frame
        tool = frame.disassembly_tool()
        if snow.unit.equipment == 3 and not tool:
            return frame
        if snow.unit.equipment:
            frame, worn = self._read_priority_gear(frame, snow)
            if (frame.page != Page.BOARD or frame.stage != board.stage or not worn
                    or len(worn) != snow.unit.equipment or not all(worn)):
                return frame
        else:
            worn = ()
        target = (XUEYI_STORM, XUEYI_STORM, XUEYI_SAW)
        missing = set((Counter(target) - Counter(worn)).elements())
        if snow.zone != "front":
            missing.discard(XUEYI_SAW)
        if not missing:
            return frame
        charges = frame.wrench_charges(tool) if tool else 0
        full = len(worn) == 3
        reserve = int(not board.firefly_full_set and any(s.unit and s.unit.name == board.core
                      and s.unit.equipment == 3 for s in board.field))
        bag = tuple(n for _, n in frame.visible_inventory_equipment())
        items = xueyi_handoff_items(board, snow, worn, bag)
        ideal = tuple(n for n in items if n in missing)
        if ideal:
            if not full:
                return self._distribute_equipment(frame, board, recipient=snow, only_items=ideal[:1])
            if charges and charges > reserve and (board.stage, "雪衣") not in self.disassembly_attempted:
                return self._remove_worn_equipment(frame, board, snow, snow, tool, snow_refit=True)
            return frame
        donors = [s for s in board.slots if not s.blocked and s.unit and s.unit.removable_equipment
                  and s.unit.name in FIREFLY_BREAK - {board.core, "雪衣"}
                  and (s.zone != "bench" or s.unit.name in XUEYI_REPLACEMENTS)
                  and (board.stage, s.unit.name) not in self.disassembly_attempted]
        options = []
        for donor in donors:
            if donor.zone != "bench" and (not charges or charges < reserve + 1 + int(full)):
                continue
            names = frame.field_equipment(donor)
            if len(names) != donor.unit.equipment or not all(names):
                frame, names = self._read_priority_gear(frame, donor, check_portrait=True)
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame
            if not names:
                continue
            matches = Counter(names) & (Counter(target) - Counter(worn))
            if snow.zone != "front":
                matches.pop(XUEYI_SAW, None)
            extras = xueyi_handoff_items(board, snow, worn, names) if donor.zone == "bench" else ()
            if matches or (extras and not full):
                options.append(((bool(matches), donor.zone == "bench", sum(matches.values()),
                                 matches[XUEYI_STORM], -donor.index), donor))
        if options:
            donor = max(options, key=lambda option: option[0])[1]
            if tool and charges and charges >= reserve + 1 + int(full):
                return self._remove_worn_equipment(frame, board, donor, snow, tool, snow_refit=True)
            field = {s.unit.name for s in board.field if s.unit}
            if donor.zone == "bench" and not donor.unit.has_halo and {"流萤", "雪衣", "大丽花", "忘归人"} <= field:
                frame, sold = self._sell_reserve(frame, donor, identified=True, retire_carry=True)
                if sold and self.checking_firefly_assets:
                    raise FireflyAssetChanged(frame)
                return frame
        if items and not full:
            return self._distribute_equipment(frame, board, recipient=snow, only_items=items[:1])
        return frame

    def _prepare_priority_gear(self, frame, board):
        snow = next((s for s in board.field if s.unit and s.unit.name == "雪衣" and not s.blocked), None)
        inventory = frame.visible_inventory_equipment()
        early_stock = (sum(n in EQUIPMENT_BASIC for _, n in inventory) >= 4
                       or any(n in SURVIVAL_GEAR for _, n in inventory))
        survival_due = board.stage.startswith(("2-", "3-")) or board.stage.startswith("1-") and early_stock
        reclaim_only = (not survival_due and _first_plane(board) and not firefly_sustain_optional(board.stage)
                        and any(s.zone == "bench" and not s.blocked and s.unit and s.unit.name in board.sustain
                                and s.unit.removable_equipment for s in board.slots)
                        and any(s.unit and not s.blocked and s.unit.name in board.sustain
                                and s.unit.equipment in (0, 1, 2) for s in board.field)
                        and (tool := frame.disassembly_tool()) is not None and (frame.wrench_charges(tool) or 0) >= 2)
        survival_due = survival_due or reclaim_only
        if not snow and not survival_due:
            return frame, board
        gear = {}
        slots = sorted((s for s in board.slots if s.unit and not s.blocked and s.unit.name not in SPECIAL),
                       key=lambda s: (s != snow, s.unit.name != self.survival_holder, s.zone == "bench"))
        found_survival = False
        bag_storm = snow and any(n == "火力风暴潮" for _, n in frame.visible_inventory_equipment())
        can_reclaim = snow and not bag_storm and frame.disassembly_tool() is not None
        for slot in slots:
            want_storm = snow and (slot == snow or can_reclaim and "火力风暴潮" not in gear.get(snow, ()))
            want_survival = survival_due and not found_survival and slot.zone != "bench"
            if not (want_storm or want_survival) or not frame.card_equipment(slot):
                continue
            visible = frame.field_equipment(slot)
            gear[slot] = visible
            if want_survival and any(survival_recipient(board, slot, name) for name in visible):
                found_survival = True
                self.survival_holder = slot.unit.name
                if not want_storm:
                    continue
            if not (slot == snow or want_storm and slot.unit.name == board.core or slot.unit.name == self.survival_holder or
                    (want_storm and "火力风暴潮" in visible) or
                    (want_survival and (any(n in SURVIVAL_GEAR for n in visible)
                                        or slot.unit.name in board.sustain and not all(visible)))):
                continue
            # 这里只读装备。商店刚收起时卡面动画会变化，进入详情后用姓名核实持有者。
            frame, names = self._read_priority_gear(frame, slot)
            if names is not None:
                gear[slot] = names
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame, board
            if want_survival and any(survival_recipient(board, slot, n) for n in gear.get(slot, ())):
                found_survival = True
                self.survival_holder = slot.unit.name
        if survival_due and not found_survival:
            self.survival_holder = None
        board = replace(board, needs_survival_gear=survival_due and not found_survival,
                        xueyi_has_storm="火力风暴潮" in gear.get(snow, ()),
                        xueyi_storm_count=gear.get(snow, ()).count("火力风暴潮"))
        snow_count = frame.card_equipment(snow) if snow else None
        snow_worn = gear.get(snow, ())
        needs_storm = snow_count == 0 or snow_count == len(snow_worn) and all(snow_worn)
        if snow and needs_storm and not board.xueyi_has_storm:
            def on_board(f):
                return f.page == Page.BOARD and f.stage == board.stage
            def has_storm(f):
                return any(n == "火力风暴潮" for _, n in f.visible_inventory_equipment())
            donor = next((s for s, worn in gear.items() if s.unit.name == board.core and "火力风暴潮" in worn), None)
            if not has_storm(frame) and donor and (tool := frame.disassembly_tool()):
                if (board.stage, donor.unit.name) not in self.disassembly_attempted:
                    frame = self._remove_worn_equipment(frame, board, donor, snow, tool, storm=True)
            if on_board(frame) and has_storm(frame) and frame.card_equipment(snow) == 3:
                known = gear.get(snow, ())
                if (len(known) == 3 and all(known) and (board.stage, "雪衣") not in self.disassembly_attempted
                        and (tool := frame.disassembly_tool())):
                    frame = self._remove_worn_equipment(frame, board, snow, snow, tool, storm=True)
            if on_board(frame) and has_storm(frame):
                count = frame.card_equipment(snow)
                if count is not None and count < 3:
                    frame = self._distribute_equipment(frame, board, only_items=("火力风暴潮",))
                    if on_board(frame) and (frame.card_equipment(snow) or 0) > count:
                        board = replace(board, xueyi_has_storm=True)
        if (board.needs_survival_gear and frame.page == Page.BOARD and frame.stage == board.stage
                and not any(n in SURVIVAL_GEAR for _, n in frame.visible_inventory_equipment())):
            recipients = [s for s in board.field if s.unit and not s.blocked
                          and frame.card_equipment(s) in (0, 1, 2)]
            plan = None if reclaim_only else survival_recipe(frame.visible_inventory_equipment(), board, recipients)
            if plan:
                product, first, second = plan
                frame = self._use_inventory_pair(frame, board, product, first, second)
            elif recipients:
                frame = self._recover_benched_survival(frame, board, recipients)
        if (board.needs_survival_gear and frame.page == Page.BOARD and frame.stage == board.stage
                and any(n in SURVIVAL_GEAR for _, n in frame.visible_inventory_equipment())):
            frame = self._distribute_equipment(frame, board, only_items=SURVIVAL_GEAR)
            if self.survival_holder:
                board = replace(board, needs_survival_gear=False)
        return frame, board

    def _recover_benched_survival(self, frame, board, recipients):
        candidates = [s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit and s.unit.stars
                      and s.unit.name in board.sustain and not s.unit.has_halo and s.unit.removable_equipment
                      and s.unit.removable_equipment == s.unit.equipment
                      and (board.stage, s.unit.name) not in self.disassembly_attempted]
        if not candidates or not (tool := frame.disassembly_tool()) or (frame.wrench_charges(tool) or 0) < 2:
            return frame
        choices = []
        for donor in candidates:
            frame, worn = self._read_priority_gear(frame, donor, check_portrait=True)
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame
            if (not worn or len(worn) != donor.unit.equipment or not all(worn)
                    or donor not in surplus_sustain_bench(board) and any(n not in SURVIVAL_GEAR for n in worn)):
                continue
            for recipient in recipients:
                rank = min((SURVIVAL_GEAR.index(n) for n in worn if survival_recipient(board, recipient, n)), default=None)
                if rank is not None:
                    choices.append((rank, recipient.unit.name not in board.sustain, donor.index, recipient.index,
                                    donor, recipient))
        if choices:
            *_, donor, recipient = min(choices, key=lambda item: item[:4])
            if (frame.wrench_charges(tool) or 0) >= 2 and frame.disassembly_tool() == tool:
                return self._remove_worn_equipment(frame, board, donor, recipient, tool)
        return frame

    def _use_inventory_pair(self, frame, board, product, first, second):
        """合成用两个已识别实物格，重铸只对背包基础件操作。"""
        stage = board.stage
        key = (stage, product or "冶金炉", first, second, tuple(frame.visible_inventory_equipment()))
        if key in self.consumable_attempted or self.last_bag_input is frame:
            return frame
        self.consumable_attempted.add(key)
        self.last_bag_input = frame
        initial_bag = frame.visible_inventory_equipment()
        before = Counter(n for _, n in initial_bag if n)
        target_name = second[1]

        origin_item, target_item = first, second
        # 右列在拖动前后位置相同，跨列配对优先把右列作为落点。
        if product and first[0][0] > second[0][0]:
            origin_item, target_item = second, first

        def locate(f):
            if f.page != Page.BOARD or f.stage != stage or f.synthesis_buttons:
                return None
            bag = f.visible_inventory_equipment()
            if dispatched and bag != initial_bag:
                return None
            origin = origin_item[0] if product and origin_item in bag else f.smelting_furnace if not product else None
            if origin == origin_item[0] and target_item in bag and origin != target_item[0]:
                return origin, synthesis_drop_point(target_item[0]) if product else target_item[0]

        def receipt(f, confirmed_preview=False):
            if f.page != Page.BOARD or f.stage != stage:
                return False
            bag = f.visible_inventory_equipment()
            after = Counter(n for _, n in bag if n)
            if product:
                consumed = before - after
                gained = after - before
                if gained == Counter(("垃圾袋",)):
                    # 「变宝为废」只改变已确认合成的产物，其他背包物品仍须对得上。
                    return (confirmed_preview and 1 <= consumed.total() <= 2 and consumed <= parts
                            and sum(n is None for _, n in bag) == sum(n is None for _, n in initial_bag))
                # 已核准两项配方时，成品到账后背包里仍可能留有一件同名材料。
                return (gained == Counter((product,)) and (consumed == parts or
                        confirmed_preview and consumed.total() == 1 and consumed <= parts))
            if before - after != Counter((target_name,)):
                return False
            gained = after - before
            if gained:
                return gained.total() == 1 and set(gained) <= set(EQUIPMENT_BASIC)
            # 随机简易装备也会以武装箱到账。确认其它背包格不变，新「开启」落在原先的空席。
            if len(bag) + 1 != len(initial_bag) or self._box_count(f) != self._box_count(frame) + 1:
                return False
            empty_seats = {s.index for s in frame.bench_slots() if not s.occupied and not s.blocked}
            buttons = [q for q in f.texts(ui.BENCH_BOX) if q.text == "开启"]
            return any(s.index in empty_seats and s.occupied and any(abs(q.point[0] - s.point[0]) < 35 for q in buttons)
                       for s in f.bench_slots())

        def pending(f):
            return product and f.page == Page.BOARD and f.stage == stage and f.synthesis_buttons

        def interrupted(f):
            return f.page in PREP_OVERLAYS and f.stage in (None, stage)

        def handle_popup(f, *, can_replan):
            # 共舞可能在落位动画结束后才弹出。只允许棋盘复核后重排一次未确认的配方，
            # 已发出的重铸或确认不能仅因弹窗而重发。
            retry = (stage, "背包弹窗", key)
            if can_replan and retry not in self.deferred_operations:
                self.deferred_operations.add(retry)
                self.consumable_attempted.discard(key)
            self.firefly_equipment_state = None
            log.info(f"{stage} {product or '冶金炉重铸'}遇到{f.page.value}，处理后重新核对背包")
            return f

        parts = Counter((first[1], target_name))
        for attempt in range(2):
            dispatched = False

            def mark_drag():
                nonlocal dispatched
                dispatched = True

            result = self._drag_to(frame, locate, lambda f: interrupted(f) or pending(f) or receipt(f),
                                   f"{stage}背包装备变化未确认", seconds=12, attempts=2 if product else 1,
                                   track_control=False, before_drag=mark_drag)
            if interrupted(result):
                return handle_popup(result, can_replan=bool(product) or not dispatched)
            if not pending(result) or Counter(result.synthesis_materials) == parts:
                break
            actual = "、".join(result.synthesis_materials) or "未辨认"
            log.info(f"{stage} {product}预览不符：{origin_item} → {target_item}，实际 {actual}，取消合成")
            frame = self._cancel_synthesis(result)
            if interrupted(frame):
                return handle_popup(frame, can_replan=True)
            if (attempt or origin_item[0][0] == target_item[0][0] == INVENTORY_COLUMNS[0] or frame.page != Page.BOARD
                    or frame.stage != stage or origin_item not in frame.visible_inventory_equipment()
                    or target_item not in frame.visible_inventory_equipment()):
                return frame
            origin_item, target_item = target_item, origin_item
        confirmed_preview = bool(pending(result))
        if confirmed_preview:
            def confirm(f):
                if pending(f) and Counter(f.synthesis_materials) == parts:
                    return f.synthesis_buttons[1]
            result = self._click_to(result, confirm,
                                    lambda f: interrupted(f) or not pending(f) and receipt(f, confirmed_preview=True),
                                    f"{product}确认后未核实材料与成装", seconds=6, attempts=1)
            if interrupted(result):
                return handle_popup(result, can_replan=False)
        verified = receipt(result, confirmed_preview)
        if verified:
            self.consumable_attempted.discard(key)
        gained = Counter(n for _, n in result.visible_inventory_equipment() if n) - before
        if not product and verified and not gained:
            log.info(f"{stage} 冶金炉已消耗{target_name}，原空备战席新出现武装箱，按开箱后的实物配装")
        elif product and gained == Counter(("垃圾袋",)):
            log.info(f"{stage} 预览合成{product}，背包实际新增垃圾袋，按现有物品重新配装")
        else:
            log.info(f"{stage} {'合成' if product else '冶金炉重铸'}{target_name}，背包新增{'、'.join(gained)}")
        if verified and self.checking_firefly_assets:
            raise FireflyAssetChanged(result)
        return result

    def _cancel_synthesis(self, frame):
        stage = frame.stage
        def cancel(f):
            if f.page == Page.BOARD and f.stage == stage and f.synthesis_buttons:
                return f.synthesis_buttons[0]
        return self._click_to(frame, cancel, lambda f: f.page in PREP_OVERLAYS or (
            f.page == Page.BOARD and f.stage == stage and not f.synthesis_buttons),
            "合成预览未关闭", attempts=1, seconds=5)

    def _reforge_surplus(self, frame, board):
        if not frame.smelting_furnace or (board.stage, "冶金炉") in self.consumable_attempted:
            return frame
        # 开局上人和补位后会重算队友配方，布阵前不能把待用的散件当作余料重铸。
        if (board.stage.startswith("1-") and self._deployment_layout(board) not in self.deployment_history
                and deployment(board)):
            return frame
        bag = frame.visible_inventory_equipment()
        seek_second_boot = (board.firefly_core_gear_ready and not board.firefly_full_set and board.stage != board.final_node)
        candidate = surplus_for_reforge(bag, needs_survival=not self.survival_holder, seek_second_boot=seek_second_boot)
        drill_candidate = surplus_for_reforge(bag, needs_survival=not self.survival_holder, seek_drill=True)
        if not (candidate or drill_candidate):
            return frame
        worn = ()
        fly = next((s for s in board.field if s.unit and s.unit.name == board.core and s.zone == "front"), None)
        if fly and frame.card_equipment(fly) not in (0,):
            frame, worn = self._read_firefly_gear(frame, fly)
            if (frame.page != Page.BOARD or frame.stage != board.stage or worn is None
                    or not all(worn) and not (self.firefly_temporary_gear and FIREFLY_CORE_GEAR.issubset(worn))
                    or frame.card_equipment(fly) != len(worn)):
                return frame
        bag = frame.visible_inventory_equipment()
        goals = [*worn, *(n for _, n in bag)]
        replaceable = len(worn) == 2 or (len(worn) == 3 and self.firefly_temporary_gear
                                         and frame.disassembly_tool() is not None)
        boot_target = 2 if replaceable and FIREFLY_CORE_GEAR.issubset(worn) and board.stage != board.final_node else 1
        needed = 2 * max(0, boot_target - goals.count("反重力皮靴")) + ("光速螺旋桨" not in goals)
        ideal = worn.count("反重力皮靴") >= 2 and "光速螺旋桨" in worn
        missing_drill = ("光速螺旋桨" not in goals and "轮滑鞋" in goals and "以太钻头" not in goals)
        if missing_drill:
            candidate = drill_candidate
        elif not ideal and needed <= goals.count("轮滑鞋"):
            return frame
        if not candidate or candidate not in bag or not frame.smelting_furnace:
            return frame
        after = self._use_inventory_pair(frame, board, None, (frame.smelting_furnace, "冶金炉"), candidate)
        if after.page != Page.BOARD or after.stage != board.stage:
            return after
        received = Counter(name for _, name in after.visible_inventory_equipment()) - Counter(name for _, name in bag)
        if sum(received.values()) != 1:
            return after
        if received["轮滑鞋"] or missing_drill and received["以太钻头"]:
            return self._equip_firefly_core(after, board)
        if not self.survival_holder and received.keys() & (SURVIVAL_PARTS | {"以太钻头"}):
            after, _ = self._prepare_priority_gear(after, board)
        return after

    def _equip_firefly_core(self, frame, board):
        core = next((s for s in board.field if s.zone == "front" and s.unit and s.unit.name == board.core
                     and not s.blocked), None)
        if core is None:
            return frame
        tool = frame.disassembly_tool()
        bag = frame.visible_inventory_equipment()
        count = frame.card_equipment(core)
        goals = available_firefly_goals(bag)
        if board.xueyi_storm_count < 2 and any(s.unit and s.unit.name == "雪衣" and not s.blocked for s in board.slots):
            goals.discard("火力风暴潮")
        reserve_grenade = board.stage[:1] in {"2", "3"} and not self.survival_holder
        spare_drills = (tool and count in (0, 1, 2)
                        and spare_drill_pair(bag, None, reserve_grenade=reserve_grenade))
        if not goals and not spare_drills and (not tool or not any(self._spare_finished_item(frame, p, n) for p, n in bag)):
            return frame
        if count is None or count == 3 and (not goals or not tool or (board.stage, board.core) in self.disassembly_attempted):
            return frame
        worn = ()
        if count and (goals or spare_drills):
            frame, worn = self._read_firefly_gear(frame, core)
            if frame.page != Page.BOARD or frame.stage != board.stage or worn is None or len(worn) != count:
                return frame
        if count == 3:
            if not FIREFLY_CORE_GEAR.issubset(worn):
                goals.discard("星航履")
            refit = firefly_refit_improves(worn, goals, temporary=self.firefly_temporary_gear)
            log.info(f"{board.stage} 流萤满装核对：{'、'.join(n or '未辨认' for n in worn)}，"
                     f"可取得{'、'.join(sorted(goals))}，{'使用扳手换装' if refit else '保留扳手'}")
            if not refit:
                return frame
            frame = self._remove_worn_equipment(frame, board, core, core, tool, refit=True)
            if frame.page != Page.BOARD or frame.stage != board.stage or frame.card_equipment(core) != 0:
                return frame
            worn = ()
            self.firefly_temporary_gear = False
        while frame.page == Page.BOARD and frame.stage == board.stage:
            count = frame.card_equipment(core)
            if count is None or count >= 3:
                break
            bag = frame.visible_inventory_equipment()
            options = available_firefly_goals(bag)
            if board.xueyi_storm_count < 2 and any(s.unit and s.unit.name == "雪衣" and not s.blocked for s in board.slots):
                options.discard("火力风暴潮")
            useful = [n for n in options if firefly_gear_quality((*worn, n)) > firefly_gear_quality(worn)
                      and not (n == "杀红眼" and not frame.disassembly_tool())
                      and not (n == "反重力皮靴" and n in worn and count == 2 and "光速螺旋桨" not in worn)]
            if not useful:
                tool = frame.disassembly_tool()
                if not tool:
                    break
                pair = spare_drill_pair(bag, worn, reserve_grenade=reserve_grenade)
                product = "虫洞掘进钻头"
                if (pair and not any(n == product for _, n in bag)
                        and (frame.wrench_charges(tool) or 0) > 0):
                    frame = self._use_inventory_pair(frame, board, product, *pair)
                    if (frame.page != Page.BOARD or frame.stage != board.stage
                            or not any(n == product for _, n in frame.visible_inventory_equipment())):
                        return frame
                    return self._distribute_equipment(frame, board, core=core, worn_names=worn, only_items=(product,))
                return self._distribute_equipment(frame, board, core=core, worn_names=worn)
            goal = max(useful, key=lambda n: firefly_gear_quality((*worn, n)))
            if not any(n == goal for _, n in bag):
                pair = next(((a, b) for a, b in combinations(bag, 2) if a[0] != b[0]
                             and RECIPES.get(frozenset((a[1], b[1]))) == goal), None)
                if not pair:
                    break
                frame = self._use_inventory_pair(frame, board, goal, *pair)
                if (frame.page != Page.BOARD or frame.stage != board.stage
                        or not any(n == goal for _, n in frame.visible_inventory_equipment())):
                    return frame
            frame = self._distribute_equipment(frame, board, core=core, worn_names=worn, only_items=(goal,))
            if frame.page != Page.BOARD or frame.stage != board.stage or frame.card_equipment(core) != count + 1:
                return frame
            worn = (*worn, goal)
        return frame

    def _equip_hacker_chip(self, frame, board, bag, origin):
        holder = hacker_chip_holder(board)
        key = (board.stage, HACKER_CHIP)
        if not holder or key in self.deferred_operations:
            return frame
        face = frame.slot_mark(holder.point)
        before = Counter(name for _, name in bag)
        expected = before - Counter({HACKER_CHIP: 1})

        def same_board(f):
            return (f.page == Page.BOARD and f.stage == board.stage and f.capacity == frame.capacity
                    and f.slot_occupied(holder.point) and f.slot_portrait_matches(holder.point, face))

        def locate(f):
            if same_board(f) and (origin, HACKER_CHIP) in f.visible_inventory_equipment():
                return origin, holder.point

        def received(f):
            # 骇客改件可能使用独立装备位，不能以普通装备多一格作为唯一回执。
            return same_board(f) and Counter(n for _, n in f.visible_inventory_equipment()) == expected

        self.deferred_operations.add(key)
        updated = self._action(frame, locate, self._drag, received, "未确认银狼接收破解芯片",
                               seconds=5, attempts=1, track_control=False)
        log.info(f"{board.stage} 已将破解芯片交给在场银狼LV.999，确认背包减少一件")
        if self.checking_firefly_assets:
            raise FireflyAssetChanged(updated)
        return updated

    def _wear_firefly_emblem(self, frame, board, origin, item, holder):
        """只向指定目标拖一次。回执不明确时保留原异常，不授权再次消耗星徽。"""
        portrait = frame.slot_mark(holder.point)
        count = frame.card_equipment(holder)
        breaks = frame.active_break_count if item == "击破星徽" else None
        bag = frame.visible_inventory_equipment()
        before = Counter(n for _, n in bag)
        expected = before - Counter((item,))
        sent = refused = refusal_cleared = False
        previous = last = None

        def same_card(f):
            return (f.page == Page.BOARD and f.stage == board.stage and f.capacity == frame.capacity
                    and f.slot_occupied(holder.point) and f.slot_portrait_matches(holder.point, portrait))

        def unchanged(f):
            return (same_card(f) and f.card_equipment(holder) == count
                    and (breaks is None or f.active_break_count == breaks)
                    and f.visible_inventory_equipment() == bag and (origin, item) in bag)

        def locate(f):
            nonlocal refusal_cleared
            if not sent and unchanged(f):
                refusal_cleared = not f.equipment_refused()
                return origin, holder.point

        def dispatched():
            nonlocal sent
            sent = True

        def received(f):
            nonlocal previous, last, refused, refusal_cleared
            if not sent:
                return False
            previous, last = last, f
            if not same_card(f):
                return False
            # 上一次拒绝提示可能尚未消失，不能把它算到新目标名下。
            if not f.equipment_refused():
                refusal_cleared = True
            elif refusal_cleared and unchanged(f):
                refused = True
                return True
            if breaks is not None:
                return (f.active_break_count == breaks + 1
                        and Counter(n for _, n in f.visible_inventory_equipment()) == expected)
            return (f.card_equipment(holder) == count + 1
                    and sum(n == item for _, n in f.visible_inventory_equipment()) < before[item])

        try:
            updated = self._drag_to(frame, locate, received, f"{board.stage} 未确认{holder.unit.name}穿戴{item}",
                                    seconds=8 if breaks is not None else 12, attempts=1,
                                    track_control=False, before_drag=dispatched)
        except CurrencyWarsReceiptTimeout:
            # _action 已等待迟到回执。只接受派发后最后两次观察一致的无变化证据。
            if previous is None or last is not self.frame or not unchanged(previous) or not unchanged(last):
                raise
            return last, EmblemReceipt.UNCHANGED
        return updated, EmblemReceipt.REFUSED if refused else EmblemReceipt.APPLIED

    def _try_firefly_emblem(self, frame, board, origin, item, holder):
        updated, result = self._wear_firefly_emblem(frame, board, origin, item, holder)
        if result != EmblemReceipt.APPLIED:
            self.firefly_emblems.exclude(board.stage, holder, item, result)
            log.info(f"{board.stage} {holder.unit.name}穿戴{item}，{result.value}，排除该组合并重新评估队友")
            return updated, False
        detail = (f"，棋盘击破人数 {frame.active_break_count} → {updated.active_break_count}"
                  if item == "击破星徽" else "")
        log.info(f"{board.stage} 已确认{holder.unit.name}穿戴{item}{detail}")
        if self.checking_firefly_assets:
            raise FireflyAssetChanged(updated)
        return updated, True

    def _equip_break_emblem(self, frame, board, origin):
        count = frame.active_break_count
        if count not in (1, 3, 5, 7):
            return frame
        native_count = len({s.unit.name for s in board.field if s.unit and not s.blocked} & FIREFLY_BREAK)
        priority = ("寒鸦", "花火", "风堇", "白露")
        candidates = [s for s in board.field if s.unit and not s.blocked and s.unit.name not in SPECIAL
                      and frame.card_equipment(s) in (0, 1, 2)]
        for holder in sorted(candidates, key=lambda s: (
                priority.index(s.unit.name) if s.unit.name in priority else len(priority), frame.card_equipment(s))):
            if frame.card_equipment(holder) not in (0, 1, 2) or not frame.slot_occupied(holder.point):
                continue
            worn = frame.field_equipment(holder)
            if (not self.firefly_emblems.eligible(board.stage, holder, "击破星徽", worn)
                    or None in worn and count > native_count):
                continue
            frame, applied = self._try_firefly_emblem(frame, board, origin, "击破星徽", holder)
            if applied:
                break
        return frame

    def _equip_firefly_allies(self, frame, board):
        # 从背包实物出发选择可穿戴人，整个流程无需访问推荐页。
        rejected = set()
        while frame.page == Page.BOARD and frame.stage == board.stage:
            bag = frame.visible_inventory_equipment()
            if not bag:
                break
            emblem = next((point for point, name in bag if name == "击破星徽"), None)
            if emblem:
                frame = self._equip_break_emblem(frame, board, emblem)
                if frame.visible_inventory_equipment() != bag:
                    return frame
            chip = next((point for point, name in bag if name == HACKER_CHIP), None)
            if chip:
                updated = self._equip_hacker_chip(frame, board, bag, chip)
                if updated is not frame:
                    return updated
            spare = ally_inventory(bag, board)
            options = []
            recipes = [(n, (), None) for _, n in spare
                       if n and n not in (*EQUIPMENT_BASIC, *DIAMOND_MATERIALS, HACKER_CHIP, "击破星徽")]
            finished = {n for n, _, _ in recipes}
            spend_pistols = one_loss_from_exit(board) or board.stage == board.final_node
            recipes.extend((product, (a[1], b[1]), (a, b)) for a, b in combinations(spare, 2)
                           if a[0] != b[0] and (product := RECIPES.get(frozenset((a[1], b[1]))))
                           and (product != "天基轨道炮" or spend_pistols)
                           and product not in finished and (bag, product) not in rejected)
            protection = {"很硬的甲", "痛觉阻断芯片"}
            if (board.stage.startswith(("2-", "3-")) and board.stage != board.final_node
                    and board.firefly_core_gear_ready and self.survival_holder
                    and any(n == "量产型装甲" for _, n in spare)
                    and any(s.zone == "front" and s.unit and s.unit.name == "波提欧" for s in board.field)
                    and not any(protection.intersection(frame.field_equipment(s))
                                for s in board.field if s.unit and not s.blocked and s.unit.equipment)):
                recipes = [r for r in recipes if "量产型装甲" not in r[1] or r[0] in protection]
            if any(name == "行星钻地弹" for name, _, _ in recipes):
                active = any("行星钻地弹" in frame.field_equipment(s) for s in board.field
                             if s.unit and not s.blocked and (s.unit.equipment or 0) > 0)
                if active:
                    recipes = [entry for entry in recipes if entry[0] != "行星钻地弹" or not entry[2]]
            # 退场返还或刚合成的前台装备可能在本轮后半段才被识别。
            # 用这一帧的主输出空格和扳手决定去向；拖放未确认时留到下一轮核对。
            temporary_items = {XUEYI_SAW, KINETIC_SWORD}
            temporary_core = None
            boot_ready = (board.firefly_core_gear_ready and not board.firefly_full_set
                          and "反重力皮靴" in available_firefly_goals(bag))
            if not boot_ready and any(name in temporary_items for name, _, _ in recipes) and frame.disassembly_tool():
                temporary_core = next((s for s in board.field if s.zone == "front" and s.unit
                                 and s.unit.name == board.core and not s.blocked
                                 and frame.card_equipment(s) in (0, 1, 2)), None)
            moves = deployment(board) if recipes else ()
            # 升人口后第一步往往只是填空位，下一次布阵才决定谁退场。
            if moves and board.stage.startswith("1-") and self._deployment_layout(board) not in self.deployment_history:
                return frame
            leaving = {source.point for source, dest in moves if dest.zone == "bench"}
            for slot in board.field:
                if not slot.unit or slot.blocked or slot.unit.name in SPECIAL or slot.point in leaving:
                    continue
                if slot.unit.name == board.core and slot != temporary_core:
                    continue
                count = frame.card_equipment(slot)
                if count not in (0, 1, 2):
                    continue
                worn = frame.field_equipment(slot) if count else ()
                if len(worn) != count:
                    worn = (None,) * count
                for name, ingredients, pair in recipes:
                    if name.endswith("星徽") and not self.firefly_emblems.eligible(board.stage, slot, name, worn):
                        continue
                    if (slot == temporary_core and name not in temporary_items
                            or name == XUEYI_SAW and temporary_core and slot != temporary_core):
                        continue
                    if pair and name in ("杀红眼", "斩首行动") and board.needs_survival_gear:
                        continue
                    if (bag, name, slot.point) in rejected or name in SURVIVAL_GEAR and not survival_recipient(board, slot, name):
                        continue
                    # 材料预算已按实物扣完。比较成装穿在这个人身上的收益。
                    score = equipment_score(board, EquipmentOption(slot, Equipment(name), worn))
                    if score >= 48 or pair is None and score > 0 or name == "随便骰子" and score > 0:
                        options.append(((name == "火力风暴潮" and slot.unit.name == "雪衣",
                                         score, slot.unit.name == "雪衣", slot.unit.name in FIREFLY_BREAK,
                                         pair is None, -count), slot, name, pair))
            if not options:
                break
            _, target, product, pair = max(options, key=lambda entry: entry[0])
            if pair:
                frame = self._use_inventory_pair(frame, board, product, *pair)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
                if not any(n == product for _, n in frame.visible_inventory_equipment()):
                    rejected.add((bag, product))
                    continue
            before = frame.card_equipment(target)
            if target == temporary_core:
                frame = self._distribute_equipment(frame, board, core=target, only_items=(product,))
            else:
                frame = self._distribute_equipment(frame, board, recipient=target, only_items=(product,))
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame
            if frame.card_equipment(target) == before:
                if target == temporary_core:
                    return frame
                rejected.add((frame.visible_inventory_equipment(), product, target.point))
        return frame

    @staticmethod
    def _spare_finished_item(frame, point, name):
        if name is None:
            return frame.advanced_item_tile(point)
        return not name.endswith("星徽") and name not in (*EQUIPMENT_BASIC, *DIAMOND_MATERIALS, *SURVIVAL_GEAR, "随便骰子", "财富宝钻", "信心注入器", "行星钻地弹", HACKER_CHIP)

    def _equip_wealth_gem(self, frame, board):
        if board.core == "流萤" and any(n == "财富宝钻" for _, n in frame.visible_inventory_equipment()):
            return self._distribute_equipment(frame, board, wealth_only=True)
        return frame

    def _equip_last_material(self, frame, board):
        bag = frame.visible_inventory_equipment()
        materials = [name for _, name in bag if name in EQUIPMENT_BASIC]
        if len(materials) != 1:
            return frame, False
        frame, board = self._check_firefly_materials(frame, board)
        if frame.page != Page.BOARD or frame.stage != board.stage or not board.firefly_full_set:
            return frame, False
        item = materials[0]
        if frame.visible_inventory_equipment() != bag:
            return frame, True
        energy = ("雪衣", "寒鸦", "翡翠", "花火", "忘归人", "藿藿", "大丽花", "白露")
        candidates = [s for s in board.field if s.unit and not s.blocked and s.unit.name not in SPECIAL
                      and s.unit.name not in (board.core, "雪衣") and frame.card_equipment(s) in (0, 1, 2)
                      and (item != "光能电池" or s.unit.name in energy)]
        if not candidates:
            return frame, False
        def preference(slot):
            if item == "光能电池":
                return -energy.index(slot.unit.name)
            return equipment_score(board, EquipmentOption(slot, Equipment(item), ()))
        target = max(candidates, key=lambda s: (preference(s), -frame.card_equipment(s)))
        updated = self._distribute_equipment(frame, board, recipient=target, only_items=(item,))
        return updated, updated.page == Page.BOARD and updated.visible_inventory_equipment() != bag

    def _distribute_final_inventory(self, frame, board):
        if frame.visible_inventory_equipment():
            frame, board = self._check_firefly_materials(frame, board)
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame
        return self._distribute_equipment(frame, board)

    def _distribute_equipment(self, frame, board, *, core=None, recipient=None, worn_names=(), allow_filler=True, wealth_only=False, only_items=()):
        # 推荐合成结束后，只处理装备列里的实物。无名称时比对原格图标。
        rejected = set()
        while frame.page == Page.BOARD and frame.stage == board.stage:
            inventory = frame.visible_inventory_equipment()
            spare_skates = self._spare_skates(frame, board, inventory)
            goals = available_firefly_goals(inventory) if core else set()
            if board.xueyi_storm_count < 2 and any(s.unit and s.unit.name == "雪衣" and not s.blocked for s in board.slots):
                goals.discard("火力风暴潮")
            unknown_icons = {point: mark for point, name in inventory if name is None
                             and (mark := frame.inventory_item_mark(point)) is not None}
            options = []
            for slot in (core or recipient,) if core or recipient else board.field:
                if not slot.unit or slot.blocked or slot.unit.name in SPECIAL or not frame.slot_occupied(slot.point):
                    continue
                worn = frame.card_equipment(slot)
                if worn is None or worn >= 3:
                    continue
                for point, name in inventory:
                    # 钻石和角色已穿的散件会就地合成星徽。它们只按明确配方使用。
                    if name in (*DIAMOND_MATERIALS, HACKER_CHIP, "击破星徽") or only_items and name not in only_items:
                        continue
                    if (name and name.endswith("星徽") and not self.firefly_emblems.eligible(
                            board.stage, slot, name, frame.field_equipment(slot) if worn else ())):
                        continue
                    if slot.unit.name != board.core and uses_second_boot_material(Equipment(name), spare_skates):
                        continue
                    if (board.core == "流萤" and name == "火力风暴潮" and board.xueyi_storm_count < 2
                            and slot.unit.name != "雪衣" and any(s.unit and not s.blocked and s.unit.name == "雪衣"
                                                                for s in board.slots)):
                        continue
                    if board.needs_survival_gear and (name in SURVIVAL_PARTS or name in SURVIVAL_GEAR
                            and not survival_recipient(board, slot, name)):
                        continue
                    if (board.core == "流萤" and slot.unit.name == board.core
                            and (name and name.endswith("星徽")
                                 or name in (None, "垃圾袋") and board.stage != board.final_node)):
                        continue
                    if name == "蓄能帆" and worn and "蓄能帆" in (worn_names if core else frame.field_equipment(slot)):
                        continue
                    if wealth_only and name != "财富宝钻":
                        continue
                    if (board.core == "流萤" and name == "财富宝钻"
                            and (slot.unit.name == board.core or slot.unit.name not in FIREFLY_BREAK)):
                        continue
                    if ((name is None and point not in unknown_icons) or (name == "随便骰子" and worn != 0)
                            or (point, name, slot.point) in rejected):
                        continue
                    if (board.core == "流萤" and slot.unit.name != board.core and not board.firefly_core_gear_ready
                            and (reserved_for_firefly(Equipment(name)) or name is None and not frame.advanced_item_tile(point))):
                        continue
                    if core:
                        # 最后一格先给能用现有材料合出的更优件，避免直接拖入星航履把核心配方堵住。
                        if worn == 2 and any(firefly_gear_quality((*worn_names, goal)) >
                                             firefly_gear_quality((*worn_names, name)) for goal in goals):
                            continue
                        if not self._spare_finished_item(frame, point, name):
                            continue
                        improves = (name in FIREFLY_GOAL_GEAR and
                                    firefly_gear_quality((*worn_names, name)) > firefly_gear_quality(worn_names))
                        if not allow_filler and (not improves or name == "杀红眼"):
                            continue
                    option = EquipmentOption(slot, Equipment(name), worn_names if core else (None,) * worn)
                    score = equipment_score(board, option) if name else -worn
                    if not score and (name == "天基轨道炮" or name == "高周波电锯" and board.stage != board.final_node):
                        continue
                    options.append((name is not None, score, -worn, point, name, slot))
            if not options:
                if wealth_only and any(n == "财富宝钻" for _, n in inventory):
                    log.info(f"{board.stage} 财富宝钻暂存，当前没有可确认接收的上阵击破队友空格")
                if core or wealth_only or only_items:
                    return frame
                remaining = "、".join(n or "图标未辨认" for _, n in inventory)
                log.info(f"{board.stage}终战清点：金币 {frame.gold}，装备栏剩余 {len(inventory)} 格 {remaining}")
                return frame
            _, _, _, point, name, slot = max(options, key=lambda option: option[:3])
            if name and name.endswith("星徽"):
                frame, applied = self._try_firefly_emblem(frame, board, point, name, slot)
                if recipient or only_items and applied:
                    return frame
                continue
            item = name or f"未识别装备（{point[0]}, {point[1]}）"
            source_mark = frame.inventory_item_mark(point)
            portrait = frame.slot_mark(slot.point)
            count = frame.card_equipment(slot)

            def same_card(f):
                return (f.page == Page.BOARD and f.stage == board.stage and f.capacity == frame.capacity
                        and f.slot_occupied(slot.point) and f.slot_portrait_matches(slot.point, portrait))

            def locate(f):
                if not same_card(f) or f.card_equipment(slot) != count:
                    return None
                current = f.inventory_item_mark(point)
                if source_mark is not None and current is not None and cv2.absdiff(source_mark, current).mean() <= 8:
                    return point, slot.point
                if name is not None:
                    if current is not None and f.equipment_icon(*point) == name:
                        return point, slot.point
                    if source_mark is None and (point, name) in f.visible_inventory_equipment():
                        return point, slot.point
                return None

            def received(f):
                if not same_card(f):
                    return False
                current = f.card_equipment(slot)
                # 随便骰子穿在空装备栏时会同时生成两件装备。
                expected = 3 if name == "随便骰子" and count == 0 else count + 1
                if current != expected:
                    return False
                remaining = f.visible_inventory_equipment()
                return ((name is not None or len(remaining) < len(inventory))
                        and sum(n == name for _, n in remaining) < sum(n == name for _, n in inventory))

            # 实机偶尔松手后装备仍在原格。仅单件定向穿戴可重拖，避免同名装备补位后重复穿戴。
            retry = bool(only_items and name and sum(n == name for _, n in inventory) == 1)
            frame = self._action(frame, locate, self._drag, received, f"未确认{slot.unit.name}穿戴{item}",
                                 seconds=12, attempts=2 if retry else 1, track_control=False)
            rejected = {entry for entry in rejected if entry[0] != point}
            if core:
                worn_names = (*worn_names, name)
                if name not in FIREFLY_GOAL_GEAR or name == "杀红眼":
                    self.firefly_temporary_gear = True
                log.info(f"{board.stage} 主输出直接穿戴：{slot.unit.name}已穿戴{item}，装备位 {count} → {frame.card_equipment(slot)}")
                if self.checking_firefly_assets:
                    raise FireflyAssetChanged(frame)
                if only_items:
                    return frame
            elif only_items:
                if name in SURVIVAL_GEAR:
                    self.survival_holder = slot.unit.name
                log.info(f"{board.stage} 已确认{slot.unit.name}穿戴{name}，装备位 {count} → {frame.card_equipment(slot)}")
                if self.checking_firefly_assets:
                    raise FireflyAssetChanged(frame)
                return frame
            elif name == "财富宝钻":
                log.info(f"{board.stage} 已确认{slot.unit.name}穿戴财富宝钻，装备位 {count} → {frame.card_equipment(slot)}")
            else:
                log.info(f"剩余装备：{slot.unit.name}已穿戴{item}")
            if self.checking_firefly_assets:
                raise FireflyAssetChanged(frame)
        return frame

    @measured("恢复装备页面")
    def _recover_equipment_menu(self, stage):
        def known(f):
            return f.page in PREP_OVERLAYS or (
                f.page in (Page.BOARD, Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT) and f.stage == stage
            )

        frame = self._expect(known, 7, "装备操作后无法核对备战界面")
        for _ in range(2):
            if frame.page in PREP_OVERLAYS or frame.page == Page.BOARD:
                return frame
            try:
                recovered = self._return_from_equipment(frame)
                if recovered.page in PREP_OVERLAYS or recovered.page == Page.BOARD and recovered.stage == stage:
                    return recovered
            except CurrencyWarsRecoverable:
                pass
            frame = self._expect(known, 5, "装备层关闭后无法识别当前页面")
        if frame.page in PREP_OVERLAYS or frame.page == Page.BOARD:
            return frame
        raise CurrencyWarsError("装备推荐层仍未关闭，已保留当前页面")

    def _open_equipment(self, frame, slot):
        board_frame = frame
        frame = (self._open_detail(frame, slot, check_portrait=True) if self.default_strategy
                 else self._open_detail(frame, slot))
        if frame.page == Page.PARTNER_DETAIL:
            return self._close_detail(frame)
        if frame.page != Page.DETAIL:
            return frame
        if not self.default_strategy and frame.employee_name(local=True) != slot.unit.name:
            log.warning(f"未确认{slot.unit.name}的装备目标，跳过本次穿戴")
            return self._close_detail(frame)
        if frame.equipment_full() or not frame.find(*ui.DETAIL_RECOMMEND, area=ui.DETAIL_EQUIP):
            if not self.default_strategy:
                self._remember_equipment(board_frame, slot)
            return self._close_detail(frame)
        frame = self._click_to(
            frame, lambda f: ui.point(f.find(*ui.DETAIL_RECOMMEND, area=ui.DETAIL_EQUIP)),
            lambda f: f.page == Page.EQUIPMENT or f.page in PREP_OVERLAYS,
            "未打开装备推荐", seconds=6,
        )
        return frame

    def _equip_on_page(self, frame, board_before, slot, *, preferred=None):
        """在已打开的推荐页上执行一项配装。board_before 是打开前的备战棋盘，用于回执核对。"""
        stage = board_before.stage
        employee_name = frame.employee_name() if self.default_strategy else slot.unit.name

        def same_employee(f):
            if self.default_strategy:
                current = f.employee_name()
                # 同节点从已点击卡片的详情进入推荐，姓名漏一帧无需重读或重开。
                return not (employee_name and current and current != employee_name)
            return f.employee_name(local=True) == employee_name

        if preferred is None:
            action = frame.equipment_action()
        else:
            matching = [button for button in frame.equipment_actions() if frame.equipment_option(button) == preferred]
            action = matching[0] if len(matching) == 1 else None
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
                if self.default_strategy:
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
                    seconds=4 if self.default_strategy else 7, attempts=1,
                )
            except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout):
                current = self.frame
                if current and current.page in (Page.EQUIPMENT, Page.DETAIL) and current.stage == stage:
                    current = self._return_from_equipment(current)
                else:
                    current = self._recover_equipment_menu(stage)
                if not pressed:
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

    def _read_worn_firefly_halo(self, frame, fly):
        frame, title = self._read_worn_halo(frame, fly, FIREFLY_HALO_POINTS)
        if title:
            self.firefly_halo = title
        return frame

    def _enter_halo(self, frame, board):
        durable = {"波提欧", "大丽花", "雪衣", "乱破", "忘归人", "花火", "风堇", "寒鸦"}
        if board.core == "流萤" and self.firefly_worn_check:
            fly = next((s for s in board.field if s.unit and s.unit.name == "流萤"), None)
            if fly and fly.unit.equipment:
                marks = self._gear_icon_marks(frame, fly, fly.unit.equipment)
                worn = self._cached_firefly_gear(frame, fly, fly.unit.equipment, marks)
                if worn:
                    ready = FIREFLY_CORE_GEAR.issubset(worn)
                    board = replace(board, firefly_core_gear_ready=ready,
                                    firefly_full_set=ready and worn.count("反重力皮靴") == 2)
                    self.last_board = board
        second_firefly = board.core == "流萤" and board.stage.startswith("2-")
        def eligible(slot):
            return slot.zone == "front" or (board.core == "流萤" and slot.zone == "back"
                                            and slot.unit and slot.unit.name in durable)

        if (second_firefly and not self.firefly_halo and (board.stage, "读取原光环") not in self.deferred_operations
                and not any(s.unit and s.unit.name == "雪衣" and not s.blocked for s in board.field)):
            fly = next((s for s in board.field if s.unit and s.unit.name == "流萤" and not s.blocked
                        and (s.unit.has_halo or frame.assigned_halo(s.point))), None)
            if fly:
                self.deferred_operations.add((board.stage, "读取原光环"))
                frame = self._read_worn_firefly_halo(frame, fly)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame

        available = [slot for slot in board.slots if eligible(slot) and slot.occupied and not slot.blocked
                     and (board.stage, slot.point) not in self.halo_excluded
                     and (not frame.assigned_halo(slot.point) or
                          second_firefly and slot.unit and slot.unit.name == "流萤" and self.firefly_halo)]
        fronts = [slot for slot in available if slot.unit
                  and (slot.point if self.default_strategy else slot.unit.name) not in self.halo_excluded]
        if not fronts:
            # 姓名或站位标记漏读时，仍能用已占用且未分配光环的真实卡位进入选主角页。
            fronts = [slot for slot in available if slot.unit is None and frame.slot_occupied(slot.point)]
            if not fronts:
                raise CurrencyWarsError("主角光环节点没有可确认的前台角色")
            target = fronts[0]
        elif self.default_strategy:
            target = max(fronts, key=default_priority)
            stage = frame.stage
            detail = self._open_detail(frame, target, check_portrait=True)
            if detail.page == Page.DETAIL:
                if name := detail.employee_name(local=True):
                    target = replace(target, unit=replace(target.unit, name=name))
            if detail.page in (Page.DETAIL, Page.PARTNER_DETAIL):
                frame = self._close_detail(detail)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
            elif detail.page != Page.BOARD or detail.stage != stage:
                return detail
            else:
                frame = detail
        else:
            def priority(slot):
                name = slot.unit.name
                regular = board.core == "流萤" and name in durable
                return (second_firefly and name == "雪衣", name == board.core, regular,
                        slot.unit.is_output,
                        slot_priority(board, slot.unit, slot.zone))
            if second_firefly:
                stable = [s for s in fronts if s.unit.name not in XUEYI_REPLACEMENTS]
                if stable:
                    fronts = stable
            target = max(fronts, key=priority)
        snow_priority = second_firefly and target.unit and target.unit.name == "雪衣"
        ordered = (target,) if snow_priority else (target, *(slot for slot in fronts if slot.point != target.point))
        self.halo_candidate = HaloSelection(
            board.stage, tuple((slot, frame.slot_mark(slot.point).copy()) for slot in ordered),
            rear_points=tuple((round(960 + (s.point[0] - 960) * 0.694), 760)
                              for s in sorted(board.slots, key=lambda item: item.index) if s.zone == "back"),
        )
        return self._click_to(
            frame, lambda f: ui.point(f.find("返回主角选择", area=ui.TEA_RETURN)
                                      or f.find("选择主角", area=ui.BOARD_FIGHT)),
            lambda f: f.page == Page.HALO, "未打开主角光环", seconds=18,
        )

    @staticmethod
    def _deployment_layout(board):
        field = frozenset((s.zone, s.index, s.occupied, s.blocked, s.unit) for s in board.slots if s.zone != "bench")
        reserves = tuple(sorted((s.occupied, s.blocked, s.unit.name if s.unit else "",
                                 (s.unit.move_stars or 0) if s.unit else 0, (s.unit.equipment or 0) if s.unit else 0)
                                for s in board.slots if s.zone == "bench"))
        return board.stage, board.used, board.capacity, board.hp, field, reserves

    def _next_deployment(self, board):
        if self.deployment_stage != board.stage:
            self.deployment_stage = board.stage
            self.deployment_moves = ()
            self._release_move()
        slots = {(slot.zone, slot.index): slot for slot in board.slots}
        while self.deployment_moves:
            original, target = self.deployment_moves[0]
            source = slots.get((original.zone, original.index))
            destination = slots.get((target.zone, target.index))

            def same_unit(slot):
                return (slot.unit and slot.unit.name == original.unit.name
                        and (not board.lineup and original.unit.name != board.core
                             or slot.unit.move_stars is not None and original.unit.move_stars in (None, slot.unit.move_stars)))

            if source and destination:
                # 暂存核心前重新从当前棋盘确认两张卡；补位时核对原计划的星级。
                if (same_unit(source) and can_move(board, source, destination)
                        and (original.unit.name != board.core and not board.lineup or destination.zone != "bench")):
                    return source, destination
                if not source.occupied and same_unit(destination):
                    # 页面遮罩可能先到，回到棋盘后只根据实际落位消化这一条。
                    self.deployment_moves = self.deployment_moves[1:]
                    if not self.deployment_moves:
                        self._release_move()
                    continue
                if (self.held_deployment == (original, target) and target.zone == "bench"
                        and same_unit(source) and not destination.occupied and not destination.blocked):
                    # 备战弹窗打断首步时，以原位角色和空候补格共同核实尚未暂存。
                    log.info(f"{board.stage} {original.unit.name}仍在原位，候补第 {target.index + 1} 格为空，重新布阵")
                    self._release_move()
            log.info(f"{board.stage} 调位计划变化，原角色{original.unit.name} {original.unit.stars}★，"
                     f"实际来源{source and source.unit}，目标占用{destination and destination.occupied}")
            self.deployment_moves = ()
        if self.held_deployment is not None:
            return None
        if (board.front_count and board.used <= board.capacity
                and self._deployment_layout(board) in self.deployment_history):
            # 同节点已从这套阵容成功执行过部署。保留当前阵容，继续商店、经验和装备。
            log.debug(f"{board.stage}已回到本节点部署过的阵容，暂缓重复换位")
            return None
        moves = deployment(board)
        failed = self._failed_moves(board)
        if board.core == "流萤" and any(s.unit.move_stars is None for s, _ in moves[1:]):
            log.info(f"{board.stage} 后续调位角色星级未确认，暂缓本次换阵")
            return None
        if any((source.point, target.point) in failed for source, target in moves):
            return None
        self.deployment_moves = moves
        return moves[0] if moves else None

    def _sell_reserve(self, frame, slot, *, identified=False, retire_carry=False):
        key = frame.stage, slot.point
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

        detail = self._open_detail(before, slot, check_portrait=True,
                                   ready=sale_still_pending if previous is not None else None)
        if detail.page == Page.PARTNER_DETAIL:
            return self._close_detail(detail), False
        if detail.page != Page.DETAIL:
            return detail, False
        name = slot.unit.name if identified else detail.employee_name()

        # 退场输出只在详情姓名、候补位置及本轮阵容均已核实后出售。其他出售路径仍保护带装角色。
        reclaim = (retire_carry and identified and self.lineup and self.lineup.core == "流萤"
                   and slot.zone == "bench" and (name in {"那刻夏", "大黑塔", EVERNIGHT} or name in self.supply_for_sale
                   or self.last_board and self.last_board.stage == before.stage
                   and (slot in surplus_sustain_bench(self.last_board)
                        or name == "乱破" and {"流萤", "雪衣", "大丽花", "忘归人"} <= {
                            s.unit.name for s in self.last_board.field if s.unit}))
                   and not slot.unit.has_halo)
        inventory_before = len(before.visible_inventory_equipment()) if reclaim and slot.unit.equipment else None
        final_aha = (identified and retire_carry and self.last_board and self.last_board.stage == before.stage
                     and final_reserve_aha(self.last_board, slot))

        def sell(f):
            current = f.employee_name(local=identified)
            if (f.preparation_banner or f.shop_open or f.employee_deployment_locked()
                    or (current or name) in SPECIAL and not (final_aha and current == name and f.sell_price == 4)
                    or (name and current and current != name)
                    or (reclaim or identified and name in HIGH_SUSTAIN) and current != name):
                return None
            if not reclaim:
                bound_coin = (identified and current == name == "赛飞儿" and slot.zone == "bench"
                              and not slot.unit.has_halo and slot.unit.equipment == 1)
                occupied = sum(mark.std(axis=(0, 1)).max() >= 24 for mark in f.equipped_slots())
                if occupied > int(bound_coin):
                    return None
            point = ui.point(f.find("出售", area=ui.DETAIL_SELL))
            return (point,) if point is not None else None

        def cleared(f):
            return (f.page in BOARD_PAGES and f.stage == before.stage and not f.shop_open
                    and (not final_aha or before.gold is not None and f.gold == before.gold + 4)
                    and (not f.slot_occupied(slot.point)
                         or cv2.absdiff(f.slot_mark(slot.point), portrait).mean() > 27))

        def advanced(f):
            if f.page in PREP_OVERLAYS - {Page.BENCH_FULL, Page.SHOP}:
                return True
            return (f.page in BOARD_PAGES | {Page.SHOP} and f.stage == before.stage
                    and (cleared(f) or f.shop_open or before.page == Page.BENCH_FULL and f.page == Page.BOARD))

        def mark_sale():
            count = 1 if previous is None else previous.count + 1
            self.reserve_sales[key] = ReserveSaleAttempt(slot.unit.name, before.gold, before.capacity, portrait, count)

        def send(f, point, *, mark_sent):
            return self._tap(f, point, mark_sent=mark_sent, before_click=mark_sale)

        if not sell(detail):
            return self._close_detail(detail), False
        message = f"出售{name}后未确认腾出备战位" if identified else "出售候补后未确认备战格变化"
        frame = self._action(detail, sell, send, advanced, message, seconds=8 if identified else 4, attempts=1)
        if cleared(frame) and self.reserve_sales.get(key) is not previous:
            self.reserve_sales.pop(key)
            sold = self._copy_count((slot.unit.stars,))
            self._change_copies(slot.unit.name, -sold if sold is not None else None)
            # 腾出的备战位随后可能放进新卡，旧姓名不再适用。
            self.slot_cache.pop((slot.zone, slot.index), None)
            self.preparation_progress += 1
            if self.lineup and self.lineup.core == "流萤":
                self.sold_transition.add((frame.stage, name or slot.unit.name))
            self._run_log.count(f"出售{name or slot.unit.name}")
            log.info(f"已出售多余角色{name or slot.unit.name}")
            if inventory_before is not None:
                returned = len(frame.visible_inventory_equipment()) - inventory_before
                if returned >= slot.unit.removable_equipment:
                    log.info(f"{frame.stage} 已确认退场{name}装备回包 {returned} 件，重新核对上阵角色配装")
                else:
                    log.warning(f"{frame.stage} 已确认{name}退场，装备回包数量待复核")
            return frame, True
        if frame.page == Page.SHOP or frame.page == Page.BENCH_FULL and frame.shop_open:
            log.info("出售期间商店展开，关闭后重新读取棋盘")
            frame = self._close_shop(frame)
        return frame, False

    def _ready_star_swap(self, board):
        if not board.has_bench_space or (board.stage, "部署") in self.deferred_operations:
            return False
        if not any(stronger_bench_copy(board, slot) for slot in board.field):
            return False
        if self._deployment_layout(board) in self.deployment_history:
            return False
        moves = deployment(board)
        return (len(moves) >= 2 and moves[0][1].zone == "bench"
                and moves[1][1].point == moves[0][0].point
                and moves[1][0] == stronger_bench_copy(board, moves[0][0]))

    def _firefly_equipment_state(self, frame, board, bag, tool):
        # 金币和经验仍由商店、升本逻辑读取。仅濒死时低于五金会改变候补的退场与回装选择。
        low_gold = one_loss_from_exit(board) and board.gold is not None and board.gold < 5
        inputs = (board.stage, board.slots, board.used, board.capacity, board.level, board.hp,
                  board.consecutive_losses, low_gold, bag, tool, frame.smelting_furnace)
        marks = []
        animated_icons = set()
        sparkle = any(s.unit and s.unit.name == "花火" for s in board.field)
        for slot in board.slots:
            if slot.unit and not slot.blocked and slot.unit.equipment:
                start = len(marks)
                marks.extend(self._gear_icon_marks(frame, slot, slot.unit.equipment))
                if slot.zone != "bench" and (frame.blade_empowered(slot)
                        or sparkle and slot.zone == "front" and self._dance_beam(frame, slot)):
                    animated_icons.update(range(start, len(marks)))
        for point, name in bag:
            if name is None:
                x, y = point
                tile = frame.crop((x - 19, y - 20, x + 16, y + 14))
                marks.append(cv2.resize(tile, (16, 12)).astype(np.int16))
        if tool:
            x, y = tool
            marks.append(cv2.resize(frame.crop((x + 6, y + 4, x + 41, y + 39)), (16, 12)).astype(np.int16))
        return inputs, marks, animated_icons

    def _firefly_assets(self, frame, board):
        economy_only = self.equipment_economy_stage == board.stage
        self.equipment_economy_stage = None
        updated = self._use_firefly_consumable(frame, board)
        if updated is not None:
            self.firefly_equipment_state = None
            return updated, True
        # 低星已卸装，先完成两步同名换人，避免裸装的旧角色再把装备穿回去。
        if self._ready_star_swap(board):
            return frame, False
        bag, tool = tuple(frame.visible_inventory_equipment()), frame.disassembly_tool()
        state = self._firefly_equipment_state(frame, board, bag, tool)
        previous = self.firefly_equipment_state
        if previous and previous[0] == state[0] and len(state[1]) == len(previous[1]):
            animated = state[2] | previous[2] if economy_only else set()
            if all(self._same_gear_marks((a,), (b,), i in animated)
                   for i, (a, b) in enumerate(zip(state[1], previous[1]))):
                return frame, False
        self.firefly_equipment_state = None
        self.checking_firefly_assets = True
        try:
            if bag or tool or (any(s.unit and s.unit.name == "雪衣"
                    and s.unit.equipment in (0, 1, 2) for s in board.field)
                    and any(s.zone == "bench" and s.unit and s.unit.name in XUEYI_REPLACEMENTS
                            and s.unit.removable_equipment for s in board.slots)):
                frame = self._equip(frame, board)
                if frame.page == Page.BOARD and frame.stage == board.stage:
                    frame = self._equip_wealth_gem(frame, board)
                if frame.page == Page.BOARD and frame.stage == board.stage and frame.disassembly_tool():
                    frame = self._reclaim_bench_gear(frame, board)
                if frame.page == Page.BOARD and frame.stage == board.final_node and frame.visible_inventory_equipment():
                    frame = self._distribute_final_inventory(frame, board)
        except FireflyAssetChanged as receipt:
            return receipt.frame, True
        finally:
            self.checking_firefly_assets = False
        if frame.page == Page.BOARD and frame.stage == board.stage:
            if frame.visible_inventory_equipment() != bag:
                # 确认动画使读数迟到时也重排队列，继续处理新成装和余料。
                return frame, True
            self.firefly_equipment_state = state
        return frame, False

    def _prepare(self, frame):
        stage = frame.stage
        if self.lineup and self.lineup.core == "流萤" and frame.synthesis_buttons:
            frame = self._cancel_synthesis(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
        if stage and self.pointer_parked_stage != stage:
            self._park_pointer(stage)
        frame = self._settle_board(frame)
        if frame.page != Page.BOARD or frame.stage != stage:
            return frame
        self._check_opening_affixes(frame)
        if frame.halo_preview():
            # 从光环临时返回的预览棋盘会锁住商店，先恢复主角选择。正常准备页仍先运营。
            frame, board = self._read_board(frame, front_only=not (frame.stage or "").startswith("2-"))
            return self._enter_halo(frame, board) if board is not None else frame
        self._run_log.restrictions_changed(stage, {str(k[1:]): "本节点暂缓" for k in self.deferred_operations if k[0] == stage})
        firefly_opening = self.lineup and self.lineup.core == "流萤" and stage in ("1-1", "1-2")
        reward_node = self.lineup and self.lineup.core == "流萤" and frame.active_reward_node
        if not self.held_deployment and reward_node and self._visible_reward_pickups(frame):
            frame, ready = self._collect_preparation_rewards(frame)
            if not ready or frame.page != Page.BOARD or frame.stage != stage:
                return frame
        if not self.held_deployment and not reward_node:
            frame, ready = self._collect_preparation_rewards(frame)
            if not ready or frame.page != Page.BOARD or frame.stage != stage:
                return frame
        if (not self.held_deployment and self.lineup and self.lineup.core == "流萤"
                and (stage, "开拓商店查看") not in self.deferred_operations):
            if self._rail_entry(frame):
                key = stage, "开拓商店查看"
                return self._click_to(frame, lambda f: ui.point(self._rail_entry(f)) if f.stage == stage else None,
                                      lambda f: (f.page == Page.RAIL_SHOP and f.stage == stage
                                                 or f.page == Page.CHOICE and key not in self.deferred_operations),
                                      "未打开开拓商店", seconds=5, attempts=1,
                                      before_click=lambda: self.deferred_operations.add(key))
        refreshes = self.stage_refreshes.get(stage, 0)
        shop_needed = True
        shop_space_checks = 0

        for _ in range(120 if self.lineup and self.lineup.core == "流萤" else 64 if self.lineup else 40):
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
            if (not self.held_deployment and not self.deployment_moves and (stage, "经验") not in self.deferred_operations
                    and board.exp and _level_nine_after_loss(board) and frame.find("购买经验", area=ui.BOARD_XP)
                    and self._can_buy_exp(board, frame.experience_cost)):
                # 先兑现新增人口，避免为让花火回场拆掉六击破，或把整级预算花在刷新上。
                if (stage, "升九提示") not in self.deferred_operations:
                    self.deferred_operations.add((stage, "升九提示"))
                    log.info(f"{stage} 近期战斗掉血，九人阵容已齐，先升九再补位，"
                             f"经验 {board.exp[0]}/{board.exp[1]}，金币 {board.gold}")
                frame = self._buy_exp(frame, board, frame.experience_cost)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if frame.capacity and frame.capacity[1] > board.capacity:
                    self.deferred_operations.discard((stage, "部署"))
                    shop_needed = True
                continue
            if board.core == "流萤" and not self.held_deployment:
                frame, changed = self._firefly_assets(frame, board)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if changed:
                    shop_needed = True
                    continue
            if board.core == "流萤" and not self.held_deployment and self.supply_for_sale:
                reserve_sustain = best_sustain(board)
                if reserve_sustain:
                    self.supply_for_sale.discard(reserve_sustain.unit.name)
                # 补给后的首个完整货架前清理未到账的候选，避免以后误卖同名新购角色。
                if all(not s.occupied or s.unit or s.blocked for s in board.slots):
                    self.supply_for_sale.intersection_update(s.unit.name for s in board.slots
                                                            if s.zone == "bench" and s.unit and s.unit.stars == 1)
                candidates = (s for s in board.slots if s.zone == "bench" and s.unit and s.unit.stars == 1
                              and not s.blocked and not s.unit.has_halo and s.unit.name in self.supply_for_sale
                              and s.unit.equipment is not None)
                sale = next(iter(self._reserve_sale_candidates(frame, candidates)), None)
                if sale:
                    frame, sold = self._sell_reserve(frame, sale, identified=True, retire_carry=True)
                    if sold:
                        self.supply_for_sale.discard(sale.unit.name)
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    if sold:
                        continue
            opening_reward = firefly_opening and frame.active_reward_node
            reward = board.core == "流萤" and (reward_node or frame.active_reward_node)
            reward_node = reward
            move = None
            preferred_healer = best_sustain(board)
            active_healers = {s.unit.name for s in board.field if s.unit and s.unit.name in board.sustain}
            support_waiting = reward and any(s.unit.name in {"花火", "翡翠"} for s in _bench_candidates(board))
            if (not reward or opening_reward or self.held_deployment
                    or support_waiting
                    or self._ready_star_swap(board)
                    or not active_healers or len(active_healers) > 1
                    or preferred_healer and preferred_healer.unit.name not in active_healers
               ) and (stage, "部署") not in self.deferred_operations:
                move = self._next_deployment(board)
            if self.held_deployment is not None and not self.deployment_moves:
                return self._recover_move(frame, board)
            if move:
                frame = self._deploy_move(frame, board, move)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if not board.has_bench_space and move[0].zone == "bench":
                    shop_needed = True
                continue
            if (stage, "备战腾位") not in self.deferred_operations:
                retired = self._reserve_sale_candidates(frame, retired_firefly_carries(board))
                if retired:
                    slot = retired[0]
                    frame = self._sell_for_space(frame, slot, identified=True, retire_carry=True)
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    shop_needed = True
                    continue
            if board.core == "流萤":
                if (stage, "备战腾位") not in self.deferred_operations:
                    surplus = self._reserve_sale_candidates(frame, surplus_support_copies(board))
                    if surplus:
                        frame = self._sell_for_space(frame, surplus[0], identified=True)
                        if frame.page != Page.BOARD or frame.stage != stage:
                            return frame
                        shop_needed = True
                        continue
                catalog = self.shop_catalog
                known = catalog is not None and catalog.stage == stage
                buy = shop_purchase(board, catalog.offers) if known else None
                if (known and not buy and not board.has_bench_space and board.gold
                        and (stage, "备战腾位") not in self.deferred_operations):
                    safe = (s for s in off_roster_bench(board)
                            if not s.unit.has_halo and s.unit.name not in board.sustain)
                    for spare in self._reserve_sale_candidates(frame, safe):
                        freed = replace(board, slots=tuple(replace(s, unit=None, occupied=False) if s == spare else s
                                                           for s in board.slots))
                        if shop_purchase(freed, catalog.offers):
                            frame = self._sell_for_space(frame, spare, identified=True)
                            if frame.page != Page.BOARD or frame.stage != stage:
                                return frame
                            break
                    else:
                        spare = None
                    if spare is not None:
                        continue
            if reward:
                names = {s.unit.name for s in board.field if s.unit}
                bonds = opening_bonds(names)
                if (shop_needed and (not known or buy) and board.gold
                        and (stage, "商店") not in self.deferred_operations):
                    frame, refreshes, shop_needed = self._shop(frame, board, refreshes, natural_only=True)
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    if shop_needed or (not known and not board.has_bench_space
                                       and self.shop_catalog and self.shop_catalog.stage == stage):
                        shop_needed = True
                        continue
                frame = self._equip_wealth_gem(frame, board)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                log.info(f"{stage} 奖励战出战：{board.used}/{board.capacity}，阵容{'、'.join(sorted(names))}，"
                         f"已激活羁绊{'、'.join(bonds) or '无'}，保留 {board.gold} 金")
                return self._advance_reward_node(frame)
            # 阵容外的卡不占备战席：部署已先用它们补满空位，其余立即出售（第一位面留一张过渡卡）。
            expansion_price = (frame.experience_cost if board.core == "流萤"
                               and (stage, "经验") not in self.deferred_operations
                               and frame.find("购买经验", area=ui.BOARD_XP) else None)
            if (stage, "备战腾位") not in self.deferred_operations and (
                    outsiders := self._reserve_sale_candidates(frame, off_roster_bench(
                        board, expansion_price=expansion_price))):
                slot = outsiders[0]
                log.debug(f"{stage}备战席的{slot.unit.name}不在阵容内，出售腾出备战位")
                frame = self._sell_for_space(frame, slot, identified=True)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = True
                continue
            if (stage, "拆装") not in self.deferred_operations:
                disassembled = self._disassemble_for_upgrade(frame, board)
                if disassembled is not None:
                    frame = disassembled
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    continue
            price = frame.experience_cost
            can_merge = board.lineup and has_merge_pair(board)
            if ((stage, "备战腾位") not in self.deferred_operations and shop_space_checks < 2
                    and (not shop_needed or not can_merge) and self._should_make_shop_space(board)):
                shop_space_checks += 1
                empty = len(board.empty_bench)
                frame = self._free_reward_slot(frame, optional=True, minimum_free=empty + 1)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if sum(not s.occupied and not s.blocked for s in frame.bench_slots()) > empty:
                    shop_needed = True
                    continue
            if ((stage, "商店") not in self.deferred_operations and (shop_needed or board.core == "流萤") and board.gold is not None
                    and (board.gold > 0 or board.lineup) and (board.has_bench_space or can_merge or board.core == "流萤" and self.shop_catalog is None)
                    and self._shop_needs_visit(board, refreshes, price)):
                frame, refreshes, bought = self._shop(frame, board, refreshes, experience_price=price)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = bought
                if (bought or board.core != "流萤" or not board.has_bench_space and not known
                        and self.shop_catalog and self.shop_catalog.stage == stage):
                    continue
            if ((stage, "经验") not in self.deferred_operations and frame.find("购买经验", area=ui.BOARD_XP)
                    and self._can_buy_exp(board, price)):
                frame = self._buy_exp(frame, board, price)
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
            if (stage.startswith("3-") and stage != board.final_node and one_loss_from_exit(board)
                    and not frame.active_reward_node):
                frame, changed = self._equip_last_material(frame, board)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if changed:
                    continue
            break
        else:
            raise CurrencyWarsUnavailable(f"{stage} 备战达到操作上限，已停止并保留棋盘")

        if board.lineup and board.core == "流萤":
            names = "、".join(f"{slot.unit.name}{slot.unit.stars or '?'}星" for slot in board.field if slot.unit)
            break_count = len({s.unit.name for s in board.field if s.unit} & FIREFLY_BREAK)
            log.info(f"{stage} 流萤出战前：生命 {board.hp}，金币 {board.gold}，商店等级 {board.level}，"
                     f"上阵 {board.used}/{board.capacity}，已识别原生击破 {break_count} 人，阵容 {names}")
        return self._finish_preparation(frame, board)

    def _finish_preparation(self, frame, board):
        stage = board.stage
        if board.core == "流萤" and board.cheer_active:
            backs = sum(s.zone == "back" for s in board.field)
            log.info(f"{stage} 应援团出战核对：后台 {backs}/4")
        if board.core != "流萤":
            frame = self._equip(frame, board)
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame
        if board.core == "流萤" and stage.startswith("2-") and not frame.active_reward_node:
            log.info(f"{stage} 生存装备：{self.survival_holder or '本节点未确认，下个节点继续找材料或成装'}")
        fight = frame.board_advance
        if fight is None or (fight.text == "出战" and not board.front_count):
            raise CurrencyWarsActionUnready("备战结束时未确认可推进按钮或前台角色")
        if fight.text == "出战" and board.used > board.capacity:
            raise CurrencyWarsActionUnready("部署人数仍超过上限")
        if fight.text == "选择主角":
            return self._enter_halo(frame, board)
        return self._advance_board(frame, fight)

    def _record_combat_health(self, frame):
        stage, before = self.last_combat_health
        hp = frame.squad_health
        if not frame.stage or stage == frame.stage:
            return
        self.last_combat_health = None
        damage = max(0, before - hp) if hp is not None else 0
        if damage:
            self.combat_losses.append(damage)
        else:
            self.combat_losses.clear()
        if self.last_board is not None:
            # 投资或补给可能先于下一次完整读盘弹出，使用刚结算的生命和净损失。
            self.last_board = replace(self.last_board, hp=hp, recent_loss=damage, consecutive_losses=len(self.combat_losses))
        if hp is not None:
            log.info(f"{stage} 战后生命 {before} → {hp}，连续净掉血 {len(self.combat_losses)} 场")

    def _mark_battle_entry(self):
        self._battle_entry_stage = self.frame.stage or self.last_result_stage or ""
        log.info(f"{self._battle_entry_stage} [出战输入] 已请求推进当前节点")
        if self.lineup and self.lineup.core == "流萤" and self.frame.page == Page.BOARD:
            self.supply_finishing_items = self._supply_finishers(self.frame)
            if self.frame.active_reward_node:
                return
            hp = self.frame.squad_health
            if hp is None or not self.frame.stage:
                self.last_combat_health = None
                self.combat_losses.clear()
            else:
                self.last_combat_health = self.frame.stage, hp

    def _read_blade_gear(self, frame, core):
        return self._read_firefly_gear(frame, core)

    @staticmethod
    def _can_restore_blade_item(item):
        return item in FIREFLY_GOAL_GEAR

    def _restore_blade_gear(self, frame, board, core, remaining, item):
        return self._distribute_equipment(frame, board, core=core, worn_names=remaining, only_items=(item,))

    def _advance_board(self, frame, fight):
        stage = frame.stage
        if (self.lineup and self.lineup.core == "流萤" and (stage, "晶矿") in self.deferred_operations
                and (stage, "金球复查") not in self.deferred_operations and frame.large_gold_orbs
                and any(not slot.occupied and not slot.blocked for slot in frame.bench_slots())):
            self.deferred_operations.add((stage, "金球复查"))
            self.deferred_operations.discard((stage, "晶矿"))
            log.info(f"{stage} 出战前仍有大金球且备战席有空，按球心重新收取 {frame.large_gold_orbs}")
            updated, _ = self._collect_preparation_rewards(frame)
            return updated
        if self.lineup and self.lineup.core == "流萤" and fight.text == "出战":
            if self.held_deployment:
                raise CurrencyWarsUnavailable(f"{stage} 暂存角色尚未核实回场，停止出战")
            frame, checked = self._read_board(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
            if checked is None:
                raise CurrencyWarsReadTimeout("未读到开战前的生存位")
            if checked.used < checked.capacity and (failed := self._failed_moves(checked)):
                moves = deployment(checked)
                if moves and (moves[0][0].point, moves[0][1].point) in failed:
                    raise CurrencyWarsUnavailable(f"{stage} {moves[0][0].unit.name}补位仍未完成，停止出战并保留棋盘")
            while True:
                front = tuple(s for s in checked.slots if s.zone == "front")
                rear = tuple(s for s in checked.slots if s.zone == "back")
                moves = _front_vacancy_move(checked, front, rear)
                if not moves:
                    break
                count = checked.front_count
                source, target = moves[0]
                if (source.point, target.point) in self._failed_moves(checked):
                    raise CurrencyWarsUnavailable(f"{stage} 出战前补前台仍未完成，保留棋盘")
                frame = self._deploy_move(frame, checked, moves[0])
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                frame, checked = self._read_board(frame)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if checked is None or checked.front_count <= count:
                    raise CurrencyWarsReadTimeout(f"{stage} 出战前补前台未确认，已保留棋盘")
            healers = {s.unit.name for s in checked.field if not s.blocked and s.unit and s.unit.name in checked.sustain}
            early_node = firefly_sustain_optional(stage)
            if not healers and not early_node:
                retry = (stage, "生存出战复核")
                if retry not in self.deferred_operations:
                    self.deferred_operations.add(retry)
                    self.deferred_operations.discard((stage, "部署"))
                    self.deployment_history.clear()
                    if not checked.has_bench_space:
                        disposable = (slot for slot in off_roster_bench(checked)
                                      if not slot.unit.has_halo and slot.unit.name not in checked.sustain)
                        spare = next(iter(self._reserve_sale_candidates(frame, disposable)), None)
                        if spare:
                            return self._sell_for_space(frame, spare, identified=True)
                    if not any(u.name in checked.sustain for u in checked.units) and checked.has_bench_space:
                        frame, _, changed = self._shop(frame, checked, self.stage_refreshes.get(stage, 0),
                                                       natural_only=frame.active_reward_node, survival_only=True)
                        if changed:
                            self.deferred_operations.discard(retry)
                    return frame
                raise CurrencyWarsUnavailable(f"{stage} 已复核候补、自然商店及可用预算，仍无生存上场，已停在备战页")
            selected = best_sustain(checked)
            if selected and healers != {selected.unit.name}:
                retry = (stage, "单生存上场复核")
                if retry not in self.deferred_operations:
                    self.deferred_operations.add(retry)
                    self.deferred_operations.discard((stage, "部署"))
                    self.deployment_history.clear()
                    return frame
                raise CurrencyWarsUnavailable(f"{stage} 单生存布阵未完成，目标{selected.unit.name}，"
                                              f"当前上阵{'、'.join(sorted(healers))}，已停止出战")
            if updated := self._check_blade_empowerment(frame, checked):
                return updated
            if healers:
                log.info(f"{stage} 生存出战核对：{'、'.join(sorted(healers))}")
            else:
                log.info(f"{stage} 第一位面过渡，无生存位可出战；从 1-7 开始核实场上生存")

        def advance(f):
            button = f.board_advance
            return button.point if button is not None and button.text == fight.text else None

        return self._click_to(
            frame, advance,
            lambda f: f.page in PLAY_PAGES | {Page.CONFIRM_FIGHT}
            and (f.page != Page.BOARD and (f.page != Page.SHOP or self.default_strategy)
                 or f.stage != stage),
            f"点击{fight.text}后未确认离开当前备战节点", seconds=22, attempts=2,
            before_click=self._mark_battle_entry if fight.text == "出战" or fight.text.startswith("跳过") else None,
        )

    def _advance_reward_node(self, frame):
        if frame.page != Page.BOARD:
            return frame
        if frame.shop_open:
            return self._close_shop(frame)
        if self._visible_reward_pickups(frame):
            updated, ready = self._collect_preparation_rewards(frame)
            if not ready or updated is not frame:
                return updated
        fight = frame.board_advance
        if fight is None:
            raise CurrencyWarsActionUnready("奖励节点未识别到推进按钮")
        if fight.text == "出战" and self._deployment_blocks_fight(frame):
            raise CurrencyWarsUnavailable(f"{frame.stage} 前台或上阵人数未满足出战条件，已停止备战")
        if fight.text == "选择主角" or frame.halo_preview():
            frame, board = self._read_board(frame, front_only=not (frame.stage or "").startswith("2-"))
            return self._enter_halo(frame, board) if board is not None else frame
        return self._advance_board(frame, fight)

    def _firefly_investment_fit(self, effect, stage):
        board = self.last_board
        stage = stage or self.last_result_stage or (board.stage if board else None) or "1-1"
        return investment_fit(effect, stage, board, BOSS_STAGES[self.mode])

    def _supply_finishers(self, frame):
        # 补给页看不到背包。用出战前同一张棋盘核实已穿件、材料和换装次数。
        board = self.last_board
        if board is None or board.stage != frame.stage or not self.firefly_worn_check:
            return frozenset()
        fly = next((s for s in board.field if s.zone == "front" and not s.blocked and s.unit and s.unit.name == "流萤"), None)
        count = frame.card_equipment(fly) if fly else None
        if count not in (2, 3):
            return frozenset()
        if count == 3 and not ((tool := frame.disassembly_tool()) and (frame.wrench_charges(tool) or 0) > 0):
            return frozenset()
        worn = self._cached_firefly_gear(frame, fly, count, self._gear_icon_marks(frame, fly, count))
        if not worn:
            return frozenset()
        missing = Counter(("反重力皮靴", "反重力皮靴", "光速螺旋桨")) - Counter(worn)
        if missing.total() != 1:
            return frozenset()
        goal = next(iter(missing))
        bag = frame.visible_inventory_equipment()
        if goal in available_firefly_goals(bag):
            return frozenset()
        return frozenset({goal} | {part for part in FIREFLY_MATERIALS for _, owned in bag
                                   if owned in FIREFLY_MATERIALS and RECIPES.get(frozenset((part, owned))) == goal})

    def _firefly_supply(self, frame):
        board = self.last_board
        def priority(card):
            label, item, _ = card
            name = label.text
            need = firefly_supply_need(board, name)
            fee = SUPPLY_COST.get(name, 0)
            premium = name in ("雪衣", "翡翠") and fee == 5
            items = item.split("、")
            finishes_set = not self.supply_finishing_items.isdisjoint(items)
            return finishes_set, premium, premium and name == "雪衣", "轮滑鞋" in items, need, fee, -label.point[0]

        cards = (card for card in firefly_supply_cards(frame, self.supply_layout) if card[0].text not in SPECIAL)
        return [card[0] for card in sorted(cards, key=priority, reverse=True)]

    def _should_refresh_firefly_supply(self, _frame, cards):
        board = self.last_board
        if board and _dahlia_count(board) in (2, 8) and any(label.text == "大丽花" for label, _, _ in cards):
            return False
        if board and _first_plane(board) and board.recent_loss and any(label.text == board.core for label, _, _ in cards):
            copies = _owned(board, board.core)
            if not copies or not board.core_upgraded and _merge_ready(copies):
                # 前一战已掉血，首张流萤或当场能合二星的流萤有确定收益。
                return False
        return not any(label.text in {"雪衣", "翡翠"} or "轮滑鞋" in item.split("、")
                       or not self.supply_finishing_items.isdisjoint(item.split("、")) for label, item, _ in cards)

    def _remember_supply_sale(self, frame, x):
        if not self.lineup or self.lineup.core != "流萤" or self.last_board is None:
            return
        owned = {u.name for u in self.last_board.units}
        for label, item, _ in firefly_supply_cards(frame, self.supply_layout):
            if (label.point[0] == x and label.text not in owned and label.text not in {"雪衣", "翡翠"}
                    and label.text not in SPECIAL and not firefly_supply_need(self.last_board, label.text)):
                self.supply_for_sale.add(label.text)
                log.info(f"补给拟回收{label.text}（{SUPPLY_COST.get(label.text, '?')}费，{item or '装备待核'}）")
                return

    def _choice_option(self, frame, *, token_loadout=None):
        title = frame.choice

        def reward(name, area):
            matches = [card for card in frame.reward_texts(area) if card.text == name]
            return matches[0] if len(matches) == 1 else None

        if token_loadout and title in ITEM_CHOICES:
            board, target, worn = token_loadout
            names = tuple(dict.fromkeys((*FIREFLY_ITEMS, *OBSERVED_ITEMS)))
            options = []
            for name in names:
                if label := reward(name, (230, 220, 1750, 839)):
                    label = ui.reward_equipment_label(label, title)
                    score = equipment_score(board, EquipmentOption(target, Equipment(label.text), worn))
                    options.append((score, label))
            if options:
                return max(options, key=lambda option: option[0])[1]
        labels = frame.texts((200, 220, 1735, 835))
        priorities = () if self.default_strategy or self.lineup is None else self.lineup.preferences
        investment = title == "投资环境" or title in ui.INVESTMENT_CHOICES
        blocked_columns = self._blacklisted_investment_columns(frame) if investment else set()
        catalog_first = investment and (
            self.default_strategy or cfg.get_value("currencywars_investment_priority", "strategy") == "catalog"
        )
        uncollected = frame.uncollected_investment_columns - blocked_columns if catalog_first else ()
        environments = ()
        preferred_environment = None
        if title == "补给阶段":
            if self.lineup and self.lineup.core == "流萤":
                return next(iter(self._firefly_supply(frame)), None)
            eligible = [card for card in firefly_supply_cards(frame, self.supply_layout) if card[0].text not in SPECIAL
                        and (self.default_strategy or card[1] or card[0].text in priorities)]
            if self.default_strategy and (self.last_board is None or not self.last_board.front_count):
                eligible = [card for card in eligible if card[2]] or eligible
            best = min(eligible, key=lambda card: (
                priorities.index(card[0].text) if card[0].text in priorities else len(priorities),
                SUPPLY_ITEMS.index(card[1]) if card[1] in SUPPLY_ITEMS else len(SUPPLY_ITEMS),
                not card[2], card[0].point[0],
            ), default=None)
            return best[0] if best else None
        if title == "投资环境":
            environments = NEUTRAL_ENVIRONMENTS
            if self.default_strategy:
                environments = ("增发货币", "人身意外险", "蓝钻贵族", "连击概念股", "能量概念股")
            if self.lineup:
                environments = ("连击概念股", "人才下沉", "青梅牛马", "银·金·彩", "头彩",
                                "长线利好", "增发货币", "人身意外险")
            if self.lineup and self.lineup.core == "流萤":
                environments = ()  # 所有可读候选在下面逐栏比较实际收益。
            for name in environments:
                candidate = frame.find(name, area=(210, 360, 1720, 420))
                if candidate and min(range(3), key=lambda i: abs(ui.INVESTMENT_CENTERS[i] - candidate.point[0])) not in blocked_columns:
                    preferred_environment = candidate
                    if not uncollected:
                        return preferred_environment
                    break
        if title in ("请选择主角", "选择主角") and not self.default_strategy:
            for name in (self.lineup.front if self.lineup else ()):
                if label := frame.find(name, area=(350, 235, 1615, 795)):
                    return label
        if title == "遭遇节点":
            levels = frame.encounter_levels
            if len(levels) == len(ui.ENCOUNTER_CENTERS) or any(level == 1 for level, _ in levels):
                return min(levels, key=lambda option: (option[0], option[1].point[0]))[1]
            return None
        if title in ui.RECRUIT_CHOICES or title and title == frame.priced_recruitment:
            sustain = FIREFLY_SUSTAIN if self.lineup and self.lineup.core == "流萤" else SUSTAIN
            best = best_sustain(self.last_board) if self.last_board else None
            return min(frame.recruitment_cards, key=lambda label: (
                label.text in SPECIAL,
                bool(best and label.text in sustain and label.text != best.unit.name
                     and sustain_priority(label.text) <= sustain_priority(best.unit.name)),
                priorities.index(label.text) if label.text in priorities else len(priorities),
                label.text not in sustain, self._pending_recruits[self._card_name(label.text)], label.point[0],
            ), default=None)
        if title in REWARD_CHOICES:
            if title == "星徽秘典":
                emblems = [label for label in frame.item_cards() if label.text.endswith("星徽")]
                order = (*self.lineup.emblems, *EMBLEM_PREFERENCES) if self.lineup else EMBLEM_PREFERENCES
                if self.lineup and self.lineup.core == "流萤":
                    order = tuple(name for name in order if name != "连击星徽")
                return min(emblems, key=lambda label: (
                    order.index(label.text) if label.text in order else len(order), label.point[0]
                ), default=None)
            area = ui.ITEM_CARD_NAMES if title in (ui.EQUIPMENT_REWARD, ui.AHA_EQUIPMENT_REWARD) else (230, 220, 1750, 839)
            items = FIREFLY_ITEMS if self.lineup and self.lineup.core == "流萤" else ()
            if items and (frame.stage or self.last_result_stage or "").startswith("2-") and not self.survival_holder:
                missing = "光能电池" if "生命之花" in self.box_materials else "生命之花"
                items = (*SURVIVAL_GEAR, "轮滑鞋", missing, "生命之花", "和平手枪", "量产型装甲", *items)
            if items and self.box_wants_drill and title in ui.WEAPON_BOXES:
                items = ("光速螺旋桨", "以太钻头", *items)
            for name in (*priorities, *items, *SUPPLY_ITEMS):
                for candidate in (name, name + "·特权") if name + "·特权" in ui.EQUIPMENT_PRIVILEGED else (name,):
                    if label := reward(candidate, area):
                        return ui.reward_equipment_label(label, title)
            if title in ITEM_CHOICES:
                card = next(iter(frame.item_cards()), None)
                return ui.reward_equipment_label(card, title) if card else None

        # 对可选说明逐栏检查；拿不到完整效果时等候可识别选项。
        # 主要匹配显式收益，排除涉及放弃、支付或替换角色的效果。
        scores = []
        catalog_scores = []
        columns = ((195, 700), (700, 1225), (1225, 1740))
        groups = frame.investment_groups if investment else ((0,), (1,), (2,))
        for group in groups:
            if group[0] in blocked_columns:
                continue
            if investment:
                card_effects, costs, _, _ = self._investment_effects(frame, group)
                effect = "。".join(card_effects)
            else:
                left, right = columns[group[0]]
                column = [label for label in labels if left <= label.point[0] < right]
                effect = "".join(label.text for label in column)
            cost_text = effect
            if investment and self.lineup and self.lineup.core == "流萤":
                cost_text = "。".join(investment_cost_text(text) for text in costs)
            cost_text = cost_text.replace("消耗品", "").replace("未损失小队生命值", "")
            lower_difficulty = self.lineup is not None and re.search(r"敌人难度降低[1-9]", effect)
            if lower_difficulty:
                cost_text = cost_text.replace("敌人难度降低", "")
            if any(risk in cost_text for risk in EVENT_RISKS):
                continue
            restricted = any(text in effect for text in INVESTMENT_RESTRICTIONS)
            if self.lineup and restricted:
                continue
            score = sum(word in effect for word in SAFE_BENEFITS)
            if self.lineup:
                score += self._investment_value(effect)
                if self.lineup.core == "流萤":
                    if investment:
                        score += sum(self._firefly_investment_fit(text, frame.stage)[0] for text in card_effects)
                    score += 14 * any(word in effect for word in ("好运来", "轮滑鞋", "反重力皮靴"))
                    score += 8 * any(word in effect for word in ("武装箱", "2费角色", "击破星徽", "击破效率", "削韧"))
                else:
                    score += 9 * any(word in effect for word in ("超光速提拔", "脱颖而出", "1费角色升星", "1费角色获得"))
                emblem = "击破星徽" if self.lineup.core == "流萤" else "连击星徽"
                score += 5 * any(word in effect for word in (emblem, "免费刷新", "初始能量", "小小巨人星徽"))
                score += 4 * any(word in effect for word in ("武装箱", "进阶装备", "立刻获得", "立即获得"))
            score += 2 * any(word in effect for word in ("伤害增幅", "恢复能量", "速度增幅提高"))
            score += 3 * bool(re.search(
                r"我方(?:小队|全体|角色|队友)(?:均|额外|立即|将)?(?:恢复|回复|获得)[^，。！？；]{0,20}能量", effect
            ))
            score += bool(re.search(r"获得(?:\d+|[一二两三四五六七八九十]+)(个|件|金币)", effect))
            score += 3 * any(name in effect for name in priorities)
            readable_firefly_group = (investment and self.lineup and self.lineup.core == "流萤"
                                      and all(frame.investment_card_title(index) for index in group))
            if score or readable_firefly_group:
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
        if catalog_scores:
            return max(catalog_scores, key=lambda option: option[:2])[2]
        return preferred_environment or max(scores, key=lambda option: option[0], default=(0, None))[1]

    def _refresh_unusable_investments(self, frame):
        kind = frame.choice
        key = frame.stage or self.last_result_stage, "投资刷新"
        if key in self.deferred_operations:
            return frame
        refresh_points = frame.investment_refresh_points
        # Only spend the free quota visibly present on this catalog. Each click needs a receipt.
        pending = [(group, point) for group, point in zip(frame.investment_groups, refresh_points)
                   for _ in range(frame.investment_refresh_count(point) or 0)]
        independent = ((0,), (1,), (2,))
        compare_alternatives = (
            pending and kind in ui.INVESTMENT_CHOICES and self.lineup and self.lineup.core == "流萤"
            and not self.default_strategy and cfg.get_value("currencywars_investment_priority", "strategy") == "strategy"
            and frame.investment_groups == independent and len(set(refresh_points)) == 3
            and self._choice_option(frame) is not None
        )

        def eligible_groups(f):
            if f.investment_refresh_points != refresh_points or f.investment_confirm(enabled_only=True):
                return ()
            best = self._choice_option(f)
            if not best:
                return () if compare_alternatives else f.investment_groups
            if compare_alternatives and f.investment_groups == independent:
                protected = [group for group in independent if f.investment_card_title(group[0]) == best]
                if len(protected) == 1:
                    return tuple(group for group in independent if group != protected[0])
            return ()

        while pending:
            eligible = eligible_groups(frame)
            candidate = next((entry for entry in pending if entry[0] in eligible), None)
            if not candidate:
                break
            pending.remove(candidate)
            group, point = candidate
            titles = frame.investment_titles()
            quota = frame.investment_refresh_count(point)
            if not all(titles) or not quota:
                continue
            issued = False

            def available(f):
                if (f.choice == kind and f.investment_refresh_points == refresh_points
                        and f.investment_titles() == titles and f.investment_refresh_count(point) == quota
                        and group in eligible_groups(f)):
                    return (point,)
                return None

            def mark_refresh():
                nonlocal issued
                issued = True

            def send(f, target, *, mark_sent):
                return self._tap(f, target, mark_sent=mark_sent, before_click=mark_refresh)

            last_titles = None
            titles_since = 0.0

            def changed(f):
                nonlocal last_titles, titles_since
                if f.page != Page.CHOICE or f.choice != kind:
                    return False
                if not issued:
                    return group not in eligible_groups(f)
                if f.investment_refresh_points != refresh_points or f.investment_refresh_count(point) != quota - 1:
                    return False
                current = f.investment_titles()
                if any(not resolve_investment(current[i] or "") for i in group):
                    last_titles = None
                    return False
                if compare_alternatives:
                    if any(current[i] != titles[i] for i in range(len(titles)) if i not in group):
                        return False
                    # 翻牌中的「全武」随后才补成「全武行」，下一栏要以稳定的卡名重新评分。
                    if current != last_titles:
                        last_titles, titles_since = current, time.monotonic()
                        return False
                    if time.monotonic() - titles_since < 0.6:
                        return False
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
                log.info(f"已确认投资卡免费刷新（{quota} → {quota - 1}）：{before} → {after}")
        return frame

    def _refresh_opening_environment(self, frame):
        key = "1-1", "投资环境免费重选"
        titles = frame.investment_titles()
        if (key in self.deferred_operations or not reroll_opening_environments(titles)
                or frame.investment_confirm(enabled_only=True)):
            return frame
        remaining = frame.environment_refresh_remaining
        if not remaining:
            return frame

        def available(f):
            if (f.page == Page.CHOICE and f.choice == "投资环境" and f.investment_titles() == titles
                    and f.environment_refresh_remaining == remaining and not f.investment_confirm(enabled_only=True)):
                return (672, 984)

        def changed(f):
            if f.page != Page.CHOICE or f.choice != "投资环境":
                return False
            current = f.investment_titles()
            return (all(resolve_environment(name or "") for name in current)
                    and current != titles and f.environment_refresh_remaining == remaining - 1)

        fresh = self._click_to(frame, available, changed, "未确认投资环境整排免费重选",
                               seconds=8, attempts=1, before_click=lambda: self.deferred_operations.add(key))
        log.info(f"投资环境免费重选 {remaining} → {fresh.environment_refresh_remaining}，"
                 f"{'、'.join(titles)} → {'、'.join(fresh.investment_titles())}")
        return fresh

    def _choose_investment(self, frame):
        title = frame.choice
        if (title == "投资环境" and self.lineup and self.lineup.core == "流萤" and not self.default_strategy
                and cfg.get_value("currencywars_investment_priority", "strategy") == "strategy"):
            frame = self._refresh_opening_environment(frame)
            if frame.page != Page.CHOICE or frame.choice != title:
                return frame
        if title in ui.INVESTMENT_CHOICES and not self.default_strategy:
            frame = self._refresh_unusable_investments(frame)
            if frame.page != Page.CHOICE or frame.choice != title:
                return frame
        stage = frame.stage
        submitted_frame = None
        submitted_titles = ()
        clicked_from_disabled = None
        previous_titles = None
        firefly = self.lineup and self.lineup.core == "流萤"
        def same_investment(f):
            return f.page == Page.CHOICE and f.choice == title and (stage is None or f.stage in (None, stage))

        def group_at(f, x):
            column = min(range(3), key=lambda i: abs(f.investment_card_point(i)[0] - x))
            return next(group for group in f.investment_groups if column in group)

        def option(f, _):
            nonlocal clicked_from_disabled
            if previous_titles is not None:
                return None
            if candidate := self._choice_option(f):
                if firefly:
                    clicked_from_disabled = None if f.investment_confirm(enabled_only=True) else group_at(f, candidate.point[0])
                return candidate
            if firefly:
                return None
            blocked = self._blacklisted_investment_columns(f)
            for column in (1, 0, 2):
                if column not in blocked:
                    return ui.Label("投资卡牌", f.investment_card_point(column))
            return None

        def remember_confirmation(f):
            nonlocal submitted_frame, submitted_titles
            submitted_frame = f
            submitted_titles = f.investment_titles()
            if firefly:
                notes = []
                for col, name in enumerate(submitted_titles):
                    effect = "".join(label.text for label in f.investment_card_texts(col))
                    _, reason = self._firefly_investment_fit(effect, stage)
                    notes.append(f"{name or '未识别'}（{reason}）" if reason else name or "未识别")
                log.info(f"{title}候选：" + "、".join(notes))

        def enabled_confirmation(f):
            return f.investment_confirm(enabled_only=True) if previous_titles is None else None

        def confirm(f):
            if button := enabled_confirmation(f):
                return button.point

        def ready_to_submit(f):
            if not enabled_confirmation(f):
                return False
            if not firefly:
                return True
            candidate = self._choice_option(f)
            if candidate is None:
                return False
            return selection_matches(f, candidate)

        def selection_matches(f, candidate):
            group = group_at(f, candidate.point[0])
            chosen = f.investment_selected_column()
            if chosen is not None:
                return chosen in group
            return clicked_from_disabled == group and bool(f.investment_confirm(enabled_only=True))

        def finished(result):
            if firefly and submitted_frame is not None:
                col = submitted_frame.investment_selected_column()
                group = group_at(submitted_frame, submitted_frame.investment_card_point(col)[0]) if col is not None else clicked_from_disabled
                for index in group or ():
                    name = submitted_titles[index]
                    if name:
                        self.firefly_investments.add(name)
                        self._record_affix_change(name)
                        log.info(f"{title}已确认第 {index+1} 栏「{name}」，选择页面已推进")
            return result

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
            return finished(self._choose_single(
                frame, option, confirm, advanced, message, seconds=10, retry_after=4,
                ready_confirm=ready_to_submit, on_confirm=remember_confirmation,
                can_confirm=lambda f, c: not firefly or selection_matches(f, c),
            ))
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout):
            frame = self.frame
            if frame is None or not same_investment(frame):
                raise

        # A second catalog may still have been sliding in on the first read.
        if title in ui.INVESTMENT_CHOICES and not self.default_strategy and not self._choice_option(frame):
            frame = self._refresh_unusable_investments(frame)
            if not same_investment(frame):
                return frame

        log.warning(f"「{title}」常规点选未推进，改用固定卡位")
        next_column = 0

        def locate_fixed(f):
            if previous_titles is not None:
                return None
            if ready_to_submit(f):
                return enabled_confirmation(f).point, None
            if firefly:
                candidate = option(f, 0)
                if candidate is None:
                    return None
                col = group_at(f, candidate.point[0])[0]
                return f.investment_card_point(col), col
            blocked = self._blacklisted_investment_columns(f)
            for column in range(next_column, len(ui.INVESTMENT_CENTERS)):
                if column not in blocked:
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
            return finished(self._action(
                frame, locate_fixed, send_fixed, advanced, message, seconds=10,
                attempts=len(ui.INVESTMENT_CENTERS) + 3, track_control=False, same_view=same_investment,
            ))
        except (CurrencyWarsActionUnready, CurrencyWarsReceiptTimeout) as error:
            if self.frame is not None and same_investment(self.frame):
                raise CurrencyWarsPageBlocked(self.frame, f"「{title}」多次尝试后仍无法提交，已保留当前现场") from error
            raise

    def _prepare_encounter(self, frame):
        key = frame.stage or self.last_result_stage, "遭遇刷新"
        if (len(frame.encounter_levels) != len(ui.ENCOUNTER_CENTERS)
                or any(stars == 1 for stars, _ in frame.encounter_levels)
                or not frame.encounter_refresh_count or key in self.deferred_operations):
            return frame
        count = frame.encounter_refresh_count
        original = frame.encounter_levels
        refreshed = self._click_to(
            frame, lambda f: (671, 900) if f.choice == "遭遇节点" and f.encounter_levels == original
            and f.encounter_refresh_count == count else None,
            lambda f: f.page == Page.CHOICE and f.choice == "遭遇节点" and f.encounter_refresh_count == count - 1,
            "遭遇刷新未确认扣次", attempts=1, seconds=8,
        )
        self.deferred_operations.add(key)
        log.info(f"遭遇两张均非 1 星，已刷新一次，剩余次数 {count} → {count - 1}")
        return refreshed

    def _choose(self, frame, *, token_loadout=None):
        return self._reviewed_selection(frame, self._submit_choice, token_loadout=token_loadout)

    def _submit_choice(self, frame, *, token_loadout=None):
        title = frame.choice
        if title == ui.PRIVILEGE_CARD:
            return self._choose_s2_consumable_reward(frame)
        if title == "遭遇节点":
            refreshed = self._prepare_encounter(frame)
            if refreshed is not frame:
                # 刷新扣次已确认。下一步按新批次核对星标，不沿用旧候选。
                return refreshed
        supply_preferred = None
        offers = {}
        supply_centers = ()
        supply_layout = ()
        if title == "补给阶段":
            if frame.stage is not None:
                if self.supply_stage not in (None, frame.stage):
                    self._reset_supply()
                self.supply_stage = frame.stage
            self.supply_layout = frame.supply_layout or self.supply_layout
            supply_layout = self.supply_layout or ui.SUPPLY_CENTERS
            if self.lineup and self.lineup.core == "流萤":
                stage = self.supply_stage or self.last_result_stage
                frame = self._run_supply_refresh(frame, stage, supply_layout, read_cards=firefly_supply_cards,
                                                 should_refresh=self._should_refresh_firefly_supply)
                if frame.page != Page.CHOICE or frame.choice != title or frame.stage not in (None, stage):
                    return frame
                supply_layout = self.supply_layout or supply_layout
                offers = {label.point[0]: (label.text, item) for label, item, _ in firefly_supply_cards(frame, supply_layout)}
                ordered = [offers[label.point[0]] for label in self._firefly_supply(frame)]
                if ordered:
                    log.info("补给候选优先顺序：" + "、".join(f"{name}（{item or '装备未识别'}）" for name, item in ordered))
            count = frame.supply_selection()
            if count is not None:
                self.supply_required = count[1]
            if (self.supply_required is not None or self._supply_confirm(frame) is not None
                    or all(x in self.supply_attempted or frame.supply_card_selected(x) for x in supply_layout)):
                updated = self._choose_supply(frame, count, supply_layout)
                if offers and updated.page in ACTIVE_PAGES and updated.choice != title:
                    self._record_recruits(title, (offers[x][0] for x in self._supply_picks if x in offers))
                return updated
            supply_preferred = self._choice_option(frame)
            preferred_x = supply_preferred.point[0] if supply_preferred else 960
            supply_centers = tuple(sorted(supply_layout, key=lambda x: abs(x - preferred_x)))
        else:
            self._reset_supply()
        if title == "投资环境" or title in ui.INVESTMENT_CHOICES:
            stage = frame.stage or self.last_result_stage or "1-1"
            frame = self._review_investment_strategy(frame, stage, names_only=True)
            if frame.page != Page.CHOICE or frame.choice != title or frame.stage not in (None, stage):
                return frame
            return self._choose_investment(frame)
        equipment_reward = title == ui.EQUIPMENT_REWARD
        reward_choice = title in REWARD_CHOICES or frame.priced_recruitment is not None
        confirm_area, confirm_point = {
            "补给阶段": (ui.SUPPLY_CONFIRM, (1692, 984)),
            "遭遇节点": (ui.ENCOUNTER_CONFIRM, (1083, 900)),
        }.get(title, (ui.CHOICE_CONFIRM, None))

        def is_single_supply(f):
            count = f.supply_selection() if title == "补给阶段" else None
            if count is not None:
                self.supply_required = count[1]
            return title != "补给阶段" or self.supply_required in (None, 1)

        def option(f, attempt):
            if not is_single_supply(f) or title == "补给阶段" and f.supply_selection() == (1, 1):
                return None
            if title == "补给阶段":
                for x in supply_centers:
                    if x in self.supply_attempted or f.supply_card_selected(x):
                        continue
                    if supply_preferred is not None and x == supply_preferred.point[0]:
                        return supply_preferred
                    return ui.Label("补给卡片", (x, 566))
                return None
            chosen = self._choice_option(f, token_loadout=token_loadout) if token_loadout else self._choice_option(f)
            if chosen is not None:
                return chosen
            if title in ITEM_CHOICES:
                details = f.matching(("查看详情",), ui.ITEM_CARD_DETAILS)
                if details:
                    return ui.Label("详情上方的奖励", (min(details, key=lambda label: label.point[0]).point[0], 230))
            if title == "遭遇节点":
                return None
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
            if not is_single_supply(f):
                return None
            if title == "补给阶段" and (count := f.supply_selection()) is not None and count[0] != count[1]:
                return None
            button = f.find("确认", "确认选择", "选定", "选择", area=confirm_area)
            if button or reward_choice:
                return ui.point(button)
            if confirm_point is not None:
                return confirm_point
            if f.has("请选择1个", "请选择一个", area=ui.ITEM_SELECTION):
                return (960, 984)

        def advanced(f):
            return f.page in ACTIVE_PAGES and (
                f.page != Page.CHOICE or f.choice != title
                or title == "补给阶段" and f.supply_layout not in (None, supply_layout)
            )

        auto_claim = not equipment_reward and (title in ITEM_CHOICES or frame.priced_recruitment is not None)
        if (self.lineup and self.lineup.core == "流萤"
                and (title in ui.RECRUIT_CHOICES or frame.priced_recruitment is not None)):
            return self._choose_recruit(frame, option, None if auto_claim else confirm, advanced)

        selected_x = None

        def remember_supply(f, point):
            nonlocal selected_x
            selected_x = point[0]
            self._remember_supply_sale(f, selected_x)

        updated = self._choose_single(
            frame, option, None if auto_claim else confirm, advanced, f"「{title}」选择后未转场",
            ready_confirm=Frame.choice_confirm if equipment_reward else None,
            on_select=remember_supply if title == "补给阶段" else None,
        )
        if offers and updated.page in ACTIVE_PAGES and updated.choice != title:
            self._record_recruits(title, (offers[selected_x][0],) if selected_x in offers else ())
        return updated

    def _choose_supply(self, frame, count, layout):
        required, stage = self.supply_required, self.supply_stage

        def same_popup(f):
            return (f.page == Page.CHOICE and f.choice == "补给阶段"
                    and f.supply_layout in (None, layout)
                    and (not stage or not f.stage or f.stage == stage))

        def advanced(f):
            return f.page in ACTIVE_PAGES and not same_popup(f)

        def confirm(f):
            if button := self._supply_confirm(f, required):
                return (button.point,)

        def verified_selection(f):
            current = f.supply_selection()
            if current is None or required not in (None, current[1]) or current[0] >= current[1]:
                return None
            selected = frozenset(x for x in layout if f.supply_card_selected(x))
            return (current, selected) if len(selected) == current[0] else None

        choice = self._choice_option(frame) if not confirm(frame) else None
        preferred_x = choice.point[0] if choice else 960
        centers = sorted(layout, key=lambda x: abs(x - preferred_x))
        if self.lineup and self.lineup.core == "流萤" and not confirm(frame):
            ranked = [label.point[0] for label in self._firefly_supply(frame)]
            centers = [*ranked, *(x for x in centers if x not in ranked)]
        fresh_centers = iter(centers)
        rechecked = set()
        selection = None

        def retry_card(selected):
            # 对未操作过或操作时漏读计数的卡，只按复核结果补点一次。
            return next((x for x in centers if x not in selected and x not in rechecked
                         and self.supply_attempted.get(x) is None), None)

        def ready(f):
            nonlocal selection
            if advanced(f) or same_popup(f) and confirm(f):
                return True
            current = verified_selection(f) if same_popup(f) else None
            stable = current is not None and current == selection and retry_card(current[1]) is not None
            selection = current
            return stable

        while not confirm(frame):
            x = next((x for x in fresh_centers if x not in self.supply_attempted
                      and not frame.supply_card_selected(x)), None)
            selection = None
            if x is None:
                fresh = self._wait(ready, 12)
                if fresh is None:
                    message = ("暂未读到补给已选张数或可用确认按钮" if count is None
                               else f"补给已选择 {count[0]}/{required} 张，未达到确认要求")
                    raise CurrencyWarsPageBlocked(self.frame, f"多次复核补给后仍无法继续，保留当前现场：{message}")
                frame = fresh
                if not same_popup(frame):
                    return frame
                if confirm(frame):
                    break
                count, selected = selection
                self.supply_required = required = count[1]
                x = retry_card(selected)
                rechecked.add(x)

            sent = False
            sent_count = None

            def changed(f):
                if advanced(f):
                    return True
                if same_popup(f):
                    current = f.supply_selection()
                    return (current is not None and current != count
                            or current is None and (confirm(f) or f.supply_card_selected(x)))

            def available(f):
                current = f.supply_selection()
                if sent and (sent_count is None or current != sent_count):
                    return None
                if selection is not None and verified_selection(f) != selection:
                    return None
                if (not confirm(f) and not f.supply_card_selected(x)
                        and (current is None or current == count and current[0] < required)):
                    return ((x, 566),)

            def mark_card(f):
                nonlocal sent, sent_count
                sent = True
                sent_count = f.supply_selection()
                self.supply_attempted[x] = sent_count
                self._remember_supply_sale(f, x)

            def select(f, point, *, mark_sent):
                return self._tap(f, point, mark_sent=mark_sent, before_click=lambda: mark_card(f))

            frame = self._action(frame, available, select, changed, "补给卡片选择数量未变化",
                                 seconds=5, attempts=1 if selection is not None else 2,
                                 retry_after=4, same_view=same_popup)
            if not same_popup(frame):
                if sent and advanced(frame):
                    self._supply_picks.add(x)
                return frame
            current = frame.supply_selection()
            if frame.supply_card_selected(x) or (sent and current and sent_count and current[0] > sent_count[0]):
                self._supply_picks.add(x)
            if current is not None and current[1] != required:
                return frame
            if sent and count is not None and current is not None and current[0] < count[0]:
                # 接管时可能点到已选卡，只在计数核实减少后恢复这张卡。
                frame = self._action(
                    frame, lambda f: ((x, 566),) if f.supply_selection() == current else None, self._tap,
                    lambda f: advanced(f) or same_popup(f) and f.supply_selection() == count,
                    "补给已选卡未恢复", seconds=3, attempts=1, same_view=same_popup,
                )
                if not same_popup(frame):
                    return frame
            count = frame.supply_selection()

        self._supply_picks.update(x for x in layout if frame.supply_card_selected(x))
        return self._action(
            frame, confirm, self._tap, advanced, "补给选足后确认未转场", seconds=6, attempts=2, retry_after=4,
            same_view=same_popup,
        )

    def _select_halo_target(self, frame):
        selection = self.halo_candidate
        if selection.same_face(frame):
            return frame
        target, portrait = selection.cards[0]
        points = ui.HALO_FRONT
        index = target.index
        if target.zone == "back":
            index += len(points)
            points = (*points, *selection.rear_points)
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

        frame = self._expect(ready, 8, "未能核对主角选择页的前台角色")
        if frame.page != Page.HALO:
            return frame

        placed_target = False
        for attempt in range(2):
            if portrait_matches(frame):
                break
            if frame.halo_target_present():
                if placed_target and (self.default_strategy or target.unit is None):
                    break
                if target.unit is not None and (not self.default_strategy or not target.unit.name.endswith("格角色")):
                    frame, matches = self._inspect_halo_target(frame, target.unit.name)
                    if matches or (matches is None and placed_target and target.zone == "front"):
                        break
            if attempt:
                raise CurrencyWarsUnavailable(f"{frame.stage or self.last_result_stage} 光环详情未确认角色，已保留选择界面")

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

            frame = self._action(
                frame, lambda f: (source, ui.HALO_TARGET) if source_matches(f) else None,
                drag, placed, "主角光环未确认放入角色", seconds=8, attempts=3,
            )
            if frame.page != Page.HALO:
                return frame
        self.halo_candidate = replace(selection, selected_face=frame.crop(ui.HALO_TARGET_FACE).copy())
        return frame

    def _halo(self, frame):
        if self.halo_candidate is None:
            return self._return_halo_board(frame)
        if not self._same_halo_page(frame, self.halo_candidate.stage):
            self.halo_candidate = None
            return frame
        frame = self._select_halo_target(frame)
        if frame.page != Page.HALO:
            if frame.page not in (Page.HALO_DETAIL, Page.HALO_REPLACE):
                self.halo_candidate = None
            return frame
        selection = self.halo_candidate
        target, _ = selection.cards[0]

        halos = self.lineup.halos if self.lineup else ()
        firefly_team = self.lineup and self.lineup.core == "流萤"
        firefly_target = firefly_team and target.unit and target.unit.name == "流萤"
        strict_identity = (firefly_team and selection.stage.startswith("2-") and target.unit and
                           (target.unit.name == "雪衣" or firefly_target and (target.unit.has_halo or self.firefly_halo)))
        if strict_identity and frame.halo_portrait_scores((ui.HALO_TARGET,), selection.cards[0][1])[0] < ui.HALO_PORTRAIT_MIN_SCORE:
            frame, matches = self._inspect_halo_target(frame, target.unit.name)
            if frame.page != Page.HALO:
                return frame
            if matches is not True:
                raise CurrencyWarsPageBlocked(frame, f"{selection.stage} 无法核准中央角色为{target.unit.name}，保留光环选择")
        def choose_halo(frame, **kwargs):
            if firefly_team and target.unit:
                kwargs.update(break_dps=bool(firefly_target), firefly_holder=target.unit)
                if self.last_board:
                    board = self.last_board
                    kwargs["halo_board"] = board
                    kwargs["two_cost_stars"] = sum(slot.unit.stars or 0 for slot in board.field if slot.unit
                                                  and (slot.unit.cost or SUPPLY_COST.get(slot.unit.name)) == 2)
                    kwargs["safe_break_field"] = (board.hp is not None and board.hp >= 80 and board.recent_loss == 0
                                                  and len({s.unit.name for s in board.field if s.unit} & FIREFLY_BREAK) >= 4)
                    kwargs["one_cost_stacks"] = sum(1 + (slot.unit.stars == 3) for slot in self.last_board.field
                                                     if slot.unit and (slot.unit.cost or SUPPLY_COST.get(slot.unit.name)) == 1)
            return choose_halo_effect(frame, preferred=halos, **kwargs)

        stage = selection.stage

        def initial_choice(f):
            choice = choose_halo(f)
            if not choice and self.lineup:
                choice = choose_halo(f, allow_support=True)
            return choice

        def review(f):
            return self._review_halo(f, stage, lambda current: initial_choice(current) is None)

        frame = review(frame)
        if not self._same_halo_page(frame, stage):
            return frame
        full = (self.last_board is not None and self.last_board.stage == stage
                and self.last_board.used >= self.last_board.capacity)
        allowed = (0, 1)
        if self.default_strategy and full:
            allowed = tuple(i for i in allowed if frame.halo_title(i) != "高傲巨人")
        retry_refresh = (not self.default_strategy or not allowed) and (stage, "光环刷新") not in self.deferred_operations
        max_difficulty = 5 if (self.lineup is None and cfg.currencywars_rank_difficulty == "lowest"
                               and target.unit is not None and (target.unit.stars or 0) >= 2) else 0
        effect = initial_choice(frame)
        refresh_limit = DEFAULT_HALO_REFRESHES if self.default_strategy else (10 if self.lineup else 6)
        for attempt in range(refresh_limit):
            if firefly_team and target.unit:
                for column in (0, 1):
                    candidate = choose_halo(frame, allowed=(column,), allow_support=True)
                    rating = f"常规初选 {candidate[0]} 分" if candidate else "常规初选排除"
                    log.info(f"{selection.stage} {target.unit.name}光环第 {column + 1} 栏："
                             f"{frame.halo_title(column) or '词条未识别'}（{rating}）")
            index = attempt % 2
            if not retry_refresh:
                break
            refresh = self._halo_refresh_quote(frame)
            if effect:
                if (not firefly_team or refresh is None or effect[0] >= 80 or attempt >= 2
                        or not resolve_halo(frame.halo_title(1 - effect[1]) or "")):
                    break
                cost, remaining = refresh
                gold = frame.halo_gold
                # 固定保留当前较佳一栏，只换另一栏。留住利息档和本轮已能支付的人口预算。
                if cost > 0:
                    if attempt or cost > 1 or gold is None or gold < 15 or gold // 10 != (gold - cost) // 10:
                        break
                    if (self.last_board and should_buy_exp(self.last_board, 4)):
                        break
                index = 1 - effect[1]
            else:
                titles = [frame.halo_title(i) for i in (0, 1)]
                unknown = [i for i, title in enumerate(titles) if title and not resolve_halo(title)]
                if len(unknown) == 1:
                    index = unknown[0]
                elif not titles[index]:
                    index = 1 - index
            if refresh is None or not frame.halo_title(index):
                break
            cost, remaining = refresh
            gold = frame.halo_gold
            if firefly_team:
                free, paid = self.halo_refresh_spending.get(selection.stage, (0, 0))
                if (cost == 0 and free >= 2 or cost > 0 and (paid or cost > 1 or gold is None or gold < 15
                        or gold // 10 != (gold - cost) // 10 or self.last_board and should_buy_exp(self.last_board, 4))):
                    break
            reserve = 5 if firefly_team or not self.lineup else 0
            if firefly_target and all(frame.halo_title(i) in ("共生战衣", "乱披风拳法") for i in (0, 1)):
                reserve = 2
            if firefly_team and gold is not None and gold >= 50:
                reserve = 50
            if remaining == 0 or gold is None or cost > 0 and gold - cost < reserve:
                break
            try:
                frame = self._refresh_halo(frame, refresh, index)
                if firefly_team:
                    self.halo_refresh_spending[selection.stage] = free + (cost == 0), paid + (cost > 0)
            except CurrencyWarsRecoverable as error:
                frame = self._stop_halo_refresh(stage, error)
                if not self._same_halo_page(frame, stage):
                    return frame
                effect = initial_choice(frame)
                break
            frame = review(frame)
            if not self._same_halo_page(frame, stage):
                return frame
            effect = initial_choice(frame)
            if self.default_strategy and full:
                allowed = tuple(i for i in (0, 1) if frame.halo_title(i) != "高傲巨人")
                effect = choose_halo(frame, allowed=allowed)
                if allowed:
                    break
        effect = (effect or choose_halo(frame, allow_support=True, allowed=allowed)
                  or choose_halo(frame, max_difficulty=max_difficulty, allowed=allowed))
        if effect is None and self.lineup:
            # 强制选择且预算已耗尽时，可以接受有明确增益的难度词条。自伤和手动条件仍排除。
            effect = choose_halo(frame, max_difficulty=5, allow_support=True)

        identified = any(resolve_halo(frame.halo_title(i) or "") for i in allowed)
        if not identified and not frame.halo_skip():
            raise CurrencyWarsUnavailable(f"{stage} 光环标题均未核对且无法跳过，已保留选择界面")
        previous = None
        checking_replacement = (identified and firefly_target and selection.stage.startswith("2-")
                                and (target.unit.has_halo or self.firefly_halo))
        if checking_replacement:
            previous = self.firefly_halo
            score, _, label = effect or (0, None, None)
            title = label.text if label else None
            old_score = firefly_halo_score(previous, target.unit, self.last_board)
            upgrade = firefly_halo_upgrade(previous, title, score, target.unit, self.last_board)
            log.info(f"{selection.stage} 流萤光环 {previous}({old_score}) → {title}({score})，"
                     + ("替换" if upgrade else "保留，第二光环转给队友"))
            if not upgrade:
                self.halo_excluded.add((selection.stage, target.point))
                self.halo_candidate = None
                return self._return_halo_board(frame)

        def advanced(f):
            return f.page in PLAY_PAGES - {Page.HALO, Page.HALO_DETAIL} and (f.page != Page.BOARD or not f.halo_preview())

        if effect is None and frame.halo_skip():
            frame = self._click_to(frame, lambda f: ui.point(f.halo_skip()), advanced,
                                   "跳过主角光环后未确认转场", seconds=8, attempts=1)
            if frame.page != Page.HALO:
                if frame.page != Page.HALO_REPLACE:
                    self.halo_candidate = None
                return frame
        effect = effect or choose_halo(frame, max_difficulty=5, allow_support=True, allowed=allowed)

        if effect is None and firefly_target:
            safe = tuple(i for i in allowed if firefly_halo_score(frame.halo_title(i), target.unit, self.last_board))
            if not safe and len(selection.cards) > 1:
                self.halo_excluded.add((stage, target.point))
                self.halo_candidate = None
                return self._return_halo_board(frame)
            if safe:
                allowed = safe

        if effect is None:
            raise CurrencyWarsUnavailable(f"{stage} 未识别到可选择的光环，已保留选择界面")
        _, index, title = effect

        if firefly_team and target.unit:
            options = "、".join(frame.halo_title(i) or "未识别" for i in (0, 1))
            log.info(f"主角光环备选：{options}；佩戴者 {target.unit.name}，剩余 {frame.halo_gold} 金")

        def remember_choice(_):
            if firefly_target:
                self.halo_candidate = replace(selection, chosen_title=title.text, replaces=previous)

        updated, confirmed = self._choose_catalog_halo(
            frame, selection, index, title.text, advanced, on_confirm=remember_choice,
        )
        return self._settle_halo_confirmation(updated) if confirmed else updated

    def _settle_halo_confirmation(self, frame):
        if frame.page != Page.HALO_REPLACE:
            if self.halo_candidate:
                self.last_halo_holder = self.halo_candidate.cards[0][0].unit
                if self.last_halo_holder and self.last_halo_holder.name == "流萤":
                    self.firefly_halo = self.halo_candidate.chosen_title
            self.halo_candidate = None
        if frame.page == Page.BOARD:
            # 授予光环后的备战画面可能只是过渡。确认已生效，静候「从师」等后续页面。
            return self._wait(lambda f: f.page in HALO_EXIT_PAGES - {Page.BOARD},
                              HALO_FOLLOWUP_SECONDS) or self.frame
        return frame

    def _halo_mentor(self, frame):
        def option(f, attempt):
            cards = f.mentor_candidates
            if self.lineup and self.lineup.core == "流萤" and self.last_board and self.last_halo_holder:
                learner = self.last_halo_holder
                field = {s.unit.name for s in self.last_board.field if s.unit}
                active = [members for _, minimum, members in OPENING_BONDS
                          if learner and learner.name not in members and len(field & members) >= minimum]
                cards = sorted(cards, key=lambda c: sum(c.text in members for members in active), reverse=True)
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

    def _dance(self, frame):
        started = time.monotonic()
        end = started + DANCE_SECONDS
        stage = frame.stage
        preferences = () if self.default_strategy or self.lineup is None else self.lineup.preferences
        if preferences:
            preferences = tuple(dict.fromkeys((*self.lineup.dancers, *preferences)))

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

        def target(f):
            if len(f.dance_cards) >= 2 and not wait_for_confirm(f):
                choice = min((entry for entry in f.dance_cards if column_key(entry[1]) not in selections),
                             key=priority, default=None)
                if choice is not None:
                    return (choice[0].point,)

        for _ in range(2):
            remember_selection(frame)
            if wait_for_confirm(frame):
                break
            sent_column = None

            def select(f, point, *, mark_sent):
                x = next(x for card, x in f.dance_cards if card.point == point)

                def record():
                    nonlocal card_dispatches, sent_column
                    card_dispatches += 1
                    sent_column = x
                    selections[x] = False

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
                    seconds=DANCE_CARD_SECONDS, attempts=1, same_view=same_popup, until=step_end(DANCE_CARD_SECONDS),
                )
            except CurrencyWarsReceiptTimeout:
                # 徽标漏读时，只能补选另一张。已发过的卡仍占一个名额，避免取消或超选。
                log.warning(f"{stage} 梦境交织共舞点选已派发但暂未确认选中，已派发 {card_dispatches} 次")
                frame = self.frame
                if not same_popup(frame) or time.monotonic() >= end:
                    break
            except CurrencyWarsActionUnready as error:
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

    def _choose_board_effect(self, frame):
        event = frame.page
        stage = frame.stage
        priorities = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升", "幸运一击伤害提升",
                      *SAFE_BENEFITS, "获得更多", "获得额外")

        def option(f, attempt):
            offers = []
            for label, effect in f.board_effect_cards:
                if not effect:
                    continue
                risky = any(risk in effect for risk in EVENT_RISKS) or bool(re.search(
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

    def _resolve_halo_replacement(self, frame):
        selection = self.halo_candidate
        if (selection and selection.stage.startswith("2-") and selection.replaces
                and selection.replaces == self.firefly_halo and selection.chosen_title
                and selection.cards[0][0].unit and selection.cards[0][0].unit.name == "流萤"
                and self.lineup and self.lineup.core == "流萤"):
            updated = self._click_to(
                frame, lambda f: ui.point(f.find("确认", "确定", area=(980, 631, 1370, 720))),
                lambda f: f.page in HALO_EXIT_PAGES - {Page.HALO_REPLACE, Page.HALO_DETAIL}
                and (f.page != Page.BOARD or not f.halo_preview()),
                "替换流萤光环后未确认转场", seconds=8, attempts=1,
            )
            log.info(f"{selection.stage} 已确认流萤光环由{selection.replaces}更换为{selection.chosen_title}")
            return self._settle_halo_confirmation(updated)
        return self._cancel_halo_replacement(frame)

    def _reset_match_state(self):
        self._reset_enemy_affixes()
        self._reset_board_tracking()
        self.slot_cache.clear()
        self.firefly_worn_check = None
        self.supply_finishing_items = frozenset()
        self.moved_identities.clear()
        self.blocked_orbs.clear()
        self.equipment_checks.clear()
        self.firefly_emblems = FireflyEmblems()
        self.firefly_equipment_state = None
        self.equipment_economy_stage = None
        self.priority_gear_reads.clear()
        self.pointer_parked_stage = None
        self.shop_catalog = None
        self.purchased_card = None
        self.unit_outputs.clear()
        self.stage_refreshes.clear()
        self.survival_refresh_start.clear()
        self.deployment_stage = None
        self.deployment_moves = ()
        self.deployment_history.clear()
        self.held_deployment = None
        self.preparation_progress = 0
        self.experience_probes.clear()
        self.experience_top_ups.clear()
        self.experience_paid_prices.clear()
        self.disassembly_attempted.clear()
        self.consumable_attempted.clear()
        self.last_bag_input = None
        self.firefly_temporary_gear = False
        self.survival_holder = None
        self.box_materials = ()
        self.box_wants_drill = False
        self.equipment_deferred_stage = None
        self.default_equipment_attempted.clear()
        self.default_deployment_skips.clear()
        self.default_sale_skips.clear()
        self.reserve_sales.clear()
        self.sold_transition.clear()
        self.battle_auto_attempts = 0
        self.battle_auto_retry_at = None
        self._reset_supply()
        self.deferred_operations.clear()
        self.halo_excluded.clear()
        self.halo_refresh_spending.clear()
        self.firefly_halo = None
        self.last_halo_holder = None
        self.halo_identity_retries.clear()
        self.halo_candidate = None
        self.last_board = None
        self.supply_for_sale = set()
        self.last_combat_health = None
        self.break_formation_established = False
        self.combat_losses.clear()
        self.last_result_stage = None
        self.firefly_investments = set()
        self._last_match_page = None
        self._battle_entry_stage = None
        self._escaped_pages.clear()

    def _play(self, frame):
        self._reset_match_state()
        stage = self.last_result_stage
        same_stage = 0
        rechecks = 0
        opened_boxes = None
        while frame.page not in (Page.HOME, Page.WEEKLY):
            if frame.page in ACTIVE_PAGES:
                self._last_match_page = frame.page
            self._check_budget()
            before = frame
            progress = self.preparation_progress
            if frame.page not in (Page.CHOICE, Page.UNKNOWN, Page.CONFLICT):
                self._reset_supply()
            if frame.stage and frame.stage != stage:
                self.last_result_stage = stage = frame.stage
                same_stage = 0
                rechecks = 0
                if frame.page in BOARD_PAGES:
                    self.battle_auto_attempts = 0
                    self.battle_auto_retry_at = None
                self._run_log.stage_changed(stage)
                log.info(f"货币战争节点 {stage}")
            if frame.page == Page.BOARD and self.last_combat_health:
                self._record_combat_health(frame)
            if frame.page in (Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT, Page.TIMED_SHOP):
                same_stage = 0
            else:
                same_stage += 1
            if frame.page == Page.BOARD and same_stage > 16:
                raise CurrencyWarsUnavailable(f"{stage or '开局'} 备战连续 16 次未确认进展，已停止并保留棋盘")
            try:
                frame = self._play_step(frame)
            except (CurrencyWarsTerminalError, DangerousOpening):
                raise
            except (FireflyMoveUnconfirmed, CurrencyWarsActionUnready, CurrencyWarsReadTimeout) as error:
                # 未发出输入、暂时读不到画面、或移动落错格时，交回同一策略按新画面决策。
                # 已发出但扣费、出售或消耗结果不明的操作不能在这里重发。
                if not stage or before.page not in ACTIVE_PAGES or rechecks >= 2:
                    raise CurrencyWarsUnavailable(
                        f"{stage or '开局'} {before.page.value}操作失败，已重新识别 {rechecks} 次：{error}"
                    ) from error
                rechecks += 1
                log.warning(f"{stage} {before.page.value}操作未完成，重新识别后再处理（{rechecks}/2）：{error}")
                if before.page in BOARD_PAGES:
                    self._park_pointer(stage)
                    frame = self._stable_preparation(stage, "重新识别")
                    # 原移动坐标失效，保留暂存记录，回棋盘先核实角色是否归位。
                    self.moved_identities.clear()
                    self.deployment_moves = ()
                    self.deployment_history.clear()
                    self.purchased_card = None
                    self.shop_catalog = None
                    self.firefly_equipment_state = None
                else:
                    frame = self._observe()
                continue
            except Exception as error:
                raise CurrencyWarsUnavailable(f"{stage or '开局'} {before.page.value}操作失败：{error}") from error
            if before.page == Page.BOARD and frame.page == Page.CHOICE and frame.choice in ui.WEAPON_BOXES:
                opened_boxes = before.stage, self._box_count(before)
            elif opened_boxes is not None and frame.page == Page.BOARD:
                origin, count = opened_boxes
                opened_boxes = None
                if origin and frame.stage == origin and self._box_count(frame) < count:
                    self.preparation_progress += 1
            if self.preparation_progress != progress:
                same_stage = 0
            time.sleep(ACTION_POLL)
        outcome = {True: "胜利", False: "失败", None: "未知"}[self.result]
        log.info(f"已离开货币战争对局，整局结果：{outcome}")
        return frame

    def _play_step(self, frame):
        page = frame.page
        if self.held_deployment and not self._move_dialog_slots and page != Page.BOARD:
            return self._resolve_held_dialogs(frame)
        if page in (Page.PREP_COLLAPSED, Page.INVENTORY_CRAFT):
            return super()._play_step(frame)
        if page == Page.MODES:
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
        if page == Page.BATTLE:
            return self._watch_battle(frame)
        if page == Page.CHOICE:
            return self._choose(frame)
        if page == Page.TREASURY:
            return self._claim_treasury(frame)
        if page == Page.DANCE:
            return self._reviewed_selection(frame, self._dance)
        if page == Page.RANGER:
            return self._reviewed_selection(frame, self._appoint_ranger)
        if page == Page.SVAROG_MODIFICATION:
            return self._reviewed_selection(frame, self._choose_special_event)
        if page == Page.DRAGON_CLEANSE:
            return self._choose_dragon_cleanse(frame)
        if page == Page.DRAGON_BOND:
            return self._reviewed_selection(frame, self._choose_dragon_bond)
        if page in (Page.GARDEN, Page.HACK):
            return self._reviewed_selection(frame, self._choose_board_effect)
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
            return self._resolve_halo_replacement(frame)
        if page == Page.HALO_MENTOR:
            return self._halo_mentor(frame)
        if page == Page.TEA:
            return self._tea(frame)
        if page in (Page.NODE_RESULT, Page.MATCH_RESULT):
            return self._result_page(frame)
        if page == Page.CONFIRM_FIGHT:
            if self.held_deployment or self._move_dialog_slots:
                raise CurrencyWarsUnavailable("调位尚未核实，停止确认出战并保留现场")
            if self.lineup and self.lineup.core == "流萤":
                board = self.last_board
                verified = (board and board.stage == self._battle_entry_stage
                            and frame.stage in (None, board.stage)
                            and (firefly_sustain_optional(board.stage) or any(
                                s.unit and not s.blocked and s.unit.name in board.sustain for s in board.field)))
                if not verified:
                    def cancel(_, *, mark_sent):
                        return self._press_key("esc", mark_sent=mark_sent)
                    return self._action(frame, lambda f: () if f.page == Page.CONFIRM_FIGHT else None,
                                        cancel, lambda f: f.page == Page.BOARD,
                                        "返回棋盘核对生存位", seconds=6, attempts=1)
            return self._click_to(
                frame, lambda f: ui.point(f.find("确认", area=(780, 605, 1280, 830))),
                lambda f: f.page in PLAY_PAGES - {Page.BOARD, Page.CHOICE},
                "出战确认后未进入战斗", seconds=22, before_click=self._mark_battle_entry,
            )
        if page == Page.REVEAL:
            return self._advance_reveal(frame)
        recoverable = PLAY_PAGES | {Page.HOME, Page.CONFIRM_FIGHT, Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT}
        return self._expect(lambda f: f.page in recoverable, 20, f"货币战争页面未确认（{page.value}）")

    def start(self, *, weekly=False, resume=False, loop=False):
        """开始或接管一局，或在同一个总时限内处理本周积分奖励。循环入口跨调用保留局号。"""
        configured = cfg.get_value("currencywars_strategy", DEFAULT_STRATEGY)
        try:
            selected = resolve_strategy(configured)
        except ValueError as exc:
            raise CurrencyWarsError(str(exc)) from exc
        if get_ui_profile(cfg).name != "pc_1080":
            raise CurrencyWarsError("货币战争 S2 目前需要简体中文 PC 游戏界面")
        mode = cfg.currencywars_type
        if mode not in ("normal", "overclock") or cfg.currencywars_rank_difficulty not in (
                "lowest", "current", "highest", PROMOTION_CAP_DIFFICULTY):
            raise CurrencyWarsError("货币战争模式或职级难度配置无效")
        if configured in LEGACY_STRATEGIES:
            label = STRATEGY_NAMES[selected]
            try:
                cfg.set_value("currencywars_strategy", selected)
            except Exception as error:
                log.warning(f"货币战争旧策略 {configured} 保存失败，本次使用「{label}」（{selected}）。{error}")
            else:
                log.info(f"货币战争旧策略 {configured} 已自动迁移为「{label}」（{selected}）")
        self.configured_strategy = selected
        self.default_strategy = selected == DEFAULT_STRATEGY
        self.lineup = LINEUP
        self.equipment_focus = EQUIPMENT_FOCUS
        log.hr(f"准备货币战争·入画奇航 ({selected})", "0")
        started = time.monotonic()
        self._begin_run_log(selected, mode, weekly, resume, loop)
        limit = task_limit_seconds(cfg.get_value("currencywars_time_limit"))
        self.deadline = None if limit is None else started + limit
        log.info("货币战争总时限：不限" if limit is None else f"货币战争总时限：{limit // 60} 分钟")
        self.weekly_score = None
        self.result = None
        self.screenshot = None
        self.mode = mode
        # 直接接管局内页面时先用配置读棋盘，续局菜单显示的才是该局模式。
        self.mode_confirmed = False
        matches = 0
        claimed = False
        try:
            with screenshot_retry_timeout(CAPTURE_SECONDS):
                frame = self._observe()
                score = None
                if weekly and not self._can_take_over(frame, resume=resume):
                    self._start_match_sent = False
                    frame = self._enter_match(frame, resume=resume, weekly_entry=True)
                    if frame is None:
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
                    took_over = self._can_take_over(frame, resume=resume)
                    if took_over:
                        log.info(f"从「{frame.choice or frame.page.value}」接管当前货币战争对局")
                    elif self.result is None:
                        match_number = (self._loop_matches if loop else matches) + 1
                        log.info(f"货币战争第 {match_number} 局")
                        entered = None
                        try:
                            if loop:
                                entered = self._enter_with_recovery(frame, resume=resume, loop=True)
                            else:
                                self._start_match_sent = False
                                entered = self._enter_match(frame, resume=resume)
                        finally:
                            if entered is None and self.result is None:
                                self.result, self.screenshot = previous_result
                        if entered is None:
                            if loop and self.result is None:
                                raise CurrencyWarsUnavailable("多次核验仍未进入新局，停止循环以免重复重试和留图。已有对局可由中途接管继续")
                            break
                        frame = entered
                    matches += 1
                    if loop:
                        self._loop_matches += 1
                    source = "直接接管" if took_over else "新开局" if self._start_match_sent else "继续存档"
                    self._run_log.entry = f"{source}，流萤，模式={self.mode}，重新读取场上状态"
                    log.info(f"[对局初始化] {self._run_log.entry}")
                    frame = self._play_with_restarts(frame)
                    if self.result is None:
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
            error = CurrencyWarsUnavailable(f"流萤策略运行失败：{exc}")
            self._record_terminal_failure(error)
            raise error from exc
        finally:
            self._run_log.finish("运行中断或未进入对局" if not self._run_log.stage else "对局未完成")
            log.info(f"货币战争已尝试 {matches} 局，耗时 {time.monotonic() - started:.0f} 秒")
            self.deadline = None
            self.frame = None
            self.screenshot = None

    def _settle_saved_match(self, frame, *, current_match=False):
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
                frame = self._click_to(
                    frame, lambda f: ui.point(f.end_match_button()),
                    lambda f: f.page == Page.END_MATCH_CONFIRM or settled(f),
                    "未确认旧对局的结束提示", seconds=10, attempts=2,
                )
            if frame.page == Page.END_MATCH_CONFIRM:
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

    def _accept_recovered_match(self, frame):
        self._record_match_result(frame)
        return frame.page in ACTIVE_PAGES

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
            f"未确认{slot.zone}第 {slot.index + 1} 格的角色详情", seconds=6, track_control=False,
        )
        return self._review_employee_detail(detail, slot, frame.stage)

    def _close_detail(self, frame):
        return self._click_to(frame, lambda f: (12, 12),
                              lambda f: f.page in (Page.BOARD, Page.BENCH_FULL) or f.page in PREP_OVERLAYS,
                              "未退出角色详情", seconds=7)

    def _open_shop(self, frame):
        return self._click_to(
            frame, lambda f: ui.point(f.find("商店", area=ui.BOARD_SHOP)),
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

    def _settle_shop(self, frame):
        previous = frame

        def settled(f):
            nonlocal previous
            if f.page in PREP_OVERLAYS - {Page.SHOP}:
                return True
            ready = (previous.page == f.page == Page.SHOP
                     and not (f.shop_auto_refreshing or previous.shop_auto_refreshing)
                     and f.gold is not None and f.gold == previous.gold and not f.shop_catalog_changed(previous))
            previous = f
            return ready

        try:
            return self._expect(settled, 8, "商店商品尚未稳定")
        except CurrencyWarsReadTimeout:
            current = self.frame
            if current is None or current.page != Page.SHOP or not current.shop_auto_refreshing:
                raise
        # 强制刷新期间商品每 4 秒一变，不读也不点，刷完再按常规核对。
        log.debug(f"{current.stage}商店正在强制刷新，刷完再读商品")
        return self._expect(settled, SHOP_FORCED_REFRESH_SECONDS, "商店强制刷新后商品尚未稳定")

    @staticmethod
    def _rail_entry(frame):
        if frame.page != Page.BOARD:
            return None
        title = frame.find("打开商店", area=(300, 240, 630, 309))
        if title and (frame.has("有商品可购", "品可购买", area=(270, 320, 625, 394), contains=True)
                      or frame.value(r"[×xX][1-9]\d*", (505, 295, 610, 328))):
            return title
        return None

    @staticmethod
    def _rail_purchase(frame):
        if frame.page != Page.RAIL_SHOP or not frame.rail_catalog_ready():
            return None
        balance = frame.number((565, 81, 718, 137), 9999)
        if not balance:
            return None
        priorities = ("反重力皮靴", "光速螺旋桨", "轮滑鞋", "特权武装箱", "进阶武装箱",
                      "简易武装箱", "员工投影仪", "好运令牌")
        choices = []
        for x in ui.RAIL_COLUMNS:
            price = frame.number((x + 38, 350, x + 119, 409), 9999)
            if not price or price > balance:
                continue
            for i, name in enumerate(priorities):
                label = frame.find(name, area=(x - 122, 350, x + 37, 409))
                if label:
                    choices.append((i, price, x, label))
        if choices:
            _, price, _, label = min(choices, key=lambda c: c[:3])
            return label, price, balance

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
            if self.lineup and self.lineup.core == "流萤":
                items = frame.texts((395, 348, 1439, 412))
                log.info("开拓商店货架：" + "、".join(item.text for item in items))
                for _ in ui.RAIL_COLUMNS:
                    offer = self._rail_purchase(frame)
                    if not offer:
                        break
                    label, price, balance = offer
                    key_purchase = stage, f"开拓兑换-{label.text}-{balance}"
                    if key_purchase in self.deferred_operations:
                        break

                    def locate(f):
                        if f.stage == stage and self._rail_purchase(f) == offer:
                            return label.point

                    def received(f):
                        return (f.stage == stage and f.page == Page.RAIL_SHOP and f.rail_catalog_ready()
                                and f.number((565, 81, 718, 137), 9999) == balance - price)

                    try:
                        frame = self._click_to(frame, locate, received, "未核实开拓力扣减", seconds=5, attempts=1,
                                               before_click=lambda: self.deferred_operations.add(key_purchase))
                    except CurrencyWarsRecoverable:
                        frame = self._expect(lambda f: advanced(f) or catalog(f), 5, "开拓兑换后未识别界面")
                        if not current_shop(frame):
                            return frame
                        break
                    log.info(f"开拓商店已兑换{label.text}，开拓力 {balance} → {balance-price}")
            return self._action(
                frame, close_target, close, advanced, "未从开拓商店返回备战", seconds=6,
                attempts=2 if self._move_dialog_slots else 3,
            )
        except CurrencyWarsRecoverable as error:
            raise CurrencyWarsUnavailable(f"{stage} {error}，已保留当前现场") from error

    def _verify_merge(self, before, name):
        copies = tuple(slot for slot in before.slots if slot.unit and slot.unit.name == name)
        old_level = max(slot.unit.stars or 0 for slot in copies)

        def confirmed(f):
            if f.page in PREP_OVERLAYS:
                return True
            if f.page != Page.BOARD or f.stage != before.stage:
                return False
            return any((self._card_stars(f, slot) or 0) > old_level for slot in copies if f.slot_occupied(slot.point)) or (
                any(not f.slot_occupied(slot.point) for slot in copies if slot.unit.stars == 1)
            )

        # 已核对购买，合成后如果牌落入不同格，交给棋盘重读，不能重发购买。
        settled = self._wait(confirmed, 5)
        if settled is not None:
            log.info(f"已核对{name}自动合成的卡位变化")
            return settled
        log.info(f"{name}购买已到账，按最新棋盘重新读取星级")
        return self.frame

    def _close_equipment(self, frame):
        return self._click_to(frame, lambda f: (12, 12),
                              lambda f: f.page in (Page.DETAIL, Page.BOARD) or f.page in PREP_OVERLAYS,
                              "未退出装备推荐", seconds=8)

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

        confirmed = frame if frame.page in PREP_OVERLAYS else self._wait(receipt, 2.5 if self.default_strategy else 6)
        if confirmed is not None and confirmed.page == Page.BOARD:
            log.info(f"已从备战棋盘确认{slot.unit.name}装备更新或材料扣除")
            return confirmed, True
        if not self.default_strategy:
            self.equipment_deferred_stage = stage
        if confirmed is None and stable_board is None:
            current = self.frame
            if current and current.page == Page.BOARD and current.stage == stage and current.capacity:
                raise CurrencyWarsEquipmentReplan("装备操作后角色或卡位已变化，需要重读备战")
            raise CurrencyWarsError("装备操作后无法核对原备战棋盘与角色")
        log.warning(f"{slot.unit.name}装备回执暂未确认，保留当前装备与阵容")
        return confirmed if confirmed is not None else stable_board, False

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
            log.warning("当前战斗耗时较长，重新读取战斗与结算画面")
            return frame
        self.battle_auto_attempts = 0
        self.battle_auto_retry_at = None
        return frame

    def _choose_special_event(self, frame):
        event = frame.page

        def advanced(f):
            return f.page in ACTIVE_PAGES and f.page != event

        def option(f, attempt):
            return next((card for card, price in f.svarog_offers if price == 0), None)

        def can_confirm(f, selected):
            matched = 0
            for card, price in f.svarog_offers:
                intended = abs(card.point[0] - selected.point[0]) < 60
                if intended:
                    if price != 0:
                        return False
                    matched += 1
                # 点选可能尚未生效。先排除旧选中的可能付费卡，再按确认。
                if not intended and price != 0 and f.svarog_card_outlined(card):
                    return False
            return matched == 1

        def confirm(f):
            return ui.point(f.find("确认选择", area=ui.EMPLOYEE_EVENT_CONFIRM)) or ui.SVAROG_CONFIRM_POINT

        message = f"{event.value}点选并确认后未转场"
        return self._choose_single(frame, option, confirm, advanced, message, can_confirm=can_confirm)

    def _claim_treasury(self, frame):
        try:
            return self._click_to(
                frame, lambda f: ui.point(f.enabled_button(f.treasury_claim)),
                lambda f: f.page in ACTIVE_PAGES - {Page.TREASURY} and f.treasury_claim is None,
                "未确认珠珠鱼宝库领取全部奖励并转场", seconds=12, attempts=2, retry_after=5,
            )
        except (CurrencyWarsRecoverable, CurrencyWarsPageBlocked) as error:
            raise CurrencyWarsUnavailable(f"{error}，已保留当前现场") from error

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

    def _open_tea_dialogue(self, frame, button):
        def advanced(f):
            if f.page != Page.TEA:
                return f.page in ACTIVE_PAGES or f.page in (Page.HOME, Page.WEEKLY)
            current = f.tea_button()
            return current is not None and current not in f.tea_menu_actions

        def locate(f):
            actions = f.tea_menu_actions
            if f.tea_button() not in actions:
                return None
            return next(((option.point,) for option in actions if option.text == button.text), None)

        return self._action(frame, locate, lambda f, point, *, mark_sent: self._tap(f, point, mark_sent=mark_sent),
                            advanced, f"幕后茶歇「{button.text}」未推进", seconds=12, attempts=2,
                            same_view=lambda f: f.page == Page.TEA)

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

class FireflyRunner(AutonomousRunner):
    review_names = True
    catalog_halos = True
    track_enemy_affixes = True
    verify_opening_cards = True
    allow_partial_shop = False
    include_large_reward_orbs = True
    expanded_inventory = True
    craft_confirmation_attempts = 1
    independent_three_star = None
    three_star_spare_only = frozenset()
    supply_equipment_icons = ("轮滑鞋",)
    tracked_employees = ("大黑塔", "流萤")
    frame_options = cw.FrameOptions(
        preserve_fullwidth_parentheses=True, strict_badge_digits=True, strict_card_cost=True,
        synthesis_preview_on_board=True, encounter_icons_only=True, equipment_option_recipes=BASE_RECIPES,
    )
    strict_rank = True
    prep_round_limit = 120
    stop_on_prep_exhaustion = True
    prep_stall_limit = 16
    retry_unready = 2
    strict_reward_orbs = True
    track_reward_nodes = True
    enable_rail_shop = True
    controlled_overflow = True
    verify_sale_returns = True
    same_star_equipped_names = frozenset(LINEUP.preferences) - {LINEUP.core, "雪衣"}
    track_box_rewards = True
    verify_gear_icons = True
    track_equipment_progress = True
    read_inventory_cells = True
    tracked_bonds = ("击破",)
    retain_shop_level = True
    sustain_names = FIREFLY_SUSTAIN
    controlled_consumables = True
    track_supply = True
    investment_evidence = True
    investment_whitelist = INVESTMENT_WHITELIST - {"藏一手"}
    single_dance_input = True
    halo_target_first = True
    decide_mentor = True
    decide_tea_menu = True
    allow_tea_menu_change = False
    track_battle_health = True
    verify_fight = True


_RAIL_ORDER = ("反重力皮靴", "光速螺旋桨", "轮滑鞋", "特权武装箱", "进阶武装箱",
               "简易武装箱", "员工投影仪", "好运令牌")


def _rail_action(stage, catalog):
    choices = [o for o in catalog.offers if o.name in _RAIL_ORDER and o.point and o.column is not None
               and o.price and 0 < o.price <= (catalog.balance or 0)]
    if catalog.currency != "开拓力" or not choices:
        return cw.CloseShopAction()
    best = min(choices, key=lambda o: (_RAIL_ORDER.index(o.name), o.price, o.column))
    return cw.ExchangeRailOfferAction(stage, best, catalog.currency, catalog.balance)


def _move_plan(board, moves, failed):
    if not moves or any((s.point, t.point) in failed for s, t in moves):
        return None
    (source, target), *rest = moves
    if any(not s.unit or s.unit.move_stars is None for s, _ in rest):
        return None
    hold = target.zone == "bench" and bool(rest)
    same = bool(hold and rest[0][1].point == source.point and rest[0][0] == stronger_bench_copy(board, source))
    equipped = same and equipped_support_copy(board, source.unit, rest[0][0].unit)
    grant = None
    if hold and source.unit.has_halo and not same:
        successor = rest[-1][0]
        if source.unit.name != "乱破" or successor.unit.name not in ("雪衣", "翡翠"):
            return None
        grant = cw.HaloWithdrawal(board.stage, board.slots, successor)
    return cw.MoveUnitAction(source, target, replacing_same_name=same, hold_step=hold,
                             remaining=tuple(rest), allow_same_star_equipped=equipped, halo_withdrawal=grant)


def _pending_move(board, moves, failed):
    slots = {s.point: s for s in board.slots}
    for i, (old, dest) in enumerate(moves):
        source, target = slots.get(old.point), slots.get(dest.point)

        def matches(s):
            return (s.unit and old.unit and s.unit.name == old.unit.name and s.unit.move_stars is not None
                    and old.unit.move_stars in (None, s.unit.move_stars))

        if not source or not target:
            break
        if not source.occupied and matches(target):
            continue
        if matches(source) and target.zone != "bench" and can_move(board, source, target):
            return _move_plan(board, ((source, target), *moves[i + 1:]), failed)
        break
    return None


def _field_slot(board, name):
    return next((s for s in board.field if not s.blocked and s.unit and s.unit.name == name), None)


def _active_names(board):
    return {s.unit.name for s in board.field if not s.blocked and s.unit}


class FireflyAutonomousStrategy:
    """只消费本次观察与已核实的回执。棋盘视图不回写公共调度。"""

    strategy_id = HIGH_FIREFLY
    display_name = DISPLAY_NAME
    cores = LINEUP.cores
    allow_dual_output = True
    reforgeable_items = cw.BASIC - {"轮滑鞋"}
    investment_whitelist = INVESTMENT_WHITELIST - {"藏一手"}

    def __init__(self):
        self.reset_match()

    def reset_match(self):
        self.mode = "normal"
        self.stage = None
        self.reward_nodes = set()
        self.battle_stage = None
        self.settled_battles = set()
        self.combat_losses = []
        self.last_health = None
        self.last_result = None
        self.break_formation_established = False
        self.investments = set()
        self.supply_for_sale = set()
        self.supply_finishing_items = frozenset()
        self.firefly_halo = None
        self.last_halo_holder = None
        self.halo_refresh_spending = {}
        self.emblems = FireflyEmblems()
        self.inherited = {}
        self.inventory = ()
        self.worn = {}
        self.last_equipment = None
        self.last_equipment_reward = ()
        self._reset_node()

    def _reset_node(self):
        self.sold_transition = set()
        self.survival_refresh_start = None
        self.space_checks = 0
        self.experience_paid_prices = {}
        self.experience_top_up = False
        self.experience_probe = False
        self.last_purchase = None
        self.pending_merge = None
        self.consumed = set()
        self.disassembled = set()
        self.refitting = set()
        self.emblems.failed.clear()
        self.equip_layout = None
        self.last_material_layout = None
        self.rail_seen = False
        self.halo_excluded = set()
        self.formation_deferred = False
        self.snow_available = False

    def _node(self, stage):
        if stage and self.stage != stage:
            self._reset_node()
            self.stage = stage

    def _view(self, board, worn=None, *, complete=False):
        if board is None:
            return None
        gear = self.worn if worn is None else dict(worn)
        field = _active_names(board)
        if complete and LINEUP.core in field and len(field & FIREFLY_BREAK) >= 4:
            self.break_formation_established = True
        fly, snow = _field_slot(board, LINEUP.core), _field_slot(board, "雪衣")
        def equipment(slot):
            if not slot or len(gear.get(slot.point, ())) != slot.unit.equipment:
                return ()
            return gear.get(slot.point, ())
        goals = tuple(n for n in equipment(fly) if n in FIREFLY_CORE_GEAR)
        ready = FIREFLY_CORE_GEAR.issubset(goals)
        storms = equipment(snow).count(XUEYI_STORM)
        hp = board.hp
        if self.last_health and board.stage == self.last_health.source_stage:
            hp = self.last_health.hp_after
        values = {k: getattr(board, k) for k in UpstreamBoard.__dataclass_fields__}
        values.update(lineup=LINEUP, hp=hp)
        return Board(**values, first_boss=BOSS_STAGES[self.mode][0],
                     break_formation_established=self.break_formation_established,
                     recent_loss=self.combat_losses[-1] if self.combat_losses else 0,
                     consecutive_losses=len(self.combat_losses), cheer_active="应援团" in self.investments,
                     sold_transition=frozenset(self.sold_transition), firefly_worn_goals=goals,
                     firefly_core_gear_ready=ready, firefly_full_set=ready and goals.count("反重力皮靴") == 2,
                     xueyi_has_storm=bool(storms), xueyi_storm_count=storms)

    def mark_reward_node(self, stage):
        if stage:
            self.reward_nodes.add(stage)

    def mark_battle(self, stage):
        if stage and stage not in self.reward_nodes:
            self.battle_stage = stage

    def record_node_result(self, result):
        self.last_result = result

    def record_battle_health(self, health: cw.BattleHealth):
        source = health.source_stage
        key = health.battle_id, source
        if (not source or not health.next_stage or source == health.next_stage or source in self.reward_nodes
                or key in self.settled_battles or health.hp_before is None or health.hp_after is None):
            return
        self.settled_battles.add(key)
        self.last_health = health
        self.battle_stage = None
        damage = max(0, health.hp_before - health.hp_after)
        if damage:
            self.combat_losses.append(damage)
        else:
            self.combat_losses.clear()

    def battle_roster(self, board, worn_gear):
        return tuple(f"{s.unit.name}{s.unit.stars or '?'}星" for s in board.field if s.unit and not s.blocked)

    def consume_decision_trace(self):
        return None

    def decide_battle(self, board, failed_moves=frozenset(), *, can_retry=True):
        board = self._view(board, complete=True)
        stage = board.stage
        if board.used > board.capacity or not board.front_count:
            return cw.BattlePlan(LINEUP, blocked=f"{stage} 前台为空或人口超限，停止出战", allow_confirmation=False)
        front = tuple(s for s in board.slots if s.zone == "front")
        rear = tuple(s for s in board.slots if s.zone == "back")
        vacancy = _front_vacancy_move(board, front, rear)
        moves = vacancy or (deployment(board) if board.used < board.capacity and failed_moves else ())
        if moves and (moves[0][0].point, moves[0][1].point) in failed_moves:
            return cw.BattlePlan(LINEUP, blocked=f"{stage} 补位未完成，停止出战", allow_confirmation=False)
        active = _active_names(board) & board.sustain
        best = best_sustain(board)
        missing = not active and not firefly_sustain_optional(stage)
        mismatch = best and active != {best.unit.name}
        if missing or mismatch or vacancy:
            retry = bool(can_retry and (vacancy or best))
            back = bool(can_retry and missing and not retry)
            reason = "" if retry or back else f"{stage} 未完成前台或生存位部署，停止出战"
            return cw.BattlePlan(LINEUP, retry_deployment=retry, blocked=reason, return_to_prep_once=back,
                                 allow_confirmation=False)
        return cw.BattlePlan(LINEUP, allow_confirmation=True, blade=cw.BladeAuthorization(
            restore_returned=True, allow_unconfirmed=True, allowed_restore_items=frozenset(FIREFLY_GOAL_GEAR)))

    def keep_shop_after_level(self, stage):
        return True

    def observe_merge(self, board, name, stars):
        self.pending_merge = (board.stage, name, stars)

    def record_shop_purchase(self, receipt):
        self._node(receipt.stage)
        self.last_purchase = receipt
        if receipt.offer:
            self.supply_for_sale.discard(receipt.offer.name)

    def record_experience(self, receipt):
        self._node(receipt.stage)
        if receipt.quoted_price and receipt.actual_cost == receipt.quoted_price + 1:
            self.experience_paid_prices[receipt.quoted_price] = receipt.actual_cost
        self.experience_top_up |= receipt.retried

    def _experience(self, board, price, deferred):
        if not price or board.gold is None or "经验" in deferred or firefly_holds_level(board):
            return None
        probe = board.exp is None
        if probe and (self.experience_probe or "经验探买" in deferred):
            return None
        count = 1 if probe else experience_purchases(board.exp)
        cost = self.experience_paid_prices.get(price, price)
        budgeted = replace(board, gold=board.gold - count * (cost - price))
        if not (should_probe_exp if probe else should_buy_exp)(budgeted, price):
            return None
        extra = board.level == 8 and not probe
        return cw.BuyExpAction(probe=probe, quoted_price=price, budget=board.gold,
                               allow_single_extra_gold=extra, allow_retry_once=extra and not self.experience_top_up)

    def authorize_experience_retry(self, board, action):
        if not action.allow_retry_once or self.experience_top_up or board.stage != self.stage:
            return False
        return self._experience(self._view(board), action.quoted_price, ()) == action

    def _session(self, board, purpose, refreshes):
        if purpose == "sustain":
            if self.survival_refresh_start is None:
                self.survival_refresh_start = refreshes
            refreshes = self.survival_refresh_start
        return cw.ShopSession(purpose, board.stage, purpose != "natural" and board.stage not in self.reward_nodes,
                              0, refreshes, close_after_refresh=True)

    def decide_shop(self, state: cw.ShopSnapshot) -> cw.ShopAction:
        self._node(state.stage)
        if state.rail_catalog is not None:
            return _rail_action(state.stage, state.rail_catalog)
        board = self._view(state.board, state.worn_gear)
        session = state.session or self._session(board, "normal", state.refreshes_used)
        if session.stage not in (None, state.stage) or board.gold is None:
            return cw.CloseShopAction()
        sustain = session.purpose == "sustain"
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns
                       and (not sustain or o.name in board.sustain))
        price = state.experience_cost if session.purpose == "normal" else None
        offer = shop_purchase(board, offers, experience_price=price)
        floor = session.gold_floor or 0
        if offer and board.gold >= offer.cost + floor:
            merge = merge_purchase(board, offer)
            pair = [s for s in _owned(board, offer.name) if s.unit.stars == offer.stars]
            retry = (board.stage == board.final_node and len(pair) == 2 and board.gold < 2 * offer.cost
                     if merge else offer.cost > 0 and board.has_bench_space)
            return cw.BuyShopOfferAction(offer, merge, verify_same_column_restock=not merge,
                                         allow_retry_once=retry, pair_stars=offer.stars if merge else None)
        cost = state.refresh_price
        if (session.purpose == "natural" or board.stage in self.reward_nodes or not session.allow_refresh
                or cost is None or cost < 0 or board.gold < cost + floor):
            return cw.CloseShopAction()
        if sustain:
            if self.survival_refresh_start is None:
                self.survival_refresh_start = (session.refreshes_at_open if session.refreshes_at_open is not None
                                               else state.refreshes_used)
            refresh = (0 <= state.refreshes_used - self.survival_refresh_start < 8 and board.has_bench_space
                       and board.gold >= cost + 1)
        else:
            refresh = should_refresh(board, cost, state.refreshes_used, experience_price=price)
        return cw.RefreshShopAction() if refresh else cw.CloseShopAction()

    def _shop_visit(self, state, board, purpose):
        if "商店" in state.deferred_ops or board.gold is None:
            return None
        catalog = state.cached_shop
        session = self._session(board, purpose, state.refreshes_used)
        if catalog and catalog.stage == board.stage and catalog.refreshes == state.refreshes_used:
            check = cw.ShopSnapshot(board, catalog.refresh_price, catalog.offers, state.refreshes_used,
                                    state.experience_cost, session=session, worn_gear=state.worn_gear)
            if isinstance(self.decide_shop(check), cw.CloseShopAction):
                return None
        return cw.OpenShopAction(session)

    def _sale(self, state, board, slots, *, reclaim=False):
        if "备战腾位" in state.deferred_ops:
            return None
        for slot in slots:
            u = slot.unit
            if (slot.point in state.blocked_sales or slot.blocked or slot.fixed_partner or not u
                    or slot.zone != "bench" or u.has_halo or u.equipment is None):
                continue
            if reclaim and final_reserve_aha(board, slot):
                return cw.SellUnitAction(slot, exact_price=4, special_name_once="星神★阿哈", stage=board.stage)
            if u.name in SPECIAL or not u.stars or u.removable_equipment and not reclaim:
                continue
            snow = _field_slot(board, "雪衣")
            transfer = (reclaim and u.name in XUEYI_REPLACEMENTS and u.removable_equipment and snow
                        and xueyi_handoff_items(board, snow, self.worn.get(snow.point, ()), self.worn.get(slot.point, ())))
            return cw.SellUnitAction(slot, allow_equipped=bool(u.equipment), inherit_to="雪衣" if transfer else None)

    def _supply_sale(self, board, state):
        if not self.supply_for_sale:
            return None
        if best := best_sustain(board):
            self.supply_for_sale.discard(best.unit.name)
        if all(not s.occupied or s.unit or s.blocked for s in board.slots):
            self.supply_for_sale.intersection_update(s.unit.name for s in board.slots
                                                    if s.zone == "bench" and s.unit and s.unit.stars == 1)
        return self._sale(state, board, (s for s in board.slots if s.unit and s.unit.stars == 1
                                         and s.unit.name in self.supply_for_sale), reclaim=True)

    def _assets(self, state, board, swap):
        for tool in state.consumables:
            if (tool.name not in (*PROJECTORS, "好运令牌") or tool.name in self.consumed
                    or tool.name in state.deferred_ops or tool.charges == 0):
                continue
            if target := firefly_tool_target(board, tool.name):
                return cw.UseConsumableAction(tool.name, target, tool.point, allow_unread_charges=True)
        if swap or "配装" in state.deferred_ops:
            return None
        donor = (_field_slot(board, "雪衣") and any(s.zone == "bench" and s.unit
                 and s.unit.name in XUEYI_REPLACEMENTS and s.unit.removable_equipment for s in board.slots))
        if not (state.disassembly_tool_ready or state.inventory_items or donor
                or any(c.occupied for c in state.inventory_cells)):
            return None
        for s in board.slots:
            if (s.zone == "bench" and s.unit and s.unit.removable_equipment and not s.blocked
                    and s.point not in self.worn and self.should_read_equipment(s, state.inventory_items)
                    and f"穿戴核对:{s.point}" not in state.deferred_ops
                    and (donor and s.unit.name in XUEYI_REPLACEMENTS or state.disassembly_tool_ready)):
                return cw.RunEquipAction(sync_slot=s)
        layout = (board.slots, board.used, board.capacity, board.level, board.hp, board.consecutive_losses,
                  one_loss_from_exit(board) and board.gold is not None and board.gold < 5,
                  state.inventory_items, state.inventory_cells, state.worn_gear,
                  state.wrench_charges, state.furnace, self.formation_deferred)
        if not state.equip_done or self.equip_layout != layout:
            self.equip_layout = layout
            return cw.RunEquipAction()
        if donor and (source := _FireflyGear(self, board, state).sale_donor()):
            return self._sale(state, board, (source,), reclaim=True)

    def decide_prep(self, state: cw.PrepSnapshot) -> cw.PrepAction:
        self._node(state.stage)
        self.mode = state.mode
        if self.battle_stage and self.battle_stage != state.stage:
            # 已回到完整棋盘仍没有可信生命，按零损收尾。
            self.combat_losses.clear()
            self.battle_stage = None
        self.observe_inventory(state.inventory_items, state.worn_gear)
        board = self._view(state.board, complete=True)
        stage, deferred = board.stage, state.deferred_ops
        if state.is_reward_node:
            self.mark_reward_node(stage)
        reward = stage in self.reward_nodes
        self.formation_deferred = "部署" in deferred
        snow = _field_slot(board, "雪衣")
        self.snow_available = bool(snow and not snow.unit.has_halo and snow.point not in self.halo_excluded)
        self.supply_finishing_items = self._finishers(board, state.wrench_charges)
        if state.pending_moves:
            return (_pending_move(board, state.pending_moves, state.failed_moves)
                    or cw.BlockPrepAction(f"{stage} 连续调位的来源或落点未核实，停止推进"))
        if state.halo_preview:
            return cw.EnterHaloAction()
        if state.has_uncollected_rewards:
            return cw.CollectRewardsAction(verify_glow=stage == "1-1" and not board.used)
        if state.rail_entry and "开拓商店查看" not in deferred and not self.rail_seen:
            self.rail_seen = True
            return cw.OpenRailShopAction(stage, state.rail_entry)
        exp = self._experience(board, state.experience_cost, deferred)
        if exp and board.exp and _level_nine_after_loss(board):
            return exp
        moves = () if self.formation_deferred else deployment(board)
        swap = (len(moves) >= 2 and moves[0][1].zone == "bench" and moves[1][1].point == moves[0][0].point
                and moves[1][0] == stronger_bench_copy(board, moves[0][0]))
        if action := self._assets(state, board, swap) or self._supply_sale(board, state):
            return action
        active = _active_names(board) & board.sustain
        best = best_sustain(board)
        if (not reward or stage in ("1-1", "1-2") or swap or len(active) != 1
                or best and best.unit.name not in active
                or any(s.unit.name in ("花火", "翡翠") for s in _bench_candidates(board))):
            if action := _move_plan(board, moves, state.failed_moves):
                return action
        if action := (self._sale(state, board, retired_firefly_carries(board), reclaim=True)
                      or self._sale(state, board, surplus_support_copies(board))):
            return action
        catalog = state.cached_shop
        known = catalog and catalog.stage == stage and catalog.refreshes == state.refreshes_used
        if known and not board.has_bench_space and board.gold and not shop_purchase(board, catalog.offers):
            for spare in off_roster_bench(board):
                if spare.unit.name in board.sustain:
                    continue
                freed = replace(board, slots=tuple(_empty(s) if s == spare else s for s in board.slots))
                if shop_purchase(freed, catalog.offers) and (sale := self._sale(state, board, (spare,))):
                    return sale
        if reward:
            if board.gold and (visit := self._shop_visit(state, board, "natural")):
                return visit
        else:
            price = state.experience_cost if "经验" not in deferred else None
            if sale := self._sale(state, board, off_roster_bench(board, expansion_price=price)):
                return sale
            if state.disassembly_tool_ready and board.has_bench_space and "拆装" not in deferred:
                gear = _FireflyGear(self, board, state)
                if action := gear.upgrade():
                    return action
            merge = has_merge_pair(board)
            if (self.space_checks < 2 and not board.has_bench_space and not merge and board.gold
                    and "备战腾位" not in deferred and _spare_to_sell(board)):
                self.space_checks += 1
                if action := self._sale(state, board, disposable_bench(board)):
                    return action
            if board.has_bench_space or merge or not known:
                if visit := self._shop_visit(state, board, "normal"):
                    return visit
            if exp:
                self.experience_probe |= exp.probe
                return exp
            if (stage.startswith("3-") and stage != board.final_node and one_loss_from_exit(board)
                    and board.firefly_full_set and sum(n in cw.BASIC for n in state.inventory_items) == 1
                    and self.last_material_layout != (board.slots, state.inventory_items)):
                self.last_material_layout = (board.slots, state.inventory_items)
                return cw.RunEquipAction(before_battle=True)
        if state.advance_text == "选择主角":
            return cw.EnterHaloAction()
        if not state.advance_text or not (state.advance_text == "出战" or state.advance_text.startswith("跳过")
                                          or state.advance_text in cw.NON_COMBAT_ADVANCE):
            return cw.BlockPrepAction(f"{stage} 未核实推进按钮，保留棋盘")
        if state.advance_text == "出战":
            if not board.front_count or board.used > board.capacity:
                return cw.BlockPrepAction(f"{stage} 前台为空或人口超限，保留棋盘")
            if not active and not firefly_sustain_optional(stage) and not best:
                if not board.has_bench_space:
                    spare = (s for s in off_roster_bench(board) if s.unit.name not in board.sustain)
                    if sale := self._sale(state, board, spare):
                        return sale
                if board.has_bench_space and (visit := self._shop_visit(state, board, "sustain")):
                    return visit
                return cw.BlockPrepAction(f"{stage} 补购后仍无生存角色可上场，停止出战")
        return cw.AdvanceBoardAction(recheck_gold_orbs="晶矿" in deferred and "金球复查" not in deferred)

    def decide_overflow(self, state: cw.OverflowSnapshot) -> cw.OverflowAction:
        self._node(state.stage)
        board = self._view(state.board, state.worn_gear)
        if len(board.empty_bench) >= state.minimum_free:
            return cw.OverflowAbortAction("已有足够空席，等待安放")
        moves = deployment(board, overflow=True)
        if moves and board.used == len(board.field):
            src, dst = moves[0]
            if ((src.point, dst.point) in state.failed_moves or src.point in state.blocked_points
                    or dst.point in state.blocked_points or len(moves) > 1):
                return cw.OverflowAbortAction("腾位调位受阻或交接尚未完成")
            return cw.OverflowMoveAction(src, dst)
        if not state.optional and (exp := self._experience(board, state.experience_cost, state.deferred_ops)):
            return cw.OverflowBuyExpAction(exp.times, exp.probe)
        candidates = disposable_bench(board)
        if board.stage == board.final_node and board.front_count and board.used == board.capacity:
            candidates += tuple(s for s in board.slots if s.zone == "bench" and s.unit and s.unit.stars == 1
                                and s.unit.name not in {board.core, "大丽花", "昔涟", "砂金·戏浪"})
        if not state.optional:
            candidates += overflow_reserves(board)
        for s in candidates:
            if (s.point not in state.blocked_points and s != best_sustain(board) and not s.fixed_partner
                    and not s.blocked and not s.unit.has_halo and s.unit.name not in SPECIAL
                    and s.unit.equipment == 0 and s.unit.name not in self.inherited):
                return cw.OverflowSellAction(s)
        return cw.OverflowAbortAction("备战席已满且没有可安全出售的角色")

    def halo_review(self, stage):
        if stage and stage.startswith("2-") and not (stage == self.stage and self.snow_available):
            return cw.HaloReview(LINEUP.core)

    def record_worn_halo(self, owner, title):
        if owner == LINEUP.core:
            self.firefly_halo = title

    def allow_halo_skip(self, stage):
        return True

    def allow_halo_replacement(self, stage, target, previous=None):
        return bool(stage and stage.startswith("2-") and target.unit and target.unit.name == LINEUP.core
                    and self.firefly_halo in FIREFLY_HALO_POINTS and previous in (None, self.firefly_halo))

    def record_halo_selection(self, stage, target, title):
        if target.unit:
            self.last_halo_holder = target.unit.name
            self.record_worn_halo(target.unit.name, title)

    def record_halo_replacement(self, stage, owner, before, title):
        self.record_halo_selection(stage, owner, title)

    def record_halo_refresh(self, state, action):
        free, paid = self.halo_refresh_spending.get(state.stage, (0, 0))
        self.halo_refresh_spending[state.stage] = (free + (state.refresh_price == 0),
                                                   paid + (state.refresh_price > 0))

    def decide_halo_target(self, state: cw.HaloTargetSnapshot) -> cw.HaloTargetAction:
        self._node(state.stage)
        board = self._view(state.board)
        second = state.stage.startswith("2-")
        durable = {"波提欧", "大丽花", "雪衣", "乱破", "忘归人", "花火", "风堇", "寒鸦"}
        candidates = [s for s in state.candidates if s.unit and not s.blocked and s.occupied
                      and s.point not in state.excluded | self.halo_excluded
                      and (s.zone == "front" or s.zone == "back" and s.unit.name in durable)
                      and (not s.unit.has_halo or self.allow_halo_replacement(state.stage, s))]
        if second:
            candidates = [s for s in candidates if s.unit.name not in XUEYI_REPLACEMENTS] or candidates
        if not candidates:
            return None
        target = max(candidates, key=lambda s: (second and s.unit.name == "雪衣", s.unit.name == board.core,
                                                s.unit.name in durable, s.unit.is_output,
                                                slot_priority(board, s.unit, s.zone)))
        strict = second and (target.unit.name == "雪衣" or target.unit.name == board.core
                             and (target.unit.has_halo or bool(self.firefly_halo)))
        return cw.SelectHaloTargetAction(target, strict_identity=strict or target.point in state.strict_targets,
                                         target_first=True)

    def _halo_scores(self, state, board, difficulty=0):
        target = state.target.unit
        field = [s.unit for s in board.field if s.unit and not s.blocked]
        two = sum(u.stars or 0 for u in field if (u.cost or SUPPLY_COST.get(u.name)) == 2)
        one = sum(1 + (u.stars == 3) for u in field if (u.cost or SUPPLY_COST.get(u.name)) == 1)
        safe = (board.hp is not None and board.hp >= 80 and not board.recent_loss
                and len(_active_names(board) & FIREFLY_BREAK) >= 4)
        titles = [(c.index, c.title) for c in state.options if c.title and c.index in (0, 1)]
        for support in (False, True):
            if result := _rank_halos(titles, state.gold, difficulty, support, LINEUP.halos,
                                     target.name == board.core, target, one, two, safe, board):
                return result

    def _halo_refresh(self, state, board, effect):
        free, paid = self.halo_refresh_spending.get(state.stage, (0, 0))
        cost, gold = state.refresh_price, state.gold
        attempt = state.attempt_round
        if (cost is None or cost < 0 or gold is None or (state.refresh_remaining or 0) <= 0
                or attempt >= state.refresh_limit or not cost and free >= 2):
            return None
        titles = {c.index: c.title for c in state.options}
        index = attempt % 2
        if effect:
            score, column, _ = effect
            index = 1 - column
            if score >= 80 or attempt >= 2 or cost and attempt or not resolve_halo(titles.get(index, "")):
                return None
        else:
            unknown = [i for i, title in titles.items() if title and not resolve_halo(title)]
            if len(unknown) == 1:
                index = unknown[0]
            elif not titles.get(index):
                index = 1 - index
        if not titles.get(index):
            return None
        reserve = 2 if (state.target.unit.name == board.core and all(
            titles.get(i) in ("共生战衣", "乱披风拳法") for i in (0, 1))) else 5
        if gold >= 50:
            reserve = 50
        if cost and (paid or state.refresh_spent or cost > 1 or gold < 15 or gold - cost < reserve
                     or gold // 10 != (gold - cost) // 10 or should_buy_exp(board, 4)):
            return None
        return cw.RefreshHaloAction(index)

    def probe_halo_option(self, state):
        return self.decide_halo_option(replace(state, probe_only=True))

    def decide_halo_option(self, state: cw.HaloSnapshot) -> cw.HaloOptionAction:
        target = state.target
        if (not state.target_verified or not target or not target.unit or not state.board
                or target.point in state.excluded or target not in state.board.field or target.blocked):
            return cw.SkipHaloAction()
        board = self._view(state.board)
        core = target.unit.name == board.core
        replacing = core and state.stage.startswith("2-") and (target.unit.has_halo or self.firefly_halo)
        if state.stage.startswith("2-") and (replacing or target.unit.name == "雪衣") and not state.strict_identity:
            return cw.SkipHaloAction()
        effect = self._halo_scores(state, board)
        if state.probe_only:
            return (cw.SelectHaloOptionAction(effect[1], target, strict_identity=state.strict_identity)
                    if effect else cw.SkipHaloAction())
        if refresh := self._halo_refresh(state, board, effect):
            return refresh
        effect = effect or self._halo_scores(state, board, 5)
        identified = any(resolve_halo(c.title or "") for c in state.options)
        if (replacing and identified and (not effect or not firefly_halo_upgrade(
                self.firefly_halo, effect[2], effect[0], target.unit, board))
                or not effect and identified and not state.can_skip and core and len(state.candidates) > 1):
            self.halo_excluded.add(target.point)
            return cw.ReselectHaloTargetAction(target)
        if not effect:
            return cw.SkipHaloAction()
        return cw.SelectHaloOptionAction(effect[1], target, self.firefly_halo if replacing else "",
                                         strict_identity=state.strict_identity)

    def _finishers(self, board, charges):
        fly = _field_slot(board, board.core)
        if not fly or fly.zone != "front" or fly.unit.equipment not in (2, 3) or fly.unit.equipment == 3 and not charges:
            return frozenset()
        worn = self.worn.get(fly.point, ())
        missing = Counter(("反重力皮靴", "反重力皮靴", "光速螺旋桨")) - Counter(worn)
        if missing.total() != 1 or len(worn) != fly.unit.equipment:
            return frozenset()
        goal = next(iter(missing))
        if goal in available_firefly_goals(tuple(enumerate(self.inventory))):
            return frozenset()
        return frozenset({goal} | {n for n in FIREFLY_MATERIALS for other in self.inventory
                                   if other in FIREFLY_MATERIALS and RECIPES.get(frozenset((n, other))) == goal})

    def _supply(self, state, board, cards):
        def rank(c):
            fee = SUPPLY_COST.get(c.title, 0)
            premium = c.title in ("雪衣", "翡翠") and fee == 5
            items = c.supply_item.split("、")
            return (not self.supply_finishing_items.isdisjoint(items), premium, premium and c.title == "雪衣",
                    "轮滑鞋" in items, firefly_supply_need(board, c.title), fee, -_left(c))
        names = {c.title for c in cards}
        keep = (board and _dahlia_count(board) in (2, 8) and "大丽花" in names
                or board and _first_plane(board) and board.recent_loss and board.core in names
                and (not _owned(board, board.core) or not board.core_upgraded and _merge_ready(_owned(board, board.core))))
        if (state.refresh_available and not keep and not state.attempted_indices and not any(c.selected for c in cards)
                and not any(c.title in {"雪衣", "翡翠"} or "轮滑鞋" in c.supply_item.split("、")
                            or not self.supply_finishing_items.isdisjoint(c.supply_item.split("、")) for c in cards)):
            return cw.RefreshDialogAction()
        eligible = [c for c in cards if not c.selected and c.title not in SPECIAL and (c.title or c.supply_item)]
        ranked = sorted(eligible, key=rank, reverse=True)
        return cw.SelectDialogIndicesAction(tuple(c.index for c in ranked))

    def record_supply_selection(self, state, indices):
        if not state.board:
            return
        board = self._view(state.board)
        owned = {u.name for u in board.units}
        for c in state.cards:
            if (c.index in indices and c.title and c.title not in owned | SPECIAL | {"雪衣", "翡翠", "角色未辨认"}
                    and not firefly_supply_need(board, c.title)):
                self.supply_for_sale.add(c.title)

    def record_supply_board(self, state, indices, board):
        if all(s.unit or s.blocked or not s.occupied for s in board.slots):
            self.supply_for_sale.intersection_update(s.unit.name for s in board.slots
                                                    if s.zone == "bench" and s.unit and s.unit.stars == 1)
        if best := best_sustain(self._view(board)):
            self.supply_for_sale.discard(best.unit.name)

    def record_investment(self, state, group):
        self.investments.update(c.title for c in state.cards if c.index in group and c.title)

    def _investment(self, state, board):
        by_index = {c.index: c for c in state.cards}
        groups = state.groups or tuple((i,) for i in by_index)
        environment = state.title == "投资环境"
        refresh = state.refresh_available and not any(c.selected for c in state.cards)
        if environment and refresh and not state.catalog_first and reroll_opening_environments(
                tuple(c.title for c in state.cards)):
            return cw.RefreshDialogAction()
        choices = []
        for group in groups:
            if not group or not all(i in by_index for i in group):
                continue
            cards = [by_index[i] for i in group]
            effects, costs = [], []
            for c in cards:
                if not c.title:
                    break
                text = c.effect_text if c.title in c.effect_text else c.title + "。" + c.effect_text
                evidence = "。".join((text, c.raw_risk_text or "", c.raw_cost_text or ""))
                if any(n in investment_text(evidence) for n in INVESTMENT_BLACKLIST):
                    break
                effects.append(text)
                if environment or investment_text(c.title) not in self.investment_whitelist:
                    costs.append(investment_cost_text(evidence))
                for i, raw in enumerate(c.group_costs):
                    if i >= len(cards) or environment or investment_text(cards[i].title) not in self.investment_whitelist:
                        owner = cards[i].title if i < len(cards) else ""
                        costs.append(investment_cost_text(owner + raw))
            if len(effects) != len(cards):
                continue
            effect = "。".join(effects)
            if _costly("。".join(costs)) or any(word in effect for word in INVESTMENT_RESTRICTIONS):
                continue
            score = _event_score(effect, board, state.stage)
            score += sum(investment_fit(text, state.stage, board, BOSS_STAGES[state.mode])[0] for text in effects)
            catalog = (state.catalog_first and any(c.uncollected for c in cards)
                       and not re.search(r"从商店中移除|交换[^。；]{0,24}(?:生命值|金币)|移除[^。；]{0,24}角色", effect))
            choices.append((catalog, score, group))
        best = max(choices, key=lambda t: t[:2])[2] if choices else None
        if refresh and not environment and all(c.title for c in state.cards):
            compare = not state.catalog_first and groups == ((0,), (1,), (2,))
            options = tuple(g for g in state.refreshable_groups if not best or compare and g != best)
            if options:
                return cw.RefreshDialogAction(options)
        return cw.SelectDialogIndicesAction(best) if best else cw.SkipDialogAction()

    def decide_tea_menu(self, state):
        item = next((c for c in state.cards if c.selected), None) or next(iter(state.cards), None)
        if item and item.point:
            return cw.ClickDialogPointAction(item.point, item.title, allow_menu_change=False)
        return cw.SkipDialogAction()

    def decide_dialog(self, state: cw.DialogSnapshot) -> cw.DialogAction:
        self.mode = state.mode
        page, title = state.page, state.title
        board = self._view(state.board, state.worn_gear or None)
        cards = [c for c in state.mentor_candidates or state.cards if c.index not in state.attempted_indices]
        if page == Page.TEA:
            return self.decide_tea_menu(state)
        if page == Page.TREASURY and state.claim_point:
            return cw.ClickDialogPointAction(state.claim_point, "领取全部")
        if title == "补给阶段":
            return self._supply(state, board, cards)
        if title in ("投资环境", "投资策略", "请选择投资策略"):
            return self._investment(state, board)
        if title == "遭遇节点":
            known = [c for c in cards if c.encounter_stars and c.encounter_stars > 0]
            if not any(c.encounter_stars == 1 for c in known):
                if len(known) != 2:
                    return cw.SkipDialogAction()
                if state.refresh_available and (state.refresh_remaining or 0) > 0:
                    return cw.RefreshEncounterAction(state.stage, state.cards, state.refresh_remaining)
            return _pick(min(known, key=lambda c: (c.encounter_stars, _left(c))))
        if not cards:
            if state.fallback_point and title in ITEM_CHOICES:
                return cw.ClickDialogPointAction(state.fallback_point, "详情上方的奖励")
            return cw.SkipDialogAction()
        if page == Page.HALO_MENTOR:
            learner = state.learner or self.last_halo_holder
            field = _active_names(board) if board else set()
            active = [members for _, minimum, members in OPENING_BONDS
                      if learner and learner not in members and len(field & members) >= minimum]
            chosen = max(cards, key=lambda c: sum(c.title in members for members in active))
            return cw.SelectDialogIndicesAction((chosen.index,), learner=learner)
        if page == Page.SVAROG_MODIFICATION:
            return _pick(next((c for c in cards if c.price == 0), None))
        if page in (Page.GARDEN, Page.HACK):
            return _pick(min((c for c in cards if c.effect_text), key=_effect_priority, default=None))
        if page in (Page.DRAGON_CLEANSE, Page.DRAGON_BOND):
            return _pick(cards[0])
        if page in (Page.DANCE, Page.RANGER) or title in ("选择主角", "请选择主角"):
            sequence = (*LINEUP.dancers, *LINEUP.preferences) if page == Page.DANCE else (
                LINEUP.preferences if page == Page.RANGER else LINEUP.front)
            return _pick(min((c for c in cards if not c.selected), key=lambda c: (
                _order(sequence, c.title), _left(c)), default=None))
        if title in ("员工招募书", "员工聘用书", "专家邀请函") or "费聘用书" in title or "费招募书" in title:
            best = best_sustain(board) if board else None
            return _pick(min(cards, key=lambda c: (
                c.title in SPECIAL, bool(best and c.title in FIREFLY_SUSTAIN and c.title != best.unit.name
                                         and sustain_priority(c.title) <= sustain_priority(best.unit.name)),
                _order(LINEUP.preferences, c.title), c.title not in FIREFLY_SUSTAIN,
                state.pending_recruits.count(c.title), _left(c))))
        if title == "星徽秘典":
            order = tuple(n for n in (*LINEUP.emblems, *EMBLEM_PREFERENCES) if n != "连击星徽")
            return _pick(min((c for c in cards if c.title.endswith("星徽")),
                             key=lambda c: (_order(order, c.title), _left(c)), default=None))
        if title in ITEM_CHOICES or state.consumable_item or state.box_source:
            if board and state.consumable_slot:
                target = state.consumable_slot
                worn = dict(state.worn_gear).get(target.point, ())
                return _pick(max(cards, key=lambda c: equipment_score(
                    board, EquipmentOption(target, Equipment(c.title), worn))))
            order = FIREFLY_ITEMS
            stock = state.inventory_items
            if state.stage.startswith("2-") and not _has_survival(board, dict(state.worn_gear) or self.worn):
                missing = "光能电池" if "生命之花" in stock else "生命之花"
                order = (*SURVIVAL_GEAR, "轮滑鞋", missing, "生命之花", "和平手枪", "量产型装甲", *order)
            if (board and title in WEAPON_BOXES and "轮滑鞋" in stock and "以太钻头" not in stock
                    and "光速螺旋桨" not in stock and "反重力皮靴" in board.firefly_worn_goals
                    and "光速螺旋桨" not in board.firefly_worn_goals):
                order = ("光速螺旋桨", "以太钻头", *order)
            items = (*LINEUP.preferences, *order, *SUPPLY_ITEMS)
            return _pick(min(cards, key=lambda c: (_order(items, c.title.removesuffix("·特权")),
                                                    c.title.endswith("·特权"), _left(c))))
        ranked = []
        for c in cards:
            effect = c.title + c.effect_text
            if _costly(effect) or any(word in effect for word in INVESTMENT_RESTRICTIONS):
                continue
            if score := _event_score(effect, board, state.stage):
                ranked.append((score, c))
        return _pick(max(ranked, key=lambda pair: pair[0])[1] if ranked else None)

    def observe_inventory(self, inventory, worn_gear):
        self.inventory = tuple(inventory)
        self.worn = dict(worn_gear)
        # 继承意图只跟随仍在包中的实物，不能把同名新奖励算成上一次返装。
        stock = Counter(self.inventory)
        for name in tuple(self.inherited):
            self.inherited[name] &= stock
            stock -= self.inherited[name]
            if not self.inherited[name]:
                del self.inherited[name]

    def record_equipment_progress(self, receipt):
        self._node(receipt.stage)
        self.last_equipment = receipt
        self.equip_layout = None
        if isinstance(receipt.action, cw.DisassembleAction):
            owner = receipt.action.slot.unit.name
            self.disassembled.add(owner)
            if receipt.action.same_owner_refit:
                self.refitting.add(owner)
        # 只记净变化。返料不扣，替代产物不记成配方目标。
        self.inventory = tuple((Counter(self.inventory) - Counter(receipt.consumed) + Counter(receipt.gained)).elements())

    def record_equipment_reward(self, items):
        # 选装和武装箱可能已通知同一笔实物净增。库存只按实物回执和完整观察更新。
        self.last_equipment_reward = tuple(items)
        self.equip_layout = None

    def record_loadout_sync(self, slot):
        self.worn.pop(slot.point, None)
        self.equip_layout = None

    def record_reforge(self, item):
        self.equip_layout = None

    def record_consumable(self, action):
        if action.item not in PROJECTORS:
            self.consumed.add(action.item)
        self.equip_layout = None

    def record_sale(self, name, successor, gear):
        self.supply_for_sale.discard(name)
        self.sold_transition.add(name)
        self.equip_layout = None
        if successor and gear:
            self.record_disassembly(successor, gear)

    def record_disassembly(self, successor, items):
        self.inherited.setdefault(successor, Counter()).update(items)

    def is_inherited_equipment(self, name, item):
        return self.inherited.get(name, {}).get(item, 0) > 0

    def record_equipped(self, name, item):
        if self.is_inherited_equipment(name, item):
            self.inherited[name][item] -= 1
            if not self.inherited[name].total():
                del self.inherited[name]

    def record_emblem_conflict(self, name, item):
        self.emblems.conflicts.add((EMBLEM_WEARER_ALIASES.get(name, name), item))

    def record_emblem_receipt(self, receipt: cw.EmblemReceipt):
        if receipt.result in (cw.EmblemResult.REFUSED, cw.EmblemResult.UNCHANGED):
            self.emblems.exclude(receipt.stage, receipt.target, receipt.item, EmblemReceipt[receipt.result.name])
        # APPLIED 由穿戴与库存回执入账。UNKNOWN 由调度停止，不登记排除。

    def should_read_equipment(self, slot, inventory):
        return bool(slot.unit and not slot.blocked and slot.unit.name not in SPECIAL
                    and (inventory or slot.unit.name in LINEUP.preferences or slot.unit.name in FIREFLY_SUSTAIN))

    def check_disassembly(self, inventory):
        return True

    @property
    def acquired_basic_counts(self):
        return ()

    def equipment_restrictions(self):
        return {f"{name}·{item}": "本局已拒绝" for name, item in self.emblems.conflicts} | {
            f"{name}·{item}": "本节点未生效" for stage, name, item in self.emblems.failed if stage == self.stage}

    def decide_inventory_equip(self, state: cw.InventoryEquipSnapshot) -> cw.InventoryEquipAction:
        self._node(state.stage)
        self.mode = state.mode
        self.observe_inventory(state.inventory, state.worn_gear)
        return _FireflyGear(self, self._view(state.board), state).choose()


def _left(card):
    return card.point[0] if card.point else card.index


def _order(sequence, name):
    return sequence.index(name) if name in sequence else len(sequence)


def _pick(card):
    return cw.SelectDialogIndicesAction((card.index,)) if card else cw.SkipDialogAction()


def _effect_priority(card):
    effect = card.effect_text
    priorities = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升",
                  "幸运一击伤害提升", *SAFE_BENEFITS, "获得更多", "获得额外")
    risky = any(risk in effect for risk in EVENT_RISKS) or bool(re.search(
        r"(?:敌人|敌方(?:小队|全体|目标)?)(?:获得|提高|提升|增加)", effect))
    boost = re.search(r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", effect)
    score = next((i for i, word in enumerate(priorities) if word in effect), len(priorities) + int(not boost))
    return risky, score, _left(card)


def _costly(text):
    text = text.replace("消耗品", "").replace("未损失小队生命值", "")
    text = re.sub(r"敌人难度降低(?=[1-9])", "", text)
    return any(word in text for word in EVENT_RISKS)


def _event_score(effect, board, stage):
    pressure = board is not None and board.hp is not None and board.hp <= 65
    score = sum(word in effect for word in SAFE_BENEFITS)
    if re.search(r"敌人难度降低[1-9]", effect):
        score += 13 + 4 * pressure
    if re.search(r"我方(?:小队|全体|角色|队友)[^。]{0,25}(?:恢复|回复|获得)[^。]{0,22}能量", effect):
        score += 8
    if "前台1号位" in effect and any(word in effect for word in ("伤害", "生命", "强度")):
        score += 5
    if re.search(r"回复\d+点?小队生命值", effect) and "最终首领战结束时" not in effect:
        score += 12 if pressure else 6
    if re.search(r"战斗开始\d+行动值后", effect):
        score -= 7 if stage.startswith("3-") else 3
    score += 14 * any(word in effect for word in ("好运来", "轮滑鞋", "反重力皮靴"))
    score += 8 * any(word in effect for word in ("武装箱", "2费角色", "击破星徽", "击破效率", "削韧"))
    score += 5 * any(word in effect for word in ("击破星徽", "免费刷新", "初始能量", "小小巨人星徽"))
    score += 4 * any(word in effect for word in ("武装箱", "进阶装备", "立刻获得", "立即获得"))
    score += 2 * any(word in effect for word in ("伤害增幅", "恢复能量", "速度增幅提高"))
    score += 3 * bool(re.search(r"我方(?:小队|全体|角色|队友)(?:均|额外|立即|将)?(?:恢复|回复|获得)[^，。！？；]{0,20}能量", effect))
    score += bool(re.search(r"获得(?:\d+|[一二两三四五六七八九十]+)(个|件|金币)", effect))
    return score + 3 * any(name in effect for name in LINEUP.preferences)


def _has_survival(board, worn):
    return bool(board and any(survival_recipient(board, s, n) for s in board.field if not s.blocked
                              for n in worn.get(s.point, ())))


class _FireflyGear:
    """一次背包或棋盘快照的配装计划。每次只返回一个能核实来源的动作。"""

    def __init__(self, policy, board, state):
        self.policy = policy
        self.state = state
        self.worn = dict(state.worn_gear)
        self.cells = {c.point: c for c in state.inventory_cells if c.occupied and c.point is not None}
        self.bag = tuple((p, c.item) for p, c in self.cells.items())
        self.stock = Counter(n for _, n in self.bag)
        self.charges = (state.wrench_charges or 0) if state.disassembly_tool_ready else 0
        self.core = _field_slot(board, board.core)
        if self.core and self.core.zone != "front":
            self.core = None
        self.snow = _field_slot(board, "雪衣")
        self.final = board.stage == board.final_node
        self.survival = _has_survival(board, self.worn)
        self.recipients = tuple(s for s in board.field if s.unit and s.unit.stars and not s.blocked
                                and s.unit.name not in SPECIAL and s.unit.equipment in (0, 1, 2))
        due = (not _first_plane(board) or sum(self.stock[n] for n in cw.BASIC) >= 4
               or any(self.stock[n] for n in SURVIVAL_GEAR))
        self.reclaim_only = (not due and not firefly_sustain_optional(board.stage) and self.charges >= 2
                             and any(s.unit.name in board.sustain for s in self.recipients)
                             and any(s.zone == "bench" and not s.blocked and s.unit and s.unit.name in board.sustain
                                     and s.unit.removable_equipment for s in board.slots))
        self.board = replace(board, needs_survival_gear=not self.survival and (due or self.reclaim_only))
        self.goals = available_firefly_goals(self.bag)
        self.keep_storm = board.xueyi_storm_count < 2 and any(
            s.unit and s.unit.name == "雪衣" and not s.blocked for s in board.slots)
        if self.keep_storm:
            self.goals.discard(XUEYI_STORM)
        self.temporary = any(n not in FIREFLY_CORE_GEAR for n in self.gear(self.core))
        self.spare_skates = None
        if (board.firefly_core_gear_ready and not self.final and self.core and
                (self.core.unit.equipment == 2 or self.temporary and self.charges)):
            self.spare_skates = max(0, self.stock["轮滑鞋"] - 2)

    def gear(self, slot):
        if slot and slot.unit.equipment and len(self.worn.get(slot.point, ())) == slot.unit.equipment:
            return self.worn[slot.point]
        return ()

    def _spare(self, point, item):
        if item is None:
            return self.cells[point].advanced
        return not item.endswith("星徽") and item not in (
            *cw.BASIC, *DIAMOND_MATERIALS, *SURVIVAL_GEAR, "随便骰子", "财富宝钻", "信心注入器", "行星钻地弹", HACKER_CHIP)

    def _keep_wrench(self):
        if not self.core:
            return False
        return (self.core.unit.equipment == 3 and bool(available_firefly_goals(self.bag))
                or not self.final and (self.temporary or self.core in self.recipients and any(
                    n not in FIREFLY_GOAL_GEAR and self._spare(p, n) for p, n in self.bag)))

    def _remove(self, source, target, purpose, minimum=1):
        unit = source.unit
        worn = self.gear(source)
        if (self.charges < minimum or not unit.removable_equipment or not unit.stars or not worn
                or not all(worn) or unit.name in self.policy.disassembled
                or source.point in getattr(self.state, "deferred_disassembly", ())
                or f"已拆装:{unit.name}" in getattr(self.state, "deferred_ops", ())):
            return None
        retained = ("翻飞之币",) if unit.name == "赛飞儿" else ()
        if Counter(retained) - Counter(worn):
            return None
        return cw.DisassembleAction(source, target, target.unit.name if target else None, purpose == "refit",
                                    worn, purpose, retained, minimum)

    def upgrade(self):
        for source in self.board.field:
            if not source.unit or not source.unit.removable_equipment:
                continue
            target = stronger_bench_copy(self.board, source, preserve_gear=False)
            if target and target.unit.equipment < source.unit.equipment:
                minimum = 1 + int(source != self.core and self._keep_wrench())
                if action := self._remove(source, target, "upgrade", minimum):
                    return action

    def _craft(self, name, pair):
        a, b = pair
        action = cw.CraftEquipmentAction((a[1], b[1]), name, (a[0], b[0]),
                                         allow_reverse_once=True, substitute="垃圾袋")
        if a[0] != b[0] and action.key not in self.state.unavailable_actions:
            return action

    def _equip(self, slot, name, *, origin=None, last=False, directed=True):
        worn = self.gear(slot)
        if not slot or not slot.unit.stars or slot.unit.equipment not in (0, 1, 2, 3):
            return None
        if name != HACKER_CHIP and len(worn) != slot.unit.equipment:
            return None
        if name != HACKER_CHIP and slot not in self.recipients:
            return None
        if name in DIAMOND_MATERIALS or (name in cw.BASIC and not last and (not self.final or worn)):
            return None
        if self.board.needs_survival_gear and not last and (
                name in SURVIVAL_PARTS or name in SURVIVAL_GEAR and not survival_recipient(self.board, slot, name)):
            return None
        if slot != self.core:
            if (not self.board.firefly_core_gear_ready and reserved_for_firefly(Equipment(name))
                    or uses_second_boot_material(Equipment(name), self.spare_skates)):
                return None
            if name == XUEYI_STORM and self.keep_storm and slot != self.snow:
                return None
        if name == "财富宝钻" and (slot == self.core or slot.unit.name not in FIREFLY_BREAK):
            return None
        if name == "随便骰子" and worn or name == "蓄能帆" and name in worn:
            return None
        emblem = bool(name and name.endswith("星徽"))
        if emblem and (slot == self.core or not self.policy.emblems.eligible(self.board.stage, slot, name, worn)):
            return None
        if origin is None:
            origin = next((p for p, n in self.bag if n == name), None)
        if origin is None or name is None and not self.cells[origin].comparable:
            return None
        mode = {HACKER_CHIP: cw.EquipAcceptance.CHIP, "随便骰子": cw.EquipAcceptance.DICE,
                None: cw.EquipAcceptance.UNKNOWN_ITEM}.get(name)
        if last:
            mode = cw.EquipAcceptance.LAST_BASIC
        action = cw.EquipInventoryItemAction(
            slot, name or "", origin, mode, worn, same_owner_refit=slot.unit.name in self.policy.refitting,
            allow_retry_once=directed and not mode and not emblem and self.stock[name] == 1,
            emblem=emblem, active_bond="击破" if name == "击破星徽" else None)
        if action.key not in self.state.unavailable_actions:
            return action

    def _core(self):
        slot = self.core
        worn = self.gear(slot)
        if not slot or len(worn) != slot.unit.equipment:
            return None
        goals = self.goals.copy()
        if len(worn) == 3:
            if not self.board.firefly_core_gear_ready:
                goals.discard("星航履")
            if firefly_refit_improves(worn, goals, temporary=self.temporary):
                return self._remove(slot, slot, "refit")
            return None
        useful = [n for n in goals if firefly_gear_quality((*worn, n)) > firefly_gear_quality(worn)
                  and not (n == "杀红眼" and not self.charges)
                  and not (n == "反重力皮靴" and n in worn and len(worn) == 2 and "光速螺旋桨" not in worn)]
        if useful:
            goal = max(useful, key=lambda n: firefly_gear_quality((*worn, n)))
            if self.stock[goal]:
                return self._equip(slot, goal)
            for a, b in combinations(self.bag, 2):
                if RECIPES.get(frozenset((a[1], b[1]))) == goal:
                    return self._craft(goal, (a, b))
        if not self.charges:
            return None
        pair = spare_drill_pair(self.bag, worn, reserve_grenade=not _first_plane(self.board) and not self.survival)
        if pair and not self.stock["虫洞掘进钻头"]:
            return self._craft("虫洞掘进钻头", pair)
        choices = []
        for p, n in self.bag:
            if (not self._spare(p, n) or not self.final and n in (None, "垃圾袋")
                    or n == XUEYI_STORM and self.keep_storm or n == XUEYI_SAW and self.snow
                    or len(worn) == 2 and any(firefly_gear_quality((*worn, g)) > firefly_gear_quality((*worn, n))
                                              for g in goals)):
                continue
            score = self._score(slot, n) if n else -len(worn)
            if not score and (n == "天基轨道炮" or n == XUEYI_SAW and not self.final):
                continue
            if action := self._equip(slot, n, origin=p, directed=False):
                choices.append(((bool(n), score), action))
        return _top_action(choices)

    def sale_donor(self):
        # 扳手不足时只允许已组成四人阵容的候补移交。出售仍走备战的原格与返装校验。
        if {"流萤", "雪衣", "大丽花", "忘归人"} <= _active_names(self.board):
            return self._snow(sale_only=True)

    def _snow(self, *, sale_only=False):
        snow, board = self.snow, self.board
        worn = self.gear(snow)
        if not snow or len(worn) != snow.unit.equipment:
            return None
        missing = Counter((XUEYI_STORM, XUEYI_STORM, XUEYI_SAW)) - Counter(worn)
        if snow.zone != "front":
            missing.pop(XUEYI_SAW, None)
        if not missing:
            return None
        full = len(worn) == 3
        reserve = int(not board.firefly_full_set and self.core is not None and self.core.unit.equipment == 3)
        minimum = reserve + 1 + int(full)
        if sale_only and (self.charges >= minimum or full and not self.state.disassembly_tool_ready):
            return None
        items = xueyi_handoff_items(board, snow, worn, self.stock)
        for n in items:
            if n in missing:
                if sale_only:
                    return None
                if full:
                    return self._remove(snow, snow, "refit", 1 + reserve)
                return self._equip(snow, n)
        donors = []
        for donor in board.slots:
            names = self.gear(donor)
            if (not donor.unit or donor.blocked or not names or not all(names) or not donor.unit.removable_equipment
                    or donor.unit.name in self.policy.disassembled
                    or donor.unit.name not in FIREFLY_BREAK - {board.core, "雪衣"}
                    or donor.zone == "bench" and donor.unit.name not in XUEYI_REPLACEMENTS):
                continue
            matches = Counter(names) & missing
            extras = donor.zone == "bench" and xueyi_handoff_items(board, snow, worn, names)
            if matches or extras and not full:
                if donor.zone == "bench" or self.charges >= minimum:
                    donors.append(((bool(matches), donor.zone == "bench", matches.total(),
                                    matches[XUEYI_STORM], -donor.index), donor))
        if sale_only:
            return _top_action(donors)
        if donors:
            return self._remove(_top_action(donors), snow, "transfer", minimum)
        if items and not full:
            return self._equip(snow, items[0])
        if XUEYI_STORM not in worn and XUEYI_STORM in self.gear(self.core):
            return self._remove(self.core, snow, "transfer")

    def _score(self, slot, item):
        return equipment_score(self.board, EquipmentOption(slot, Equipment(item), self.gear(slot)))

    def _survival(self):
        board = self.board
        if not board.needs_survival_gear:
            return None
        if any(self.stock[n] for n in SURVIVAL_GEAR):
            return _top_action([((self._score(s, n), -s.unit.equipment), action)
                                for s in self.recipients for _, n in self.bag if n in SURVIVAL_GEAR
                                and survival_recipient(board, s, n) and (action := self._equip(s, n))])
        if not self.reclaim_only and (plan := survival_recipe(self.bag, board, self.recipients)):
            return self._craft(plan[0], plan[1:])
        choices = []
        for donor in board.slots:
            worn = self.gear(donor)
            if (donor.zone != "bench" or donor.blocked or not worn or donor.unit.has_halo
                    or donor.unit.name not in board.sustain or donor not in surplus_sustain_bench(board)
                    and any(n not in SURVIVAL_GEAR for n in worn)):
                continue
            for s in self.recipients:
                rank = min((SURVIVAL_GEAR.index(n) for n in worn if survival_recipient(board, s, n)), default=None)
                if rank is not None and (action := self._remove(donor, s, "transfer", 2)):
                    choices.append(((-rank, s.unit.name in board.sustain, -donor.index, -s.index), action))
        return _top_action(choices)

    def _break_emblem(self):
        count = dict(self.state.active_bonds).get("击破")
        if self.stock["击破星徽"] and count in (1, 3, 5, 7):
            order = ("寒鸦", "花火", "风堇", "白露")
            for s in sorted(self.recipients, key=lambda s: (_order(order, s.unit.name), s.unit.equipment)):
                if action := self._equip(s, "击破星徽"):
                    return action

    def _allies(self):
        board = self.board
        if self.stock[HACKER_CHIP] and (holder := hacker_chip_holder(board)):
            if action := self._equip(holder, HACKER_CHIP):
                return action
        spare = ally_inventory(self.bag, board)
        recipes = [(n, None) for _, n in spare if n and n not in (
            *cw.BASIC, *DIAMOND_MATERIALS, HACKER_CHIP, "击破星徽")]
        finished = {n for n, _ in recipes}
        protection = {"很硬的甲", "痛觉阻断芯片"}
        armor = (not _first_plane(board) and not self.final and board.firefly_core_gear_ready and self.survival
                 and any(s.zone == "front" and s.unit and s.unit.name == "波提欧" for s in board.field)
                 and not any(protection.intersection(self.gear(s)) for s in board.field))
        for a, b in combinations(spare, 2):
            parts = frozenset((a[1], b[1]))
            n = RECIPES.get(parts)
            if (not n or n in finished or n == "天基轨道炮" and not (one_loss_from_exit(board) or self.final)
                    or armor and "量产型装甲" in parts and n not in protection
                    or n == "行星钻地弹" and any(n in self.gear(s) for s in board.field)
                    or n in ("杀红眼", "斩首行动") and board.needs_survival_gear):
                continue
            recipes.append((n, (a, b)))
        moves = deployment(board) if recipes else ()
        if moves and _first_plane(board) and not self.policy.formation_deferred:
            return None
        leaving = {s.point for s, t in moves if t.zone == "bench"}
        temporary = (self.charges and self.core in self.recipients and not (
            board.firefly_core_gear_ready and not board.firefly_full_set and "反重力皮靴" in self.goals))
        choices = []
        for s in self.recipients:
            if s.point in leaving or s == self.core and not temporary:
                continue
            for n, pair in recipes:
                if (s == self.core and n not in (XUEYI_SAW, KINETIC_SWORD)
                        or n == XUEYI_SAW and temporary and s != self.core
                        or n in SURVIVAL_GEAR and not survival_recipient(board, s, n)
                        or n == XUEYI_STORM and self.keep_storm and s != self.snow):
                    continue
                score = self._score(s, n)
                if score < 48 and (score <= 0 or pair and n != "随便骰子"):
                    continue
                action = self._craft(n, pair) if pair else self._equip(s, n)
                if action:
                    choices.append(((n == XUEYI_STORM and s == self.snow, score, s == self.snow,
                                     s.unit.name in FIREFLY_BREAK, not pair, -s.unit.equipment), action))
        return _top_action(choices)

    def _reforge(self):
        board, state = self.board, self.state
        if (not state.furnace or _first_plane(board) and not self.policy.formation_deferred and deployment(board)
                or self.core and self.core.unit.equipment != len(self.gear(self.core))):
            return None
        worn = self.gear(self.core)
        goals = Counter(worn) + self.stock
        replaceable = len(worn) == 2 or len(worn) == 3 and self.temporary and self.charges
        second = board.firefly_core_gear_ready and not board.firefly_full_set and not self.final
        target = 2 if replaceable and board.firefly_core_gear_ready and not self.final else 1
        needed = 2 * max(0, target - goals["反重力皮靴"]) + (not goals["光速螺旋桨"])
        drill = bool(not goals["光速螺旋桨"] and goals["轮滑鞋"] and not goals["以太钻头"])
        if not drill and not board.firefly_full_set and needed <= goals["轮滑鞋"]:
            return None
        candidate = surplus_for_reforge(self.bag, needs_survival=not self.survival, seek_drill=drill,
                                        seek_second_boot=second)
        if candidate:
            point, name = candidate
            action = cw.ReforgeItemAction(name, min_charges=1, source_cell=point, furnace=state.furnace,
                                          allow_icon_only=True)
            if action.key not in state.unavailable_actions:
                return action

    def _reclaim(self):
        board = self.board
        if not self.charges:
            return None
        holders = [s for s in retired_gear_holders(board) if s not in retired_firefly_carries(board)]
        if self.charges == float("inf") and _active_names(board) & board.sustain:
            holders.extend(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                           and s.unit.name in board.sustain and s.unit.name not in LINEUP.preferences
                           and s.unit.stars == 1 and not s.unit.has_halo and s.unit.removable_equipment)
        if self.recipients and (self.final or self.charges >= 2 or self.core in self.recipients):
            for s in holders:
                if action := self._remove(s, None, "reclaim", 1 + int(self._keep_wrench())):
                    return action

    def _last_material(self):
        board = self.board
        basics = [n for _, n in self.bag if n in cw.BASIC]
        if (len(basics) != 1 or not board.firefly_full_set or self.final or not board.stage.startswith("3-")
                or board.stage in self.policy.reward_nodes or not one_loss_from_exit(board)):
            return None
        n = basics[0]
        energy = ("雪衣", "寒鸦", "翡翠", "花火", "忘归人", "藿藿", "大丽花", "白露")
        choices = []
        for s in self.recipients:
            if s in (self.core, self.snow) or n == "光能电池" and s.unit.name not in energy:
                continue
            score = -energy.index(s.unit.name) if n == "光能电池" else equipment_score(
                board, EquipmentOption(s, Equipment(n), ()))
            if action := self._equip(s, n, last=True):
                choices.append(((score, -s.unit.equipment), action))
        return _top_action(choices)

    def _leftovers(self, *, wealth_only=False):
        choices = []
        for s in self.recipients:
            for p, n in self.bag:
                if (n in (HACKER_CHIP, "击破星徽") or wealth_only and n != "财富宝钻"
                        or not n and not self.board.firefly_core_gear_ready and not self.cells[p].advanced):
                    continue
                if action := self._equip(s, n, origin=p, directed=False):
                    score = self._score(s, n) if n else -s.unit.equipment
                    if not score and n == "天基轨道炮":
                        continue
                    choices.append(((bool(n), score, -s.unit.equipment), action))
        return _top_action(choices)

    def choose(self):
        if self.state.before_battle:
            return self._last_material() or cw.SkipEquipAction()
        return (self._core() or self._snow() or self._survival() or self._break_emblem() or self._allies()
                or self._reforge() or self._leftovers(wealth_only=True) or self._reclaim()
                or (self.final and self._leftovers()) or cw.SkipEquipAction())


def _top_action(choices):
    return max(choices, key=lambda pair: pair[0], default=(None, None))[1]


RUNNER = FireflyExecutor
