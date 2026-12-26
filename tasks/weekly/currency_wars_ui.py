"""S2 PC 棋盘识别。区域和点使用 1920×1080 设计坐标。"""

import re
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import cv2
import numpy as np
from PIL import Image

from utils import paths
from module.logger import log
from tasks.weekly.currency_wars_io import CurrencyWarsIO
from tasks.weekly.currency_wars_s2_card_catalog import (
    resolve_affix, resolve_environment, resolve_halo, resolve_investment,
)
from tasks.weekly import weekly_reward as reward_ui
from tasks.weekly.currency_wars_driver import (
    FORTUNE_TOKEN, HALO_RISKS, NON_COMBAT_ADVANCE, PRIVILEGE_CARD, PROJECTORS,
    employee_name as _employee_name,
    EQUIPMENT_REWARD as EQUIPMENT_REWARD, ITEM_CHOICES as ITEM_CHOICES,
    AHA_EQUIPMENT_REWARD as AHA_EQUIPMENT_REWARD,
    Consumable, FrameOptions, InventoryCell, Page, RailCatalog, RailOffer, base_equipment_name,
)
from tasks.weekly.currency_wars_driver import (
    BLUE_DIAMOND, DREAM_EMBLEM, PRIVILEGED_PROPELLER, RED_DIAMOND, ROASTED_SWEET_POTATO,
    Equipment, ITEMS,
)
from tasks.weekly.currency_wars_driver import (
    S2_DISPLAY_COSTS as DISPLAY_COSTS,
    S2_SUPPLY_COSTS, Offer, Point, Slot,
)

Area = tuple[int, int, int, int]
WHOLE = (0, 0, 1920, 1080)
SEASON = (35, 35, 290, 205)
HOME_START = (1300, 905, 1895, 1030)
HOME_POINTS = (30, 915, 430, 1025)
MODE_CARDS = (50, 174, 510, 550)
BOTTOM_RIGHT = (1200, 880, 1920, 1040)
MODE_HEADER = (570, 123, 1110, 200)
MODE_END_BUTTON = (1272, 924, 1520, 997)
END_MATCH_CONFIRM_BUTTON = (743, 696, 1215, 789)
END_ACTIVE_MATCH_CONFIRM_BUTTON = (570, 696, 935, 789)
RANK_MODE = (38, 840, 330, 925)
RANK_PROMOTION_LABEL = (183, 374, 400, 487)
RANK_NAMES = ("黑铁", "青铜", "翠钢", "钴银", "冰钛", "紫金", "投资大师", "资本帝王", "财富造物主")
RANK_ENEMY = (498, 925, 590, 990)
RANK_TIER = (75, 297, 335, 344)
RANK_AFFIXES = (629, 922, 720, 989)
INTRO_AFFIXES = (300, 950, 1220, 1015)  # 敌人难度右侧、下一步按钮左侧
# 底栏未检出框线时，仍可按原有的短标题布局严格核对。
INTRO_AFFIX_CENTERS = (382, 551, 722, 892)
RANK_EFFECTS = (710, 342, 1770, 491)
RANK_DOWN = (900, 809, 1021, 885)
RANK_STEP_UP = (960, 148)
RANK_STEP_DOWN = (960, 845)
RANK_RETURN = (1250, 925, 1495, 998)
WEEKLY_TITLE = reward_ui.WEEKLY_TITLE
WEEKLY_SCORE = reward_ui.WEEKLY_SCORE
REWARD_DISMISS = reward_ui.REWARD_DISMISS
BOARD_STAGE = (226, 25, 558, 122)
BOARD_CAPACITY = (850, 215, 1050, 290)
BOARD_CAPACITY_DIGITS = (894, 219, 1047, 290)
BOARD_SHOP = (1548, 945, 1696, 1012)
BOARD_GOLD = (1612, 890, 1686, 946)
BOARD_GOLD_DIGITS = (1617, 897, 1686, 941)
BOARD_GOLD_SINGLE = (1635, 897, 1686, 941)
BOARD_COIN = (1548, 890, 1640, 947)
BOARD_HP = (1422, 62, 1491, 100)
BOARD_XP = (236, 835, 359, 895)
BOARD_XP_GAIN = (196, 769, 392, 839)
BOARD_EXP = (235, 929, 354, 969)
BOARD_LEVEL = (242, 881, 352, 932)
BOARD_XP_COST = (303, 972, 342, 1008)
BOARD_FIGHT = (1690, 704, 1918, 800)
FRONT_Y, BACK_Y, BENCH_Y = 405, 667, 912
FRONT_X = (745, 888, 1030, 1173)
BENCH_POINTS = tuple((440 + i * 125, BENCH_Y) for i in range(9))
CARD_COST_PALETTE = np.array(((128, 131, 148), (44, 130, 121), (89, 112, 226), (143, 109, 248),
                              (209, 170, 79)), dtype=np.int16)
# 棋盘 7 费卡左紫右红，按两端分别取色。商店单点比色仍只识别原有五档。
BOARD_CARD_FEES = (1, 2, 3, 4, 5, 7)
BOARD_COST_LEFT = np.vstack((CARD_COST_PALETTE, np.array((208, 113, 231), dtype=np.int16)))
BOARD_COST_RIGHT = np.vstack((CARD_COST_PALETTE, np.array((222, 80, 131), dtype=np.int16)))
SHOP_ROW = (367, 283, 1682, 335)
SHOP_REFRESH = (1540, 451, 1700, 564)
SHOP_REFRESH_LABELS = ('刷新', '免费刷新')
SHOP_REFRESH_COST = (1594, 505, 1670, 558)
DETAIL_NAME = (1480, 199, 1806, 251)
DETAIL_PORTRAIT = (1446, 239)
# 角色名通常不少于两个字，单字名只有「刃」。开拓者显示玩家自定的名字，可能是任意单字。
SINGLE_CHARACTER_NAMES = frozenset(("刃",))
EMPLOYEE_NAME = r"(?:[\u3400-\u9fffA-Za-z&＆·.★☆]{2,18}|刃)(?:\d{1,3})?"
DETAIL_ROLE = (1508, 251, 1660, 315)
DETAIL_FUNCTION = (1740, 242, 1888, 340)
BENCH_BOX = (375, 925, 1496, 981)
DETAIL_EQUIP = (1360, 765, 1610, 900)
DETAIL_RECOMMEND = ('推荐', '装备推荐')
# 物品栏右列放满后向左扩列的区域。右列按格读取。
# 物品栏右列，以及物品超过六件后依次向左扩出的列。
INVENTORY_COLUMNS = (1844, 1766, 1688)
EXPANDED_INVENTORY_COLUMNS = (*INVENTORY_COLUMNS, 1610, 1532)
DETAIL_SELL = (1670, 879, 1885, 958)
DETAIL_SELL_PRICE = (1604, 885, 1725, 947)
DETAIL_SELL_DIGITS = (1650, 899, 1691, 932)
PARTNER_DETAIL_NAME = (1488, 498, 1790, 546)
PARTNER_DETAIL_ROLE = (1500, 546, 1680, 585)
PARTNER_DETAIL_TEXT = (1395, 612, 1865, 658)
RESULT_TITLE = (410, 135, 1350, 410)
RESULT_BUTTON = (650, 785, 1270, 1020)
MATCH_WIN_TITLES = ("对局胜利", "晋升成功")
MATCH_LOSS_TITLES = ("对局失败", "对局未完成", "晋升失败")
MATCH_WINS = ("挑战成功", *MATCH_WIN_TITLES, "触发晋升赛")
MATCH_LOSSES = ("挑战失败", *MATCH_LOSS_TITLES)
CHOICE_TITLE = (555, 38, 1370, 215)
CHOICE_CONFIRM = (615, 775, 1900, 1045)
INVESTMENT_CONFIRM = (850, 945, 1310, 1024)
INVESTMENT_CONFIRM_POINT = (960, 984)
EQUIPMENT_REWARD_TITLE = (835, 16, 1230, 65)
EQUIPMENT_REWARD_CENTERS = (1028, 738, 1319)
AHA_EQUIPMENT_CENTERS = (593, 883, 1174, 1464)
ITEM_SELECTION = (835, 65, 1230, 125)
ITEM_CARD_NAMES = (450, 279, 1590, 354)
ITEM_CARD_DETAILS = (450, 354, 1590, 410)
SUPPLY_CONFIRM = (1495, 949, 1890, 1021)
ENCOUNTER_CONFIRM = (895, 866, 1280, 936)
ENCOUNTER_CENTERS = (667, 1252)
ENCOUNTER_REFRESH = (645, 865, 854, 935)
INVESTMENT_CENTERS = (460, 960, 1460)
ENVIRONMENT_REFRESH = (672, 984)
INVESTMENT_REFRESH = ((389, 856), (888, 856), (1388, 856))
PAIRED_INVESTMENT_CENTERS = (514, 1005, 1409)
PAIRED_INVESTMENT_REFRESH = ((441, 841), (1135, 841))
EMPLOYEE_EVENT_TITLE = (600, 43, 1465, 102)
EMPLOYEE_EVENT_SUBTITLE = (636, 103, 1485, 161)
EMPLOYEE_EVENT_DETAILS = (440, 385, 1650, 436)
EMPLOYEE_EVENT_CONFIRM = (1280, 541, 1700, 626)
DANCE_SELECTION_PROMPT = (1300, 501, 1684, 542)
DANCE_CONFIRM_X = 1487
DANCE_MIN_CARD_GAP = 136
SVAROG_TITLE = (900, 51, 1190, 107)
SVAROG_SUBTITLE = (880, 114, 1210, 160)
SVAROG_COLUMNS = (
    ((463, 837), (859, 1234), (1257, 1631)),
    ((463, 738), (760, 1035), (1057, 1332), (1354, 1629)),
)
SVAROG_LAST_CARD = (1444, 285)  # 三列和四列布局的末卡都覆盖此处。
SVAROG_CONFIRM_POINT = (1492, 585)
GARDEN_TITLE = (920, 49, 1175, 111)
GARDEN_SUBTITLE = (908, 113, 1190, 153)
PREP_EXPAND = (460, 38, 670, 126)
BOARD_EFFECT_CONFIRM = (1310, 566, 1667, 633)
GARDEN_COLUMNS = ((444, 832), (852, 1240), (1260, 1649))
HACK_COLUMNS = ((563, 1017), (1070, 1534))
BOARD_EFFECT_PROMPT = (1300, 515, 1680, 566)
DRAGON_TITLE = (900, 30, 1190, 90)
DRAGON_SUBTITLE = (790, 76, 1330, 135)
DRAGON_PROMPT = (1280, 423, 1725, 584)
DRAGON_CONFIRM = (1280, 451, 1725, 655)
DRAGON_BOND_TITLE = (900, 45, 1200, 132)
DRAGON_BOND_PROMPT = (845, 112, 1260, 200)
DRAGON_BOND_CARDS = (575, 325, 1525, 448)
DRAGON_BOND_CONFIRM = (1300, 550, 1690, 725)
DRAGON_BOND_NAMES = ("召唤", "治疗", "连击", "反击")
DRAGON_BOND_SIDEBAR = (95, 212, 277, 790)
DRAGON_BOND_FIRST_CARD = (686, 352)
SUPPLY_CENTERS = (250, 605, 960, 1315, 1670)
SUPPLY_FOUR_CENTERS = (428, 783, 1137, 1492)
RAIL_TITLE = (655, 51, 1450, 108)
RAIL_DETAILS = (430, 409, 1540, 480)
RAIL_LAUNCH = (937, 352, 1093, 409)
RAIL_LAUNCH_CENTER = (1046, 260)
RAIL_UNLOCK = (1470, 312, 1640, 354)
RAIL_SPENT = (1480, 380, 1640, 434)
RAIL_COLUMNS = (556, 806, 1056, 1306)
TREASURY_TITLE = (885, 37, 1210, 83)
TREASURY_PROMPT = (885, 83, 1210, 118)
TREASURY_REFRESH = (1090, 483, 1255, 540)
TREASURY_CLAIM = (1340, 483, 1650, 540)
BOARD_ADVANCE = ("出战", "跳过", "选择主角", *NON_COMBAT_ADVANCE)
REVEAL_CONTINUE = (525, 650, 1780, 1065)
PARTNER_REVEAL_TITLE = (680, 453, 902, 520)
PARTNER_REVEAL_CONTINUE = (845, 682, 1080, 726)
PARTNER_REVEAL_CONTINUE_WIDE = (845, 682, 1080, 760)
HALO_HEADER = (610, 45, 1305, 115)
HALO_TARGET = (960, 446)
HALO_CONFIRM = (760, 913, 1152, 987)
HALO_GOLD = (1342, 930, 1426, 983)
HALO_REFRESH = (290, 739, 560, 816)
HALO_REFRESH_AREAS = (HALO_REFRESH, (1360, 739, 1638, 816))
HALO_FRONT = ((803, 618), (908, 618), (1013, 618), (1118, 618))
HALO_PORTRAIT_MIN_SCORE = 0.72
HALO_PORTRAIT_MIN_GAP = 0.08
HALO_EFFECTS = ((235, 401, 610, 758), (1320, 401, 1700, 758))
HALO_OPTION_POINTS = ((420, 435), (1499, 435))
HALO_TARGET_FACE = (930, 412, 989, 468)
HALO_DETAIL_BUTTON = (27, 919, 262, 994)
HALO_DETAIL_NAME = (813, 180, 1088, 225)
MENTOR_TITLE = (780, 40, 1250, 145)
MENTOR_PROMPT = (590, 78, 1460, 201)
MENTOR_CONFIRM = (1250, 451, 1760, 650)
MENTOR_CONFIRM_X = 1492
TEA_RETURN = (1600, 20, 1919, 115)
AUTO_CONTROLS = (1592, 17, 1912, 98)
AUTO_HINT = (0, 903, 144, 1023)
BATTLE_AUTO_CONTROL = (1724, 25, 1803, 75)
BATTLE_HUD = (650, 4, 855, 54)
AUTO_TOGGLE = (1764, 46)

SEASON_TITLE = "入画奇航"
MODE_NAMES = {"normal": "标准博弈", "overclock": "超频博弈"}
MODE_ENTRIES = tuple("进入" + name for name in MODE_NAMES.values())
CONTINUE_MATCH = ("继续进度", "继续对局", "继续博弈")
END_MATCH = ("结束并结算", "放弃并结算")
FORTUNE_REWARD = FORTUNE_TOKEN
S2_TOOLBAR = (1536, 106, 1896, 213)
S2_REWARD_TOOLS = (FORTUNE_REWARD, PRIVILEGE_CARD)
RECRUIT_CHOICES = ("员工招募书", "员工聘用书", "专家邀请函")
INVESTMENT_CHOICES = ("请选择投资策略", "投资策略")
# PP-OCRv4 容易把「孪」读成「李」，字表不含「铳」。仅在对应卡牌的标题行整词纠正。
_INVESTMENT_TITLE_FIXES = {"李生素数": "孪生素数"}
HALO_TITLE_FIXES = {"终结火": "终结火铳"}
CHOICES = (
    "投资环境", *INVESTMENT_CHOICES, "奇遇伙伴", "选择奇遇", "奇遇效果",
    "请选择主角", "选择主角", "选择主角光环", "主角光环",
    "伙伴事件", "遭遇节点", "补给阶段",
    *ITEM_CHOICES, *RECRUIT_CHOICES,
)


def point(label: "Label | None") -> Point | None:
    return label.point if label is not None else None


def _keep_parentheses(text: str) -> str:
    return re.sub(r'[\s「」『』【】]', '', text).replace("／", "/").replace("－", "-").replace("•", "·")


def normalized(text: str) -> str:
    return _keep_parentheses(text).replace("（", "(").replace("）", ")")


@dataclass(frozen=True)
class Label:
    text: str
    point: Point
    confidence: float = 1.0
    raw_text: str | None = field(default=None, compare=False, repr=False)


def _title_correction(label: Label | None, fixes: dict[str, str] | None) -> Label | None:
    if label and fixes and label.text in fixes:
        return Label(fixes[label.text], label.point, label.confidence, label.raw_text or label.text)
    return None


def reward_equipment_label(label: Label, title: str) -> Label:
    if title in ("特权武装箱", "阿哈·特权武装箱", PRIVILEGE_CARD) and label.text + "·特权" in EQUIPMENT_PRIVILEGED:
        return Label(label.text + "·特权", label.point, label.confidence)
    return label


def known_employee(text: str) -> bool:
    name = _employee_name(text)
    return name in DISPLAY_COSTS


def offer_stars(base: int, price: int | None) -> int | None:
    """货架星级只取决于图鉴费阶和实际报价。"""
    if price == base:
        return 1
    if price == 3 * base:
        return 2
    return None


def _shop_label(labels: list[Label], x: int) -> tuple[str, int | None]:
    """先分离独立报价。合框时保留完整图鉴名和两位数报价。"""
    text = "".join(label.text for label in labels)
    if known_employee(text):
        return _employee_name(text), None
    if labels and labels[-1].point[0] >= x + 200:
        start = -1
        if (len(labels) >= 2 and labels[-2].point[0] >= x + 200
                and labels[-2].text == "1" and re.fullmatch(r"[0-9]", labels[-1].text)):
            start = -2
        quote = "".join(label.text for label in labels[start:]).lstrip("?？")
        if re.fullmatch(r"[1-9][0-9]?", quote):
            name = "".join(label.text for label in labels[:start]).rstrip("?？")
            # 金币图标有时粘在姓名末尾。不能截断银狼LV.999。
            if not known_employee(name) and re.search(r"(?<=[\u3400-\u9fff])[0-9A-Za-z]$", name):
                name = name[:-1]
            return _employee_name(name), int(quote)
    for width in (2, 1):
        quote = text[-width:]
        if not re.fullmatch(r"[1-9][0-9]?", quote):
            continue
        name = text[:-width].rstrip("?？")
        if not known_employee(name) and re.search(r"(?<=[\u3400-\u9fff])[a-zA-Z]$", name):
            name = name[:-1]
        if known_employee(name):
            return _employee_name(name), int(quote)
    # 姓名漏字时保留报价，供局部姓名复核后校验。
    match = re.fullmatch(r"(.*?)[?？]?([1-9][0-9]?)", text)
    return (_employee_name(match[1]), int(match[2])) if match else (_employee_name(text), None)


def known_equipment(text: str) -> bool:
    return text in OBSERVED_ITEMS or text in (RED_DIAMOND, BLUE_DIAMOND)


def player_trailblazer(name: str) -> bool:
    """单字的玩家自定义开拓者名不算漏识别。单字角色「刃」照常识别。"""
    return bool(re.fullmatch(r"[\u3400-\u9fff]", name)) and name not in SINGLE_CHARACTER_NAMES


@lru_cache(maxsize=16)
def template(path: str) -> np.ndarray:
    with Image.open(paths.layout().install / "assets" / "images" / path) as image:
        return np.asarray(image.convert("RGB"))


@lru_cache(maxsize=1)
def _equipment_icon_patterns():
    icons = ((RED_DIAMOND, "s2_red_diamond.png"), (RED_DIAMOND, "s2_live_red_diamond.png"),
             (DREAM_EMBLEM, "s2_dream_emblem.png"),
             ("永动机", "s2_perpetual_motion.png"), ("冷笑话引擎", "s2_joke_engine.png"),
             ("反螺旋舞步", "s2_spiral_step.png"), ("蓄能帆", "s2_charge_sail.png"),
             ("痛觉阻断芯片", "s2_pain_block_chip.png"),
             ("信心注入器", "s2_live_confidence_injector.png"),
             ("追逐星辰", "s2_star_chaser.png"), (base_equipment_name(PRIVILEGED_PROPELLER), "s2_privileged_propeller.png"),
             ("掩体生成枪", "s2_live_cover_generator.png"), ("战场进化手册", "s2_live_combat_manual.png"),
             ("奇兽花园星徽", "s2_live_garden_emblem.png"), ("生命之环", "s2_live_life_ring.png"),
             ("小小巨人星徽", "s2_live_giant_emblem.png"),
             ("小小巨人星徽", "s2_live_giant_emblem_crafted.png"),
             (ROASTED_SWEET_POTATO, "s2_live_roasted_sweet_potato.png"),
             (BLUE_DIAMOND, "s2_live_blue_diamond.png"))
    extra_arts = inventory_art().items()
    arts = [(name, template(f"screen/currency_wars/{path}")) for name, path in icons]
    # 从 69×69 的完整图标居中裁取 48×48，同时保留偏左、偏下各一像素的实机模板。
    red = template("screen/currency_wars/s2_red_diamond.png")
    arts.append((RED_DIAMOND, next(_inventory_art_views(red, (69,)))))
    patterns = {}
    for name, art in (*arts, *extra_arts):
        images = tuple(cv2.resize(art, (size, size), interpolation=cv2.INTER_AREA) for size in (32, 36, 40))
        if name in ("反螺旋舞步", "蓄能帆", "生命之环"):
            # 以内侧图案定位，给装备格内的少量偏移留出余量。
            images += (images[-1][5:-5, 5:-5], images[-1][8:-8, 8:-8])
        if name == DREAM_EMBLEM or name in ("冷笑话引擎", "动能激发剑", "很硬的甲", "痛觉阻断芯片", "永动机", "杀红眼"):
            # 使用背包中放大后的内部图案，避开角标和裁切边缘。
            enlarged = cv2.resize(art, (56, 56), interpolation=cv2.INTER_AREA)
            images += (enlarged[10:-10, 10:-10], enlarged[14:-14, 14:-14])
        patterns[name] = (*patterns.get(name, ()), *images)

    inventory_patterns = []
    for name, art in extra_arts:
        images = []
        for view in _inventory_art_views(art, range(52, 73, 4)):
            crop = cv2.resize(view, (40, 40), interpolation=cv2.INTER_AREA)
            images.append(crop[3:-3, 3:-3])
        inventory_patterns.append((name, tuple(images)))
    return tuple(patterns.items()), tuple(inventory_patterns)


# BWIKI 装备一览（含各赛季）：https://wiki.biligame.com/sr/装备一览
EQUIPMENT_BASIC = ITEMS[:8]

EQUIPMENT_ADVANCED = (
    "反螺旋舞步", "星航履", "信心注入器", "光能盾牌", "光速螺旋桨", "动能激发剑",
    "反卫星狙击枪", "反重力皮靴", "很硬的甲", "战场进化手册", "掩体生成枪", "杀红眼",
    "武器大师", "永动机", "流星飞翼", "火力风暴潮", "热血沸腾拳", "物质分解液",
    "生命之环", "电磁弹射器", "痛觉阻断芯片", "碎星斩舰刀", "胜利之旗", "蓄能帆",
    "虫洞掘进钻头", "行星钻地弹", "追逐星辰", "闪光手榴弹", "随便骰子", "高周波电锯",
    "以牙还牙甲", "冷笑话引擎", "天基轨道炮", "斩首行动", "步步生花", "电光履",
    "绝对热量", "自适应外骨骼", "幻造巨铠", "未唱名面具",
)

EQUIPMENT_PRIVILEGED = (
    "信心注入器·特权", "光能盾牌·特权", "光速螺旋桨·特权", "冷笑话引擎·特权", "动能激发剑·特权",
    "反卫星狙击枪·特权", "反重力皮靴·特权", "天基轨道炮·特权", "很硬的甲·特权", "战场进化手册·特权", "掩体生成枪·特权",
    "斩首行动·特权", "杀红眼·特权", "武器大师·特权", "永动机·特权", "流星飞翼·特权",
    "火力风暴潮·特权", "热血沸腾拳·特权", "物质分解液·特权", "生命之环·特权", "电磁弹射器·特权",
    "痛觉阻断芯片·特权", "碎星斩舰刀·特权", "绝对热量·特权", "胜利之旗·特权", "蓄能帆·特权",
    "虫洞掘进钻头·特权", "行星钻地弹·特权", "追逐星辰·特权", "闪光手榴弹·特权", "随便骰子·特权", "高周波电锯·特权",
    "反螺旋舞步·特权", "星航履·特权", "未唱名面具·特权", "幻造巨铠·特权",
)

EQUIPMENT_EMBLEM = (
    "命运圣杯星徽", "欢愉星徽", "仙舟星徽", "列车同行星徽", "夜之半神星徽", "星间旅人星徽",
    "昼之半神星徽", "狼狩星徽", "盛会之星星徽", "贝洛伯格星徽", "银河学者星徽", "减益星徽",
    "击破星徽", "战技点星徽", "护盾星徽", "持续伤害星徽", "治疗星徽", "燃血星徽",
    "群攻星徽", "能量星徽", "追击星徽", "量子同频星徽", "仙舟舰队星徽", "千星商会星徽",
    "反击星徽", "召唤星徽", "奇兽花园星徽", "守护星徽", "小小巨人星徽", "幻月游戏星徽",
    "开拓银轨星徽", "星核猎手星徽", "梦境交织星徽", "连击星徽", "黄金大饭店星徽",
)
# 两个名称的图鉴图案逐像素相同，只有卡位文字能确定名称。
INDISTINGUISHABLE_EMBLEMS = frozenset(("护盾星徽", "守护星徽"))

# s2_equipment.png 与上游主图集布局一致：一列一件，三行依次为完整图标、角色详情和背包。
EQUIPMENT_NAMES = (*EQUIPMENT_BASIC, *EQUIPMENT_ADVANCED, *EQUIPMENT_EMBLEM, *EQUIPMENT_PRIVILEGED, "财富宝钻")
# 棋盘小格和放大图标的补充取景。星徽列从命运圣杯到量子同频。
CLOSEUP_ART_NAMES = (*ITEMS, "杀红眼", "虫洞掘进钻头", "行星钻地弹", "闪光手榴弹", "绝对热量", "幻造巨铠",
                     *EQUIPMENT_EMBLEM[:22])
# 64px 背包样本沿用上游扩展图集的列序，用于多尺寸匹配。
INVENTORY_ART_NAMES = (
    "光能盾牌", "动能激发剑", "天基轨道炮", "奇兽花园星徽", "小小巨人星徽", "幻造巨铠", "很硬的甲",
    "战场进化手册", "斩首行动", "未唱名面具", "杀红眼", "治疗星徽", "物质分解液", "碎星斩舰刀",
    "绝对热量", "虫洞掘进钻头", "行星钻地弹", "连击星徽", "闪光手榴弹",
)
INNER_ICON_EQUIPMENT = ("绝对热量", "闪光手榴弹", "痛觉阻断芯片", "很硬的甲", "掩体生成枪", "生命之环")
EQUIPMENT_ICON_OFFSETS = (
    tuple((dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if dx or dy),
    ((0, -8), (0, -4), (0, 4), (0, 8)),
)
OFFSET_ICON_ITEMS = (RED_DIAMOND, BLUE_DIAMOND, ROASTED_SWEET_POTATO)
EXTENDED_ICON_THRESHOLD = 0.75
EXTENDED_ICON_ART_MARGIN = 0.12
EXTENDED_ICON_MARGIN = 0.08
SPECIAL_ITEMS = ("财富宝钻", "破解芯片")
OBSERVED_ITEMS = (*EQUIPMENT_NAMES, "破解芯片")
FINISHED_ART_NAMES = (*EQUIPMENT_ADVANCED, *EQUIPMENT_EMBLEM, *SPECIAL_ITEMS)
EQUIPMENT_TEXT = re.compile("|".join(map(re.escape, sorted(OBSERVED_ITEMS, key=len, reverse=True))))


def _equipment_columns(filename, names):
    sheet = template(f"screen/currency_wars/{filename}")
    if sheet.shape[:2] != (120, 40 * len(names)):
        raise ValueError(f"货币战争装备图集尺寸与名称表不一致：{filename}")
    return {name: tuple(sheet[y:y + 40, x:x + 40] for y in (0, 40, 80))
            for name, x in zip(names, range(0, sheet.shape[1], 40))}


@lru_cache(maxsize=1)
def equipment_art():
    result = _equipment_columns("s2_equipment.png", EQUIPMENT_NAMES)
    result.update(_equipment_columns("s2_hacker_chip.png", ("破解芯片",)))
    return result


@lru_cache(maxsize=1)
def _closeup_art():
    columns = _equipment_columns("s2_equipment_closeups.png", CLOSEUP_ART_NAMES)
    return {name: tuple(tile for tile in tiles if tile.any()) for name, tiles in columns.items()}


@lru_cache(maxsize=1)
def inventory_art():
    sheet = template("screen/currency_wars/s2_extra_equipment.png")
    if sheet.shape[:2] != (64, 64 * len(INVENTORY_ART_NAMES)):
        raise ValueError("货币战争装备扩展图集尺寸与名称表不一致")
    return {name: sheet[:, x:x + 64] for name, x in zip(INVENTORY_ART_NAMES, range(0, sheet.shape[1], 64))}


def _normalized_art(image):
    sample = cv2.resize(image, (40, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
    sample -= sample.mean(axis=(0, 1))
    norm = np.linalg.norm(sample)
    return (sample / norm if norm else sample).ravel()


@lru_cache(maxsize=1)
def _privileged_originals():
    art = equipment_art()
    originals = np.stack([art[name][0] for name in EQUIPMENT_PRIVILEGED])
    # 从截图中提取共同的白色 V 笔画，排除装备本身的高光。
    white = originals[:, 26:38, 26:38].min(axis=3) > 195
    frequency = white.mean(axis=0)
    return EQUIPMENT_PRIVILEGED, np.stack([_normalized_art(im) for im in originals]), frequency > 0.85, frequency < 0.20


def same_tool_slot(expected: Point, observed: Point | None) -> bool:
    # 工具格间距约 77px。炉身与次数模板的中心会相差数像素。
    return observed is not None and max(abs(a - b) for a, b in zip(expected, observed)) <= 8


def _inventory_icon_center(x: int, y: int) -> Point:
    """只校正图标取样，保留原格位标识和拖动坐标。"""
    if not 240 <= y <= 665 or (x not in EXPANDED_INVENTORY_COLUMNS and x != 1767):
        return x, y
    # 两种读取入口的第二列分别使用 1766 和 1767，实测边框中心相同。
    if x == 1844:
        x = 1845
    elif x == 1767:
        x = 1766
    # 实测后面三行为 478、555、632，装备追踪条出现时整列下移 23 像素。
    if y in (479, 556, 633) or y - 23 in (479, 556, 633):
        y -= 1
    return x, y


def _inventory_art_views(art, scales):
    for scale in scales:
        image = cv2.resize(art, (scale, scale), interpolation=cv2.INTER_AREA)
        start = (scale - 48) // 2
        yield image[start:start + 48, start:start + 48]


@lru_cache(maxsize=4)
def _equipment_bank(source):
    if source == "inventory":
        samples = ((name, _inventory_art_views(art, range(52, 73))) for name, art in inventory_art().items())
    else:
        closeups = _closeup_art()
        samples = ((name, tiles + closeups.get(name, ())) for name, tiles in equipment_art().items()
                   if (name in EQUIPMENT_PRIVILEGED) == (source == "privileged")
                   and (name not in SPECIAL_ITEMS or source == "observed"))
    names, offsets, images = [], [], []
    for name, variants in samples:
        names.append(name)
        offsets.append(len(images))
        images.extend(_normalized_art(image) for image in variants)
    return tuple(names), offsets, np.stack(images)


def _same_emblem_symbol(sample, reference):
    # 群攻星徽两季沿用相同的金框和粉底，旧图的整图相似度仍可达 0.90。单独核对中央白色图案。
    def center(vector):
        return vector.reshape(40, 40, 3)[13:27, 13:27]

    return cv2.matchTemplate(center(sample), center(reference), cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.60


def _best_equipment(sample, source):
    names, offsets, images = _equipment_bank(source)
    # 卡位偏移时，同一列的三行和各个采样位置一起评分，再与其他装备比较。
    vectors = np.atleast_2d(sample)
    matches = np.einsum("ij,kj->ki", images, vectors)
    scores = np.maximum.reduceat(matches.max(axis=0), offsets)
    best = int(scores.argmax())
    if names[best] == "群攻星徽":
        row, column = np.unravel_index(matches.argmax(), matches.shape)
        if not _same_emblem_symbol(vectors[row], images[column]):
            return names[best], float(scores[best]), 0.0
    runner_up = np.partition(scores, -2)[-2]
    return names[best], float(scores[best]), float(scores[best] - runner_up)


_TRASH_BAG_HASH = 0x850B15A1E9500EBC
# 棋盘前、后台的图标透视不同。比较内芯，排除金框与卡面星标。
_WORN_TRASH_BAG_HASHES = (0x194B1B61D0981B17, 0x191397E15198BB37)


def _icon_hash(mark: np.ndarray) -> int:
    gray = cv2.cvtColor(mark, cv2.COLOR_RGB2GRAY)
    sample = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    edges = np.packbits(sample[:, 1:] > sample[:, :-1])
    return int.from_bytes(edges.tobytes(), "big")


def _worn_trash_bag(mark: np.ndarray) -> bool:
    if min(mark.shape[:2]) < 24:
        return False
    signature = _icon_hash(mark)
    if (signature ^ _TRASH_BAG_HASH).bit_count() <= 5:
        return True
    return (any((signature ^ ref).bit_count() <= 6 for ref in _WORN_TRASH_BAG_HASHES)
            and 0.25 < (mark.max(axis=2) < 75).mean() < 0.8 and mark[..., 1].std() > 35)


def equipment_name(mark: np.ndarray, *, extended=False, detailed_art=False, privileged=False) -> str | None:
    if min(mark.shape[:2]) < 12 or mark.std(axis=(0, 1)).max() < 24:
        return None
    sample = cv2.resize(mark, (40, 40), interpolation=cv2.INTER_AREA)
    vector = _normalized_art(sample)
    source = "observed" if extended or detailed_art else "standard"
    if privileged:
        source = "privileged"
    sample_name, sample_score, margin = _best_equipment(vector, source)
    if sample_score >= 0.85:
        if sample_name in INDISTINGUISHABLE_EMBLEMS:
            return None
        if margin >= 0.045:
            return sample_name
    if extended or detailed_art or privileged:
        name, confidence, separation = _best_equipment(vector, "inventory")
        # 入包动画中只接受与稳定背包样本高度吻合的图案。
        if confidence >= 0.95 and separation >= 0.10 and confidence >= sample_score:
            if not privileged:
                return name
            return name + "·特权" if name + "·特权" in EQUIPMENT_PRIVILEGED else None
    if extended and not privileged:
        # 背包与配方小图有留边，允许在固定图标格内少量缩放。
        def icon_score(patterns):
            return max(cv2.matchTemplate(sample, art, cv2.TM_CCOEFF_NORMED).max() for art in patterns)

        icons, inventory_icons = _equipment_icon_patterns()
        matches = {name: icon_score(patterns) for name, patterns in icons}
        ranked = sorted(((score, name) for name, score in matches.items()), reverse=True)
        score, name = ranked[0]
        if (score >= EXTENDED_ICON_THRESHOLD and (sample_name == name or score - sample_score >= EXTENDED_ICON_ART_MARGIN)
                and score - ranked[1][0] >= EXTENDED_ICON_MARGIN):
            return name
        # 放大裁切的中心图案只在原有扩展模板未确认时参与，并与两个图集的候选一起核对。
        for name, patterns in inventory_icons:
            matches[name] = max(matches[name], icon_score(patterns))
        ranked = sorted(((score, name) for name, score in matches.items()), reverse=True)
        score, name = ranked[0]
        if (score >= 0.82 and (sample_name == name or score - sample_score >= 0.12)
                and score - ranked[1][0] >= 0.12):
            return name
    # 全图集包含更多相似轮廓，弱匹配容易把空格背景认成手枪或钻头。
    if sample_score >= 0.60 and margin >= 0.10 and sample_name not in INDISTINGUISHABLE_EMBLEMS:
        return sample_name
    return None


@lru_cache(maxsize=1)
def _offset_icon_vectors():
    # 实机模板与格心采样都是 48×48，统一缩到 40×40 后可直接复用普通图集的归一化向量。
    return tuple((name, np.stack([_normalized_art(art) for art in patterns if art.shape[:2] == (40, 40)]))
                 for name, patterns in _equipment_icon_patterns()[0] if name in OFFSET_ICON_ITEMS)


def _offset_extra_icon(samples, vectors, art_score):
    """三种独立模板按各自的最高分比较，不套用普通图集的 0.60 阈值。"""
    candidates = []
    for name, templates in _offset_icon_vectors():
        scores = np.einsum("ij,kj->ki", templates, vectors).max(axis=1)
        index = int(scores.argmax())
        candidates.append((float(scores[index]), name, index))
    candidates.sort(reverse=True)
    score, name, index = candidates[0]
    if (score < EXTENDED_ICON_THRESHOLD or score - art_score < EXTENDED_ICON_ART_MARGIN
            or score - candidates[1][0] < EXTENDED_ICON_MARGIN):
        return None
    # 只在最佳位置执行原有的 32、36、40 三种尺寸及全部扩展模板竞争检查。
    return name if equipment_name(samples[index], extended=True) == name else None


@lru_cache(maxsize=8)
def scaled_equipment_templates(names, sizes):
    templates = []
    for name in names:
        images = equipment_art()[name] + _closeup_art().get(name, ())
        templates.append((name, tuple(cv2.resize(image, (size, size)) for image in images for size in sizes)))
    return tuple(templates)


def scaled_equipment_name(tile, names, sizes, threshold, margin):
    def match(art):
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(tile, art, cv2.TM_CCOEFF_NORMED))
        return score, x, y, art

    scores = []
    for name, arts in scaled_equipment_templates(names, sizes):
        best, x, y, art = max(map(match, arts), key=lambda result: result[0])
        scores.append((best, name, x, y, art))
    scores.sort(key=lambda result: result[:2], reverse=True)
    if (scores and scores[0][1] not in INDISTINGUISHABLE_EMBLEMS and scores[0][0] >= threshold
            and (len(scores) == 1 or scores[0][0] - scores[1][0] >= margin)):
        _, name, x, y, art = scores[0]
        if name == "群攻星徽":
            mark = tile[y:y + art.shape[0], x:x + art.shape[1]]
            if not _same_emblem_symbol(_normalized_art(mark), _normalized_art(art)):
                return None
        return name
    return None


@dataclass(frozen=True)
class ShopReadFailure:
    detail: str
    blank: bool = False


def absorber_active_affixes(slots: tuple[str | None, ...]) -> tuple[str | None, ...]:
    """吸星魔王左侧仅保留已识别的侵蚀，右侧未识别的位置仍须复核。"""
    position = slots.index("吸星魔王")
    erosion = tuple(name for name in slots[:position] if name and name.startswith("侵蚀·"))
    return erosion + slots[position:]


_ORB_ANGLES = np.linspace(0, 2*np.pi, 24, endpoint=False)
_ORB_DX, _ORB_DY = np.cos(_ORB_ANGLES), np.sin(_ORB_ANGLES)


def orb_glows(gray: np.ndarray, x: float, y: float, radius: float) -> bool:
    """灰度图中至少一半方向的球缘比外侧亮，排除棋盘斜线交点。"""
    if radius <= 0 or min(x, y, gray.shape[1] - 1 - x, gray.shape[0] - 1 - y) < radius + 7:
        return False

    def ring(distance):
        row = np.rint(y + distance * _ORB_DY).astype(int)
        col = np.rint(x + distance * _ORB_DX).astype(int)
        return gray[row, col].astype(np.int16)

    edge = np.maximum.reduce([ring(radius + offset) for offset in (-3, 0, 3)])
    return np.count_nonzero(edge > ring(radius + 7) + 18) >= 12


def same_gear_marks(current, previous, *, occluded=False) -> bool:
    """普通图标只认均差 ≤3。仅已核实的红框或共舞遮挡可另验局部纹理。"""
    if not current or len(current) != len(previous):
        return False
    for a, b in zip(current, previous):
        if a.shape != (12, 16, 3) or b.shape != a.shape:
            return False
        delta = np.abs(a.astype(np.int16, copy=False) - b.astype(np.int16, copy=False)).mean()
        if delta <= 3:
            continue
        if not occluded or delta > 45:
            return False
        # 火焰会盖住上边，中央仍须有可比的图案。
        center_a = a[3:, 2:-2].astype(np.float32)
        center_b = b[3:, 2:-2].astype(np.float32)
        if min(center_a.std(axis=(0, 1)).max(), center_b.std(axis=(0, 1)).max()) < 10:
            return False
        score = cv2.matchTemplate(center_a, center_b, cv2.TM_CCOEFF_NORMED)[0, 0]
        if score >= .87:
            continue
        if score < .60:
            return False
        for y, x in ((0, 0), (0, 6), (3, 0), (3, 6)):
            lhs, rhs = center_a[y:y + 6, x:x + 6], center_b[y:y + 6, x:x + 6]
            if (min(lhs.std(axis=(0, 1)).max(), rhs.std(axis=(0, 1)).max()) >= 20
                    and np.abs(lhs - rhs).mean() <= 10
                    and cv2.matchTemplate(lhs, rhs, cv2.TM_CCOEFF_NORMED)[0, 0] >= .95):
                break
        else:
            return False
    return True


class Frame:
    options = FrameOptions()
    on_recognition_issue = None
    review_names = True
    detail_name_unconfirmed = False
    shop_read_context = ""
    shop_settled_after_auto_refresh = False
    strict_card_cost = False

    def __init__(self, image: Image.Image, labels: tuple[Label, ...], *, options: FrameOptions | None = None):
        self.image = image
        self.labels = labels
        # 仅复用本帧的图像计算。新截图独立识别，不能把同一结果计作多帧证据。
        self._occupied: dict[Point, bool] = {}
        self._portrait_scores = {}
        self._stars = {}
        self._equipment_counts = {}
        if options is not None:
            self.options = options
            if options.preserve_fullwidth_parentheses:
                self.normalize_local_text = _keep_parentheses
            self.strict_card_cost = options.strict_card_cost
            if options.review_names is not None:
                self.review_names = options.review_names

    @classmethod
    def from_ocr(cls, image: Image.Image, results, *, options: FrameOptions | None = None):
        sx, sy = 1920 / image.width, 1080 / image.height
        normalize = _keep_parentheses if options and options.preserve_fullwidth_parentheses else normalized
        labels = tuple(
            Label(normalize(value), (round(sum(p[0] for p in box) * sx / len(box)),
                                     round(sum(p[1] for p in box) * sy / len(box))), confidence, value)
            for box, (value, confidence) in results if box is not None and len(box) and confidence >= 0.52
        )
        return cls(image, labels) if options is None else cls(image, labels, options=options)

    @cached_property
    def pixels(self):
        image = self.image if self.image.mode == "RGB" else self.image.convert("RGB")
        return np.asarray(image if image.size == (1920, 1080) else image.resize((1920, 1080)))

    def crop(self, area: Area):
        x1, y1, x2, y2 = area
        return self.pixels[y1:y2, x1:x2]

    @cached_property
    def action_context(self):
        """输入必须始终属于同一节点和同一层界面。"""
        # 独立弹层的操作只依赖弹层本身。背景节点号漏读或跳变不代表弹层已关闭。
        if self.page in (Page.SVAROG_MODIFICATION, Page.HALO_MENTOR, Page.TREASURY, Page.INVENTORY_CRAFT):
            return self.page, None, None
        dialog = {Page.CHOICE: "choice", Page.REVEAL: "reveal_kind"}.get(self.page)
        return self.page, self.stage, getattr(self, dialog) if dialog else None

    @staticmethod
    def same_position(target: Point, previous: Point) -> bool:
        return max(abs(target[0] - previous[0]), abs(target[1] - previous[1])) <= 5

    def same_control(self, target: Point, older: "Frame", old_target: Point) -> bool:
        x, y = target
        if not self.same_position(target, old_target):
            return False
        # 只比较控件附近。场景粒子和角色的循环动画不会阻塞其它控件。
        area = max(0, x - 19), max(0, y - 9), min(1920, x + 20), min(1080, y + 10)
        return cv2.absdiff(self.crop(area), older.crop(area)).mean() <= 17

    def texts(self, area: Area = WHOLE) -> tuple[Label, ...]:
        x1, y1, x2, y2 = area
        return tuple(label for label in self.labels if x1 <= label.point[0] < x2 and y1 <= label.point[1] < y2)

    def matching(self, targets, area, contains=False):
        return tuple(
            label for label in self.texts(area)
            if label.text in targets or contains and any(target in label.text for target in targets)
        )

    def find(self, *targets: str, area: Area = WHOLE, contains: bool = False) -> Label | None:
        matches = self.matching(targets, area, contains)
        return matches[0] if len(matches) == 1 else None

    def has(self, *targets: str, area: Area = WHOLE, contains=False) -> bool:
        return bool(self.matching(targets, area, contains))

    def value(self, pattern: str, area: Area) -> str | None:
        matches = {label.text for label in self.texts(area) if re.fullmatch(pattern, label.text, re.IGNORECASE)}
        return next(iter(matches)) if len(matches) == 1 else None

    normalize_local_text = staticmethod(normalized)

    def _recognition_issue(self, scope, error):
        if self.on_recognition_issue is not None:
            self.on_recognition_issue(scope, self, error)

    def read_local(self, area: Area, *, recognition_only=False, all_lines=False, original_size=False) -> str | None:
        try:
            value = CurrencyWarsIO.read_region_text(self.crop(area), recognition_only=recognition_only,
                                                    all_lines=all_lines, original_size=original_size)
            return self.normalize_local_text(value) if value is not None else None
        except Exception as error:
            self._recognition_issue("局部文字", f"区域{area} {error}")
            log.debug(f"货币战争局部文字暂未识别（{area}）：{error}")
            return None

    @cached_property
    def _name_reads(self):
        # 同帧内评分、选项核对和输入回执可能重复取名。包括失败在内，每个区域每种读法只做一次。
        return {}

    def review_name(self, label: Label | None, area: Area, matches, kind: str, *,
                    title_fixes: dict[str, str] | None = None) -> Label | None:
        """只在当前卡位复核一行名称。未命中时由调用方决定是否保留原文作未识别处理。"""
        label = _title_correction(label, title_fixes) or label
        if label and matches(label.text):
            return label
        left, top, right, bottom = area
        point = label.point if label else ((left + right) // 2, (top + bottom) // 2)
        # 放大可能漏掉首字，优先按原尺寸读取，直接识别仍使用两倍放大的图像。
        methods = ("original", "direct", "local") if self.review_names else ("local", "direct")
        for method in methods:
            key = area, method
            first = key not in self._name_reads
            if first:
                if method == "direct":
                    self._name_reads[key] = self.read_local(area, recognition_only=True)
                elif method == "original":
                    self._name_reads[key] = self.read_local(area, original_size=True)
                else:
                    self._name_reads[key] = self.read_local(area)
            # 缓存保留局部识别原文，供同帧复查和诊断。
            raw = self._name_reads[key]
            value = title_fixes.get(raw, raw) if title_fixes and raw else raw
            accepted = value and matches(value)
            if first and (accepted or method == methods[-1]):
                log.debug(f"[名称复核] {kind}{point} 整屏={label.text if label else None!r}，"
                          f"原尺寸={self._name_reads.get((area, 'original'))!r}，"
                          f"直接={self._name_reads.get((area, 'direct'))!r}，局部={self._name_reads.get((area, 'local'))!r}，"
                          f"结果={value if accepted else '未确认'}")
            if accepted:
                source = raw if value != raw else (label.text if label else None)
                return Label(value, point, raw_text=source)
        return None


    def number(self, area: Area, upper: int, *, local=False, badge=False) -> int | None:
        pattern = r"\d{1,7}"
        if badge:
            # 徽章装饰可能被读成数字间的小数点，例如 71 → [7.1]。
            pattern = r"\d(?:\.?\d){0,6}"
            pattern = rf"(?:{pattern}|\[{pattern}\])"
        value = self.value(pattern, area)
        if value is None and local:
            value = self.read_local(area)
        if not value or not re.fullmatch(pattern, value):
            return None
        number = int(value.strip("[]").replace(".", ""))
        return number if number <= upper else None

    def ratio(self, area: Area) -> tuple[int, int] | None:
        value = self.value(r"\d{1,7}/\d{1,7}", area)
        if value:
            left, right = map(int, value.split("/"))
            if 0 <= left <= right and right > 0:
                return left, right
        return None

    @cached_property
    def encounter_title_levels(self) -> tuple[tuple[int, Label], ...]:
        digits = "一二三四五六七八九"
        levels = []
        for x in ENCOUNTER_CENTERS:
            title = self.value(r"遭遇其[一二三四五六七八九1-9]", (x - 155, 340, x + 155, 419))
            if title:
                number = title[-1]
                levels.append((digits.index(number) + 1 if number in digits else int(number), Label(title, (x, 390))))
        return tuple(levels)

    @cached_property
    def encounter_icon_levels(self) -> tuple[tuple[int, Label], ...]:
        return tuple((stars, Label(f"{stars} 星遭遇", (x, 390))) for x in ENCOUNTER_CENTERS
                     if (stars := self.encounter_stars(x)) is not None)

    @cached_property
    def encounter_levels(self) -> tuple[tuple[int, Label], ...]:
        levels = {label.point[0]: (number, label) for number, label in self.encounter_title_levels}
        if len(levels) < len(ENCOUNTER_CENTERS):
            digits = "一二三四五六七八九"
            for number, label in self.encounter_icon_levels:
                levels.setdefault(label.point[0], (number, Label(f"遭遇其{digits[number - 1]}（难度标记）", label.point)))
        return tuple(levels[x] for x in ENCOUNTER_CENTERS if x in levels)

    def encounter_stars(self, x: int) -> int | None:
        patch = self.crop((x - 130, 457, x + 130, 514)).astype(np.int16)
        red, green, blue = np.moveaxis(patch, -1, 0)
        blue_badges = (blue >= 155) & (blue - red >= 24) & (blue - green >= 34)
        red_badges = (red >= 155) & (red - green >= 65) & (red - blue >= 35)
        for mask, allowed in ((blue_badges, range(1, 5)), (red_badges, (4,))):
            columns = mask.sum(axis=0) >= 5
            spans = np.flatnonzero(np.diff(np.r_[False, columns, False])).reshape(-1, 2)
            if len(spans) in allowed and all(32 <= end - start <= 58 for start, end in spans):
                return len(spans)
        return None

    @cached_property
    def encounter_refresh_count(self) -> int | None:
        count = self.value(r"剩余次数[:：]?[0-9]", ENCOUNTER_REFRESH)
        match = re.fullmatch(r"剩余次数[:：]?([0-9])", count or "")
        return int(match[1]) if match else None

    def match(self, path: str, area: Area, threshold: float = 0.88) -> Point | None:
        source, target = self.crop(area), template(path)
        height, width = target.shape[:2]
        if source.shape[0] < height or source.shape[1] < width:
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED))
        if score >= threshold:
            return area[0] + x + width // 2, area[1] + y + height // 2
        return None

    @cached_property
    def season(self) -> bool:
        return self.has(SEASON_TITLE, "货币战争" + SEASON_TITLE, area=SEASON)

    @cached_property
    def stage(self) -> str | None:
        return self.value(r"[1-3]-[1-9]\d?", BOARD_STAGE)

    @cached_property
    def capacity(self) -> tuple[int, int] | None:
        pattern = r"[iI:：·.]?(\d{1,2})/(\d{1,2})"

        def parse(raw):
            if value := re.fullmatch(pattern, raw or ""):
                used, cap = map(int, value.groups())
                if 3 <= cap <= 14 and (used <= cap or used <= 14 and self.over_capacity):
                    return used, cap
            return None

        whole = parse(self.value(pattern, BOARD_CAPACITY))
        if not self.stage or not self.has("备战阶段", area=BOARD_STAGE):
            return whole
        # 单读数字，避免把左侧人形并作 1。整帧的 12/3 实际可能是 2/3。
        digits = parse(self.read_local(BOARD_CAPACITY_DIGITS, recognition_only=True))
        if digits is None and whole is None:
            digits = parse(self.read_local(BOARD_CAPACITY_DIGITS))
        # 超过 9 人时，数字组向两侧展开。裁剪过窄会把 11/11 读成 1/11。
        candidate = digits or whole
        if candidate and candidate[1] >= 10:
            wide = parse(self.read_local((860, 215, 1085, 302), recognition_only=True))
            if wide and wide[1] == candidate[1] and wide != candidate:
                if self._matches_field(wide[0], self.field_slots()):
                    return wide
        if digits is None or whole is None or whole[0] == digits[0]:
            return candidate
        slots = self.field_slots()
        if slots:
            return next((count for count in (digits, whole) if self._matches_field(count[0], slots)), None)
        return None

    @cached_property
    def over_capacity(self) -> bool:
        # 额外人口光环会暂时让已用人数大于上限，游戏用红色显示这组数字。
        r, g, b = self.crop(BOARD_CAPACITY_DIGITS).astype(np.int16).transpose(2, 0, 1)
        return bool(((r >= 186) & (r - g >= 80) & (r - b >= 70)).sum() >= 150)

    def field_count_matches(self, slots: tuple[Slot, ...]) -> bool:
        return self.capacity is not None and self._matches_field(self.capacity[0], slots)

    def _matches_field(self, used: int, slots: tuple[Slot, ...]) -> bool:
        visible = sum(slot.occupied for slot in slots if slot.zone != "bench")
        if visible == used:
            return True
        if used < visible:
            return False
        # 双人口光环的角色仍只占一个实体卡位。每名光环角色最多解释一个差额。
        try:
            return used - visible <= sum(
                slot.zone == "front" and slot.occupied and self.assigned_halo(slot.point) for slot in slots
            )
        except (OSError, cv2.error) as error:
            self._recognition_issue("人口光环", error)
            log.debug(f"货币战争暂未核对部署人数中的光环加成：{error}")
            return False

    @cached_property
    def squad_health(self) -> int | None:
        # 独立读取生命值，整帧分框可能把 91 漏成 9。裁剪从心形图标下方开始。
        digits = self.read_local(BOARD_HP, recognition_only=True)
        if digits and re.fullmatch(r"\d{1,3}", digits) and int(digits) <= 150:
            return int(digits)
        return self.number(BOARD_HP, 150, local=True)

    @cached_property
    def gold(self) -> int | None:
        if self.page in (Page.DETAIL, Page.EQUIPMENT, Page.HALO_DETAIL):
            # 详情遮住实际金币栏，这一区域的数字属于出售报价。
            return None
        # 金币只占一行，裁剪应保留三位数。重新分框会把紧邻的两个 1 拆开。
        for area in (BOARD_GOLD_DIGITS, BOARD_GOLD):
            digits = self.read_local(area, recognition_only=True)
            if digits and re.fullmatch(r"\d{1,3}", digits):
                return int(digits)
        whole = self.number(BOARD_GOLD, 999)
        if whole is not None:
            return whole
        # 余额与金币图标一起居中。只有图标处于个位数位置时，才缩窄裁剪。
        r, g, b = self.crop(BOARD_COIN).astype(np.int16).transpose(2, 0, 1)
        coin = (r > 110) & (r - g > 12) & (g - b > 23)
        _, _, parts, _ = cv2.connectedComponentsWithStats(coin.astype(np.uint8))
        if any(1584 <= BOARD_COIN[0] + x <= 1596 and 38 <= w <= 54 and h >= 30 and area >= 350
               for x, _, w, h, area in parts[1:]):
            digit = self.read_local(BOARD_GOLD_SINGLE, recognition_only=True)
            if digit and re.fullmatch(r"\d", digit):
                return int(digit)
        return None

    @cached_property
    def level(self) -> int | None:
        pattern = r"Lv?\.?([3-9]|10)"
        value = self.value(pattern, BOARD_LEVEL)
        if value is None and self.has("购买经验", area=BOARD_XP):
            value = self.read_local(BOARD_LEVEL, recognition_only=True)
            if not re.fullmatch(pattern, value or "", re.IGNORECASE):
                value = self.read_local(BOARD_LEVEL)
        return int(level[1]) if (level := re.fullmatch(pattern, value or "", re.IGNORECASE)) else None

    @cached_property
    def experience(self) -> tuple[int, int] | None:
        if result := self.ratio(BOARD_EXP):
            return result
        if self.has("购买经验", area=BOARD_XP):
            value = self.read_local(BOARD_EXP, recognition_only=True)
            if match := re.fullmatch(r"(\d{1,3})/(\d{1,3})", value or ""):
                used, total = map(int, match.groups())
                if 0 <= used <= total and total > 0:
                    return used, total
        return None

    @cached_property
    def experience_cost(self) -> int | None:
        if not self.has("购买经验", area=BOARD_XP):
            return None
        digit = self.value(r"\d", BOARD_XP_COST) or self.read_local(BOARD_XP_COST, recognition_only=True)
        if digit and re.fullmatch(r"\d", digit):
            return int(digit)
        return self.number(BOARD_XP_COST, 9, local=True)

    @cached_property
    def experience_gain(self) -> bool:
        return bool(self.value(r"获得经验[+＋]?\d+", BOARD_XP_GAIN))

    @cached_property
    def choice(self) -> str | None:
        if label := self.find(*S2_REWARD_TOOLS, area=EQUIPMENT_REWARD_TITLE):
            if self.has("请选择1个", "请选择一个", area=ITEM_SELECTION) or self.s2_consumable_reward_cards():
                return label.text
        label = self.find(EQUIPMENT_REWARD, area=EQUIPMENT_REWARD_TITLE) or self.find(*CHOICES, area=CHOICE_TITLE)
        if (label and (label.text in ("武装箱", "阿哈", EQUIPMENT_REWARD, AHA_EQUIPMENT_REWARD)
                       or label.text.startswith("阿哈·"))
                and not self.has("请选择1个", "请选择一个", area=ITEM_SELECTION)
                and not self.has("查看详情", area=ITEM_CARD_DETAILS)):
            return None
        return label.text if label else self.priced_recruitment

    @cached_property
    def priced_recruitment(self) -> str | None:
        if self.has("请选择1个", "请选择一个", area=ITEM_SELECTION):
            return self.value(r"[1-5]费聘用书", CHOICE_TITLE)
        return None

    def _review_card_row(self, labels, details, top, bottom, matches, kind):
        """以本栏名称或详情按钮定位，缺一栏时不借用相邻卡的坐标。"""
        if not self.review_names:
            return labels
        result = []
        for label in labels:
            x = label.point[0]
            if matches(label.text) or any(other is not label and abs(other.point[0] - x) < 110 for other in labels):
                result.append(label)
                continue
            line = x - 110, top, x + 110, bottom
            result.append(self.review_name(label, line, matches, kind) or label)
        for detail in details:
            x = detail.point[0]
            if any(abs(label.point[0] - x) <= 95 for label in result):
                continue
            if label := self.review_name(None, (x - 110, top, x + 110, bottom), matches, kind):
                result.append(label)
        return tuple(result)

    @cached_property
    def recruitment_cards(self) -> tuple[Label, ...]:
        labels = tuple(label for label in self.texts((375, 369, 1680, 408))
                       if re.fullmatch(EMPLOYEE_NAME, label.text))
        if self.review_names:
            labels = tuple(label for label in labels if label.text not in ("详情", "查看详情"))
        details = self.matching(("详情", "查看详情"), EMPLOYEE_EVENT_DETAILS)
        cards = self._review_card_row(labels, details, 369, 408, known_employee, "招募角色")
        return tuple(Label(_employee_name(label.text), label.point, label.confidence) for label in cards)

    @cached_property
    def combat_progress(self) -> bool:
        labels = self.texts(BATTLE_HUD)
        progress = r"(?:100|\d{1,2})[%％]"
        node = r"[1-3]-[1-9]\d?"
        if any(re.fullmatch(node + progress, label.text) for label in labels):
            return True
        nodes = (label for label in labels if re.fullmatch(node, label.text))
        percentages = tuple(label for label in labels if re.fullmatch(progress, label.text))
        return any(0 < percent.point[0] - stage.point[0] <= 125 and abs(percent.point[1] - stage.point[1]) <= 14
                   for stage in nodes for percent in percentages)

    @cached_property
    def combat_buttons(self) -> bool:
        if self.combat_progress or self.find("敌方行动中", "我方行动中", area=(1580, 945, 1920, 1050)):
            return True
        # 自动战斗关闭时右上按钮没有高亮边框，使用关卡 HUD 和左下提示识别该画面。
        if any(re.search(r"[1-3]-[1-9](?:\d{1,3}%)?$", label.text)
               for label in self.texts(BATTLE_HUD)) and self.auto_off:
            return True
        for path, area, threshold in (
            ("screen/currency_wars/s2_auto_button.png", BATTLE_AUTO_CONTROL, 0.87),
            ("forgottenhall/pause.png", AUTO_CONTROLS, 0.86),
        ):
            try:
                if self.match(path, area, threshold):
                    return True
            except (OSError, cv2.error) as error:
                self._recognition_issue("战斗控件", f"{path} {error}")
                log.debug(f"货币战争战斗控件暂未识别（{path}）：{error}")
        return False

    @cached_property
    def auto_off(self) -> bool | None:
        try:
            return bool(self.match("share/base/not_auto.png", AUTO_HINT, 0.9))
        except (OSError, cv2.error) as error:
            self._recognition_issue("自动战斗", error)
            log.debug(f"货币战争暂未识别自动战斗状态：{error}")
            return None

    @cached_property
    def bench_overflow(self) -> bool:
        area = (420, 490, 1510, 561)
        return (self.has("备战席已满", area=area, contains=True)
                and self.has("出售角色或提升等级", area=area, contains=True))

    @cached_property
    def shop_open(self) -> bool:
        return self.has("收起", area=BOARD_SHOP) and (
            self.has(*SHOP_REFRESH_LABELS, area=SHOP_REFRESH) or self.shop_auto_refreshing)

    @cached_property
    def shop_auto_refreshing(self) -> bool:
        """奇遇「菇菇兔」每 4 秒强制刷新商店、共 7 次：刷新按钮换成「自动刷新」和次数，期间不能手动刷新。"""
        return self.has("自动刷新", area=SHOP_REFRESH)

    @cached_property
    def end_match_confirm_area(self) -> Area | None:
        if not self.has("提示", area=(714, 306, 884, 372)):
            return None
        message = "".join(label.text for label in self.texts((740, 377, 1490, 465)))
        if "中断挑战并保存当前进度" in message:
            # 局内退出时左侧是放弃结算，右侧是暂时离开。
            return END_ACTIVE_MATCH_CONFIRM_BUTTON
        if any(prompt in message for prompt in ("结算并重置进度", "确定结束进程")):
            return END_MATCH_CONFIRM_BUTTON
        return None

    @cached_property
    def end_match_dialog(self) -> bool:
        return self.end_match_confirm_area is not None

    def end_match_confirm(self) -> Label | None:
        if (area := self.end_match_confirm_area) is not None:
            return self.enabled_button(self.find("放弃并结算", area=area))
        return None

    @cached_property
    def page(self) -> Page:
        if (self.find("连接中断") and self.find("退出游戏")) or (
                self.find("加载失败", contains=True) and self.find("立即切换")):
            return Page.DISCONNECTED
        if reward_ui.fuel_ticket_limit(self):
            return Page.REWARD_LIMIT
        cancel = self.find("取消", area=(552, 631, 930, 720))
        halo_replace = cancel and self.has("替换该角色原有光环", area=(713, 453, 1210, 565), contains=True)
        fight_prompt = self.find("本局不再提示", area=(730, 480, 1150, 730)) and self.find(
            "确认", area=(780, 605, 1280, 830))
        # 未识别的居中提示可能覆盖已读到的背景控件。
        if (not (halo_replace or fight_prompt) and self.has("提示", area=(868, 379, 1056, 443))
                and self.has("确认", area=(1050, 631, 1310, 711))
                and (cancel or self.texts((620, 486, 1310, 568))) and not self.empty_front_confirm()):
            return Page.CONFLICT
        try:
            if self.reward_close():
                return Page.REWARD_RECEIPT
        except (OSError, cv2.error) as error:
            self._recognition_issue("奖励关闭按钮", error)
            log.debug(f"货币战争奖励关闭按钮暂未识别：{error}")
            return Page.UNKNOWN
        if self.find("积分奖励", area=WEEKLY_TITLE):
            return Page.WEEKLY

        node_title = self.node_result_heading
        match_title = self.has(*MATCH_WIN_TITLES, *MATCH_LOSS_TITLES, area=RESULT_TITLE)
        # 评价页先出现标题，随后才有「下一步」。整局的「挑战失败」不能作为节点战败标题。
        rating = self.find("对局评价", area=RESULT_TITLE) and self.find(
            "挑战成功", "挑战失败", "挑战结束", area=RESULT_TITLE)
        if (rating or match_title or self.promoted_rank is not None
                or self.has("返回货币战争", area=(500, 735, 1900, 1055))
                or self.has("触发晋升赛", area=RESULT_TITLE)
                and self.find("下一页", "下一步", "前往结算", area=RESULT_BUTTON)):
            return Page.CONFLICT if self.combat_buttons else Page.MATCH_RESULT
        if node_title and self.find("继续挑战", "前往结算", area=RESULT_BUTTON):
            return Page.CONFLICT if self.combat_buttons else Page.NODE_RESULT
        if self.combat_buttons:
            if self.season or self.board_advance:
                return Page.CONFLICT
            return Page.BATTLE
        if self.end_match_dialog:
            return Page.END_MATCH_CONFIRM
        if self.empty_front_confirm():
            return Page.EMPTY_FRONT
        if (self.has("珠珠鱼宝库", "珠珠鱼的幸运宝库", area=TREASURY_TITLE, contains=True)
                or self.has("刷新宝库或者拿走全部奖励", area=TREASURY_PROMPT)
                or self.treasury_claim and self.has("刷新", area=TREASURY_REFRESH)):
            return Page.TREASURY
        if self.mentor_prompt or (self.has("从师", area=MENTOR_TITLE) and (
                self.mentor_confirm_label or self.mentor_selection_prompt or self.mentor_confirm())):
            return Page.HALO_MENTOR
        if self.svarog_modification:
            return Page.SVAROG_MODIFICATION
        if self.dragon_cleanse:
            return Page.DRAGON_CLEANSE
        if all(self.dragon_bond_heading) or (self.has("确认选择", area=DRAGON_BOND_CONFIRM) and (
                any(self.dragon_bond_heading)
                or {label.text for label in self.matching(DRAGON_BOND_NAMES, DRAGON_BOND_CARDS)}
                == set(DRAGON_BOND_NAMES))):
            # 识别不全时仍把操作留在弹层，等标题和提示都恢复后再选。
            return Page.DRAGON_BOND

        if self.has("主角光环与奇遇详情", area=(420, 27, 1065, 104), contains=True) and (
                self.has("前往重选", area=(640, 164, 1360, 260), contains=True)
                or self.has("重选主角", area=(690, 640, 1250, 750))):
            return Page.HALO_INFO
        if self.stage and self.has("提示", area=(275, 202, 670, 297), contains=True) and self.has(
                "重选主角光", area=(275, 202, 670, 297), contains=True):
            highlight = self.crop((19, 119, 232, 225)).astype(np.int16)
            red, green, blue = highlight.transpose(2, 0, 1)
            bright = (green > 185) & (blue > 180) & (green - red > 30)
            if bright.mean(axis=1).max() >= 0.66:
                return Page.HALO_TIP

        if self.dance_overlay:
            return Page.DANCE
        if (self.has("巡海游侠", area=EMPLOYEE_EVENT_TITLE)
                and (self.has("任命1名角色", "任命一名角色", area=EMPLOYEE_EVENT_SUBTITLE, contains=True)
                     or self.has("确认选择", area=EMPLOYEE_EVENT_CONFIRM))):
            return Page.RANGER
        if (self.has("奇兽花园", area=GARDEN_TITLE)
                and (self.has("选择奇美拉", area=GARDEN_SUBTITLE, contains=True)
                     or self.has("确认选择", area=BOARD_EFFECT_CONFIRM))):
            return Page.GARDEN
        if self.collapsed_preparation is not None:
            return Page.PREP_COLLAPSED
        if self.has("请选择一个骇入效果", area=EMPLOYEE_EVENT_SUBTITLE) or (
                self.has("我来当", area=EMPLOYEE_EVENT_TITLE, contains=True)
                and (self.has("请选择骇入效果", area=BOARD_EFFECT_PROMPT)
                     or len(self.matching(("详情",), (535, 434, 1560, 479))) >= 2)):
            return Page.HACK
        if self.stage and self.has("开拓商店", area=RAIL_TITLE) and self.has("详情", area=RAIL_DETAILS):
            return Page.RAIL_SHOP
        if (self.has("黑市主理人", area=(850, 51, 1210, 104))
                and self.has("轮换商品", "招牌商品", area=(785, 132, 1420, 192))
                and len(self.matching(("详情",), (680, 457, 1415, 507))) >= 2):
            return Page.BLACK_MARKET

        if self.season:
            if self.find("开始货币战争", area=HOME_START, contains=True):
                return Page.HOME
            if self.rank_mode and self.find("开始对局", area=BOTTOM_RIGHT):
                return Page.RANK
            if self.has(*MODE_NAMES.values(), area=MODE_CARDS) and (
                    self.unfinished_match or self.has(*MODE_ENTRIES, area=BOTTOM_RIGHT)
                    or self.find("周额外晋升点", area=(45, 115, 515, 173), contains=True)):
                return Page.MODES

        if fight_prompt:
            return Page.CONFIRM_FIGHT
        if halo_replace:
            return Page.HALO_REPLACE
        if self.find("选择一个角色获得主角光环", area=HALO_HEADER):
            return Page.HALO
        # 站位图标可能与文字合并为「日后台」，用底部按钮和站位区域共同确认详情页。
        if (self.has("角色详情", area=(788, 925, 1132, 1015))
                and self.has("前台", "后台", "前后台", area=(815, 228, 1030, 264), contains=True)):
            return Page.HALO_DETAIL
        if (
            self.value(r"[^-]{0,2}[1-3]-[1-9]\d?", (825, 16, 938, 84)) and (
                self.has("返回备战界面", area=TEA_RETURN, contains=True)
                or self.has("巧兔留影", area=(580, 109, 1350, 190)) and self.reveal_button()
            )
            or self.has("领取茶歇奖励", "离开幕后茶歇前", area=(615, 161, 1400, 293), contains=True)
            and self.has("开启", area=(735, 927, 1170, 1032))
        ):
            return Page.TEA
        if self.reveal_kind:
            return Page.REVEAL
        if self.choice:
            return Page.CHOICE
        if self.shop_open and self.has("剩余时间", area=BOARD_STAGE):
            return Page.TIMED_SHOP
        # 详情叠加推荐面板时，整屏 OCR 可能漏读姓名。实际装备操作单独复核角色。
        if (self.has("推荐光环", area=(946, 371, 1125, 438))
                and self.has("推荐装备", area=(946, 552, 1125, 637))):
            return Page.EQUIPMENT
        preparing = self.find("备战阶段", area=BOARD_STAGE)
        if ((not preparing or not self.stage)
                and (preparing or self.find("商店", area=BOARD_SHOP) and self.board_advance and self._board_rows_visible())
                and not self.shop_open and self.inventory_craft_buttons):
            return Page.INVENTORY_CRAFT
        if preparing:
            partner_equipment = (self.has("携带装备", area=(1390, 601, 1620, 666))
                                 and self.has("特殊角色携带的装备无法拆除",
                                              area=(1390, 648, 1790, 706), contains=True))
            if partner_equipment or (self.has("前台", "后台", "前后台", area=PARTNER_DETAIL_ROLE)
                                     and self.value(EMPLOYEE_NAME, PARTNER_DETAIL_NAME)
                                     and self.texts(PARTNER_DETAIL_TEXT)):
                return Page.PARTNER_DETAIL
            role_panel = self.has("前台", "后台", "前后台", area=DETAIL_ROLE) and self.has(
                "能量", "速度", area=(1380, 333, 1880, 429)
            )
            sell = self.has("出售", area=(1685, 879, 1917, 958))
            detail_buttons = sell and self.has("详情", area=(1400, 879, 1598, 958))
            if role_panel or detail_buttons or self.employee_name() and (
                    self.has(*DETAIL_RECOMMEND, area=DETAIL_EQUIP) or sell):
                return Page.DETAIL
            if not self.stage:
                return Page.UNKNOWN
            if self.bench_overflow:
                return Page.BENCH_FULL
            if self.shop_open:
                return Page.SHOP
            if self.inventory_craft_buttons:
                return Page.INVENTORY_CRAFT
            if (self.find("商店", area=BOARD_SHOP)
                    and self.board_advance
                    and self._board_rows_visible()):
                return Page.BOARD
        return Page.UNKNOWN

    @cached_property
    def treasury_claim(self) -> Label | None:
        return self.find("全部拿走", area=TREASURY_CLAIM)

    @cached_property
    def board_advance(self) -> Label | None:
        buttons = tuple(
            label for label in self.texts(BOARD_FIGHT)
            if label.text in BOARD_ADVANCE or re.fullmatch(r"跳过\([1-9]\d*/[1-9]\d*\)", label.text)
        )
        return buttons[0] if len(buttons) == 1 else None

    @cached_property
    def collapsed_preparation(self) -> Label | None:
        expand = self.find("展开", area=PREP_EXPAND)
        if (expand and self.stage and self.has("战斗节点", "遭遇节点", area=BOARD_STAGE)
                and self.board_advance and self.capacity):
            return expand
        return None

    def _board_rows_visible(self):
        front_area = (850, 304, 1100, 326)
        back_area = (850, 565, 1100, 589)
        if (self.has("前台区域", area=front_area, contains=True)
                and self.has("后台区域", area=back_area, contains=True)):
            return True
        # 共舞连线和光环可能挡住区域字样。保留前台位置锚点，再用实际卡框和人数复核。
        if (self.preparation_banner or not self.has("前台区", area=front_area, contains=True)
                or self.has("前台区", area=(850, 327, 1100, 353), contains=True)
                or self.has("备战席已满", area=(420, 266, 1510, 561), contains=True)):
            return False
        slots = self.field_slots()
        return bool(slots and self.field_count_matches(slots))

    @cached_property
    def _shop_price_reads(self):
        return {}

    def _local_shop_price(self, column: int, *, wide: bool) -> int | None:
        key = column, wide
        if key not in self._shop_price_reads:
            x = 367 + 269 * column
            area = (x + (198 if wide else 208), 282, x + 245, 333)
            self._shop_price_reads[key] = self.read_local(area, recognition_only=True)
        raw = (self._shop_price_reads[key] or "").lstrip("?？")
        return int(raw) if re.fullmatch(r"[1-9][0-9]?", raw) else None

    def _shop_price(self, column: int, base: int, whole: int | None, *, buying=False) -> int | None:
        """普通一星浏览走快路径。购买前、疑似二星及五费商品须独立核价。"""
        stars = offer_stars(base, whole)
        if not buying and stars == 1 and base != 5:
            return whole
        local = self._local_shop_price(column, wide=False)
        if offer_stars(base, local) is None:
            local = None
        if stars and local is not None and whole != local:
            return None
        # 15 漏掉十位仍是合法的 5。五费必须看宽框；没有整屏报价时二星也须交叉核对。
        if base == 5 or local is None or (not stars and local == 3 * base):
            wide = self._local_shop_price(column, wide=True)
            if offer_stars(base, wide) is None or (stars and wide != whole) or (local and wide != local):
                return None
            if not stars and local is None and (base == 5 or wide == 3 * base):
                return None
            return wide
        return local

    def shop_price_matches(self, offer: Offer) -> bool:
        base = DISPLAY_COSTS.get(offer.name)
        return (base is not None and offer_stars(base, offer.cost) == offer.stars
                and self._shop_price(offer.column, base, offer.cost, buying=True) == offer.cost)

    @cached_property
    def offers(self) -> tuple[Offer, ...]:
        offers = []
        self.shop_read_failures = {}

        def failed(reason):
            if self.shop_slot_empty(index) or player_trailblazer(self.shop_column_name(index)):
                return
            raw = [label.raw_text or label.text for label in names]
            match = "未核对" if not name else "匹配" if name in DISPLAY_COSTS else "未匹配"
            # 不为日志发起额外 OCR。售空过渡帧由购买回执决定是否输出。
            reads = self._name_reads
            local = self._shop_price_reads.get((index, False), "未执行")
            wide = self._shop_price_reads.get((index, True), "未执行")
            self.shop_read_failures[index] = ShopReadFailure(
                f"整屏OCR={raw}，拼接={original!r}，整屏报价={whole}，局部名称={reads.get((area, 'local'))!r}，"
                f"原尺寸名称={reads.get((area, 'original'))!r}，直接识别名称={reads.get((area, 'direct'))!r}，"
                f"局部价格={local!r}，宽框价格={wide!r}，图鉴费用={DISPLAY_COSTS.get(name)}，底栏费用={border}，"
                f"解析名称={name!r}，图鉴={match}，原因={reason}",
                blank=not names and border is None and name not in DISPLAY_COSTS and whole is None,
            )

        for index in range(5):
            x = 367 + 269 * index
            names = sorted(self.texts((x, SHOP_ROW[1], x + 242, SHOP_ROW[3])), key=lambda label: label.point[0])
            original = "".join(label.text for label in names)
            name, whole = _shop_label(names, x)
            area = (x + 3, 289, x + 159, 318)
            border = None
            if name not in DISPLAY_COSTS:
                if self.shop_slot_empty(index):
                    continue
                border = self.offer_border_cost(x)
                # 整屏无文字且底栏无色时，仍可从有卡面的栏位复核名称与实际报价。
                if not names and border is None and self.shop_card_image(index).std(axis=(0, 1)).max() < 13:
                    failed("名称区域无有效文本")
                    continue
                if border is None and player_trailblazer(self.shop_column_name(index)):
                    continue
                if self.options.local_shop_names:
                    if not names:
                        failed("名称区域无有效文本")
                        continue
                    name = _employee_name(self.read_local((x + 12, 288, x + 170, 324)) or "")
                    if name not in self.options.local_shop_names:
                        failed("局部名称未匹配攻略候选")
                        continue
                else:
                    def matches_offer(value):
                        fee = DISPLAY_COSTS.get(_employee_name(value))
                        return fee is not None and (border is None or fee == border)

                    reviewed = self.review_name(None, area, matches_offer, "商店")
                    direct = self._name_reads.get((area, "direct"))
                    name = _employee_name(reviewed.text if reviewed else direct or self._name_reads.get((area, "local")) or name)
                    if not reviewed:
                        failed("复核名称的图鉴费用与底栏费用不符" if name in DISPLAY_COSTS else "局部名称未匹配图鉴")
                        continue
            base = DISPLAY_COSTS.get(name)
            if base is None or (border is not None and base != border):
                failed("角色基础费用未核实")
                continue
            cost = self._shop_price(index, base, whole)
            stars = offer_stars(base, cost)
            if stars is None:
                failed("商品实际报价未核实或与费阶冲突")
                continue
            # 卡面右上角两枚方块的实心部分表示可上前台、后台，避开边框和「试用」角标。
            front_square = self.crop((x + 212, 79, x + 220, 87))
            is_front = bool((front_square.min(axis=2) > 205).sum() >= 48)
            back_square = self.crop((x + 212, 97, x + 220, 105))
            is_back = bool((back_square.min(axis=2) > 205).sum() >= 48)
            offers.append(Offer(name, cost, (x + 106, 194), index, is_front,
                                is_back if is_front or is_back else None, stars))
        return tuple(offers)

    def shop_column_name(self, column: int) -> str:
        """商店一栏底部名字条上的文字，去掉末尾的报价。"""
        x = 367 + 269 * column
        names = self.texts((x, SHOP_ROW[1], x + 242, SHOP_ROW[3]))
        return _shop_label(sorted(names, key=lambda label: label.point[0]), x)[0]

    def shop_card_image(self, column: int) -> np.ndarray:
        x = 367 + 269 * column
        return self.crop((x + 20, 78, x + 221, 185))

    def shop_slot_empty(self, column: int) -> bool:
        card = self.shop_card_image(column)
        return card.mean() < 44 and card.std(axis=(0, 1)).max() < 13

    @cached_property
    def shop_refresh_price(self) -> int | None:
        label = self.find(*SHOP_REFRESH_LABELS, area=SHOP_REFRESH)
        if label is None:
            return None
        if label.text == "免费刷新":
            return 0
        return self.number(SHOP_REFRESH_COST, 5, local=True)

    @cached_property
    def active_reward_node(self) -> bool:
        # 路线中仅当前节点在图标正下方显示金色文字牌。模板同时包含高亮宝箱和文字牌。
        advance = self.board_advance
        return (bool(advance and advance.text in NON_COMBAT_ADVANCE)
                or self.has("奖励", "茶歇", "幕后茶歇", "补给", area=(540, 83, 1490, 104))
                or self.match("screen/currency_wars/s2_active_reward_node.png", (528, 25, 1500, 111), 0.77)
                is not None
                or self.match("screen/currency_wars/s2_reward_advance.png", (1645, 701, 1780, 800), 0.85)
                is not None)

    @cached_property
    def _regular_orbs(self) -> tuple[Point, ...]:
        return self._reward_orbs_in((1275, 202, 1624, 465), verify_glow=True)

    def reward_orbs(self, *, include_large=False) -> tuple[Point, ...]:
        gold = self.large_gold_orbs if include_large else ()
        lower = self._regular_orbs
        return gold + tuple(p for p in lower if all((p[0] - x)**2 + (p[1] - y)**2 > 54**2 for x, y in gold))

    @cached_property
    def large_gold_orbs(self) -> tuple[Point, ...]:
        # 顶部金矿直径约 80 像素，常有一部分被路线栏盖住。普通的找圆会漏掉被遮的圆弧，
        # 也会把右侧小道具误当奖励。只在棋盘内识别金色实心球及其可见下半部。
        left, top, right, bottom = 1250, 105, 1640, 482
        hsv = cv2.cvtColor(self.crop((left, top, right, bottom)), cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (12, 95, 128), (37, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
        points = []
        for x, y, width, height, size in boxes[1:]:
            if not (58 <= width <= 100 and 0.58 * width <= height <= 1.12 * width
                    and 0.55 <= size / (width * height) <= 0.92 and y + height < bottom - top):
                continue
            if not mask[y + height // 2, x + width // 2]:
                continue
            point = (int(left + x + width // 2), int(top + y + 0.58 * height))
            if self._outside_timed_gift(point):
                points.append(point)
        return tuple(points)

    @cached_property
    def _timed_gift_position(self):
        return self.match("screen/currency_wars/s2_timed_gift.png", (1280, 112, 1570, 270), 0.86)

    def _outside_timed_gift(self, point):
        gift = self._timed_gift_position
        return gift is None or not (gift[0] - 83 <= point[0] <= gift[0] + 83
                                    and gift[1] - 51 <= point[1] <= gift[1] + 112)

    def _reward_orbs_in(self, area: Area, *, verify_glow=False) -> tuple[Point, ...]:
        left, top, right, bottom = area
        margin = 46 if verify_glow else 0
        gray = cv2.cvtColor(self.crop((left - margin, top - margin, right + margin, bottom + margin)), cv2.COLOR_RGB2GRAY)
        inner = gray[margin:-margin, margin:-margin] if margin else gray
        circles = cv2.HoughCircles(cv2.medianBlur(inner, 5), cv2.HOUGH_GRADIENT, 1.1, 22,
                                   param1=85, param2=17, minRadius=12, maxRadius=37)
        if circles is None:
            return ()
        if not verify_glow:
            points = ((left + int(x), top + int(y)) for x, y, _ in circles[0])
            return tuple(point for point in points if self._outside_timed_gift(point))

        found = []
        for x, y, radius in circles[0]:
            if not orb_glows(gray, margin + x, margin + y, radius):
                continue
            point = left + int(x), top + int(y)
            if self._outside_timed_gift(point):
                found.append(point)
        return tuple(found)

    @cached_property
    def _opening_orbs(self) -> tuple[Point, ...]:
        return self._reward_orbs_in((1250, 203, 1640, 540))

    def opening_orbs(self) -> tuple[Point, ...]:
        return self._opening_orbs

    def slot_mark(self, point: Point) -> np.ndarray:
        x, y = point
        return self.crop((x - 30, y - 31, x + 30, y + 30))

    def slot_portrait_score(self, point: Point, previous: np.ndarray) -> float:
        # 忽略卡边和星徽。拖放后角色卡可能抬起，允许肖像在目标格内偏移。
        face = previous[1:47, 6:54]
        # 同一格可能先后核对不同的来源肖像，不能仅按格位或数组地址复用。
        key = point, face.shape, face.dtype, face.tobytes()
        if key not in self._portrait_scores:
            self._portrait_scores[key] = self._match_slot_portrait(point, face)
        return self._portrait_scores[key]

    def _match_slot_portrait(self, point: Point, face: np.ndarray) -> float:
        x, y = point
        if face.std() < 12:
            return 0.0
        area = self.crop((x - 55, y - 67, x + 55, y + 48))
        return float(cv2.matchTemplate(area, face, cv2.TM_CCOEFF_NORMED).max())

    def slot_portrait_matches(self, point: Point, previous: np.ndarray) -> bool:
        return self.slot_portrait_score(point, previous) >= 0.70

    def bench_portrait_matches(self, point: Point, field_mark: np.ndarray) -> bool:
        """暂存后按缩小的原场上肖像复核备战格，允许落位时卡面轻微偏移。"""
        x, y = point
        area = self.crop((x - 40, y - 54, x + 41, y + 30))
        face = field_mark[4:44, 8:52]
        if face.std(axis=(0, 1)).max() < 12:
            return False
        return any(cv2.matchTemplate(area, cv2.resize(face, None, fx=scale, fy=scale),
                                     cv2.TM_CCOEFF_NORMED).max() >= 0.70 for scale in (0.96, 0.90, 0.84))

    def deployed_copy(self, source: Slot, deployed: tuple[Slot, ...]) -> Slot | None:
        """同一肖像在前后台比备战席略大，卡片上抬时也会偏移。"""
        x, y = source.point
        return self.match_deployed_portrait(self.crop((x - 30, y - 29, x + 30, y + 19)), deployed)

    def match_deployed_portrait(self, face: np.ndarray, deployed: tuple[Slot, ...]) -> Slot | None:
        if face.std(axis=(0, 1)).max() < 12:
            return None
        faces = [cv2.resize(face, None, fx=scale, fy=scale) for scale in (0.96, 1.04, 1.12, 1.20)]
        scores = []
        for target in deployed:
            x, y = target.point
            area = self.crop((x - 40, y - 54, x + 41, y + 30))
            score = max(cv2.matchTemplate(area, crop, cv2.TM_CCOEFF_NORMED).max() for crop in faces)
            scores.append((score, target))
        scores.sort(key=lambda item: item[0], reverse=True)
        if scores and scores[0][0] >= 0.76 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.09):
            return scores[0][1]
        return None

    def slot_occupied(self, point: Point) -> bool:
        if point not in self._occupied:
            self._occupied[point] = self._read_slot_occupied(point)
        return self._occupied[point]

    def _read_slot_occupied(self, point: Point) -> bool:
        if point[1] == FRONT_Y and point in self.front_markers:
            return False
        if point[1] == BENCH_Y and point in self.black_hole_slots:
            return False
        # 空卡位只有低对比的背景和细框。采用内区纹理，避免边框、星徽和光环。
        patch = self.slot_mark(point)
        contrast = patch.std(axis=(0, 1))
        if point[1] in (FRONT_Y, BACK_Y):
            if contrast.max() < 14:
                return False
            if any(self._card_role(point, 44)):
                return True
            if contrast.min() < 17:
                return False
            # 共舞连线发亮时三个通道都有对比度。只在长条紫光横穿卡面内区时检查线外纹理。
            purple = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV), (128, 92, 156), (158, 255, 255))
            points = cv2.findNonZero(purple)
            if points is not None:
                width, length = sorted(cv2.minAreaRect(points)[1])
                if length >= patch.shape[1] * 0.8 and width < length * 0.4:
                    return bool(patch[purple == 0].std(axis=0).min() >= 17)
            return True
        # 溢出页给空格绘制红色斜纹。真正角色仍有多通道纹理。
        return float(np.median(contrast) if self.bench_overflow else contrast.max()) >= 14.0

    def fixed_partner(self, point: Point) -> bool:
        x, y = point
        # 佩佩占用后台格和部署人数。头像在获得不同星徽时相同。
        return y == BACK_Y and self.match(
            "screen/currency_wars/s2_peppy.png", (x - 52, y - 54, x + 52, y + 39), 0.85,
        ) is not None

    def back_row(self) -> tuple[int, ...]:
        """从横向边缘确定 S2 后台布局。6/8 格与 7/9 格交错，比较左右两侧的边缘。"""
        candidates = []
        for n in range(6, 10):
            xs = tuple(round(960 + (i - (n - 1) / 2) * 142) for i in range(n))
            edges = []
            for x in xs:
                # 取格子中央的上边缘，避免相邻两格的边缘合成错误的候选。
                sample = self.crop((x - 12, 589, x + 12, 621)).mean(axis=2)
                horizontal_edges = np.abs(np.diff(sample, axis=0)) > 8
                edges.append(float(horizontal_edges.mean(axis=1).max()))
            if min(edges) >= 0.70:
                candidates.append((len(xs), sum(edges) / len(edges), xs))
        if not candidates:
            return ()
        # 更宽的候选必须两端均有卡框。两种奇偶布局同时成立视为冲突。
        if len({candidate[0] % 2 for candidate in candidates}) > 1:
            return ()
        return max(candidates)[2]

    def field_slots(self) -> tuple[Slot, ...]:
        xs = self.back_row()
        if not xs:
            return ()
        result = []
        for zone, centers, y in (("front", FRONT_X, FRONT_Y),
                                 ("back", xs, BACK_Y)):
            for i, x in enumerate(centers):
                point = (x, y)
                occupied = self.slot_occupied(point)
                partner = occupied and zone == "back" and self.fixed_partner(point)
                result.append(Slot(zone, i, point, occupied, blocked=partner or point in self.front_markers,
                                   fixed_partner=partner))
        return tuple(result)

    def slots(self) -> tuple[Slot, ...]:
        field = self.field_slots()
        return field + self.bench_slots() if field else ()

    @cached_property
    def front_markers(self) -> frozenset[Point]:
        # 金色弯月星标既不是人物肖像，也没有可确认的空卡位，不能计入人口或用作拖动目标。
        return frozenset((x, FRONT_Y) for x in FRONT_X if not any(self._card_role((x, FRONT_Y), 44))
                         and self.match("screen/currency_wars/s2_front_star_marker.png",
                                        (x - 52, FRONT_Y - 46, x + 52, FRONT_Y + 46), 0.86))

    @cached_property
    def black_hole_slots(self) -> frozenset[Point]:
        # 奇遇的空乱流格有独立标记。角色站在其中会在下一节点被换成同费用角色。
        return frozenset((x, y) for x, y in BENCH_POINTS if self.match(
            "screen/currency_wars/s2_black_hole_slot.png", (x - 47, y - 48, x + 47, y + 48), 0.60))

    @cached_property
    def locked_bench_slots(self) -> frozenset[Point]:
        return frozenset((x, y) for x, y in BENCH_POINTS if self.match(
            "screen/currency_wars/s2_bench_deployment_lock.png", (x - 39, y - 104, x + 17, y - 71), 0.75))

    def bench_slots(self) -> tuple[Slot, ...]:
        blocked = self.black_hole_slots | self.locked_bench_slots
        return tuple(Slot("bench", i, point, self.slot_occupied(point), blocked=point in blocked)
                     for i, point in enumerate(BENCH_POINTS))

    def card_role(self, slot: Slot) -> tuple[bool, bool]:
        # 角色卡右上角两格，上方亮块表示能站前台，下方亮块表示能站后台。
        return self._card_role(slot.point, 36 if slot.zone == "bench" else 44)

    def card_cost(self, slot: Slot) -> int | None:
        # 避开中心星标，左右两侧共同确认同一行，包含星神阿哈的渐变底边。
        x, y = slot.point
        tolerance = 38 if self.strict_card_cost else 50
        # 上抬、高亮时底边会升高，优先扫描常态底边再找上抬处。
        for top, bottom in ((y + 50, y + 58), (y + 38, y + 50)):
            left = np.median(self.crop((x - 40, top, x - 24, bottom)), axis=1).astype(np.int16)
            right = np.median(self.crop((x + 23, top, x + 38, bottom)), axis=1).astype(np.int16)
            left_distance = np.abs(left[:, None] - BOARD_COST_LEFT).sum(axis=2)
            right_distance = np.abs(right[:, None] - BOARD_COST_RIGHT).sum(axis=2)
            # 截图中的轻微增亮会让蓝、金费用条超出原先的色差；仍要求左右两端共同命中唯一档位。
            hits = np.count_nonzero((left_distance <= tolerance) & (right_distance <= tolerance), axis=0)
            if hits.max() >= 2 and np.count_nonzero(hits == hits.max()) == 1:
                return BOARD_CARD_FEES[hits.argmax()]
        return None

    def _card_role(self, point: Point, shift: int) -> tuple[bool, bool]:
        x, y = point
        icon = self.crop((x + shift - 6, y - 57, x + shift + 7, y - 31)).astype(np.int16)
        # 推荐的站位是实心方块：卡在推荐区或备战席时是白色；站到另一区时，推荐区的方块变成红色（实机为 255, 98, 98），
        # 例如刻律德菈站前台时她的后台方块是红的。不推荐的站位是空心框。
        red = (icon[..., 0] > 200) & (icon[..., 0] - icon[..., 1:].max(axis=2) > 100)
        light = ((icon.min(axis=2) > 183) | red).sum(axis=1)
        return bool(light[3:10].sum() >= 22), bool(light[13:22].sum() >= 22)

    def blade_empowered(self, slot: Slot) -> bool:
        x, y = slot.point
        rgb = self.crop((x - 83, y - 77, x + 84, y + 78)).astype(np.int16)
        if rgb.shape[:2] != (155, 167):
            return False
        r, g, b = rgb.transpose(2, 0, 1)
        red = (r > 183) & (g < 156) & (r > g + 68)
        flame = red & (g > b + 12)
        # 红色衣饰和邻格特效可能压到单侧。强化火焰同时包住两侧下缘及卡片底部。
        # 光环叠加时侧焰偏粉红，底部仍须有橙色火焰。
        sides = red & (r > b + 25)
        return (sides[73:145, :30].mean() >= .032 and sides[73:145, -30:].mean() >= .032
                and flame[140:152, 25:143].mean() >= .02)

    def _star_pixels(self, slot: Slot, separate_glow: bool):
        x, y = slot.point
        radius = 39 if separate_glow else 34
        # 选中或刚移动的前台卡会上抬，保留星标的两种高度。
        top = y + (18 if slot.zone == "front" else 30)
        img = self.crop((x - radius, top, x + radius, y + 51)).astype(np.int16)
        r, g, b = img.transpose(2, 0, 1)
        # 只取星标的高亮核心，分离相邻星星的光晕。
        red_floor = 232 if separate_glow else 223
        green_floor = 183 if separate_glow else 171
        gold = (r > red_floor) & (g > green_floor) & (g - b > 17)
        blue = (b > 228) & (g > 202) & (b - r > 35)

        return img, radius, gold, blue

    @staticmethod
    def _star_centers(mask):
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        return [(cx, cy) for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
                if 21 <= area <= 140 and 5 <= w <= 20 and 5 <= h <= 18]

    def card_stars(self, slot: Slot, *, separate_glow=False) -> int | None:
        # 偏离中心的单颗星在两种读法下判据不同，不能复用另一种读法的结果。
        key = slot.zone, slot.point, separate_glow, self.options.allow_offset_star
        if key not in self._stars:
            self._stars[key] = self._read_card_stars(slot, separate_glow=separate_glow)
        return self._stars[key]

    def _read_card_stars(self, slot: Slot, *, separate_glow: bool) -> int | None:
        img, radius, gold, blue = self._star_pixels(slot, separate_glow)
        if not separate_glow:
            count = len(self._star_centers(gold | blue))
            return count if 1 <= count <= 3 else None

        if slot.zone == "front" and self.blade_empowered(slot):
            # 火焰会压暗星标的蓝色轮廓，白色星芯仍在相同的水平线和固定间距上。
            high = img.max(axis=2)
            low = img.min(axis=2)
            # 特效最暗时可能只剩中央一颗亮芯。较暗的星芯仅接受两颗以上的完整星列。
            single = False
            for floor in (173, 153):
                cores = sorted((cx, cy) for cx, cy in self._star_centers((low > floor) & (high - low < 65))
                               if 10 <= cy <= 26)
                if (2 <= len(cores) <= 4 and abs((cores[0][0] + cores[-1][0]) / 2 - radius) <= 5
                        and max(cy for _, cy in cores) - min(cy for _, cy in cores) <= 4
                        and all(13 <= nxt[0] - prev[0] <= 21 for prev, nxt in zip(cores, cores[1:]))):
                    return len(cores)
                if floor == 173:
                    single = len(cores) == 1 and abs(cores[0][0] - radius) <= 5
            if single:
                return 1

        # 星标一行只有一种颜色。主角镀金边及装备数字可能在附近形成异色亮点。
        groups = []
        for mask in (gold, blue):
            stars = sorted(self._star_centers(mask))
            if 1 <= len(stars) <= 4 and max(y for _, y in stars) - min(y for _, y in stars) <= 5:
                if all(11 <= b[0] - a[0] <= 24 for a, b in zip(stars, stars[1:])):
                    groups.append(stars)
        if len(groups) == 1:
            stars = groups[0]
            if slot.zone == "front" and len(stars) == 1 and stars == self._star_centers(blue):
                cx, cy = stars[0]
                if 5 <= abs(cx - radius) <= 14 and 13 <= cy <= 25:
                    # 紫色连线掩住一颗蓝星时，用固定间距复核另一侧仍可见的蓝边和白芯。
                    other = round(cx + (18 if cx < radius else -18))
                    row = round(cy)
                    patch = img[row-5:row+7, other-6:other+7]
                    pr, pg, pb = patch.transpose(2, 0, 1)
                    rim = (pb > 228) & (pg > 190) & (pb - pr > 35)
                    core = (patch.min(axis=2) > 188) & (patch.max(axis=2) - patch.min(axis=2) < 66)
                    beam = (pb > 174) & (pr - pg > 18) & (pb - pg > 35)
                    if rim.sum() >= 5 and core.sum() >= 17 and beam.sum() >= 8:
                        return 2
        if not self.options.allow_offset_star:
            # 遮挡复核也没有找到第二颗星时，偏离中心的单颗亮点不足以确认一星。
            groups = [stars for stars in groups if len(stars) > 1 or abs(stars[0][0] - radius) <= 9]
        if len(groups) == 1:
            return len(groups[0])
        for stars in groups:
            if len(stars) >= 2 and abs((stars[0][0] + stars[-1][0]) / 2 - radius) <= 13:
                if all(other is stars or len(other) == 1 for other in groups):
                    return len(stars)
        return None

    def card_star_pattern_matches(self, slot: Slot, stars: int) -> bool:
        """直接升星时复核原始星标。要求同色亮芯居中、等距、同排，不补猜受遮挡的星。"""
        if stars not in (2, 3):
            return False
        _, radius, gold, blue = self._star_pixels(slot, separate_glow=True)
        rows = [sorted(self._star_centers(mask)) for mask in (gold, blue)]
        rows = [row for row in rows if len(row) >= 2]
        if len(rows) != 1 or len(rows[0]) != stars:
            return False
        row = rows[0]
        middle = (row[0][0] + row[-1][0]) / 2
        return bool(abs(middle - radius) <= 5 and max(cy for _, cy in row) - min(cy for _, cy in row) <= 3
                    and all(13 <= right[0] - left[0] <= 21 for left, right in zip(row, row[1:]))
                    and (stars == 2 or abs(row[1][0] - middle) <= 2))

    def offer_border_cost(self, x: int) -> int | None:
        # 底栏只辅助核对漏识别的角色名称。它表示原费阶，不能当作商品报价。
        color = np.median(self.crop((x + 152, 293, x + 169, 316)).reshape(-1, 3), axis=0)
        low_cost_palette = np.array(((128, 131, 146), (52, 139, 119), (90, 107, 220)))
        distance = np.abs(CARD_COST_PALETTE - color).sum(axis=1)
        distance[:len(low_cost_palette)] = np.minimum(
            distance[:len(low_cost_palette)], np.abs(low_cost_palette - color).sum(axis=1),
        )
        hits = np.flatnonzero(distance < 39)
        return int(hits[0]) + 1 if len(hits) == 1 else None

    def shop_changed(self, before, column: int) -> bool:
        a = self.shop_card_image(column).astype(np.int16)
        b = before.shop_card_image(column)
        return float(np.abs(a - b).mean()) > 19.0

    def shop_catalog_changed(self, before) -> bool:
        return any(self.shop_changed(before, column) for column in range(5))

    def assigned_halo(self, point: Point) -> bool:
        x, y = point
        # 光环闪烁时模板相似度会下降，同时核对该卡位上的青色像素。
        mark = self.match("screen/currency_wars/s2_halo_assigned.png", (x - 36, y - 115, x + 36, y - 59), 0.52)
        if mark is None:
            return False
        cx, cy = mark
        red, green, blue = self.crop((cx - 15, cy - 15, cx + 15, cy + 15)).astype(np.int16).transpose(2, 0, 1)
        return bool(((blue > 175) & (green > 145) & (blue - red > 35)).sum() >= 40)

    def halo_preview(self) -> bool:
        return self.has("返回主角选择", area=TEA_RETURN)

    @cached_property
    def preparation_banner(self) -> bool:
        return self.has("备战阶段", "等级提升", "获得经验", area=(580, 170, 1385, 558), contains=True)

    def employee_name(self, *, local=False) -> str | None:
        if self.detail_name_unconfirmed:
            return None
        role = self.find("前台", "后台", "前后台", area=DETAIL_ROLE)
        if role:
            # 试用角色等详情布局会下移整行。姓名在同一面板站位标签的上方。
            y = role.point[1]
            area = (DETAIL_NAME[0], y - 61, DETAIL_NAME[2], y - 11)
        else:
            area = (1480, 228, 1806, 278) if self.halo_preview() else DETAIL_NAME

        def valid(text):
            return re.fullmatch(EMPLOYEE_NAME, text or "") and text not in (
                "备战阶段", "试用", "试用角色", "装备追踪中", "角色详情", "前台", "后台", "前后台",
            )

        names = {label.text: label for label in self.texts(area) if valid(label.text)}
        if local and self.review_names and len(names) <= 1:
            label = next(iter(names.values()), None)
            reviewed = self.review_name(label, area, known_employee, "角色详情")
            if reviewed:
                return _employee_name(reviewed.text)
            # 保留原有自定义名兼容，不以未经图鉴确认的直接识别结果建立身份。
            name = label.text if label else self._name_reads[area, "local"]
            return _employee_name(name) if valid(name) else None
        if len(names) == 1:
            name = next(iter(names))
        elif local and not names:
            name = self.read_local(area)
            if not valid(name):
                return None
        else:
            return None
        return _employee_name(name)

    def employee_output(self, *, allow_dual=False) -> bool:
        if allow_dual:
            # 同一角色可以同时标为输出和辅助。
            return self.has("输出", area=DETAIL_FUNCTION, contains=True) or "输出" in (
                self.read_local(DETAIL_FUNCTION) or ""
            )
        function = self.find("输出", "辅助", "治疗", "守护", area=DETAIL_FUNCTION)
        return function.text == "输出" if function else self.read_local(DETAIL_FUNCTION) == "输出"

    def employee_deployment_locked(self) -> bool:
        text = "".join(label.text for label in self.texts((1450, 890, 1885, 987)))
        return "节点后" in text and "解锁上阵" in text

    @cached_property
    def sell_price(self) -> int | None:
        pattern = r"[+＋](\d{1,2})"
        value = self.value(pattern, DETAIL_SELL_PRICE)
        if match := re.fullmatch(pattern, value or ""):
            return int(match[1])
        if self.has("出售", area=DETAIL_SELL):
            for area in (DETAIL_SELL_DIGITS, DETAIL_SELL_PRICE):
                value = self.read_local(area, recognition_only=True)
                if match := re.fullmatch(pattern, value or ""):
                    return int(match[1])
        return None

    @cached_property
    def menu_mode(self) -> str | None:
        titles = {label.text for label in self.texts(MODE_HEADER)}
        modes = [mode for mode, title in MODE_NAMES.items() if title in titles]
        return modes[0] if len(modes) == 1 else None

    @cached_property
    def unfinished_match(self) -> bool:
        return (self.has(*END_MATCH, *CONTINUE_MATCH, area=BOTTOM_RIGHT)
                or self.has("进行中", area=(52, 123, 520, 575))
                or self.has("当前进度", area=(1430, 822, 1868, 906), contains=True))

    def end_match_button(self) -> Label | None:
        button = self.find(*END_MATCH, area=MODE_END_BUTTON)
        if button is not None:
            return button
        # 全屏 OCR 可能把左侧按钮拆成两段。先确认有存档，再重读这块按钮。
        if self.unfinished_match and (text := self.read_local(MODE_END_BUTTON)) in END_MATCH:
            x1, y1, x2, y2 = MODE_END_BUTTON
            return Label(text, ((x1 + x2) // 2, (y1 + y2) // 2))
        return None

    @cached_property
    def rank_mode(self) -> str | None:
        words = {label.text for label in self.texts(RANK_MODE)}
        normal = MODE_NAMES["normal"]
        # 晋升赛的红色提示会被 OCR 与左侧的标准博弈合为一行。
        if normal + "晋升赛难度将大幅提升" in words:
            words.add(normal)
        modes = [mode for mode, name in MODE_NAMES.items() if name in words]
        return modes[0] if len(modes) == 1 else None

    @cached_property
    def rank_promotion(self) -> bool:
        return self.rank_mode == "normal" and (
            self.has("晋升赛", area=RANK_PROMOTION_LABEL)
            or self.has("通关晋升赛后可晋升至下一职级", area=RANK_EFFECTS)
        )

    @cached_property
    def enemy_rank(self) -> int | None:
        # OCR 可能把数字徽章的边框和数字一起识别为 [72]。
        return self.number(RANK_ENEMY, 999, local=True, badge=True)

    @cached_property
    def lowest_rank(self) -> bool:
        return self.match("screen/currency_wars/s2_lowest_rank.png", RANK_ENEMY, 0.9) is not None

    @cached_property
    def rank_tier(self) -> int | None:
        tags = {int(match[1].upper().replace("O", "0")) for label in self.texts(RANK_TIER)
                if (match := re.fullmatch(r"A([0-8O])(?:[^\d].*)?", label.text, re.IGNORECASE))}
        if len(tags) == 1:
            return tags.pop()
        if tags:
            return None
        return self.named_rank(RANK_TIER)

    def named_rank(self, area: Area) -> int | None:
        tiers = {i for i, name in enumerate(RANK_NAMES) for label in self.texts(area)
                 if re.fullmatch(name + r"\d{0,2}", label.text)}
        return tiers.pop() if len(tiers) == 1 else None

    @cached_property
    def promoted_rank(self) -> int | None:
        if self.has("职级提升", area=(800, 143, 1120, 227)):
            return self.named_rank((790, 745, 1130, 803))
        return None

    @cached_property
    def rank_affixes(self) -> int | None:
        value = self.number(RANK_AFFIXES, 9, local=True, badge=True)
        if value is None and self.rank_tier in (0, 1) and not self.has(
                "词缀数量", area=(605, 989, 750, 1018)):
            return 0
        return value

    @cached_property
    def active_break_count(self):
        return self.active_bond_count("击破")

    def active_bond_count(self, name: str) -> int | None:
        title = self.find(name, area=(105, 210, 205, 845))
        if title:
            y = title.point[1]
            count = self.read_local((80, y+21, 101, y+45), recognition_only=True)
            if count and re.fullmatch(r"[1-8]", count):
                return int(count)
        return None

    def gear_icon_marks(self, slot: Slot, count: int) -> tuple[np.ndarray, ...]:
        x, y = slot.point
        center = x + (x - 960) * 0.04
        marks = []
        for i in range(count):
            cx = round(center + (i - (count - 1) / 2) * 41.5)
            tile = self.crop((cx - 15, y + 67, cx + 15, y + 93))
            if tile.shape[:2] != (26, 30):
                return ()
            marks.append(cv2.resize(tile, (16, 12)).astype(np.int16))
        return tuple(marks)

    def worn_icons_match(self, slot: Slot, marks, previous) -> bool:
        return same_gear_marks(marks, previous, occluded=self.blade_empowered(slot))

    def field_equipment(self, slot: Slot) -> tuple[str | None, ...]:
        count = self.card_equipment(slot)
        if not count:
            return ()
        x, y = slot.point
        names = []
        for i in range(count):
            offset = (i - (count - 1) / 2) * 41.5
            # 图标内芯和完整卡框的透视偏移不同，以图集对应的裁剪尺寸辨认。
            inner_x = round(x + (x - 960) * 0.027 + offset)
            inner = self.crop((inner_x - 12, y + 66, inner_x + 12, y + 90))
            if _worn_trash_bag(inner):
                names.append("垃圾袋")
                continue
            name = equipment_name(inner, extended=True)
            if name not in (*INNER_ICON_EQUIPMENT, "蓄能帆", "行星钻地弹", "天基轨道炮"):
                cx = round(x + (x - 960) * 0.04 + offset)
                name = equipment_name(self.crop((cx - 18, y + 65, cx + 18, y + 101)), detailed_art=True)
            names.append(name)
        return tuple(names)

    def card_equipment(self, slot: Slot) -> int | None:
        key = slot.zone, slot.point
        if key not in self._equipment_counts:
            self._equipment_counts[key] = self._read_card_equipment(slot)
        return self._equipment_counts[key]

    def _read_card_equipment(self, slot: Slot) -> int | None:
        # 卡片下方的装备图标按件数居中排列，每件约 38 像素宽、间隔约 3 像素，四周是金色边框。
        # 透视使整组图标随卡位略向两侧偏移。按卡片正下方那组金框的总宽度换算件数；
        # 「0」等角标遮住底边一角时，左右竖边仍在。
        x, y = slot.point
        left = max(0, x - 110)
        band = self.crop((left, y + 66, x + 110, y + 100)).astype(np.int16)
        red, green, blue = band[..., 0], band[..., 1], band[..., 2]
        gold = (red > 165) & (green > 120) & (blue < 125) & (red - blue > 70)
        # 主角卡框下沿会横跨三个装备位。上半段只采信竖边，下半段保留较细的图标底边。
        sides = gold[:18].sum(axis=0) >= 8
        bottoms = gold[18:].sum(axis=0) >= 2
        groups = []
        for column in np.flatnonzero(sides | bottoms):
            if groups and column - groups[-1][1] <= 16:
                groups[-1][1] = column
            else:
                groups.append([column, column])
        center = x + (x - 960) * 0.04 - left
        width = next((end - start + 1 for start, end in groups if start - 12 <= center <= end + 12), 0)
        count = min(3, round(width / 41.5))
        if count == 3:
            return count
        if slot.zone == "front" and self.blade_empowered(slot):
            # 火焰和共舞连线会盖住顶边。卡片弹起时三格仍共享底边，各自两侧仍可见。
            cx = round(x + (x - 960) * .04)
            icons = self.crop((cx - 70, y + 58, cx + 71, y + 104)).astype(np.int16)
            down = np.abs(np.diff(icons, axis=0)).max(axis=2) > 25
            across = np.abs(np.diff(icons, axis=1)).max(axis=2) > 25
            centers = (28, 70, 112)
            for bottom in range(23, 43):
                vertical = across[bottom - 18:bottom - 5].mean(axis=0)
                if all(vertical[c + side - 5:c + side + 6].max() >= .85
                       for c in centers for side in (-18, 18)) and all(
                        down[bottom - 1:bottom + 2, c - 8:c + 12].mean(axis=1).max() >= .73 for c in centers):
                    return 3
        # 特权装备的紫框和部分青框没有金边。每格两条竖边和同一高度的顶边
        # 必须同时成立，以免把角标数字或卡面背景算成额外装备。
        art = self.crop((x - 100, y + 50, x + 101, y + 96)).astype(np.int16)
        sides = (np.abs(np.diff(art, axis=1)).max(axis=2)[15:30] > 24).astype(np.uint8)
        if slot.zone != "bench":
            # 在场卡片有透视，装备竖边在这 15 行间会横向偏移一个像素。
            sides = cv2.dilate(sides, np.ones((1, 3), np.uint8))
        vertical = sides.mean(axis=0)
        if np.count_nonzero(vertical >= 0.85) < 2:
            return count
        horizontal = np.abs(np.diff(art, axis=0)).max(axis=2)[6:20] > 25
        # 候补位正对屏幕，图标宽 33、中心间距 38，不沿用前后台透视偏移。
        on_bench = slot.zone == "bench"
        center = 98 if on_bench else 100 + (x - 960) * 0.04
        spacing = 38 if on_bench else 42
        half = 16 if on_bench else 18
        for size in range(3, count, -1):
            for shift in range(-8, 9):
                centers = [round(center + shift + (j - (size - 1) / 2) * spacing) for j in range(size)]
                if any(vertical[c + side - 2:c + side + 3].max() < 0.85 for c in centers for side in (-half, half)):
                    continue
                tops = np.stack([horizontal[:, c - 14:c + 15].mean(axis=1) for c in centers])
                if tops.min(axis=0).max() >= 0.85:
                    return size
        return count

    def reward_close(self) -> Point | None:
        return reward_ui.reward_close(self)

    def reward_limit_close(self) -> Point | None:
        if self.page != Page.REWARD_LIMIT:
            return None
        if button := self.enabled_button(self.find("确认", "确定", area=(715, 560, 1210, 828))):
            return button.point
        if close := self.find("X", "x", "×", area=(1425, 345, 1498, 413)):
            return close.point
        if (self.has("清理", area=(571, 679, 932, 738))
                and self.has("前往使用", area=(989, 679, 1349, 738))):
            return 1462, 379
        return None

    def empty_front_confirm(self) -> Label | None:
        if self.has("前台区域无角色", "前台无角色", area=(625, 360, 1350, 618), contains=True):
            return self.find("确认", area=(755, 605, 1270, 840))
        return None

    def duplicate_deployment(self) -> bool:
        return self.has("无法上阵同名角色", "同名角色无法上阵", area=(580, 215, 1345, 455), contains=True)

    @cached_property
    def precision_wrench(self) -> Point | None:
        return self.match("screen/currency_wars/s2_precision_wrench.png", (1540, 111, 1890, 206), 0.82)

    def disassembly_tool(self) -> Point | None:
        return self.precision_wrench or self.match("screen/currency_wars/s2_wrench.png", (1540, 111, 1890, 206), 0.82)

    def wrench_charges(self, tool: Point | None) -> int | float | None:
        if tool is None:
            return None
        if tool == self.precision_wrench:
            return float("inf")
        x, y = tool
        return self.number((x + 6, y + 4, x + 41, y + 39), 99, local=True, badge=True)

    @cached_property
    def synthesis_materials(self) -> tuple[str, ...]:
        if not self.inventory_craft_buttons:
            return ()
        x, y = self.inventory_craft_buttons[1]
        materials = []
        for dx in (-195, -90):
            tile = self.crop((x+dx-40, y-119, x+dx+40, y-39))
            name = scaled_equipment_name(tile, EQUIPMENT_BASIC, (34, 42, 50, 58, 66), 0.72, 0.08)
            if not name:
                return ()
            materials.append(name)
        return tuple(materials)

    @cached_property
    def smelting_furnace(self) -> Point | None:
        return self.match("share/aglaea/stove.png", (1470, 109, 1892, 710), 0.86)

    @cached_property
    def consumable_positions(self) -> dict[str, Point]:
        icons = (("员工投影仪", "projector"), ("完美投影仪", "projector2"), ("好运令牌", "token"))
        positions = {name: point for name, icon in icons
                     if (point := self.match(f"share/aglaea/{icon}.png", (1470, 109, 1892, 710), 0.86))}
        if "员工投影仪" not in positions and self._live_staff_projector:
            positions["员工投影仪"] = self._live_staff_projector
        return positions

    @cached_property
    def _live_staff_projector(self) -> Point | None:
        # 只匹配图标内部，避开左上限时标记和右下次数。
        return self._toolbar_tool("s2_live_staff_projector.png")

    def _toolbar_tool(self, asset: str) -> Point | None:
        left, top, *_ = S2_TOOLBAR
        toolbar = self.crop(S2_TOOLBAR)
        art = template(f"screen/currency_wars/{asset}")
        best = (0.85, None)
        for width in (32, 36, 40, 44, 48):
            height = round(width * art.shape[0] / art.shape[1])
            mark = cv2.resize(art, (width, height), interpolation=cv2.INTER_AREA)
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(toolbar, mark, cv2.TM_CCOEFF_NORMED))
            if score > best[0]:
                best = (score, (left + x + width // 2, top + y + height // 2))
        return best[1]

    @cached_property
    def good_fortune_tokens(self) -> tuple[Point, ...]:
        if self.page != Page.BOARD:
            return ()
        left, top, *_ = S2_TOOLBAR
        toolbar = self.crop(S2_TOOLBAR)
        art = template("screen/currency_wars/s2_live_good_fortune_token.png")
        matches = cv2.matchTemplate(toolbar, art, cv2.TM_CCOEFF_NORMED)
        points = []
        while True:
            _, score, _, (x, y) = cv2.minMaxLoc(matches)
            if score < 0.88:
                return tuple(sorted(points))
            points.append((left + x + art.shape[1] // 2, top + y + art.shape[0] // 2))
            matches[:, max(0, x - 27):x + 28] = 0

    @cached_property
    def _reforge_tool(self) -> Point | None:
        return self._toolbar_tool("s2_furnace.png")

    def reforge_tool(self) -> Point | None:
        return self._reforge_tool if self.page == Page.BOARD else None

    @cached_property
    def reforge_charges(self) -> int | None:
        return self._toolbar_charges(self.reforge_tool()) if self.page == Page.BOARD else None

    @cached_property
    def employee_projectors(self) -> tuple[tuple[str, int | None, Point, int | None], ...]:
        if self.page != Page.BOARD:
            return ()
        matches = (("实习生投影仪", 1, self._toolbar_tool("s2_live_intern_projector.png")),
                   ("员工投影仪", 3, self._live_staff_projector or self._toolbar_tool("s2_staff_projector.png")),
                   ("完美投影仪", None, self._toolbar_tool("s2_perfect_projector.png")))
        tools = []
        for name, ceiling, position in matches:
            if position is None or any(other is not None and other_name != name
                                       and max(abs(a - b) for a, b in zip(position, other)) < 22
                                       for other_name, _, other in matches):
                continue
            tools.append((name, ceiling, position, self._projector_charges(position)))
        return tuple(tools)

    @cached_property
    def s2_consumables(self) -> tuple[Consumable, ...]:
        if self.page != Page.BOARD:
            return ()
        tools = [Consumable(name, point, charges) for name, _, point, charges in self.employee_projectors]
        recognized = {tool.name for tool in tools}
        tools.extend(Consumable(name, point, self._projector_charges(point))
                     for name, point in self.consumable_positions.items()
                     if name in PROJECTORS and name not in recognized)
        tokens = self.good_fortune_tokens
        if not tokens and (point := self.consumable_positions.get(FORTUNE_TOKEN)):
            tokens = (point,)
        tools.extend(Consumable(FORTUNE_TOKEN, point, self._toolbar_charges(point)) for point in tokens)
        # 仓库没有赋予卡图标。只接受工具栏内唯一的精确文字匹配，避免把特权装备当成道具。
        cards = self.matching((PRIVILEGE_CARD,), S2_TOOLBAR)
        if len(cards) == 1:
            point = cards[0].point
            tools.append(Consumable(PRIVILEGE_CARD, point, self._toolbar_charges(point) or 1))
        return tuple(tools)

    @cached_property
    def privilege_card_unlocated(self) -> bool:
        return (self.page == Page.BOARD
                and not any(tool.name == PRIVILEGE_CARD for tool in self.s2_consumables)
                and self.has(PRIVILEGE_CARD, area=(1465, 106, 1918, 710)))

    def _projector_charges(self, tool: Point) -> int | None:
        # 投影仪可能有 8 次，不能用只有 1～5 的冶炼炉数字模板。
        x, y = tool
        badge = (x + 9, y + 5, x + 46, y + 49)
        readings = {label.text for label in self.texts(badge) if re.fullmatch(r"[1-9][0-9]?", label.text)}
        # 图标自身也有白色高光，只截取右下角独立的数字轮廓。
        mask = np.uint8(self.crop(badge).min(axis=2) > 175)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = [(int(u), int(v), int(u + w), int(v + h)) for u, v, w, h, _ in stats[1:]
                 if u > 0 and v >= 6 and 3 <= w <= 16 and 12 <= h <= 24]
        local = None
        if 1 <= len(boxes) <= 2:
            left, top, right, bottom = zip(*boxes)
            if max(top) - min(top) <= 3 and max(right) - min(left) <= 27:
                area = (badge[0] + min(left) - 3, badge[1] + min(top) - 3,
                        badge[0] + max(right) + 3, badge[1] + max(bottom) + 3)
                local = self.read_local(area, recognition_only=True)
        log.debug(f"投影仪位置{tool}，全屏OCR={sorted(readings)}，局部OCR={local}")
        if local and re.fullmatch(r"[1-9][0-9]?", local):
            readings.add(local)
        if len(readings) != 1:
            return None
        count = readings.pop()
        return int(count) if not boxes or len(count) == len(boxes) else None

    def _toolbar_charges(self, tool: Point | None) -> int | None:
        if tool is None:
            return 0
        x, y = tool
        badge = (x + 11, y + 7, x + 46, y + 46)
        number = self.value(r"0|[1-9]\d?", badge)
        if number:
            return int(number)
        # 电脑端数量角标较小，常见次数也可通过亮字轮廓复核。
        digits = template("screen/currency_wars/s2_furnace_charges.png")
        sample = np.uint8(self.crop(badge).min(axis=2) > 175)
        glyphs = np.uint8(digits.min(axis=2) > 175)
        scales = ((13, 20, cv2.INTER_NEAREST), (15, 23, cv2.INTER_NEAREST),
                  (17, 26, cv2.INTER_NEAREST), (17, 23, cv2.INTER_NEAREST_EXACT))
        scores = []
        for left in range(0, digits.shape[1], 15):
            shapes = [cv2.resize(glyphs[top:top + 23, left:left + 15], (width, height), interpolation=method)
                      for top in range(0, glyphs.shape[0], 23) for width, height, method in scales]
            scores.append(max(cv2.matchTemplate(
                sample, shape, cv2.TM_CCOEFF_NORMED
            ).max() for shape in shapes))
        ranked = sorted(((score, index) for index, score in enumerate(scores, 1)), reverse=True)
        if ranked[0][0] >= 0.75 and ranked[0][0] - ranked[1][0] >= 0.12:
            return ranked[0][1]
        return None

    def inventory_item_mark(self, point: Point) -> np.ndarray | None:
        x, y = point
        if not 240 <= y <= 665 or all(abs(x - column) > 1 for column in EXPANDED_INVENTORY_COLUMNS):
            return None
        mark = self.crop((x - 19, y - 20, x + 16, y + 14))
        return mark if mark.std(axis=(0, 1)).max() >= 20 else None

    def advanced_item_tile(self, point: Point) -> bool:
        x, y = point
        if self.inventory_item_mark(point) is None:
            return False
        bright = magenta = 0
        for dx, dy in ((-27, -26), (27, -26), (-27, 26), (27, 26)):
            corner = np.median(self.crop((x + dx - 2, y + dy - 2, x + dx + 3, y + dy + 3)), axis=(0, 1))
            red, green, blue = corner
            bright += int(corner.max() >= 118 and green >= 85)
            magenta += int(red > 150 and blue - green > 45 and red - blue > 35)
        if bright >= 2:
            return True
        # 玫红成装另验图标，避免把红色货币、货架或场景纹理当成装备。
        if magenta >= 2:
            tile = self.crop((x - 35, y - 35, x + 35, y + 35))
            return scaled_equipment_name(tile, FINISHED_ART_NAMES, (28, 32, 36, 40, 48, 56, 64), 0.86, 0.13) is not None
        return False

    def _bag_symbol(self, point):
        mark = self.inventory_item_mark(point)
        if mark is None:
            return None
        # 用实物内芯定位图标，避开选中边框。星徽还需和图集中其他羁绊的徽记区分。
        icon_hash = _icon_hash(mark)
        if (icon_hash ^ _TRASH_BAG_HASH).bit_count() <= 5:
            return "垃圾袋"
        if (icon_hash ^ 0x4BCFE6309182C065).bit_count() <= 6:
            # 面具的眉心是红点，白色面部占据大半内芯。图标从背包第二格移到第一格仍可核对。
            red, green, blue = mark[:10, 14:27].astype(np.int16).transpose(2, 0, 1)
            forehead = (red > 120) & (red - green > 45) & (red - blue > 35)
            if forehead.sum() >= 20 and (mark.min(axis=2) > 180).mean() > 0.5:
                return "未唱名面具"
        if (icon_hash ^ 0xB8C2A2B2B8B8BC59).bit_count() <= 6:
            x, y = point
            emblems = EQUIPMENT_EMBLEM
            tile = self.crop((x-35, y-35, x+35, y+35))
            if scaled_equipment_name(tile, emblems, (28, 32, 36, 40, 44, 48, 52, 56, 60, 64), 0.63, 0.08) == "击破星徽":
                return "击破星徽"
        return None

    def _nearby_equipment_art(self, x: int, y: int) -> str | None:
        # 对齐轻微的格心偏移和装备入包时的垂直位移，采样范围始终在同一格内。
        samples = [self.crop((x + dx - 24, y + dy - 24, x + dx + 24, y + dy + 24))
                   for offsets in EQUIPMENT_ICON_OFFSETS for dx, dy in offsets]
        vectors = np.stack([_normalized_art(sample) for sample in samples])
        name, score, margin = _best_equipment(vectors, "observed")
        if score >= 0.60 and margin >= 0.10 and name not in INDISTINGUISHABLE_EMBLEMS:
            return name
        return _offset_extra_icon(samples, vectors, score)

    def _detailed_equipment_icon(self, x: int, y: int) -> str | None:
        cache = self.__dict__.setdefault("_detailed_equipment_icons", {})
        point = x, y
        if point not in cache:
            x, y = _inventory_icon_center(*point)
            mark = self.crop((x - 24, y - 24, x + 24, y + 24))
            name = equipment_name(mark, detailed_art=True)
            if name is None and (x, y) != point:
                # 部分旧背包样本按操作点裁剪，仅在新格心未命中时复核原位置。
                ox, oy = point
                name = equipment_name(self.crop((ox - 24, oy - 24, ox + 24, oy + 24)), detailed_art=True)
            if name is None:
                name = self._bag_symbol(point)
            if name is None:
                name = self._nearby_equipment_art(x, y)
            advanced = name is None and self.advanced_item_tile((x, y))
            if advanced:
                # 相似星徽的 48px 内芯常分不出高下。按背包整格复核主图集，保留强匹配门槛。
                samples = [self.crop((x + dx - 34, y + dy - 34, x + dx + 34, y + dy + 34))
                           for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
                vectors = np.stack([_normalized_art(sample) for sample in samples])
                full, score, margin = _best_equipment(vectors, "observed")
                if (full in EQUIPMENT_EMBLEM and full not in INDISTINGUISHABLE_EMBLEMS
                        and score >= 0.85 and margin >= 0.045):
                    name = full
            if name is None:
                extra = equipment_name(mark, extended=True)
                if (extra in (RED_DIAMOND, BLUE_DIAMOND, ROASTED_SWEET_POTATO, "天基轨道炮")
                        or extra in FINISHED_ART_NAMES and self._finished_icon(x, y) == extra):
                    name = extra
            if name is None and not advanced:
                tile = self.crop((x-35, y-35, x+35, y+35))
                name = scaled_equipment_name(tile, EQUIPMENT_BASIC, (32, 40, 48, 52, 56, 60, 64), 0.86, 0.13)
            if name is None:
                name = self._inner_equipment_icon(x, y)
            if name is None and advanced:
                name = self._finished_icon(x, y)
            cache[point] = name
        return cache[point]

    def _finished_icon(self, x: int, y: int) -> str | None:
        tile = self.crop((x-35, y-35, x+35, y+35))
        name = scaled_equipment_name(tile, (*EQUIPMENT_BASIC, *FINISHED_ART_NAMES), (28, 32, 36, 40, 48, 56, 64), 0.78, 0.10)
        if name is not None:
            return name
        mark = self.crop((x-24, y-24, x+24, y+24))
        extended = equipment_name(mark, extended=True)
        return extended if extended in ("动能激发剑", "永动机", "斩首行动") else None

    def _inner_equipment_icon(self, x: int, y: int) -> str | None:
        tile = self.crop((x - 35, y - 35, x + 35, y + 35))
        if tile.std(axis=(0, 1)).max() < 24:
            return None
        if name := scaled_equipment_name(tile, INNER_ICON_EQUIPMENT, (32, 40, 48, 56, 64), 0.80, 0.12):
            return name
        extended = equipment_name(self.crop((x - 24, y - 24, x + 24, y + 24)), extended=True)
        return extended if extended in INNER_ICON_EQUIPMENT else None

    def inventory_equipment(self) -> tuple[tuple[Point, str | None], ...]:
        return self._inventory_equipment

    @cached_property
    def _inventory_equipment(self) -> tuple[tuple[Point, str | None], ...]:
        right = self.inventory_items()
        positions = list(right)
        # 右列填满后按同一行高向左扩展。左列从上往下填满，空格之后的场景边缘不属于装备栏。
        expanded = []
        bottom = right[-1][1] if right else 0
        if len(right) == 6 or bottom >= 248 + 77 * 5:
            for y in range(bottom - 77 * 5, bottom + 1, 77):
                point = (1767, y)
                if self._inventory_cell(*point):
                    expanded.append((point, self.equipment_icon(*point)))
                elif (max(self._inventory_cell_edges(*point)) >= 0.65
                      and (name := self.equipment_icon(*point))):
                    expanded.append((point, name))
                else:
                    break
        return (*((point, self.equipment_icon(*point)) for point in positions), *expanded)

    def _visible_privileged_equipment(self, x, y) -> str | None:
        privileged_names, originals, strokes, background = _privileged_originals()
        # 背包、详情及较小图标分别按完整尺寸取样；中心裁剪可能切掉 V。
        for half in (35, 34, 24):
            tile = self.crop((x - half, y - half, x + half, y + half))
            if tile.shape[:2] != (2 * half, 2 * half):
                continue
            icon = cv2.resize(tile, (40, 40), interpolation=cv2.INTER_AREA)
            corner = icon[26:38, 26:38].min(axis=2) > 195
            if corner[strokes].mean() - corner[background].mean() < 0.65:
                continue
            scores = np.einsum("ij,j->i", originals, _normalized_art(icon))
            best = int(scores.argmax())
            if scores[best] >= 0.85 and scores[best] - np.partition(scores, -2)[-2] >= 0.045:
                return privileged_names[best]
        return None

    def _equipment_label_at(self, x, y, *, worn=False) -> tuple[bool, str | None]:
        """用同一格的装备文字或完整 V 角标确认名称。"""
        labels = self.texts((x - 37, y - 37, x + 37, y + 37))
        names = {label.text for label in labels if known_equipment(label.text) or label.text == "垃圾袋"}
        badge = any(label.text in ("特权", "·特权") for label in labels)
        if names:
            if badge:
                names = {base_equipment_name(name) + "·特权" for name in names} & set(EQUIPMENT_PRIVILEGED)
            if len(names) != 1:
                return True, None
            name = names.pop()
            if name + "·特权" in EQUIPMENT_PRIVILEGED and self._visible_privileged_equipment(x, y) == name + "·特权":
                return True, name + "·特权"
            return True, name
        if name := self._visible_privileged_equipment(x, y):
            return True, name
        if badge:
            return True, equipment_name(self.crop((x - 24, y - 24, x + 24, y + 24)), privileged=True)
        return False, None

    def equipment_icon(self, x: int, y: int, *, worn: bool = False) -> str | None:
        """读取一个装备槽，已穿戴装备按详情面板的显示大小复核。"""
        labeled, name = self._equipment_label_at(x, y, worn=worn)
        if labeled:
            return name
        if worn:
            mark = self.crop((x - 24, y - 24, x + 24, y + 24))
            # 详情图比卡面大，按完整图标和去边框后的内芯分别核对。
            if any(_worn_trash_bag(mark[i:48 - i, i:48 - i]) for i in (0, 4, 7, 9)):
                return "垃圾袋"
            name = equipment_name(mark, detailed_art=True) or self._nearby_equipment_art(x, y)
            if name is not None:
                return name
            tile = self.crop((x - 35, y - 36, x + 35, y + 34))
            name = scaled_equipment_name(tile, (*EQUIPMENT_BASIC, *FINISHED_ART_NAMES), (32, 48, 54), 0.72, 0.10)
            return name or self._inner_equipment_icon(x, y) or self._finished_icon(x, y)
        if self.inventory_item_mark((x, y)) is not None:
            return self._detailed_equipment_icon(x, y)
        x, y = _inventory_icon_center(x, y)
        mark = self.crop((x - 24, y - 24, x + 24, y + 24))
        name = equipment_name(mark, extended=True)
        if name is not None or mark.std(axis=(0, 1)).max() < 20:
            return name
        return self._nearby_equipment_art(x, y)

    def inventory_items(self) -> tuple[Point, ...]:
        # 装备格有贯穿其宽度的水平边缘。左列的场景纹理容易误判，右列覆盖所有行。
        return self._inventory_column(INVENTORY_COLUMNS[0])

    def spare_inventory_items(self) -> tuple[Point, ...]:
        """读取向左扩展的列，远端列在前一列填满后才可见。"""
        items = []
        previous = ()
        for index, x in enumerate(EXPANDED_INVENTORY_COLUMNS[1:], 1):
            if index >= 3 and len(previous) != 6:
                break
            previous = self._inventory_column(x)
            items.extend(previous)
        return tuple(items)

    def visible_inventory_equipment(self) -> tuple[tuple[Point, str | None], ...]:
        return self._visible_inventory_equipment

    @cached_property
    def _visible_inventory_equipment(self) -> tuple[tuple[Point, str | None], ...]:
        return self._read_visible_inventory_equipment()

    def _read_visible_inventory_equipment(self, *, retain_unknown=False) -> tuple[tuple[Point, str | None], ...]:
        right = self.inventory_items()
        items = [(point, self.equipment_icon(*point)) for point in right]
        columns = EXPANDED_INVENTORY_COLUMNS
        by_column = {x: set() for x in columns}
        by_column[columns[0]].update(y for (_, y), _ in items)
        expanded = dict.fromkeys(self.spare_inventory_items())
        bottom = right[-1][1] if right else 0
        if len(right) == 6 or bottom >= 248 + 77 * 5:
            for y in range(bottom - 77 * 5, bottom + 1, 77):
                point = columns[1], y
                # 第二列边框可能被遮住，沿用单侧边框和装备图标共同确认的规则。
                if (point not in expanded and max(self._inventory_cell_edges(*point)) >= 0.65
                        and (name := self.equipment_icon(*point))):
                    expanded[point] = name
        for x, y in sorted(expanded, key=lambda point: (-point[0], point[1])):
            if y in by_column[x]:
                continue
            column = columns.index(x)
            previous_full = len(by_column[columns[column - 1]]) == 6
            if column >= 3 and not previous_full:
                continue
            name = expanded[x, y] or self.equipment_icon(x, y)
            if name or previous_full and (retain_unknown or self.advanced_item_tile((x, y))):
                items.append(((x, y), name))
                by_column[x].add(y)
        tools = (*self.consumable_positions.values(), self.smelting_furnace)
        return tuple((point, name) for point, name in items
                     if all(max(abs(a - b) for a, b in zip(point, tool)) > 32
                            for tool in tools if tool is not None))

    @cached_property
    def inventory_cells(self) -> tuple[InventoryCell, ...]:
        """保留有占用证据的格位，包括无文字且图标不可比较的物品。"""
        return tuple(InventoryCell(point, True, item, self.advanced_item_tile(point),
                                   self.inventory_item_mark(point) is not None)
                     for point, item in self._read_visible_inventory_equipment(retain_unknown=True))

    def same_inventory_item(self, point: Point, previous: "Frame") -> bool:
        """只比较原格。两次均须占用且纹理可辨，已读出的名称不能冲突。"""
        before = next((cell for cell in previous.inventory_cells if cell.point == point), None)
        after = next((cell for cell in self.inventory_cells if cell.point == point), None)
        if before is None or after is None or not all(cell.occupied and cell.comparable for cell in (before, after)):
            return False
        if before.item and after.item and before.item != after.item:
            return False
        old, current = previous.inventory_item_mark(point), self.inventory_item_mark(point)
        return old is not None and current is not None and cv2.absdiff(old, current).mean() <= 8

    def _inventory_column(self, x: int) -> tuple[Point, ...]:
        # 追踪条会把装备列整体下移约 23 像素。
        start = 271 if self.has("装备追踪中", area=(1695, 99, 1900, 148)) else 248

        def cells(offset):
            positions = []
            for y in range(offset, offset + 77 * 6, 77):
                edges = []
                for top, bottom in ((y - 43, y - 25), (y + 28, y + 45)):
                    crop = self.crop((x - 29, top, x + 30, bottom)).mean(axis=2)
                    edges.append((np.abs(np.diff(crop, axis=0)) > 16).mean(axis=1).max())
                if min(edges) >= 0.65:
                    positions.append((x, y))
            return tuple(positions)

        preferred = cells(start)
        if x != INVENTORY_COLUMNS[0] or len(preferred) == 6:
            return preferred
        alternate = cells(248 if start == 271 else 271)
        if len(alternate) > len(preferred) and any(self.equipment_icon(*point) for point in alternate):
            return alternate
        return preferred

    def _inventory_cell(self, x, y) -> bool:
        return min(self._inventory_cell_edges(x, y)) >= 0.65

    def _inventory_cell_edges(self, x, y):
        edges = []
        for top, bottom in ((y - 40, y - 28), (y + 29, y + 41)):
            crop = self.crop((x - 29, top, x + 30, bottom)).mean(axis=2)
            edges.append((np.abs(np.diff(crop, axis=0)) > 16).mean(axis=1).max())
        return edges

    @cached_property
    def inventory_craft_buttons(self) -> tuple[Point, Point] | None:
        # 弹层跟随装备格上下移动。同一行的红叉与绿勾用于识别页面和取消。
        left, top = 1400, 268
        colors = self.crop((left, top, 1902, 887)).astype(np.int16)
        red, green, blue = colors.transpose(2, 0, 1)

        def buttons(mask):
            _, _, bounds, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            points = []
            for (_, _, width, height, area), (cx, cy) in zip(bounds[1:], centroids[1:]):
                if 14 <= width <= 39 and 11 <= height <= 36 and area >= 65:
                    x, y = left + round(cx), top + round(cy)
                    button = self.crop((x - 43, y - 15, x + 43, y + 15))
                    if (button.min(axis=2) > 173).mean() >= 0.70:
                        points.append((x, y))
            return points

        cancels = buttons((red > 145) & (red - green > 38) & (red - blue > 26))
        if not cancels:
            return None
        confirms = buttons((green > 95) & (green - red > 20) & (green - blue > 15))
        pairs = [(cancel, confirm) for cancel in cancels for confirm in confirms
                 if 102 <= confirm[0] - cancel[0] <= 130 and abs(cancel[1] - confirm[1]) <= 8]
        return pairs[0] if len(pairs) == 1 else None

    @cached_property
    def inventory_craft_prompt(self) -> tuple[Point, Point, Equipment] | None:
        if not self.inventory_craft_buttons:
            return None
        cancel, confirm = self.inventory_craft_buttons
        x, y = confirm[0] + 16, (cancel[1] + confirm[1]) // 2 - 77
        parts = tuple(self.equipment_icon(x + dx, y) for dx in (-210, -105))
        result = self.equipment_icon(x, y)
        ambiguous = result is None and self._equipment_label_at(x, y)[0]
        return cancel, confirm, Equipment.from_recipe(result, parts, ambiguous=ambiguous)

    def equipment_actions(self) -> tuple[Label, ...]:
        return self.matching(("穿戴", "合成"), (940, 490, 1440, 974))

    def equipment_action(self) -> Label | None:
        return min(self.equipment_actions(),
                   key=lambda button: (button.text != "穿戴", button.point[1], button.point[0]), default=None)

    def equipped_slots(self) -> tuple[np.ndarray, ...]:
        return tuple(self.crop((x - 26, 790, x + 26, 844)) for x in (1646, 1731, 1819))

    def equipment_option(self, button: Label) -> Equipment:
        x, y = button.point
        column = min((1010, 1147, 1284), key=lambda center: abs(x - 20 - center))
        row = 656 if y < 795 else 845
        name = self.equipment_icon(column, row)
        ingredients = ()
        if button.text == "合成":
            def material(dy):
                mark = self.crop((column + 48, row + dy - 11, column + 70, row + dy + 11))
                item = equipment_name(mark, extended=True)
                if item is None and (_icon_hash(mark) ^ _TRASH_BAG_HASH).bit_count() <= 5:
                    return "垃圾袋"
                return item

            ingredients = tuple(material(dy) for dy in (-19, 18))
            ambiguous = name is None and self._equipment_label_at(column, row)[0]
            return Equipment.from_recipe(name, ingredients, (column, row), ambiguous=ambiguous)
        return Equipment(name, ingredients, (column, row))

    def equipped_names(self) -> tuple[str | None, ...]:
        return self._equipped_names

    @cached_property
    def _equipped_names(self) -> tuple[str | None, ...]:
        return tuple(self.equipment_icon(x, 817, worn=True)
                     for x, mark in zip((1646, 1731, 1819), self.equipped_slots())
                     if mark.std(axis=(0, 1)).max() >= 28)

    def equipment_full(self) -> bool:
        return all(mark.std(axis=(0, 1)).max() >= 28 for mark in self.equipped_slots())

    def equipment_refused(self) -> bool:
        return self.has("当前装备不符合穿戴条件", area=(430, 205, 1500, 474), contains=True)

    def equipment_changed(self, before) -> bool:
        name = before.employee_name(local=True)
        if name is None or self.employee_name(local=True) != name:
            return False
        return self.equipment_slots_changed(before)

    def equipment_slots_changed(self, before) -> bool:
        # 推荐面板会盖住右侧材料栏。校验角色详情中穿戴槽实际变为物品图标。
        return any(
            np.abs(previous.astype(np.int16) - current).mean() > 22
            and current.std(axis=(0, 1)).max() > 28
            for previous, current in zip(before.equipped_slots(), self.equipped_slots())
        )

    def enabled_button(self, label: Label | None) -> Label | None:
        if label is not None:
            x, y = label.point
            # 灰色的「确认」在选择前就能被 OCR 读到，按钮底色点亮才可提交。
            patch = self.crop((x - 57, y - 10, x + 57, y + 11))
            if (cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) >= 178).mean() >= 0.34:
                return label
        return None

    def _wide_confirm(self, button: Label | None, area: Area, center_x: int) -> Label | None:
        x = button.point[0] if button else center_x
        top, bottom = area[1], area[3]
        # 从文字两侧识别点亮的按钮底色，文字漏读时用横条推定按钮高度。
        sides = (self.crop((x - 125, top, x - 57, bottom)), self.crop((x + 57, top, x + 125, bottom)))
        bright = np.logical_and.reduce([
            (cv2.cvtColor(side, cv2.COLOR_RGB2GRAY) >= 178).mean(axis=1) > 0.55 for side in sides
        ])
        edges = np.flatnonzero(np.diff(np.r_[False, bright, False])) + top
        buttons = [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2]) if 22 <= end - start <= 75]
        if button:
            return button if any(start <= button.point[1] < end for start, end in buttons) else None
        if len(buttons) == 1:
            start, end = buttons[0]
            return Label("确认选择", (x, (start + end) // 2))
        return None

    def choice_confirm(self) -> Label | None:
        return self.enabled_button(self.find("确认", "确认选择", "选定", "选择", area=CHOICE_CONFIRM))

    def investment_confirm(self, *, enabled_only=False) -> Label | None:
        button = self.find("确认", area=INVESTMENT_CONFIRM) or Label("确认", INVESTMENT_CONFIRM_POINT)
        return self.enabled_button(button) if enabled_only else button

    @cached_property
    def paired_investment(self) -> bool:
        return self.choice in INVESTMENT_CHOICES and (
            self.has("选择一个", area=(300, 225, 725, 272))
            or self.has("两个都带走", area=(795, 225, 1620, 272))
        )

    @property
    def investment_groups(self) -> tuple[tuple[int, ...], ...]:
        return ((0,), (1, 2)) if self.paired_investment else ((0,), (1,), (2,))

    def investment_card_point(self, column: int) -> Point:
        if self.paired_investment:
            return PAIRED_INVESTMENT_CENTERS[column], 420
        return INVESTMENT_CENTERS[column], 393 if self.choice == "投资环境" else 490

    def investment_card_texts(self, column: int) -> tuple[Label, ...]:
        return self._investment_card(column)[1]

    def investment_card_title(self, column: int) -> Label | None:
        return self._investment_card(column)[0]

    def _investment_card(self, column: int):
        x, y = self.investment_card_point(column)
        environment = self.choice == "投资环境"
        top = 360 if environment else (537 if self.paired_investment else 353)
        texts = self.texts((x - 195, top, x + 195, 829))
        controls = ("投资环境", "确认", *INVESTMENT_CHOICES)
        bottom = 420 if self.choice == "投资环境" else (597 if self.paired_investment else 560)
        candidates = []
        for label in texts:
            if label.point[1] >= bottom:
                continue
            # 「星变」图标可能被读成「？!」。只过滤标题候选，保留完整效果文本。
            if self.choice in INVESTMENT_CHOICES and not any(ch.isalnum() for ch in label.text):
                log.info(f"投资策略{'左中右'[column]}栏忽略纯符号标题：{label.text}，坐标 {label.point}")
                continue
            candidates.append(label)
        title = min(candidates, key=lambda label: label.point[1], default=None)
        if title and title.text in controls:
            return None, texts
        fixes = _INVESTMENT_TITLE_FIXES if self.choice in INVESTMENT_CHOICES else None
        raw = title
        if self.review_names:
            resolve = resolve_environment if environment else resolve_investment
            # 普通和配对卡的标题行高度不同。只重读单行，绝不从整段说明中搜索卡名。
            # 标题整行消失时，普通卡的首行说明也可能落在候选区内。保留说明中的代价信息。
            if (title and not environment and not self.paired_investment and title.point[1] > y + 25
                    and not resolve(title.text) and (re.search(r"[，。！？：]", title.text)
                                                     or not any(t.point[1] >= title.point[1] + 24 for t in texts))):
                raw = None
            cy = raw.point[1] if raw else (567 if self.paired_investment else y)
            area = (x - 195, max(top, cy - 25), x + 195, min(bottom, cy + 25))
            verified = self.review_name(raw, area, resolve, self.choice, title_fixes=fixes)
        else:
            verified = _title_correction(raw, fixes)
        if verified:
            if verified is not raw:
                texts = tuple(verified if t is raw else t for t in texts) if raw else (verified, *texts)
            return verified, texts
        if title and environment and (title.text in self.options.environment_titles if self.options.environment_titles
                                      else resolve_environment(title.text)):
            return title, texts
        if title and any(label.point[1] >= title.point[1] + 24 for label in texts):
            return title, texts
        return None, texts

    def investment_titles(self) -> tuple[str | None, ...]:
        return tuple(label.text if label else None
                     for label in map(self.investment_card_title, range(len(INVESTMENT_CENTERS))))

    @cached_property
    def uncollected_investment_columns(self) -> frozenset[int]:
        # 环境和策略的卡宽不同，书本标记都在各自卡片的右上角。
        if self.paired_investment:
            areas = ((x + 117, 278, x + 176, 343) for x in PAIRED_INVESTMENT_CENTERS)
        else:
            areas = ((x + 125, 178, x + 265, 294) for x in INVESTMENT_CENTERS)
        return frozenset(index for index, area in enumerate(areas)
                         if self.match("screen/currency_wars/new.png", area))

    def investment_layout_changed(self, before) -> bool:
        centers, top, bottom = (PAIRED_INVESTMENT_CENTERS, 300, 500) if self.paired_investment else (
            INVESTMENT_CENTERS, 177, 375)
        areas = ((x - 145, top, x + 145, bottom) for x in centers)
        return sum(cv2.absdiff(self.crop(area), before.crop(area)).mean() > 30 for area in areas) >= 2

    @property
    def investment_refresh_points(self) -> tuple[Point, ...]:
        return PAIRED_INVESTMENT_REFRESH if self.paired_investment else INVESTMENT_REFRESH

    def investment_selected_column(self) -> int | None:
        scores = []
        for col in range(3):
            x, _ = self.investment_card_point(col)
            region = self.crop((x - 118, 172, x + 118, 365))
            scores.append(float((region.min(axis=2) > 205).mean(axis=1).max()))
        order = sorted(range(3), key=scores.__getitem__, reverse=True)
        best = order[0]
        group = next(g for g in self.investment_groups if best in g)
        other = max(scores[i] for i in order if i not in group)
        return best if scores[best] > .77 and scores[best] - other > .21 else None

    @cached_property
    def environment_refresh_remaining(self) -> int | None:
        if self.choice != "投资环境":
            return None
        area = (685, 958, 861, 1010)
        count = self.value(r"剩余次数[:：]?[0-9]", area)
        return int(count[-1]) if count else None

    def investment_refresh_count(self, point: Point) -> int | None:
        x, y = point
        value = self.value(r"(?:剩余)?刷新次数[:：]?[0-9]+", (x + 18, y - 31, x + 176, y + 31))
        return int(re.search(r"[0-9]+$", value)[0]) if value else None

    @cached_property
    def _reward_names(self):
        labels = self.texts(ITEM_CARD_NAMES)
        details = self.matching(("查看详情",), ITEM_CARD_DETAILS)
        return self._review_card_row(labels, details, 293, 354, known_equipment, "装备奖励")

    def reward_texts(self, area: Area) -> tuple[Label, ...]:
        if area == ITEM_CARD_NAMES:
            return self._reward_names
        left, top, right, bottom = ITEM_CARD_NAMES
        return (*self._reward_names, *(label for label in self.texts(area)
                                      if not (left <= label.point[0] < right and top <= label.point[1] < bottom)))

    def item_cards(self) -> tuple[Label, ...]:
        return tuple(label for label in self._reward_names
                     if (not label.text.endswith("·特权")
                         or label.text in EQUIPMENT_PRIVILEGED)
                     and re.fullmatch(r"[\u3400-\u9fff·]{3,16}", label.text) and self.has(
                         "查看详情", area=(label.point[0] - 95, 354, label.point[0] + 95, 410)))

    def s2_consumable_reward_cards(self) -> tuple[Label, ...]:
        names = set(OBSERVED_ITEMS)
        names.update(card.text for card in self.item_cards())
        return tuple(label for label in self._reward_names if label.text in names)

    @cached_property
    def employee_event_details(self) -> tuple[Label, ...]:
        return self.matching(("详情",), EMPLOYEE_EVENT_DETAILS)

    @cached_property
    def employee_event_candidates(self) -> tuple[Label, ...]:
        return tuple(label for label in self.texts((440, 325, 1650, 390))
                     if re.fullmatch(EMPLOYEE_NAME, label.text) and label.text not in ("详情", "查看详情"))

    @cached_property
    def svarog_modification(self) -> bool:
        title = self.has("机心巧匠", area=SVAROG_TITLE)
        prompt = self.has("请选择1个强化效果", "请选择一个强化效果", area=SVAROG_SUBTITLE)
        confirm = self.has("确认选择", area=EMPLOYEE_EVENT_CONFIRM)
        return (title and (prompt or confirm)
                or prompt and confirm and len(self.employee_event_details) >= 2)

    @cached_property
    def svarog_offers(self) -> tuple[tuple[Label, int | None], ...]:
        layouts = []
        for columns in SVAROG_COLUMNS:
            offers = []
            evidence = 0
            for left, right in columns:
                x = (left + right) // 2
                price_area = (right - 33, 359, right - 7, 394)
                price = self.number(price_area, 99)
                details = self.has("详情", area=(x - 18, 404, x + 38, 441))
                # 详情和报价一起漏读时，金币图标仍能区分三列和四列。
                r, g, b = self.crop((right - 68, 363, right - 33, 391)).astype(np.int16).transpose(2, 0, 1)
                coin = ((r > 130) & (g > 85) & (g - b > 25) & (r - b > 55)).mean() > 0.25
                evidence += int(price is not None or details or coin)
                name = self.value(EMPLOYEE_NAME, (left, 350, right - 74, 397))
                offers.append((Label(name or "强化模组", (x, 285)), price, price_area))
            layouts.append((evidence, offers))
        _, offers = max(layouts, key=lambda layout: layout[0])
        # 整屏 OCR 常漏掉金币图标旁的单字报价，按已确认的列布局单独读取数字。
        priced_offers = []
        for card, price, area in offers:
            if price is None:
                value = self.read_local(area, recognition_only=True)
                price = int(value) if re.fullmatch(r"\d{1,2}", value or "") else None
            priced_offers.append((card, price))
        return tuple(priced_offers)

    def svarog_card_outlined(self, card: Label) -> bool:
        x, _ = card.point
        edge = self.crop((x - 65, 393, x + 65, 401))
        return (edge.min(axis=2) > 155).mean(axis=1).max() >= 0.8

    @cached_property
    def dance_cards(self) -> tuple[tuple[Label, int], ...]:
        """返回可点选的共舞卡片及用于核对选中标记的横坐标。"""
        cards = []
        names = self.employee_event_candidates
        for detail in self.employee_event_details:
            x = detail.point[0]
            if any(abs(x - column) <= DANCE_MIN_CARD_GAP for _, column in cards):
                continue
            name = min((label for label in names if abs(label.point[0] - x) <= 68),
                       key=lambda label: abs(label.point[0] - x), default=None)
            cards.append((name or Label("候选角色", (x, 355)), x))
        # 详情漏读时，只有与已知卡位横向分开的姓名才能补出一列。
        for name in sorted(names, key=lambda label: label.confidence, reverse=True):
            x = name.point[0]
            if all(abs(x - column) > DANCE_MIN_CARD_GAP and abs(x - card.point[0]) > DANCE_MIN_CARD_GAP
                   for card, column in cards):
                cards.append((name, x))
        if self.review_names:
            for i, (card, x) in enumerate(cards):
                label = None if card.text == "候选角色" else card
                corrected = self.review_name(label, (x - 103, 330, x + 103, 380), known_employee, "共舞角色")
                if corrected:
                    cards[i] = Label(_employee_name(corrected.text), corrected.point, corrected.confidence), x
        return tuple(cards)

    @cached_property
    def employee_event_selected(self) -> frozenset[str]:
        return frozenset(label.text for label in self.employee_event_candidates
                         if self.employee_event_card_selected(label.point[0]))

    def employee_event_card_selected(self, x: int) -> bool:
        badge = self.crop((x - 75, 184, x - 29, 207)).astype(np.int16)
        r, g, b = badge.transpose(2, 0, 1)
        return self.has("已选择", area=(x - 102, 174, x + 15, 220), contains=True) or (
            ((r > 186) & (g > 138) & (r - b > 45)).mean() > 0.35
        )

    @cached_property
    def dance_needs_pair(self) -> bool:
        return self.has("请选择2名共舞的角色", "请选择2个共舞的角色",
                        area=DANCE_SELECTION_PROMPT, contains=True)

    @cached_property
    def dance_overlay(self) -> bool:
        return (self.dance_needs_pair
                or self.has("选择2个角色进行共舞", "选择2名角色进行共舞",
                            area=EMPLOYEE_EVENT_SUBTITLE, contains=True)
                or self.has("梦境交织", area=EMPLOYEE_EVENT_TITLE) and (
                    self.has("确认选择", area=EMPLOYEE_EVENT_CONFIRM) or len(self.dance_cards) >= 2))

    @cached_property
    def unlabeled_dance_confirm(self) -> Label | None:
        if (self.page == Page.DANCE and not self.dance_needs_pair
                and not self.has("确认选择", area=EMPLOYEE_EVENT_CONFIRM)):
            # 共舞弹层下可能保留角色详情，中心亮块需和按钮两侧的底色同时吻合。
            return self._wide_confirm(None, EMPLOYEE_EVENT_CONFIRM, DANCE_CONFIRM_X)
        return None

    @cached_property
    def dance_pair_selected(self) -> bool:
        return sum(self.employee_event_card_selected(x) for _, x in self.dance_cards) == 2

    def employee_event_confirm(self) -> Label | None:
        if button := self.find("确认选择", area=EMPLOYEE_EVENT_CONFIRM):
            if self.page == Page.DANCE:
                if self.dance_needs_pair:
                    return None
                # 有文字且整条按钮点亮时，游戏已校验人数。按钮文字漏读时还要核对两个选中徽标。
                return self._wide_confirm(button, EMPLOYEE_EVENT_CONFIRM, DANCE_CONFIRM_X)
            return self.enabled_button(button)
        if self.unlabeled_dance_confirm and self.dance_pair_selected:
            return self.unlabeled_dance_confirm
        return None

    @cached_property
    def dragon_cleanse(self) -> bool:
        subtitle = "".join(label.text for label in self.texts(DRAGON_SUBTITLE))
        if re.search(r"洗掉[一1]个敌人词缀", subtitle):
            return True
        return self.has("苍龙濯世", "苍龙灌世", area=DRAGON_TITLE) and (
            self.has("请选择一个词缀", "请选择1个词缀", area=DRAGON_PROMPT)
            or self.has("确认选择", area=DRAGON_CONFIRM)
        )

    @cached_property
    def dragon_affixes(self) -> tuple[Label, ...]:
        # 卡片数量可变，用红色卡身定位实际可选区域，词缀名只用于日志。
        left, right = 400, 1690
        red, green, blue = self.crop((left, 300, right, 372)).astype(np.int16).transpose(2, 0, 1)
        colored = (red >= 70) & (red - green >= 24) & (red - blue >= 17)
        columns = colored.mean(axis=0) >= 0.55
        edges = np.flatnonzero(np.diff(np.r_[0, columns, 0])) + left
        cards = []
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start < 140:
                continue
            title = "".join(label.text for label in self.texts((start, 126, end, 200)))
            cards.append(Label(title or "敌人词缀", (int((start + end) // 2), 336)))
        return tuple(cards)

    def dragon_confirm(self) -> Label | None:
        button = self.find("确认选择", area=DRAGON_CONFIRM)
        return self._wide_confirm(button, DRAGON_CONFIRM, 1492)

    @cached_property
    def dragon_bond_heading(self) -> tuple[bool, bool]:
        return (
            self.has("双龙吟", area=DRAGON_BOND_TITLE),
            self.has("请选择一个羁绊加入", "请选择1个羁绊加入", area=DRAGON_BOND_PROMPT),
        )

    def dragon_bond_card(self, name: str) -> Label | None:
        card = self.find(name, area=DRAGON_BOND_CARDS)
        return card if card is not None and card.confidence >= 0.75 else None

    def dragon_bond_selected(self, card: Label) -> bool:
        x, y = card.point
        # 悬停只改变边框。读卡面两侧的填充色，避开边框和中央羁绊图标。
        for left, right in ((x - 87, x - 63), (x + 63, x + 87)):
            red, green, blue = self.crop((left, y - 108, right, y - 48)).astype(np.int16).transpose(2, 0, 1)
            gold = (red >= 158) & (green >= 130) & (green - blue >= 26) & (red - blue >= 48)
            if gold.mean() < 0.6:
                return False
        return True

    def dragon_bond_confirm(self, *, allow_unlabeled=False) -> Label | None:
        button = self.find("确认选择", area=DRAGON_BOND_CONFIRM)
        return self._wide_confirm(button, DRAGON_BOND_CONFIRM, 1492) if button or allow_unlabeled else None

    @cached_property
    def board_effect_cards(self) -> tuple[tuple[Label, str], ...]:
        cards = []
        columns = HACK_COLUMNS if self.page == Page.HACK else GARDEN_COLUMNS
        for index, (left, right) in enumerate(columns):
            names = [label for label in self.texts((left, 383, right, 426))
                     if re.fullmatch(EMPLOYEE_NAME, label.text)]
            effect = "".join(label.text for label in self.texts((left, 282, right, 379)))
            card = names[0] if len(names) == 1 else Label(f"第{index + 1}项", ((left + right) // 2, 399))
            cards.append((card, effect))
        return tuple(cards)

    def garden_result(self, name: str) -> tuple[bool, bool]:
        """只认回场的明确结果文字，候选名、效果说明和页面消失都不是招募证据。"""
        if not name or self.page not in (Page.BOARD, Page.DETAIL, Page.PARTNER_DETAIL):
            return False, False
        texts = tuple(label.text for label in self.labels)
        recruit = rf"(?:成功招募|已招募|招募成功|获得奇美拉)[：:]?[「【]?{re.escape(name)}[」】]?[!！]?"
        return any(re.fullmatch(recruit, text) for text in texts), any(
            text.rstrip("！!") == "花园里的奇美拉们都获得了自由" for text in texts)

    def rail_entry(self) -> Label | None:
        if self.page != Page.BOARD:
            return None
        title = self.find("打开商店", area=(300, 240, 630, 309))
        if title and (self.has("有商品可购", "品可购买", area=(270, 320, 625, 394), contains=True)
                      or self.value(r"[×xX][1-9]\d*", (505, 295, 610, 328))):
            return title
        return None

    def rail_launch(self) -> Label | None:
        label = self.find("星穹列车", area=RAIL_LAUNCH, contains=True)
        if label is None and self.has("详情", area=(975, 409, 1135, 480)):
            # 小尺寸画面的整屏 OCR 可能把「穹」读成「弯」，按卡名区单独复核。
            title = self.read_local(RAIL_LAUNCH)
            if title and "星穹列车" in title:
                label = Label(title, (1012, 380))
        if label and self.number((1121, 360, 1156, 402), 99, local=True) == 0:
            return label
        return None

    def rail_catalog_ready(self) -> bool:
        if (self.has("星穹列车", area=RAIL_LAUNCH, contains=True)
                or not (self.has("累计消耗解锁", area=RAIL_UNLOCK) or self.ratio(RAIL_SPENT) is not None)):
            return False
        # 目录商品会随机变化，只有多列详情按钮和累计消耗栏是共同结构。
        details = self.matching(("详情",), RAIL_DETAILS)
        return sum(any(abs(label.point[0] - x) <= 75 for label in details) for x in RAIL_COLUMNS) >= 3

    @cached_property
    def rail_catalog(self) -> RailCatalog | None:
        """保留开拓力零余额、缺价和原列。这里不按购买能力或装备偏好筛选。"""
        if self.page != Page.RAIL_SHOP or not self.rail_catalog_ready():
            return None
        balance = self.number((565, 81, 718, 137), 9999)
        offers = []
        for column, x in enumerate(RAIL_COLUMNS):
            names = self.texts((x - 122, 350, x + 37, 409))
            if len(names) != 1 or names[0].text == "已售罄":
                continue
            price = self.number((x + 38, 350, x + 119, 409), 9999)
            offers.append(RailOffer(column, names[0].text, price, names[0].point))
        return RailCatalog("开拓力", balance, tuple(offers))

    def supply_selected(self) -> bool | None:
        value = self.value(r"已选择[01]/1", (1510, 882, 1820, 951))
        return value == "已选择1/1" if value else None

    def supply_card_selected(self, x: int) -> bool:
        border = self.crop((x - 129, 766, x + 129, 795))
        return bool((border.min(axis=2) > 210).mean(axis=1).max() > 0.65)

    @cached_property
    def _double_supply_equipment_x(self) -> tuple[int, ...]:
        # 双装备卡的两行文字中心约为 646、750。只用装备证据判断，避免把羁绊当作角色名。
        return tuple(label.point[0] for label in self.texts((100, 621, 1830, 776))
                     if not 674 <= label.point[1] < 724 and (label.text in OBSERVED_ITEMS
                         or self.review_names and label.text in (RED_DIAMOND, BLUE_DIAMOND)))

    @cached_property
    def supply_layout(self) -> tuple[int, ...] | None:
        layouts = (SUPPLY_FOUR_CENTERS, SUPPLY_CENTERS)

        def has_top_edge(x):
            # 取肖像框中央。另一种布局的卡间缝隙无法形成同样长的边。
            strip = self.crop((x - 96, 280, x + 96, 310)).mean(axis=2)
            edges = np.abs(np.diff(strip, axis=0)) > 12
            return edges.mean(axis=1).max() >= 0.75

        visible = [centers for centers in layouts if all(has_top_edge(x) for x in centers)]
        if len(visible) == 1:
            return visible[0]
        # 装备文字靠近卡片中心，角色名左对齐。漏读一张卡不会改变布局。
        equipment = [label.point[0] for label in self.texts((100, 674, 1830, 724))
                     if re.fullmatch(EMPLOYEE_NAME, label.text)]
        equipment.extend(self._double_supply_equipment_x)
        matches = [centers for centers in layouts if any(
            abs(x - center) <= 65 for x in equipment for center in centers
        )]
        return matches[0] if len(matches) == 1 else None

    @cached_property
    def supply_refresh_remaining(self) -> int | None:
        counts = {int(match[1]) for label in self.texts((15, 758, 1900, 1052))
                  if (match := re.fullmatch(r"(?:剩余刷新次数|剩余次数|刷新次数|剩余)[:：]?(\d+)次?", label.text))}
        return 0 if 0 in counts else next(iter(counts)) if len(counts) == 1 else None

    def supply_refresh_button(self) -> Label | None:
        if self.supply_refresh_remaining == 0:
            return None
        labels = self.texts((15, 758, 1900, 1052))
        if any(re.search(r"(?:剩余次数|刷新次数|剩余刷新次数|剩余)[:：]?0(?:次|$)", label.text) for label in labels):
            return None
        # 补给刷新可能只显示图标，沿用旧版的正数次数标签定位。
        return next((label for label in labels if re.fullmatch(
            r"(?:免费刷新|刷新(?:补给)?|(?:剩余次数|刷新次数|剩余刷新次数)[:：]?[1-9]次?)", label.text)), None)

    def _supply_equipment_icon(self, x: int, name: str) -> bool:
        cache = self.__dict__.setdefault("_supply_equipment_icons", {})
        key = x, name
        if key in cache:
            return cache[key]
        tile = self.crop((x - 141, 605, x + 141, 820))
        found = False
        if name in (RED_DIAMOND, BLUE_DIAMOND) and tile.std() > 16:
            # 钻石不在普通散件图集中。只在策略要求详细识别且文字不完整时核对图标。
            diamonds = dict(_equipment_icon_patterns()[0])
            other = BLUE_DIAMOND if name == RED_DIAMOND else RED_DIAMOND
            for art in diamonds[name]:
                _, score, _, (sx, sy) = cv2.minMaxLoc(cv2.matchTemplate(tile, art, cv2.TM_CCOEFF_NORMED))
                if score < 0.82:
                    continue
                # 同一张卡可能同时显示两色钻石，只比较同一位置的图标。
                region = tile[sy:sy + art.shape[0], sx:sx + art.shape[1]]
                competitor = max(cv2.matchTemplate(region, rival, cv2.TM_CCOEFF_NORMED).item()
                                 for rival in diamonds[other] if rival.shape == art.shape)
                if score >= competitor + 0.08:
                    found = True
                    break
        names = EQUIPMENT_BASIC
        if name in names and tile.std() > 16:
            templates = dict(scaled_equipment_templates(names, (32, 40, 48, 56, 64)))
            for index, art in enumerate(templates[name]):
                _, confidence, _, (sx, sy) = cv2.minMaxLoc(cv2.matchTemplate(tile, art, cv2.TM_CCOEFF_NORMED))
                if confidence < 0.77:
                    continue
                region = tile[sy:sy + art.shape[0], sx:sx + art.shape[1]]
                competitor = max(cv2.matchTemplate(region, arts[index], cv2.TM_CCOEFF_NORMED).item()
                                 for other, arts in templates.items() if other != name)
                if confidence >= competitor + 0.08:
                    found = True
                    break
        cache[key] = found
        return found

    def _detailed_supply_card_text(self, x: int, names: list[str], shift: int) -> tuple[list[str], list[str], bool]:
        labels = self.texts((x - 150, 380, x + 150, 843))
        known_names = list(dict.fromkeys(label.text for label in labels if label.text in S2_SUPPLY_COSTS))
        names = known_names or names
        if self.review_names and len(names) <= 1:
            raw = Label(names[0], (x, 566 - shift)) if names else None
            line = (x - 129, 545 - shift, x + 129, 586 - shift)
            if label := self.review_name(raw, line, known_employee, "补给角色"):
                names = [label.text]

        if self.review_names:
            # 过剩经费的两行独立复核。两件同时读在一个框里时沿用下方的组合文字解析。
            bands = ((621, 674), (724, 776)) if shift else ((674, 724),)
            for top, bottom in bands:
                row = [label for label in labels if top <= label.point[1] < bottom]
                if len(row) > 1:
                    continue
                raw = row[0] if row else None
                if raw and (len(EQUIPMENT_TEXT.findall(raw.text))
                            + sum(n in raw.text for n in (RED_DIAMOND, BLUE_DIAMOND))) >= 2:
                    continue
                line = (x - 137, top, x + 137, bottom)
                corrected = self.review_name(raw, line, known_equipment, "补给装备")
                if corrected and corrected is not raw:
                    labels = (*(label for label in labels if label is not raw), corrected)
        equipment = []
        rows = []
        for label in sorted(labels, key=lambda item: (item.point[1], item.point[0])):
            if known_equipment(label.text):
                equipment.append(label.text)
                rows.append(label.point[1])
            elif label.point[1] >= 595:
                equipment.extend(EQUIPMENT_TEXT.findall(label.text))
                equipment.extend(n for n in (RED_DIAMOND, BLUE_DIAMOND) if n in label.text)
        # 只有单装备居中或双装备上下两行均完整命中时才省去图标匹配。
        complete = (len(rows) == len(equipment) and (
            len(rows) == 1 and 674 <= rows[0] < 724
            or len(rows) == 2 and 621 <= rows[0] < 674 and 724 <= rows[1] < 776
        ))
        if not equipment:
            equipment = [label.text for label in self.texts((x - 137, 674, x + 137, 724))
                         if re.fullmatch(EMPLOYEE_NAME, label.text) and label.text not in names]
        return names, equipment, complete

    def supply_cards(self, centers=None, *, detailed=False, equipment_icons=()) -> tuple[tuple[Label, str, bool], ...]:
        """详细扫描允许空角色名，仍返回有装备证据的卡位。"""
        cards = []
        self.incomplete_supply_columns = set()
        for x in centers or self.supply_layout or SUPPLY_CENTERS:
            # 双装备卡的姓名条和前后台标记同步上移，点击位置仍在卡内。
            double = detailed and any(abs(px - x) <= 65 for px in self._double_supply_equipment_x)
            if detailed and self.review_names and self._double_supply_equipment_x:
                # 本卡两行都漏读时，可由同批其他列确认双装备布局。
                double = double or not any(known_equipment(label.text)
                                           for label in self.texts((x - 137, 674, x + 137, 724)))
            shift = 51 if double else 0
            names = [label.text for label in self.texts((x - 129, 545 - shift, x + 129, 586 - shift))
                     if re.fullmatch(EMPLOYEE_NAME, label.text)]
            complete = False
            if detailed:
                names, equipment, complete = self._detailed_supply_card_text(x, names, shift)
            else:
                equipment = [label.text for label in self.texts((x - 137, 674, x + 137, 724))
                             if re.fullmatch(EMPLOYEE_NAME, label.text)]
                if len(names) != 1 or len(equipment) > 1:
                    continue
            if not complete:
                for item in equipment_icons:
                    if item not in equipment and self._supply_equipment_icon(x, item):
                        equipment.append(item)
            name = names[0] if len(names) == 1 else ""
            if detailed and self.review_names and (
                    not known_employee(name) or sum(map(known_equipment, equipment)) < (2 if double else 1)):
                self.incomplete_supply_columns.add(x)
            if not name and not equipment:
                continue
            name = _employee_name(name)
            role = self.crop((x + 94, 304 - shift, x + 117, 326 - shift))
            front = bool((role.min(axis=2) > 210).sum() >= 70)
            cards.append((Label(name, (x, 566)), "、".join(equipment), front))
        return tuple(cards)

    @cached_property
    def node_result_heading(self) -> str | None:
        # 「挑战结束」只用于节点结算，不能据此判整局失败。
        title = self.find("挑战成功", "挑战结束", area=RESULT_TITLE)
        return title.text if title else None

    @cached_property
    def node_result_labels(self) -> tuple[Label, ...]:
        return self.texts(RESULT_TITLE)

    @cached_property
    def result_heading(self) -> str | None:
        if self.promoted_rank is not None:
            return "职级提升"
        titles = self.matching((*MATCH_WINS, *MATCH_LOSSES, "对局评价"), RESULT_TITLE)
        return "|".join(sorted({label.text for label in titles})) or None

    @cached_property
    def match_grade(self) -> str | None:
        # 评分有独立的「对局评价」样式，也有画在胜负与博弈模式之间的徽章。
        grade_pattern = r"SSS|SS|S|A|B|C|D"
        grades = set()
        for label in self.texts(RESULT_TITLE):
            if grade := re.fullmatch(rf"对局评价[:：]?({grade_pattern})", label.text):
                grades.add(grade[1])
            if label.text in ("对局评价", "对局评价:", "对局评价："):
                x, y = label.point
                nearby = max(410, x - 220), max(135, y - 95), min(1350, x + 305), min(460, y + 150)
                grades.update(item.text for item in self.texts(nearby) if re.fullmatch(grade_pattern, item.text))
        outcome = self.find(*MATCH_WIN_TITLES, *MATCH_LOSS_TITLES, "触发晋升赛", area=RESULT_TITLE)
        mode = self.find(*MODE_NAMES.values(), area=(180, 395, 910, 790))
        if outcome and mode:
            x, y = outcome.point
            mode_x, mode_y = mode.point
            if abs(x - mode_x) <= 195 and y + 120 < mode_y:
                badge = x - 120, y + 65, x + 120, min(y + 256, mode_y - 30)
                grades.update(item.text for item in self.texts(badge) if re.fullmatch(grade_pattern, item.text))
        return next(iter(grades)) if len(grades) == 1 else None

    def result_buttons(self, area):
        return tuple(label.text for label in self.texts(area)
                     if label.text in ("下一页", "下一步", "继续挑战", "前往结算", "返回货币战争"))


    def intro_button(self):
        if (self.has("本场对局首领", area=(325, 145, 855, 242))
                and self.has("本局奇遇", area=(1100, 566, 1450, 760))):
            return self.find("下一步", area=(1150, 922, 1670, 1030))
        return None

    @cached_property
    def intro_affix_labels(self) -> tuple[tuple[Label, str | None], ...]:
        """保留未匹配图鉴的整屏 OCR 文字及坐标，避免漏字使右侧词条前移。"""
        if self.reveal_kind != "开局预览":
            return ()
        labels = sorted(self.texts(INTRO_AFFIXES), key=lambda label: label.point[0])
        return tuple((label, entry.name if (entry := resolve_affix(label.text)) else None) for label in labels)

    @cached_property
    def intro_affixes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for _, name in self.intro_affix_labels if name))

    @cached_property
    def _intro_affix_boxes(self) -> tuple[Area, ...]:
        """长标题会推移后面的框。按底栏相对上方背景的亮度下降找边界，和词条类型无关。"""
        left = INTRO_AFFIXES[0]
        strip = cv2.cvtColor(self.crop((left, 947, 1205, 1001)), cv2.COLOR_RGB2GRAY)
        background = np.median(strip[:12], axis=0)
        # 用较暗的像素避开文字和图标，跨过框内的小断点，保留约 12 像素的框间隔。
        columns = np.flatnonzero(background - np.percentile(strip[18:], 25, axis=0) > 12)
        spans = np.split(columns, np.flatnonzero(np.diff(columns) > 6) + 1)
        return tuple((left + int(span[0]), 959, left + int(span[-1]) + 1, 1005)
                     for span in spans if len(span) >= 60)

    def _intro_affix_index(self, x, expected):
        if self._intro_affix_boxes:
            return next((i for i, (left, _, right, _) in enumerate(self._intro_affix_boxes)
                         if left <= x < right), None)
        return next((i for i, cx in enumerate(INTRO_AFFIX_CENTERS[:expected]) if abs(x - cx) <= 32), None)

    def reviewed_intro_affixes(self, expected):
        """只在预览已确认的格位补读，不为错位、重叠或重复的词条猜位置。"""
        names = self.intro_affixes
        slots = self.intro_affix_slots(expected) if expected else None
        if not self.review_names or not slots or None not in slots:
            return names, slots
        result = list(slots)
        for i, name in enumerate(slots):
            if name or "吸星魔王" in slots[i + 1:]:
                continue
            if self._intro_affix_boxes:
                area = self._intro_affix_boxes[i]
            else:
                x = INTRO_AFFIX_CENTERS[i]
                area = (x - 81, 959, x + 81, 1005)
            raw = next((label for label, _ in self.intro_affix_labels
                        if self._intro_affix_index(label.point[0], expected) == i), None)
            label = self.review_name(raw, area, resolve_affix, "开局词条")
            if label:
                value = resolve_affix(label.text).name
                if value in result:
                    return names, None
                result[i] = value
        return tuple(name for name in result if name), tuple(result)


    def intro_affix_slots(self, expected: int) -> tuple[str | None, ...] | None:
        """按底栏实测位置留空缺。框数不符、同格冲突或重复标题时不推断序号。"""
        # 名称全读到时按原顺序判断，兼容长标题。重叠的文字框不能算作两个格位。
        if len(self.intro_affixes) == expected:
            xs = [label.point[0] for label, name in self.intro_affix_labels if name]
            if len(xs) != expected or any(right - left < 85 for left, right in zip(xs, xs[1:])):
                return None
            return self.intro_affixes
        boxes = self._intro_affix_boxes
        if boxes:
            if len(boxes) != expected or any(right - left < 85 for left, _, right, _ in boxes):
                return None
        elif not 1 <= expected <= len(INTRO_AFFIX_CENTERS):
            return None
        slots = {}
        for label, name in self.intro_affix_labels:
            x, y = label.point
            index = self._intro_affix_index(x, expected)
            if index is None or abs(y - 982) > 18 or index in slots or (name and name in slots.values()):
                return None
            slots[index] = name
        return tuple(slots.get(i) for i in range(expected))

    def reveal_button(self):
        return self.intro_button() or self.find(
            "点击空白处继续", "击空白处继续", "空白处继续", area=REVEAL_CONTINUE
        ) or self.partner_reveal_button

    @cached_property
    def partner_reveal_button(self) -> Label | None:
        if not self.stage or not self.has("本局奇遇", area=PARTNER_REVEAL_TITLE):
            return None
        # 提示的位置会随奇遇而变，且会与后台角色卡重叠。
        prompt = "点击空白处继续"
        for area, options in ((PARTNER_REVEAL_CONTINUE, {"recognition_only": True}),
                              (PARTNER_REVEAL_CONTINUE_WIDE, {"all_lines": True})):
            # 卡片可能遮住其余文字，保留关卡和奇遇标题的前置检查后只要求读到“白”。
            if "白" in (self.read_local(area, **options) or ""):
                left, top, right, bottom = area
                return Label(prompt, ((left + right) // 2, (top + bottom) // 2))
        return None

    @cached_property
    def reveal_kind(self):
        if self.intro_button():
            return "开局预览"
        if not self.reveal_button():
            return None
        area = (325, 115, 1620, 780)
        if self.has("本局奇遇", area=area, contains=True):
            return "奇遇说明"
        if self.has("位面", area=area, contains=True):
            return "位面预览"
        if self.has("强敌来袭", "首领", "投资环境", area=area, contains=True):
            return "节点说明"
        return None

    def halo_uses_extra_capacity(self, index: int) -> bool:
        text = "".join(label.text for label in self.texts(HALO_EFFECTS[index]))
        return bool(re.search(r"占用[2-9二两三四五六七八九](?:个)?(?:团队规模|人口|上阵位置)", text)
                    or self.halo_title(index) == "高傲巨人")

    def halo_options(self, allowed=(0, 1)) -> tuple[tuple[int, Label, str], ...]:
        options = []
        for index in allowed:
            if title := self.halo_title_label(index):
                options.append((index, title, "".join(label.text for label in self.texts(HALO_EFFECTS[index]))))
        return tuple(options)

    def halo_effect(self, *, max_difficulty=0, allow_support=False, allowed=(0, 1), preferred=(),
                    effect_priority=None):
        ranked = []
        plus = r"\s*[+＋]\s*"
        for index, title, text in self.halo_options(allowed):
            if any(risk in text for risk in HALO_RISKS):
                continue
            difficulty = 0
            if "敌人难度" in text:
                increase = re.search(rf"敌人难度{plus}([1-9]\d?)", text)
                if not increase or int(increase[1]) > max_difficulty:
                    continue
                difficulty = int(increase[1])
            bonuses = ("前台强度", "前/后台强度", "伤害增幅", "施放战技", "暴击", "恢复能量",
                       "速度增幅", "额外伤害", "真实伤害", "幸运一击率", "幸运一击伤害")
            resources = ("商店内概率刷出2星", "必定出现1个与该角色任一羁绊相同", "获得自身的一个复制")
            score = 2 * sum(bonus in text for bonus in bonuses) + sum(bonus in text for bonus in resources)
            score += bool(re.search(r"获得\d*金币", text))
            if title.text in preferred and text:
                score += 14 - preferred.index(title.text)
            if allow_support and not score:
                healing = "获得" in text and "治疗强度" in text and "分摊" not in text
                shielding = "获得" in text and "护盾强度" in text and "分摊" not in text
                extending_battle = "倒计时延后" in text and "行动值" in text and "终结技" in text
                score = int(healing or shielding or extending_battle)
            if effect_priority is not None and text != title.text:
                priority = effect_priority(title.text)
                if priority is not None:
                    score = priority
            # 策略首选的光环遇到就选，排在其它增益之前。
            if score or title.text in preferred:
                ranked.append((score * 10 - difficulty + 1000 * (title.text in preferred), index, title))
        return max(ranked, key=lambda option: option[0], default=None)

    def halo_fallbacks(self) -> tuple[Label, ...]:
        cards = []
        plus = r"\s*[+＋]\s*"
        for index, (lines, point) in enumerate(zip(self.halo_effect_texts(), HALO_OPTION_POINTS)):
            text = "".join(lines)
            disruptive = any(risk in text for risk in HALO_RISKS)
            rank = re.search(rf"敌人难度{plus}(\d+)", text)
            title = self.halo_title_label(index) or Label(f"第{index + 1}项", point)
            cards.append((disruptive, int(rank[1]) if rank else 0, index, title))
        return tuple(title for *_, title in sorted(cards))

    def halo_refresh_status(self) -> tuple[int, int | None] | None:
        area = (800, 106, 1125, 151)
        quotes = set()
        for label in self.texts(area):
            if match := re.fullmatch(r"(免费|\D?\d)刷新还剩(\d+)次", label.text):
                price = 0 if match[1] == "免费" else int(match[1][-1])
                remaining = int(match[2])
                # 正式服高职级可见 8 次。读取可核对的额度，任务另有操作上限。
                if price <= 1 and remaining <= 99:
                    quotes.add((price, remaining))
        if self.has("后续刷新费用2", area=area) or (
                self.has("后续刷新费用", area=area) and self.has("2", area=area)):
            quotes.add((2, None))
        return next(iter(quotes)) if len(quotes) == 1 else None

    def halo_title_label(self, index) -> Label | None:
        left, _, right, _ = HALO_EFFECTS[index]
        labels = {label.text: label for label in self.texts((left, 409, right, 463))
                  if re.search(r"[\u3400-\u9fff]{2}", label.text)}
        title = next(iter(labels.values())) if len(labels) == 1 else None
        if self.review_names and len(labels) <= 1:
            return self.review_name(title, (left, 409, right, 463), resolve_halo, "主角光环",
                                    title_fixes=HALO_TITLE_FIXES) or title
        return _title_correction(title, HALO_TITLE_FIXES) or title

    def halo_title(self, index) -> str | None:
        label = self.halo_title_label(index)
        return label.text if label else None

    @cached_property
    def halo_gold(self) -> int | None:
        raw = self.read_local(HALO_GOLD, recognition_only=True)
        return int(raw) if raw and re.fullmatch(r"\d{1,3}", raw) else self.number(HALO_GOLD, 999, local=True)

    def halo_effect_texts(self):
        return tuple(tuple(label.text for label in self.texts(area)) for area in HALO_EFFECTS)

    def halo_effect_selected(self, index):
        x = (249, 1340)[index]
        border = self.crop((x + 19, 184, x + 305, 251))
        r, g, b = border.transpose(2, 0, 1)
        highlight = (r > 120) & (g > 177) & (b > 203)
        confirm = self.crop((772, 933, 1138, 977))
        button_ready = (confirm.min(axis=2) > 177).mean() > 0.4
        return bool(button_ready and highlight.any(axis=0).mean() > 0.68)

    def halo_portrait_scores(self, points: tuple[Point, ...], portrait: np.ndarray) -> tuple[float, ...]:
        # 从备战页的原始裁片直接缩放，保留肖像细节。
        template = cv2.resize(portrait.astype(np.float32), (42, 46), interpolation=cv2.INTER_AREA)
        if template.std(axis=(0, 1)).max() < 12:
            return (0.0,) * len(points)
        scores = []
        for x, y in points:
            card = self.crop((x - 34, y - 35, x + 34, y + 35)).astype(np.float32)
            scores.append(float(cv2.matchTemplate(card, template, cv2.TM_CCOEFF_NORMED).max()))
        return tuple(scores)

    def halo_skip(self) -> Label | None:
        if self.page == Page.HALO:
            return self.enabled_button(self.find("跳过", "跳过主角光环", area=(715, 905, 1510, 1035)))
        return None

    @cached_property
    def halo_target_face(self) -> np.ndarray | None:
        face = self.crop(HALO_TARGET_FACE)
        return face if face.std(axis=(0, 1)).max() >= 15 else None

    def halo_target_present(self) -> bool:
        return (self.halo_target_face is not None
                or self.has("尚未选择主角光环", area=(740, 864, 1170, 918))
                or any(self.halo_effect_selected(index) for index in range(2))
        )

    @cached_property
    def mentor_prompt(self) -> Label | None:
        return self.find("角色作为师父", area=MENTOR_PROMPT, contains=True)

    @cached_property
    def mentor_confirm_label(self) -> Label | None:
        return self.find("确认选择", area=MENTOR_CONFIRM)

    @cached_property
    def mentor_selection_prompt(self) -> Label | None:
        return self.find("请选择一名角色", "请选择1名角色", area=(1230, 413, 1760, 599))

    def mentor_confirm(self) -> Label | None:
        if self.mentor_selection_prompt:
            return None
        return self._wide_confirm(self.mentor_confirm_label, MENTOR_CONFIRM, MENTOR_CONFIRM_X)

    @cached_property
    def mentor_candidates(self) -> tuple[Label, ...]:
        # 候选会随名单和横向滚动移动。用名字行上方的青色卡面定位可见卡片。
        button = self.mentor_confirm_label or self.mentor_confirm()
        if button:
            confirm_y = button.point[1]
        elif self.mentor_selection_prompt:
            confirm_y = self.mentor_selection_prompt.point[1] + 52
        else:
            confirm_y = 537 if self.image.width * 9 == self.image.height * 16 else 493
        prompt_y = self.mentor_prompt.point[1] if self.mentor_prompt else 104
        row = round(0.42 * prompt_y + 0.58 * confirm_y)
        left, right = 190, 1755
        r, g, b = self.crop((left, row - 36, right, row - 28)).astype(np.int16).transpose(2, 0, 1)
        colored = (b > 108) & (g - r > 27) & (b - r > 40) & (10 * g > 7 * b)
        columns = (colored.mean(axis=0) > 0.6).astype(np.uint8)
        columns = cv2.morphologyEx(columns[None, :], cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]
        edges = np.flatnonzero(np.diff(np.r_[0, columns, 0])) + left
        names = tuple(label for label in self.texts((left, row - 18, right, row + 18))
                      if re.fullmatch(EMPLOYEE_NAME, label.text))
        cards = []
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start < 70:
                continue
            name = next((label.text for label in names if start <= label.point[0] < end), "候选角色")
            cards.append(Label(name, (int((start + end) // 2), row - 68)))
        if cards:
            return tuple(cards)
        if names:
            return tuple(Label(label.text, (label.point[0], row - 68))
                         for label in sorted(names, key=lambda label: label.point[0]))
        if self.mentor_prompt and self.mentor_selection_prompt:
            # 已确认从师要求选择。卡面和名字都漏读时尝试可见布局的中部卡位。
            return tuple(Label("候选角色", (x, row - 68)) for x in (625, 930, 1212))
        return ()

    def tea_signature(self):
        return tuple(label.text for label in self.texts((1120, 175, 1850, 855)))

    @cached_property
    def tea_shake_layout(self) -> bool:
        return (self.has("幕后茶歇", area=(840, 128, 1080, 191))
                and self.has("享用茶歇", area=(1340, 608, 1740, 700)))

    @cached_property
    def tea_menu_actions(self) -> tuple[Label, ...]:
        chat = self.find("聊一聊", area=(180, 785, 574, 880))
        heal = self.find("摇一摇", area=(1350, 785, 1780, 880))
        if heal and self.has("回复20小队生命值", area=(1340, 735, 1790, 808), contains=True):
            return (heal, chat) if chat else (heal,)
        if chat or heal:
            return tuple(label for label in (chat, heal) if label)
        if self.tea_shake_layout:
            return (Label("摇一摇", (1534, 837)),)
        return ()

    def tea_button(self):
        tutorial = self.find("欢迎来到幕后茶歇", "离开幕后茶歇前", area=(615, 161, 1400, 293), contains=True)
        if tutorial:
            return tutorial
        dialogue = self.reveal_button() or self.find(
            "领取", "继续旅程", "结束茶歇", "离开茶歇", area=(700, 455, 1875, 1020)
        )
        if dialogue is None and self.has("茶歇奖励", area=(530, 119, 1385, 240), contains=True):
            dialogue = self.find("开启", area=(735, 927, 1170, 1032)) or Label("开启", (960, 983))
        if dialogue:
            return dialogue
        coffee = self.find("圆硬币咖啡", area=(1120, 583, 1860, 660))
        if coffee or self.has("获得5金币", area=(1120, 660, 1630, 730), contains=True):
            return coffee or Label("圆硬币咖啡", (1213, 612))
        dragon = self.find("使出苍龙", area=(1120, 496, 1856, 572), contains=True)
        if dragon or self.has("后续敌人星级降低", area=(1120, 564, 1630, 650), contains=True):
            return dragon or Label("使出苍龙", (1270, 532))
        meal = self.find("美餐时间", area=(1120, 385, 1856, 445))
        if (meal or self.has("回复20小队生命值", area=(1120, 448, 1630, 529), contains=True)
                or self.has("享用茶歇", area=(840, 128, 1080, 191))):
            return meal or Label("美餐时间", (1200, 409))
        back = self.find("返回", area=(1115, 546, 1860, 870))
        if back:
            return back
        return next(iter(self.tea_menu_actions), None)
