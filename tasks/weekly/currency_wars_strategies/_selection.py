"""选择弹窗的单帧完整性检查。这里只判断本帧可读内容，不决定选哪一项。"""
from dataclasses import dataclass
import re

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_ui import Page


EVENTS = frozenset((Page.GARDEN, Page.HACK, Page.RANGER, Page.DANCE,
                    Page.DRAGON_BOND, Page.SVAROG_MODIFICATION))
PROTAGONISTS = ("请选择主角", "选择主角")
STORIES = ("奇遇伙伴", "选择奇遇", "奇遇效果", "伙伴事件")
CHOICES = (*ui.RECRUIT_CHOICES, *ui.ITEM_CHOICES, *ui.S2_REWARD_TOOLS,
           *PROTAGONISTS, *STORIES, "遭遇节点")


def applies(frame):
    return frame.page in EVENTS or frame.page == Page.CHOICE and (
        frame.choice in CHOICES or re.fullmatch(r"[1-5]费聘用书", frame.choice or "") is not None)


@dataclass(frozen=True)
class Reading:
    cards: tuple[str, ...]
    missing: str = ""
    usable: bool = True
    encounter_cards: tuple[cw.DialogCard, ...] = ()
    refresh_remaining: int | None = None

    def describe(self):
        return "、".join(f"{i}栏={text or '未识别'}" for i, text in enumerate(self.cards, 1)) or "无候选"


def encounter_labels(frame):
    return tuple(label for label in frame.texts((215, 250, 1720, 1005)) if re.fullmatch(
        r"遭遇其[一二三四五六七八九1-9]|普通遭遇|普通挑战|稳妥迎战", label.text))


def encounter_icons(frame) -> Reading:
    """按实际栏位保留星标。缺左栏时右栏仍是 1，不用标题补星。"""
    levels = frame.encounter_levels if frame.encounter_icons_only else frame.encounter_icon_levels
    cards = tuple(cw.DialogCard(i, label.text, point=label.point, encounter_stars=stars)
                  for i, x in enumerate(ui.ENCOUNTER_CENTERS)
                  for stars, label in levels if label.point[0] == x)
    both = len({card.index for card in cards}) == len(ui.ENCOUNTER_CENTERS)
    easiest = any(card.encounter_stars == 1 for card in cards)
    missing = "" if both else "难度星标不全"
    if not both and not easiest:
        # 保持缺读状态，先用完整的重读预算。没有可比的星标时，按已读到的标题选择，不推算星数。
        labels = encounter_labels(frame)
        if labels:
            columns = {c.index: c for c in cards}
            for label in labels:
                i = min(range(len(ui.ENCOUNTER_CENTERS)), key=lambda j: abs(label.point[0] - ui.ENCOUNTER_CENTERS[j]))
                known = columns.get(i)
                columns[i] = cw.DialogCard(i, label.text, point=label.point,
                                           encounter_stars=known.encounter_stars if known else None)
            choices = tuple(columns[i] for i in sorted(columns))
            return Reading(tuple(c.title for c in choices), missing, True, choices)
    remaining = None
    if both and not easiest:
        remaining = frame.encounter_refresh_count
        if remaining is None:
            missing = "刷新次数不明"
    return Reading(tuple(str(card.encounter_stars) for card in cards), missing, both or easiest, cards, remaining)


def reward_labels(frame, title):
    area = ui.ITEM_CARD_NAMES if title in (ui.EQUIPMENT_REWARD, ui.AHA_EQUIPMENT_REWARD) else (230, 220, 1750, 839)
    names = {*ui.OBSERVED_ITEMS, cw.RED_DIAMOND, cw.BLUE_DIAMOND, *(card.text for card in frame.item_cards())}
    return tuple(ui.reward_equipment_label(card, title) for card in frame.reward_texts(area)
                 if card.text in names or cw.base_equipment_name(card.text) in names
                 or re.fullmatch(r"[\u3400-\u9fff·]{1,16}星徽", card.text))


def event_columns(frame):
    raw = frame.texts((200, 220, 1735, 835))
    for i, (left, right) in enumerate(((195, 700), (700, 1225), (1225, 1740))):
        texts = tuple(label for label in raw if left <= label.point[0] < right)
        if texts:
            label = next((label for label in texts if 353 <= label.point[1] <= 559), texts[0])
            yield i, label, texts


def _names(labels, expected, details=(), *, allow_details=False, known=None):
    labels = sorted(labels, key=lambda label: label.point)
    names = tuple(card.text for card in labels)
    # 详情入口可以发现漏读的中间栏，不能用压缩后的姓名序号代替实际卡位。
    unmatched = any(not any(abs(card.point[0] - detail.point[0]) <= 95 for card in labels) for detail in details)
    missing = (len(names) < max(expected, len(details)) or unmatched
               or any(name in ("", "候选角色") or known and not known(name) for name in names))
    usable = any(name and name != "候选角色" for name in names) or (allow_details and bool(details))
    return Reading(names, "卡位或名称不全" if missing else "", usable)


def _row(labels, details, default_count, *, allow_details=False, known=None):
    # 居中的详情行给出当前弹窗实际卡数。缺栏导致明显偏向一侧时仍按原布局复核。
    if len(details) >= 2:
        center = sum(d.point[0] for d in details) / len(details)
        if abs(center - ui.EQUIPMENT_REWARD_CENTERS[0]) < 45:
            default_count = len(details)
    return _names(labels, default_count, details, allow_details=allow_details, known=known)


def read(frame, *, consumable=False):
    page = frame.page
    if page in (Page.GARDEN, Page.HACK):
        cards = frame.board_effect_cards
        expected = len(ui.GARDEN_COLUMNS if page == Page.GARDEN else ui.HACK_COLUMNS)
        complete = len(cards) == expected and all(
            effect and name.text and not re.fullmatch(r"第\d+项", name.text) for name, effect in cards)
        return Reading(tuple(f"{name.text}/{effect or '效果未读到'}" for name, effect in cards),
                       "" if complete else "名称或效果不全", any(effect for _, effect in cards))
    if page == Page.RANGER:
        return _names(frame.employee_event_candidates, 1, frame.employee_event_details, allow_details=True)
    if page == Page.DANCE:
        if frame.employee_event_confirm() or frame.unlabeled_dance_confirm:
            return Reading(("已可确认共舞",))
        return _names((card for card, _ in frame.dance_cards), 2, frame.employee_event_details,
                      allow_details=len(frame.dance_cards) >= 2, known=ui.known_employee)
    if page == Page.DRAGON_BOND:
        names = tuple(name if frame.dragon_bond_card(name) else "" for name in ui.DRAGON_BOND_NAMES)
        heading = all(frame.dragon_bond_heading)
        return Reading(names, "" if heading and all(names) else "羁绊或标题提示不全", heading and any(names))
    if page == Page.SVAROG_MODIFICATION:
        offers = frame.svarog_offers
        complete = len(offers) in (3, 4) and all(
            price is not None and card.text and card.text != "强化模组" for card, price in offers)
        return Reading(tuple(f"{card.text}/{price if price is not None else '?'}金" for card, price in offers),
                       "" if complete else "改装名称、布局或报价不全", any(price == 0 for _, price in offers))

    title = frame.choice
    if title == "遭遇节点":
        if frame.encounter_icons_only:
            return encounter_icons(frame)
        levels = encounter_labels(frame)
        sides = {min(ui.ENCOUNTER_CENTERS, key=lambda x: abs(x - label.point[0])) for label in levels}
        return Reading(tuple(c.text for c in sorted(levels, key=lambda c: c.point)),
                       "" if len(sides) == len(ui.ENCOUNTER_CENTERS) else "遭遇标题不全", bool(levels))
    if title in ui.RECRUIT_CHOICES or re.fullmatch(r"[1-5]费聘用书", title or ""):
        details = frame.matching(("详情", "查看详情"), ui.EMPLOYEE_EVENT_DETAILS)
        return _row(frame.recruitment_cards, details, 2 if title in ui.RECRUIT_CHOICES else 4,
                    known=ui.known_employee)
    if consumable or title in ui.ITEM_CHOICES or title in ui.S2_REWARD_TOOLS:
        cards = (frame.s2_consumable_reward_cards() if consumable or title in ui.S2_REWARD_TOOLS
                 else reward_labels(frame, title))
        details = frame.matching(("查看详情",), ui.ITEM_CARD_DETAILS)
        if title == "星徽秘典":
            cards = tuple(card for card in cards if card.text.endswith("星徽"))
        expected = len(ui.EQUIPMENT_REWARD_CENTERS) if title == ui.EQUIPMENT_REWARD else 4
        return _row(cards, details, expected, allow_details=not consumable and title in ui.ITEM_CHOICES,
                    known=ui.known_equipment)
    columns = tuple(event_columns(frame))
    names = tuple("。".join(label.text for label in texts) for _, _, texts in columns)
    complete = len(names) == 3 and (title in PROTAGONISTS or all(len(texts) > 1 for _, _, texts in columns))
    return Reading(names, "" if complete else "候选标题或效果不全", bool(names))
