"""扩列背包、流萤配装和战前复核所需的视觉读数，共用上游棋盘识别。"""

from __future__ import annotations
from tasks.weekly import currency_wars_ui as common
from tasks.weekly.currency_wars_catalog import load_strategy
from tasks.weekly.currency_wars_board import Equipment, ITEMS, RECIPES, SUPPLY_COST
from PIL import Image
from functools import cached_property, lru_cache
import cv2
import numpy as np
import re
from module.logger import log
from tasks.weekly.currency_wars_ui import (
    AHA_EQUIPMENT_REWARD, Area, BOARD_EFFECT_CONFIRM, BOARD_EFFECT_PROMPT, BOARD_SHOP, BOARD_STAGE,
    BOTTOM_RIGHT, CARD_COST_PALETTE, CHOICES, CHOICE_TITLE, DETAIL_EQUIP, DETAIL_NAME,
    DETAIL_RECOMMEND, DETAIL_ROLE, DRAGON_BOND_CARDS, DRAGON_BOND_CONFIRM, DRAGON_BOND_NAMES,
    EMPLOYEE_EVENT_CONFIRM, EMPLOYEE_EVENT_SUBTITLE, EMPLOYEE_EVENT_TITLE, EMPLOYEE_NAME,
    EQUIPMENT_REWARD, EQUIPMENT_REWARD_TITLE, GARDEN_SUBTITLE, GARDEN_TITLE, HALO_EFFECTS, HALO_HEADER,
    HALO_OPTION_POINTS, HALO_RISKS, HOME_START, ITEM_CARD_DETAILS, ITEM_SELECTION, Label,
    MATCH_LOSS_TITLES, MATCH_WIN_TITLES, MENTOR_TITLE, MODE_CARDS, MODE_ENTRIES, MODE_NAMES,
    PARTNER_DETAIL_NAME, PARTNER_DETAIL_ROLE, PARTNER_DETAIL_TEXT, Page, RAIL_DETAILS, RAIL_TITLE,
    RESULT_BUTTON, RESULT_TITLE, SHOP_ROW, SUPPLY_CENTERS, TEA_RETURN, TREASURY_PROMPT,
    TREASURY_REFRESH, TREASURY_TITLE, WEAPON_BOXES, template,
)
from tasks.weekly.currency_wars_strategy import Offer, Point, Slot


WEEKLY_TITLE = (55, 302, 260, 364)


WEEKLY_SCORE = (135, 710, 415, 780)


WEEKLY_CLAIM = (1450, 686, 1840, 765)


REWARD_DISMISS = (535, 625, 1390, 1065)


INVENTORY_COLUMNS = (1844, 1766, 1688, 1610, 1532)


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


def equipment_name(mark: np.ndarray) -> str | None:
    if min(mark.shape[:2]) < 12 or mark.std(axis=(0, 1)).max() < 24:
        return None
    atlas = template("screen/currency_wars/s2_firefly_equipment.png")
    sample = cv2.resize(mark, (40, 40), interpolation=cv2.INTER_AREA)
    scores = []
    for index, name in enumerate(ITEMS):
        x = index * 40
        score = max(cv2.matchTemplate(sample, atlas[y:y + 40, x:x + 40], cv2.TM_CCOEFF_NORMED).item()
                    for y in range(0, atlas.shape[0], 40))
        scores.append((score, name))
    scores.sort(reverse=True)
    return scores[0][1] if scores[0][0] >= 0.48 and scores[0][0] - scores[1][0] >= 0.10 else None


@lru_cache(maxsize=4)
def _scaled_gear_templates(names, sizes):
    atlas = template("screen/currency_wars/s2_firefly_equipment.png")
    return tuple((name, tuple(cv2.resize(atlas[row:row+40, index*40:(index+1)*40], (size,size))
                              for row in range(0, atlas.shape[0], 40) for size in sizes))
                 for name in names for index in (ITEMS.index(name),))


def _scaled_gear_name(tile, names, sizes, threshold, margin):
    scores = []
    for name, arts in _scaled_gear_templates(names, sizes):
        best = max(cv2.minMaxLoc(cv2.matchTemplate(tile, art, cv2.TM_CCOEFF_NORMED))[1]
                   for art in arts)
        scores.append((best,name))
    scores.sort(reverse=True)
    if scores[0][0] >= threshold and scores[0][0] - scores[1][0] >= margin:
        return scores[0][1]
    return None


class Frame(common.Frame):
    @classmethod
    def from_ocr(cls, image: Image.Image, results):
        sx, sy = 1920 / image.width, 1080 / image.height
        return cls(image, tuple(
            Label(normalized(value), (round(sum(p[0] for p in box) * sx / len(box)),
                                      round(sum(p[1] for p in box) * sy / len(box))), confidence)
            for box, (value, confidence) in results if box is not None and len(box) and confidence >= 0.52
        ))

    def read_local(self, area: Area, *, recognition_only=False) -> str | None:
        from module.ocr import ocr

        try:
            crop = cv2.resize(self.crop(area), None, fx=2, fy=2)
            if recognition_only:
                rows = ocr.recognize_multi_lines(crop, recognition_only=True)
                if not rows or len(rows) != 1:
                    return None
                value, confidence = rows[0][1]
                return normalized(value) if confidence >= 0.72 else None
            result = ocr.recognize_single_line(crop)
            return normalized(result[0]) if result and result[1] >= 0.55 else None
        except Exception as error:
            log.debug(f"货币战争局部文字暂未识别（{area}）：{error}")
            return None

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

    @cached_property
    def active_reward_node(self) -> bool:
        # 路线中仅当前节点在图标正下方显示金色文字牌。模板同时包含高亮宝箱和文字牌。
        advance = self.board_advance
        return (bool(advance and advance.text in ("开启宝库", "幕后茶歇", "开始茶歇", "前往茶歇", "前往补给"))
                or self.has("奖励", "茶歇", "幕后茶歇", "补给", area=(540, 83, 1490, 104))
                or self.match("screen/currency_wars/s2_active_reward_node.png", (528, 25, 1500, 111), 0.77)
                is not None
                or self.match("screen/currency_wars/s2_reward_advance.png", (1645, 701, 1780, 800), 0.85)
                is not None)

    @cached_property
    def choice(self) -> str | None:
        label = self.find(EQUIPMENT_REWARD, "好运令牌", area=EQUIPMENT_REWARD_TITLE) or self.find(*CHOICES, area=CHOICE_TITLE)
        if (label and (label.text in ("武装箱", "阿哈", "好运令牌", EQUIPMENT_REWARD, AHA_EQUIPMENT_REWARD)
                       or label.text.startswith("阿哈·"))
                and not self.has("请选择1个", "请选择一个", area=ITEM_SELECTION)
                and not self.has("查看详情", area=ITEM_CARD_DETAILS)):
            return None
        return label.text if label else self.priced_recruitment

    @cached_property
    def recruitment_cards(self) -> tuple[Label, ...]:
        return tuple(label for label in self.texts((375, 369, 1680, 408))
                     if re.fullmatch(EMPLOYEE_NAME, label.text))

    @cached_property
    def page(self) -> Page:
        if (self.find("连接中断") and self.find("退出游戏")) or (
                self.find("加载失败", contains=True) and self.find("立即切换")):
            return Page.DISCONNECTED
        if "背包内助燃券持有数量已达上限" in "".join(
                label.text for label in self.texts((385, 323, 1540, 650))):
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
            log.debug(f"货币战争奖励关闭按钮暂未识别：{error}")
            return Page.UNKNOWN
        if self.find("积分奖励", area=WEEKLY_TITLE):
            return Page.WEEKLY

        node_title = self.find("挑战成功", "挑战失败", "挑战结束", area=RESULT_TITLE)
        match_title = self.has(*MATCH_WIN_TITLES, *MATCH_LOSS_TITLES, area=RESULT_TITLE)
        if self.promoted_rank is not None or self.has("返回货币战争", area=(500, 735, 1900, 1055)) or (
                node_title and self.find("对局评价", area=RESULT_TITLE)) or match_title or (
                self.has("触发晋升赛", area=RESULT_TITLE)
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
        if (self.has("角色详情", area=(788, 925, 1132, 1015))
                and self.has("前台", "后台", "前后台", area=(815, 228, 1030, 264))):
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
        if self.stage and self.find("备战阶段", area=BOARD_STAGE):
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
            if self.bench_overflow:
                return Page.BENCH_FULL
            if self.shop_open:
                return Page.SHOP
            if (self.find("商店", area=BOARD_SHOP) and self._board_rows_visible()
                    and (self.board_advance or self.synthesis_buttons)):
                return Page.BOARD
        return Page.UNKNOWN

    def offer_border_cost(self, x: int) -> int | None:
        color = np.median(self.crop((x + 152, 293, x + 169, 316)).reshape(-1, 3), axis=0)
        hits = np.flatnonzero(np.abs(CARD_COST_PALETTE - color).sum(axis=1) < 39)
        return int(hits[0]) + 1 if len(hits) == 1 else None

    @cached_property
    def offers(self) -> tuple[Offer, ...]:
        offers = []
        # OCR 可能把价格和名字合在一个框中，也可能拆成两个框。
        for index in range(5):
            x = 367 + 269 * index
            names = self.texts((x, SHOP_ROW[1], x + 242, SHOP_ROW[3]))
            joined = "".join(label.text for label in sorted(names, key=lambda label: label.point[0]))
            # 报价前的金币图标常被识别成问号，例如「飞霄?3」。
            joined = re.sub(r"[?？](?=[1-9]\d?$)", "", joined)
            # 二星商店卡的底栏仍显示原费阶颜色。只根据可见金币报价成交。
            stars = 2 if self.match("screen/currency_wars/s2_shop_two_star.png",
                                    (x + 61, 61, x + 181, 125), 0.72) else 1
            price_area = (x + 208, 282, x + 245, 333)
            raw_price = (self.read_local(price_area, recognition_only=True) or "").lstrip("?？") if stars == 2 else None
            if stars == 2 and not re.fullmatch(r"[1-9]\d?", raw_price or ""):
                continue
            ceiling = 15 if stars == 2 else 5
            parsed = re.fullmatch(fr"({EMPLOYEE_NAME})([1-5])", joined) if stars == 1 else (
                re.fullmatch(fr"({EMPLOYEE_NAME}){raw_price}", joined) if raw_price else None
            )
            if stars == 2 and (parsed or re.fullmatch(EMPLOYEE_NAME, joined)):
                name = parsed[1] if parsed else joined
                cost = int(raw_price)
            elif parsed:
                name, raw_cost = parsed.groups()
                cost = int(raw_cost)
            elif stars == 1 and re.fullmatch(EMPLOYEE_NAME, joined):
                name = joined
                # 低费卡先读独立的底栏颜色。散落的金币图标会使局部 OCR 把 1 读成 4。
                cost = self.offer_border_cost(x)
                if cost is None:
                    cost = self.number((x + 208, 286, x + 240, 327), 5, local=True)
            elif stars == 1 and (cost := self.offer_border_cost(x)) is not None:
                # 全屏 OCR 偶尔只读到“爻光”的“光”。只从该格子已经确认的彩色底栏重读名字。
                name = self.read_local((x + 3, 289, x + 159, 318))
                if name not in SUPPLY_COST:
                    continue
            else:
                continue
            # 报价前的金币图标还会读成 1、h、Y 等字符粘在名字末尾，例如「昔涟h」「千冶·刃1」，名字对不上就会漏买。
            # 角色名没有以汉字加单个字母或数字结尾的（银狼LV.999 末尾的数字前面也是数字）。
            name = re.sub(r"(?<=[\u3400-\u9fff])[0-9A-Za-z]$", "", name)
            if cost is not None and 1 <= cost <= ceiling:
                # 卡面右上角上下两枚方块，实心表示能上前台、后台，空心表示不能。只取方块内部，
                # 避开空心方块的边框和下方的「试用」角标。
                front_square = self.crop((x + 212, 79, x + 220, 87))
                is_front = bool((front_square.min(axis=2) > 205).sum() >= 48)
                back_square = self.crop((x + 212, 97, x + 220, 105))
                is_back = bool((back_square.min(axis=2) > 205).sum() >= 48)
                offers.append(Offer(name, cost, (x + 106, 194), index, is_front,
                                    is_back if is_front or is_back else None, stars))
        return tuple(offers)

    def reward_orbs(self) -> tuple[Point, ...]:
        gold = self.large_gold_orbs
        lower = self._reward_orbs_in((1275, 202, 1624, 465))
        return gold + tuple(p for p in lower if all((p[0]-x)**2 + (p[1]-y)**2 > 54**2 for x, y in gold))

    def top_gold_orbs(self) -> tuple[Point, ...]:
        return tuple(p for p in self.large_gold_orbs if p[1] < 230)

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

    def _reward_orbs_in(self, area: Area) -> tuple[Point, ...]:
        left, top, right, bottom = area
        margin = 46
        gray = cv2.cvtColor(self.crop((left-margin, top-margin, right+margin, bottom+margin)), cv2.COLOR_RGB2GRAY)
        inner = gray[margin:-margin, margin:-margin]
        circles = cv2.HoughCircles(cv2.medianBlur(inner, 5), cv2.HOUGH_GRADIENT, 1.1, 22,
                                   param1=85, param2=17, minRadius=12, maxRadius=37)
        if circles is None:
            return ()
        # 发光球边缘比周围棋盘亮。只用找圆时，棋盘上的斜线交点也会被当成银球。
        angles = np.linspace(0, 2*np.pi, 24, endpoint=False)
        dx, dy = np.cos(angles), np.sin(angles)
        found = []
        for x, y, radius in circles[0]:
            def ring(distance):
                row = np.rint(margin + y + distance * dy).astype(int)
                col = np.rint(margin + x + distance * dx).astype(int)
                return gray[row, col].astype(np.int16)
            edge = np.maximum.reduce([ring(radius + offset) for offset in (-3, 0, 3)])
            if np.count_nonzero(edge > ring(radius + 7) + 18) < 12:
                continue
            point = left + int(x), top + int(y)
            if self._outside_timed_gift(point):
                found.append(point)
        return tuple(found)

    def blade_empowered(self, slot: Slot) -> bool:
        x, y = slot.point
        rgb = self.crop((x - 83, y - 77, x + 84, y + 78)).astype(np.int16)
        if rgb.shape[:2] != (155, 167):
            return False
        r, g, b = rgb.transpose(2, 0, 1)
        flame = (r > 183) & (g < 156) & (r > g + 68) & (g > b + 12)
        # 红色衣饰和邻格特效可能压到单侧。强化火焰同时包住两侧下缘及卡片底部。
        return (flame[73:145, :30].mean() >= .032 and flame[73:145, -30:].mean() >= .032
                and flame[140:152, 25:143].mean() >= .02)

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

    def card_stars(self, slot: Slot, *, separate_glow=False) -> int | None:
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

        def components(mask):
            _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            return [(cx, cy) for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
                    if 21 <= area <= 140 and 5 <= w <= 20 and 5 <= h <= 18]

        if not separate_glow:
            count = len(components(gold | blue))
            return count if 1 <= count <= 3 else None

        if slot.zone == "front" and self.blade_empowered(slot):
            # 火焰会压暗星标的蓝色轮廓，白色星芯仍在相同的水平线和固定间距上。
            high = img.max(axis=2)
            low = img.min(axis=2)
            cores = sorted((cx, cy) for cx, cy in components((low > 173) & (high - low < 65))
                           if 10 <= cy <= 26)
            if (1 <= len(cores) <= 4 and abs((cores[0][0] + cores[-1][0]) / 2 - radius) <= 5
                    and max(cy for _, cy in cores) - min(cy for _, cy in cores) <= 4
                    and all(13 <= nxt[0] - prev[0] <= 21 for prev, nxt in zip(cores, cores[1:]))):
                return len(cores)

        # 星标一行只有一种颜色。主角镀金边及装备数字可能在附近形成异色亮点。
        groups = []
        for mask in (gold, blue):
            stars = sorted(components(mask))
            if 1 <= len(stars) <= 4 and max(y for _, y in stars) - min(y for _, y in stars) <= 5:
                if all(11 <= b[0] - a[0] <= 24 for a, b in zip(stars, stars[1:])):
                    groups.append(stars)
        if len(groups) == 1:
            stars = groups[0]
            if slot.zone == "front" and len(stars) == 1 and stars == components(blue):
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
            return len(stars)
        for stars in groups:
            if len(stars) >= 2 and abs((stars[0][0] + stars[-1][0]) / 2 - radius) <= 13:
                if all(other is stars or len(other) == 1 for other in groups):
                    return len(stars)
        return None

    def assigned_halo(self, point: Point) -> bool:
        x, y = point
        # 光环闪烁时模板相似度会下降，同时核对该卡位上的青色像素。
        mark = self.match("screen/currency_wars/s2_halo_assigned.png", (x - 36, y - 115, x + 36, y - 59), 0.52)
        if mark is None:
            return False
        cx, cy = mark
        red, green, blue = self.crop((cx - 15, cy - 15, cx + 15, cy + 15)).astype(np.int16).transpose(2, 0, 1)
        return bool(((blue > 175) & (green > 145) & (blue - red > 35)).sum() >= 40)

    def employee_name(self, *, local=False) -> str | None:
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

        names = {label.text for label in self.texts(area) if valid(label.text)}
        if len(names) == 1:
            name = next(iter(names))
        elif local and not names:
            name = self.read_local(area)
            if not valid(name):
                return None
        else:
            return None
        return "千冶·刃" if name == "干冶·刃" else name

    def field_equipment(self, slot):
        count = self.card_equipment(slot)
        if not count:
            return ()
        x, y = slot.point
        center = x + (x - 960) * 0.04
        centers = (round(center + (i - (count - 1) / 2) * 41.5) for i in range(count))
        return tuple(equipment_name(self.crop((cx-18, y+65, cx+18, y+101))) for cx in centers)

    def card_equipment(self, slot: Slot) -> int | None:
        # 卡片下方的装备图标按件数居中排列，每件约 38 像素宽、间隔约 3 像素，四周是金色边框。
        # 透视使整组图标随卡位略向两侧偏移。按卡片正下方那组金框的总宽度换算件数；
        # 「0」等角标遮住底边一角时，左右竖边仍在。
        x, y = slot.point
        left = max(0, x - 110)
        band = self.crop((left, y + 66, x + 110, y + 100)).astype(np.int16)
        red, green, blue = band[..., 0], band[..., 1], band[..., 2]
        gold = (red > 165) & (green > 120) & (blue < 125) & (red - blue > 70)
        groups = []
        for column in np.flatnonzero(gold.sum(axis=0) >= 2):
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
        vertical = (np.abs(np.diff(art, axis=1)).max(axis=2)[15:30] > 24).mean(axis=0)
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
        if label := self.find("点击空白处关闭", area=REWARD_DISMISS, contains=True):
            return label.point
        if self.has("获得物品", "获得奖励", "获得道具", area=(570, 105, 1350, 610)):
            return self.match("zh_CN/base/click_close.png", REWARD_DISMISS, 0.80)
        return None

    def claim_button_visible(self) -> bool:
        text = "".join(label.text for label in sorted(self.texts(WEEKLY_CLAIM), key=lambda item: item.point[0]))
        patch = self.crop(WEEKLY_CLAIM)
        yellow = (patch[:, :, 0] > 204) & (patch[:, :, 1] > 141) & (patch[:, :, 2] < 140)
        return "键领取" in text and float(yellow.mean()) > 0.18

    def claim_available(self) -> bool | None:
        if self.claim_button_visible():
            return True

        # 全部可领取奖励到账后，正式服会隐藏按钮。以积分档位与已领标志为证据。
        score = self.ratio(WEEKLY_SCORE)
        if score is None:
            return None
        tiers = sorted(
            (label.point[0], int(label.text)) for label in self.texts((72, 562, 1834, 624))
            if re.fullmatch(r"\d{1,7}", label.text)
        )
        if (len(tiers) < 2 or tiers[0][0] > 230 or tiers[-1][0] < 1600
                or tiers[-1][1] != score[1]):
            return None
        gaps = np.diff([x for x, _ in tiers])
        if gaps.max() > 1.45 * np.median(gaps) or any(
                left[1] >= right[1] for left, right in zip(tiers, tiers[1:])):
            return None
        if all(self.match("screen/currency_wars/s2_points_claimed.png", (x - 40, 481, x + 40, 553), 0.88)
               for x, threshold in tiers if threshold <= score[0]):
            return False
        return None

    @cached_property
    def precision_wrench(self):
        return self.match("screen/currency_wars/s2_precision_wrench.png", (1540, 111, 1890, 206), 0.82)

    def disassembly_tool(self) -> Point | None:
        return self.precision_wrench or self.match("screen/currency_wars/s2_wrench.png", (1540, 111, 1890, 206), 0.82)

    def wrench_charges(self, tool):
        if tool and tool == self.precision_wrench:
            return float("inf")
        x, y = tool
        return self.number((x + 6, y + 4, x + 41, y + 39), 99, local=True, badge=True)

    @cached_property
    def synthesis_buttons(self):
        """装备栏合成预览独有的绿勾和红叉并排出现，随材料格上下移动。"""
        left, top = 1200, 135
        region = self.crop((left, top, 1887, 832)).astype(np.int16)
        r, g, b = region.transpose(2, 0, 1)
        green = (g > 105) & (g < 210) & (g-r > 38) & (g-b > 15) & (r < 160) & (b > 65)
        _, _, stats, centers = cv2.connectedComponentsWithStats(green.astype(np.uint8))
        for (_, _, w, h, count), center in zip(stats[1:], centers[1:]):
            if not (21 <= w <= 38 and 15 <= h <= 30 and 130 < count < 450):
                continue
            x, y = round(center[0])+left, round(center[1])+top
            cancel = (x-115, y)
            for cx in (x, cancel[0]):
                panel = self.crop((cx-36, y-11, cx+36, y+12))
                if np.mean(np.min(panel, axis=2) > 207) < 0.53:
                    break
            else:
                red, gr, bl = self.crop((cancel[0]-19, y-16, cancel[0]+20, y+17)).astype(np.int16).transpose(2,0,1)
                if np.count_nonzero((red-gr > 52) & (red-bl > 44) & (red > 145)) > 95:
                    return cancel, (x, y)
        return None

    @cached_property
    def synthesis_materials(self):
        if not self.synthesis_buttons:
            return ()
        x, y = self.synthesis_buttons[1]
        materials = []
        for dx in (-195, -90):
            tile = self.crop((x+dx-40, y-119, x+dx+40, y-39))
            name = _scaled_gear_name(tile, ITEMS[:8], (34,42,50,58,66), 0.72, 0.08)
            if not name:
                return ()
            materials.append(name)
        return tuple(materials)

    @cached_property
    def smelting_furnace(self):
        return self.match("share/aglaea/stove.png", (1470, 109, 1892, 710), 0.86)

    @cached_property
    def firefly_consumables(self) -> dict[str, Point]:
        icons = (("员工投影仪", "projector"), ("完美投影仪", "projector2"), ("好运令牌", "token"))
        return {name: point for name, icon in icons
                if (point := self.match(f"share/aglaea/{icon}.png", (1470, 109, 1892, 710), 0.86))}

    def _bag_gear_name(self, x, y):
        cache = self.__dict__.setdefault("_bag_gear_names", {})
        if (x, y) not in cache:
            name = equipment_name(self.crop((x-24, y-24, x+24, y+24)))
            if name is None and not self.advanced_item_tile((x, y)):
                tile = self.crop((x-35, y-35, x+35, y+35))
                name = _scaled_gear_name(tile, ITEMS[:8], (32, 40, 48, 52, 56, 60, 64), 0.86, 0.13)
            if name is None:
                name = self._survival_icon(x, y)
            if name is None and self.advanced_item_tile((x, y)):
                name = self._finished_icon(x, y)
            cache[x, y] = name
        return cache[x, y]

    def _finished_icon(self, x, y):
        tile = self.crop((x-35, y-35, x+35, y+35))
        name = _scaled_gear_name(tile, ITEMS, (28, 32, 36, 40, 48, 56, 64), 0.78, 0.10)
        if name is not None:
            return name
        mark = self.crop((x-24, y-24, x+24, y+24))
        extended = common.equipment_name(mark, a820=True)
        return extended if extended in ("动能激发剑", "永动机", "斩首行动") else None

    def _survival_icon(self, x, y):
        tile = self.crop((x-35, y-35, x+35, y+35))
        if tile.std(axis=(0,1)).max() < 24:
            return None
        survival = load_strategy("s2_firefly_hanya").SURVIVAL_GEAR
        name = _scaled_gear_name(tile, tuple(n for n in survival if n in ITEMS), (32,40,48,56,64), 0.80, 0.12)
        if name is None and common.equipment_name(self.crop((x-24, y-24, x+24, y+24)), a820=True) == "很硬的甲":
            return "很硬的甲"
        return name

    def inventory_equipment(self) -> tuple[tuple[Point, str | None], ...]:
        result = []
        for x, y in self.inventory_items():
            result.append(((x, y), self._bag_gear_name(x, y)))
        return tuple(result)

    def inventory_items(self) -> tuple[Point, ...]:
        # 装备格有贯穿其宽度的水平边缘。左列的场景纹理容易误判，右列覆盖所有行。
        return self._inventory_column(INVENTORY_COLUMNS[0])

    def spare_inventory_items(self) -> tuple[Point, ...]:
        """物品超过六件时向左扩出的列。只用于逐件比对配装记录：误认的底纹前后一致，不影响对照。"""
        items = []
        previous = ()
        for column, x in enumerate(INVENTORY_COLUMNS[1:], 1):
            if column >= 3 and len(previous) != 6:
                break
            previous = self._inventory_column(x)
            items.extend(previous)
        return tuple(items)

    def final_inventory(self):
        items = list(self.inventory_equipment())
        by_column = {x: set() for x in INVENTORY_COLUMNS}
        for (x, y), _ in items:
            by_column[x].add(y)
        for x, y in self.spare_inventory_items():
            column = INVENTORY_COLUMNS.index(x)
            previous_full = len(by_column[INVENTORY_COLUMNS[column - 1]]) == 6
            if column >= 3 and not previous_full:
                continue
            name = self._bag_gear_name(x, y)
            if name or previous_full and self.advanced_item_tile((x, y)):
                items.append(((x, y), name))
                by_column[x].add(y)
        return tuple((pos, name) for pos, name in items
                     if all(max(abs(a - b) for a, b in zip(pos, tool)) > 32 for tool in (*self.firefly_consumables.values(), self.smelting_furnace) if tool is not None))

    def inventory_item_mark(self, point: Point) -> np.ndarray | None:
        x, y = point
        if x not in INVENTORY_COLUMNS or not 240 <= y <= 665:
            return None
        mark = self.crop((x - 19, y - 20, x + 16, y + 14))
        return mark if mark.std(axis=(0, 1)).max() >= 20 else None

    def advanced_item_tile(self, point):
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
            return _scaled_gear_name(tile, ITEMS[8:], (28, 32, 36, 40, 48, 56, 64), 0.86, 0.13) is not None
        return False

    def equipment_option(self, button: Label) -> Equipment:
        x, y = button.point
        column = min((1010, 1147, 1284), key=lambda center: abs(x - 20 - center))
        row = 656 if y < 795 else 845
        icon = self.crop((column - 24, row - 24, column + 24, row + 24))
        name = equipment_name(icon)
        ingredients = ()
        if button.text == "合成":
            ingredients = tuple(equipment_name(self.crop((column + 48, row + dy - 11,
                                                           column + 70, row + dy + 11))) for dy in (-19, 18))
            if name is None and all(ingredients):
                name = RECIPES.get(frozenset(ingredients))
        return Equipment(name, ingredients, (column, row))

    def _worn_firefly_goal(self, center: int) -> str | None:
        atlas = template("screen/currency_wars/s2_firefly_equipment.png")
        tile = self.crop((center - 35, 781, center + 35, 851))
        scores = []
        for name in load_strategy("s2_firefly_hanya").FIREFLY_GOAL_GEAR:
            column = ITEMS.index(name) * 40
            best = 0
            for row in range(0, atlas.shape[0], 40):
                art = atlas[row:row + 40, column:column + 40]
                for size in (32, 48, 54):
                    icon = cv2.resize(art, (size, size))
                    score = cv2.minMaxLoc(cv2.matchTemplate(tile, icon, cv2.TM_CCOEFF_NORMED))[1]
                    best = max(best, score)
            scores.append((best, name))
        scores.sort(reverse=True)
        if scores[0][0] >= 0.72 and scores[0][0] - scores[1][0] >= 0.10:
            return scores[0][1]
        return None

    def equipped_names(self) -> tuple[str | None, ...]:
        names = []
        for x, mark in zip((1646, 1731, 1819), self.equipped_slots()):
            if mark.std(axis=(0, 1)).max() >= 28:
                name = equipment_name(self.crop((x - 24, 793, x + 24, 841)))
                # 详情页大图标的缩放和中心点随装备美术而异，核对流萤核心与过渡成装的实际图案。
                names.append(name if name in load_strategy("s2_firefly_hanya").FIREFLY_GOAL_GEAR else self._worn_firefly_goal(x) or name or self._survival_icon(x, 817) or self._finished_icon(x, 817))
        return tuple(names)

    def investment_card_title(self, column: int) -> Label | None:
        texts = self.investment_card_texts(column)
        title = min(texts, key=lambda label: label.point[1], default=None)
        bottom = 420 if self.choice == "投资环境" else (597 if self.paired_investment else 560)
        if (title and title.text not in ("投资环境", "投资策略", "确认", "请选择投资策略") and title.point[1] < bottom
                and any(label.point[1] >= title.point[1] + 24 for label in texts)):
            return title
        return None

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
        if count:
            return int(count[-1])
        if self.has("剩余次数", area=area, contains=True):
            return self.number((817, 966, 857, 1003), 9, local=True, badge=True)
        return None

    def investment_refresh_count(self, point: Point) -> int | None:
        x, y = point
        value = self.value(r"刷新次数[0-9]+", (x + 18, y - 31, x + 176, y + 31))
        return int(value.removeprefix("刷新次数")) if value else None

    def supply_refresh_button(self):
        # 只点补给面板的刷新控件，忽略候选卡说明。次数耗尽的页面不再发出点击。
        area = (15, 758, 1900, 1052)
        labels = self.texts(area)
        if any(re.search(r"(?:剩余次数|刷新次数|剩余刷新次数|剩余)[:：]?0(?:次|$)", lab.text) for lab in labels):
            return None
        return next((lab for lab in labels if re.fullmatch(
            r"(?:免费刷新|刷新(?:补给)?|(?:剩余次数|刷新次数|剩余刷新次数)[:：]?[1-9]次?)", lab.text)), None)

    def _supply_shoe_icon(self, x):
        cache = self.__dict__.setdefault("_supply_shoes", {})
        if x not in cache:
            tile = self.crop((x-141, 605, x+141, 820))
            found = False
            if tile.std() > 16:
                templates = _scaled_gear_templates(ITEMS[:8], (32, 40, 48, 56, 64))
                for idx, shoe in enumerate(templates[0][1]):
                    _, confidence, _, (sx, sy) = cv2.minMaxLoc(cv2.matchTemplate(tile, shoe, cv2.TM_CCOEFF_NORMED))
                    if confidence < 0.77:
                        continue
                    region = tile[sy:sy+shoe.shape[0], sx:sx+shoe.shape[1]]
                    rivals = [cv2.matchTemplate(region, arts[idx], cv2.TM_CCOEFF_NORMED).item()
                              for _, arts in templates[1:]]
                    if confidence >= max(rivals) + 0.08:
                        found = True
                        break
            cache[x] = found
        return cache[x]

    def supply_cards(self, centers=None) -> tuple[tuple[Label, str, bool], ...]:
        cards = []
        for x in centers or self.supply_layout or SUPPLY_CENTERS:
            labels = self.texts((x - 150, 380, x + 150, 843))
            names = list(dict.fromkeys(l.text for l in labels if l.text in SUPPLY_COST))
            if not names:
                names = [label.text for label in self.texts((x - 129, 545, x + 129, 586))
                         if re.fullmatch(EMPLOYEE_NAME, label.text)]
            equipment = []
            for label in sorted(labels, key=lambda l: (l.point[1], l.point[0])):
                if label.text in ITEMS:
                    equipment.append(label.text)
                elif label.point[1] >= 595:
                    equipment.extend(n for n in ITEMS if n in label.text)
            if not equipment:
                equipment = [l.text for l in self.texts((x-137, 674, x+137, 724))
                             if re.fullmatch(EMPLOYEE_NAME, l.text) and l.text not in names]
            if len(names) != 1:
                if not (equipment and "轮滑鞋" in equipment or self._supply_shoe_icon(x)):
                    continue
                names = ["角色未辨认"]
            if "轮滑鞋" not in equipment and self._supply_shoe_icon(x):
                equipment.append("轮滑鞋")
            role = self.crop((x + 94, 304, x + 117, 326))
            front = bool((role.min(axis=2) > 210).sum() >= 70)
            cards.append((Label(names[0], (x, 566)), "、".join(equipment), front))
        return tuple(cards)

    def halo_effect(self, *, max_difficulty=0, allow_support=False, allowed=(0, 1), preferred=(),
                    break_dps=False, firefly_holder=None, one_cost_stacks=None, two_cost_stars=0, safe_break_field=False,
                    halo_board=None):
        ranked = []
        for index in allowed:
            area = HALO_EFFECTS[index]
            title = self.halo_title_label(index)
            labels = self.texts(area)
            text = "".join(label.text for label in labels)
            if title is None or any(risk in text for risk in HALO_RISKS):
                continue
            if break_dps and title.text in ("共生战衣", "乱披风拳法"):
                continue
            if firefly_holder and title.text == "强化激素" and firefly_holder.name == "波提欧":
                # 需要佩戴者主动拉条。队友施放拉条技能不能触发佩戴者的光环。
                continue
            difficulty = 0
            if "敌人难度" in text and (title.text != "遇强则强" or "敌人难度+" in text):
                increase = re.search(r"敌人难度\+([1-9]\d?)", text)
                limit = max_difficulty
                if break_dps and safe_break_field and title.text == "双数成阵":
                    limit = max(limit, 3)
                if not increase or int(increase[1]) > limit:
                    continue
                difficulty = int(increase[1])
            if break_dps and firefly_holder and firefly_holder.name == "流萤":
                points = load_strategy("s2_firefly_hanya").firefly_halo_score(title.text, firefly_holder, halo_board,
                                            two_cost_stars=two_cost_stars, one_cost_stacks=one_cost_stacks)
                if points:
                    ranked.append((points - 3 * difficulty, index, title))
                continue
            if firefly_holder and firefly_holder.name == "雪衣":
                if title.text in {"双数跃迁", "双数成阵", "一瞬提拔", "四维狂潮", "共生战衣", "枯海行者",
                                  "乱披风拳法", "替罪羊", "风眼骑士", "意志传承"}:
                    continue
                specialist = {"伤痕击破者": 100, "灵魂打击者": 97, "五冕之王": 90, "心灵激励师": 86,
                              "脆弱杀手": 84, "虚弱猎手": 83, "速度专家": 80, "如履添翼": 80}
                if title.text in specialist:
                    ranked.append((specialist[title.text] * 10 - difficulty, index, title))
                    continue
            bonuses = ("前台强度", "前/后台强度", "伤害增幅", "施放战技", "暴击", "恢复能量",
                       "速度增幅", "额外伤害", "真实伤害", "幸运一击率", "幸运一击伤害")
            resources = ("商店内概率刷出2星", "必定出现1个与该角色任一羁绊相同", "获得自身的一个复制")
            score = 2 * sum(bonus in text for bonus in bonuses) + sum(bonus in text for bonus in resources)
            if break_dps:
                score += 8 * any(word in text for word in ("击破效率", "削韧", "击破伤害", "超击破", "弱点击破效率"))
                score += 4 * any(word in text for word in ("速度增幅", "额外行动", "行动提前"))
            if firefly_holder:
                if title.text == "三项冠军":
                    count = sum((firefly_holder.stars == 3, firefly_holder.equipment == 3,
                                 (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) == 3))
                    if not count:
                        continue
                    score = 3 * count * (2 if count == 3 else 1)
                if title.text == "双数成阵":
                    two_cost_holder = (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) == 2
                    score = 5 * two_cost_holder + min(12, 2 * two_cost_stars)
                if title.text == "五冕之王" and (firefly_holder.cost or SUPPLY_COST.get(firefly_holder.name)) != 5:
                    score = 2
                if title.text == "蚁群效应" and one_cost_stacks is not None:
                    if not one_cost_stacks:
                        continue
                    score = min(16, 3 * one_cost_stacks)
                if title.text == "从师":
                    score = max(score, 2)
                if title.text == "虚弱猎手":
                    # 在场即降低敌方伤害，独立于另需脆弱状态的增伤。
                    score += 5
                if (title.text == "双数跃迁" and firefly_holder.name == "流萤"
                        and firefly_holder.stars in (1, 2)):
                    score += 11
            score += bool(re.search(r"获得\d*金币", text))
            if allow_support and not score:
                healing = "获得" in text and "治疗强度" in text and "分摊" not in text
                shielding = "获得" in text and "护盾强度" in text and "分摊" not in text
                extending_battle = "倒计时延后" in text and "行动值" in text and "终结技" in text
                score = int(healing or shielding or extending_battle)
            # 策略首选的光环遇到就选，排在其它增益之前。
            if score or title.text in preferred:
                ranked.append((score * 10 - difficulty + 1000 * (title.text in preferred), index, title))
        return max(ranked, key=lambda option: option[0], default=None)

    def halo_fallbacks(self) -> tuple[Label, ...]:
        cards = []
        for index, (lines, point) in enumerate(zip(self.halo_effect_texts(), HALO_OPTION_POINTS)):
            text = "".join(lines)
            disruptive = any(risk in text for risk in HALO_RISKS)
            rank = re.search(r"敌人难度\+(\d+)", text)
            title = self.halo_title_label(index) or Label(f"第{index + 1}项", point)
            cards.append((disruptive, int(rank[1]) if rank else 0, index, title))
        return tuple(title for *_, title in sorted(cards))

def __getattr__(name):
    return getattr(common, name)
