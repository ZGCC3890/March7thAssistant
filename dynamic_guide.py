# -*- coding: utf-8 -*-
"""任务内动态攻略读取：打开游戏内攻略面板第一条，识别阵容，构造 GuideInput。

由公共流程在备战时调用，通过货币战争输入和 OCR 接口读取本局攻略。
"""
import json
import re
import time

from tasks.weekly.currency_wars_driver import GuideInput, Lineup
from tasks.weekly.currency_wars_io import CurrencyWarsTerminalError
from utils.paths import layout

ROOT = layout().install
CH_DIR = ROOT / "assets" / "images" / "share" / "character"
NAMES = json.loads((ROOT / "assets" / "config" / "character_names.json").read_text(encoding="utf-8"))

# 面板导航坐标（截图1920x1080）
GUIDE_ICON = (1585, 35, 1635, 95)       # 对局右上角四个图标最左的书本（实测 x1590-1635,y35-95）
BACK_LIST = (1825, 38, 1875, 85)        # 列表右上返回

# 头像框（详情页截图坐标）
FRONT_BOXES = [(815 + i * 135, 325, 815 + i * 135 + 130, 495) for i in range(4)]
BACK_BOXES = [(500 + i * 118, 570, 500 + i * 118 + 112, 740) for i in range(5)]

# SIFT 阈值
MIN_MATCHES = 10   # 实测 front_0 瓦尔特=13分/top2=7分，旧阈值15+2倍会漏掉主C
RATIO = 1.5


def _click(controls, box, retries=3):
    for _ in range(retries):
        if controls.click_region(box):
            return True
        time.sleep(0.6)
    return False


def _texts(observation):
    return [(text, box) for box, (text, _) in observation.labels]


def _guide_issue(controls, reason, image):
    journal = getattr(controls, "_run_log", None)
    if journal is not None:
        journal.issue("局内攻略", None, reason, image=image)


def _dismiss_overlays(controls, logger):
    """关掉挡在备战页上的一次性弹窗（本局奇遇/节点说明等），否则书本图标点不到。"""
    for _ in range(4):
        observation = controls.read_screen()
        words = [t for t, _ in _texts(observation)]
        if not any("点击空白处继续" in t or "本局奇遇" in t or "节点说明" in t for t in words):
            return True
        # 点画面中央空白处关弹窗（避开按钮/卡片），_click 已处理 4K 缩放
        _click(controls, (700, 560, 760, 620), retries=1)
        import time as _t
        _t.sleep(0.7)
    _guide_issue(controls, "备战页弹窗未关闭", observation.image)
    return False


def _read_detail(controls, logger):
    """从当前对局打开攻略面板→第一条详情，返回 (texts, image)。失败时报告未能识别的步骤。"""
    if not _dismiss_overlays(controls, logger):
        raise CurrencyWarsTerminalError("动态攻略：备战页弹窗未关掉")
    # 先在游戏截图里识别书本图标再点（找不到就不点，避免盲点误操作）。
    # 项目标准做法：click_element 内部 find_element 定位后走统一输入通道，前后台一致。
    if not controls.click_control(str(ROOT / "assets/images/screen/currency_wars/s2_guide_book.png"), "image", 0.9,
                              max_retries=3, crop=(1550 / 1920, 20 / 1080, 390 / 1920, 100 / 1080)):
        raise CurrencyWarsTerminalError("动态攻略：未找到攻略面板入口（书本图标）")
    # 面板加载需要时间（任务内 OCR 上下文更重），轮询直到出现列表或超时
    texts = []
    for _ in range(5):
        time.sleep(0.6)
        observation = controls.read_screen()
        texts = _texts(observation)
        if any("热门攻略" in t or "推荐攻略" in t or "攻略" in t for t, _ in texts):
            break
    if not any("热门攻略" in t or "推荐攻略" in t for t, _ in texts):
        _guide_issue(controls, "攻略列表未识别", observation.image)
        raise CurrencyWarsTerminalError(f"动态攻略：未识别到攻略列表。当前文字={[t for t, _ in texts][:12]}")
    # 对局内面板第二层有「推荐攻略|热门攻略|收藏」，推荐攻略才是按当前阵容动态推荐的列表。
    # 默认通常已选中推荐攻略，但显式点一次以防游戏记住了别的 tab（上层"热门攻略"也含同名，取 y<170 的下层）。
    rec = next((b for t, b in texts if "推荐攻略" in t), None)
    if rec is None:
        _guide_issue(controls, "攻略标签未识别", observation.image)
        raise CurrencyWarsTerminalError("动态攻略：未识别到推荐攻略标签")
    if not _click(controls, (rec[0][0] - 5, rec[0][1] - 5, rec[2][0] + 5, rec[2][1] + 5)):
        raise CurrencyWarsTerminalError("动态攻略：无法点选推荐攻略")
    # 等列表真正切换：轮询到带【】的攻略标题出现（推荐条目都带【】）。
    # 只 sleep 固定时间是竞态——切 tab 慢时会点到旧热门攻略的第一条。
    for _ in range(6):
        time.sleep(0.4)
        observation = controls.read_screen()
        texts = _texts(observation)
        if any(t.startswith("【") and "】" in t for t, _ in texts):
            break
    logger.debug("动态攻略：已点选下层「推荐攻略」tab")
    entries = [(t, box) for t, box in texts if t.startswith("【") and "】" in t]
    if not entries:
        _guide_issue(controls, "攻略标题未识别", observation.image)
        raise CurrencyWarsTerminalError("动态攻略：未识别到第一条攻略标题")
    selected = min(entries, key=lambda item: (item[1][0][1], item[1][0][0]))
    first_box = selected[1]
    opened = _click(controls, (max(first_box[0][0] - 5, 0), max(first_box[0][1] - 5, 0),
                               first_box[2][0] + 5, first_box[2][1] + 5))
    if not opened:
        raise CurrencyWarsTerminalError("动态攻略：无法打开第一条攻略")
    # 轮询等详情页出现（"攻略详情"或"运营思路"），确保截图是完整详情页
    for _ in range(5):
        time.sleep(0.6)
        observation = controls.read_screen()
        detail_texts = _texts(observation)
        if any("攻略详情" in t or "运营思路" in t or "阵容详情" in t for t, _ in detail_texts):
            # 标题来自本次实际点击的条目，详情页可能只显示运营思路。
            return [selected, *detail_texts], observation.image.copy()
    _guide_issue(controls, "攻略详情未识别", observation.image)
    raise CurrencyWarsTerminalError("动态攻略：详情页未加载完成")


def _back_to_battle(controls):
    """从详情/列表返回对局。用「看到备战标志」做成功判据，不靠「面板文字消失」（OCR 单帧会漏字）。"""
    for _ in range(8):
        observation = controls.read_screen()  # 关键：必须重读当前页，不能用调用方的旧截图
        texts = _texts(observation)
        words = [t for t, _ in texts]
        # 注意：详情页也有"前台区域/后台区域"（展示阵容），不能用它判对局！
        # 对局专属标志：备战阶段 / 商店 / 购买经验 / 出战，且绝不能有"攻略详情"。
        in_panel = any("攻略详情" in t or "运营思路" in t or "热门攻略" in t or "我的阵容" in t for t in words)
        in_battle = any("备战阶段" in t or "商店" in t or "购买经验" in t or "出战" in t for t in words)
        if in_battle and not in_panel:
            return True
        # 详情页和列表页的返回箭头都在右上角同一位置（实测），统一用 BACK_LIST。
        _click(controls, BACK_LIST, retries=2)
        time.sleep(0.8)
    _guide_issue(controls, "返回备战未确认", observation.image)
    return False


def _match_avatars(image):
    """详情页 9 张卡面 → SIFT 配对角色名。返回 (front, back, details)。"""
    import cv2
    import numpy as np
    from PIL import Image

    sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.02)
    gallery = {}
    for p in CH_DIR.glob("*.png"):
        g = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        _, d = sift.detectAndCompute(gray, None)
        if d is not None:
            gallery[p.stem] = d
    if not gallery:
        raise CurrencyWarsTerminalError("动态攻略：角色头像库为空，停止本局备战")
    bf = cv2.BFMatcher()
    details = {}

    def has_c_mark(card):
        """头像左上角黄色圆圈 C 标志（与 detect_cores.py 同阈值）：有C的黄色像素>8。"""
        rgb = cv2.cvtColor(card, cv2.COLOR_BGR2RGB)
        corner = rgb[:28, :28]
        return int(((corner[:, :, 0] > 140) & (corner[:, :, 1] > 105) & (corner[:, :, 2] < 95)).sum()) > 8

    c_cards = []

    def one(box, prefix, index):
        card = cv2.cvtColor(np.array(image.crop(box).convert("RGB")), cv2.COLOR_RGB2BGR)
        marked = has_c_mark(card)
        _, d = sift.detectAndCompute(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), None)
        if d is None:
            if marked:
                details[f"{prefix}_{index}"] = [{"cn": "核心未识别", "score": 0, "unresolved": True}]
            return None
        scores = []
        for en, dg in gallery.items():
            ms = bf.knnMatch(d, dg, k=2)
            good = [pair for pair in ms if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
            scores.append((len(good), en))
        scores.sort(reverse=True)
        top = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0
        name = NAMES.get(top[1]) if top[0] >= MIN_MATCHES and top[0] >= RATIO * second else None
        details[f"{prefix}_{index}"] = [
            {"score": s, "en": en, "cn": NAMES.get(en, en)} for s, en in scores[:3]
        ]
        if not name and (marked or top[0] >= MIN_MATCHES):
            # 这张卡有核心角标或已有明显头像匹配，不能把冲突读数当成空位。
            details[f"{prefix}_{index}"][0]["unresolved"] = True
        if marked and name:
            c_cards.append(name)  # C 标志角色的名字（输出C，可能多个）
        return name

    front = [n for i, b in enumerate(FRONT_BOXES) if (n := one(b, "front", i))]
    back = [n for i, b in enumerate(BACK_BOXES) if (n := one(b, "back", i))]
    return front, back, details, c_cards


def _parse_operation(text):
    result = {"level_from": (1, 2), "three_star_level": 9, "settle_with": (), "key_supports": ()}
    if not text:
        return result
    m = re.search(r"(\d+)\s*级\s*搜", text)
    if m:
        result["three_star_level"] = int(m.group(1))
    m = re.search(r"装备先给([\u4e00-\u9fa5]{2,4})", text)
    if m:
        result["key_supports"] = (m.group(1),)
    return result


def _members_complete(front, back, details):
    return (len(front) >= 2 and len(front) + len(back) >= 4
            and not any(v and v[0].get("unresolved") for v in details.values()))


def read_and_build_lineup(controls, logger):
    """L3 仅在原页完成读取并确认返回备战后交付攻略。"""
    texts, image = _read_detail(controls, logger)
    # 头像图片异步加载：文字("攻略详情")先渲染，头像可能还是占位色块。
    # 用识别结果本身当就绪判据，不完整就在当前详情页重截重试，不重新导航。
    front, back, details, c_cards = _match_avatars(image)
    for attempt in range(3):
        if _members_complete(front, back, details) and c_cards:
            break
        _guide_issue(controls, f"头像重读{attempt + 1}，前台{front}，后台{back}", image)
        logger.debug(f"动态攻略：头像未加载完(第{attempt+1}次) front={front} back={back}，等待重截")
        time.sleep(0.8)
        image = controls.read_image().copy()
        front, back, details, c_cards = _match_avatars(image)
    if not _members_complete(front, back, details) or not c_cards:
        _guide_issue(controls, "阵容身份或核心不完整", image)
    guide = _parse_guide(texts, front, back, details, c_cards, image.size)
    if not guide.confirmed:
        raise CurrencyWarsTerminalError("动态攻略：阵容身份或前后台站位不完整，停止本局备战")
    if not _back_to_battle(controls):
        raise CurrencyWarsTerminalError("动态攻略：读完攻略后未确认返回备战页，停止本局备战")
    logger.debug(f"动态攻略详情 {guide!r} 头像匹配={details}")
    return guide


def _parse_guide(texts, front, back, details, c_cards, image_size) -> GuideInput:
    """L2 只解析本次详情，不操作页面。"""
    title = next((t for t, _ in texts if t.startswith("【") and "】" in t), "")
    title_targets = dict(re.findall(r"(\d+)\s*([\u4e00-\u9fa5]{2,6})", title))
    bonds = []
    for i, (t, b) in enumerate(texts):
        m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*", t)
        if not m:
            continue
        name = next((texts[j][0] for j in range(i - 1, max(-1, i - 4), -1)
                     if 1 <= len(texts[j][0]) <= 8 and texts[j][1][1][1] < b[0][1]), "")
        if name:
            target = next((int(n) for n, nm in title_targets.items() if nm == name or name in nm), 0)
            bonds.append({"name": name, "target": target, "thresholds": [int(x) for x in m.groups()]})
    operation = next((t for t, _ in texts if len(t) >= 30 and ("开局" in t or "升" in t or "阵容" in t)), "")

    # 识别不完整时停止，避免把漏读的角色当作阵容外卡卖掉。
    # 详情页共有 4 前台 + 5 后台框，正常攻略至少识别出 2 前台、合计 4 个。
    if not _members_complete(front, back, details):
        tops = {k: (v[0]["cn"], v[0]["score"]) for k, v in details.items() if v}
        raise CurrencyWarsTerminalError(f"动态攻略：头像配对不完整 front={front} back={back} top1={tops} 图尺寸={image_size}")
    op = _parse_operation(operation)
    late_c = front[0]
    cores = tuple(n for n in dict.fromkeys(c_cards) if n in front + back)
    if not cores or set(cores) != set(c_cards):
        raise CurrencyWarsTerminalError("动态攻略：未从角色头像完整确认核心标记")
    key_supports = tuple(dict.fromkeys([*op["key_supports"], late_c]))
    stars = tuple((n, 3) for n in dict.fromkeys([*cores, late_c]) if n)

    lineup = Lineup(
        cores=cores, front=tuple(front), back=tuple(back), stars=stars,
        compatible_front=frozenset(front),
        # _zone_allowed 只看 card 的 front/back 标记和 guide_front，不看 lineup.front。
        # 攻略把只标后台的角色排前台时（如刻律德菈），若不填 guide_front 就永远上不了前台。
        guide_front=frozenset(front),
        combo=frozenset(front + back), combo_goal=0,
        key_supports=key_supports, level_from=op["level_from"],
        three_star_level=op["three_star_level"], settle_with=(), halos=(), emblems=(),
    )
    return GuideInput(lineup, title, operation, tuple(
        (b["name"], b["target"], tuple(b["thresholds"])) for b in bonds
    ), source="局内推荐攻略第一条", complete=True)
