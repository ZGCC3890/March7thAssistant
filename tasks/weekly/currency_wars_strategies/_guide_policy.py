"""L5 默认攻略和旧阵容的奖励偏好。仅对给定候选排序，不访问游戏画面。"""

import re

from tasks.weekly import currency_wars_driver as cw


NEUTRAL_ENVIRONMENTS = ("连击概念股", "增发货币", "能量概念股", "人身意外险", "蓝钻贵族")
SUPPLY_ITEMS = ("火力风暴潮", "反螺旋舞步", "永动机", "电磁弹射器", "轮滑鞋", "折叠小刀",
                "生命之花", "和平手枪", "幸运星", "光能电池", "以太钻头", "量产型装甲",
                "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪")
EMBLEM_PREFERENCES = ("连击星徽", "治疗星徽", "开拓银轨星徽", "奇兽花园星徽")
DRAGON_BOND_PREFERENCES = ("连击", "治疗", "召唤", "反击")
SAFE_BENEFITS = ("免费刷新", "额外金币", "获得金币", "简易装备", "获得装备", "提升伤害",
                 "伤害提高", "伤害增幅", "额外造成", "回复生命值", "经验", "治疗",
                 "前台强度", "后台强度", "速度增幅提高", "战利品晶矿")
EVENT_RISKS = cw.EVENT_RISKS
# 已核对的正常强化和被动收益，说明中的风险词不代表选择时会扣除资源或替换阵容。
INVESTMENT_WHITELIST = frozenset((
    "星变", "胜利，还是胜利", "超光速提拔", "读博深造", "完美进化", "脱颖而出",
    "武装突入", "幸运闪避EX", "离火燎原", "藏一手", "保险", "星际和平保险",
    "淘金客", "按劳分配", "超充站", "回收计划", "回收计划+", "升级锅炉", "晋升名额",
    "简单模式", "难度修改器", "退化", "远见", "锻冶专家：刃",
))
INVESTMENT_BLACKLIST = (
    # 强制出售或重新随机已有角色，破坏正在使用的阵容。
    "全员晋升", "人力重组", "大裁员", "降本增效", "现金为王", "都是这家伙的错！",
    "公司人才流动", "乱成一锅粥", "乱成一锅粥+",
    # 禁用或自动操作商店、改变等级上限及购买经验的支付方式。
    "躺平", "市场混乱", "双手狸开键盘！", "控制规模", "奋斗协议",
    # 强制扣除、交换已有资源，或使积累的免费刷新到期消失。
    "超发货币", "先亏后盈", "大扩招", "不等价交换", "高效决策",
)
INVESTMENT_RESTRICTIONS = ("节省工位", "只有3个备战", "奋斗协议", "钻石商人", "长线空头", "无法合成")


def _investment_value(effect, stage, board):
    """衡量能在后续战斗生效的收益，并给高难启动和保命留出优先级。"""
    plane = int(stage[0]) if stage and stage[0].isdecimal() else 0
    hp = board.hp if board is not None else None
    under_pressure = hp is not None and hp <= 65
    score = 0
    if re.search(r"敌人难度降低[1-9]", effect):
        score += 13 + 4 * under_pressure
    if re.search(r"我方(?:小队|全体|角色|队友)[^。]{0,25}(?:恢复|回复|获得)[^。]{0,22}能量", effect):
        score += 8
    if "前台1号位" in effect and any(word in effect for word in ("伤害", "生命", "强度")):
        score += 5
    if re.search(r"回复\d+点?小队生命值", effect):
        if "最终首领战结束时" not in effect:
            score += 12 if under_pressure else 6
    if re.search(r"战斗开始\d+行动值后", effect):
        score -= 3 if plane < 3 else 7
    return score


def investment_score(effect, cost_text, *, known_score, lineup, stage, board, priorities):
    cost_text = cost_text.replace("消耗品", "").replace("未损失小队生命值", "")
    if lineup is not None and re.search(r"敌人难度降低[1-9]", effect):
        cost_text = cost_text.replace("敌人难度降低", "")
    if any(risk in cost_text for risk in EVENT_RISKS):
        return None
    restricted = any(text in effect for text in INVESTMENT_RESTRICTIONS)
    if lineup and restricted:
        return None
    score = known_score + sum(word in effect for word in SAFE_BENEFITS)
    if lineup:
        score += _investment_value(effect, stage, board)
        score += 9 * any(word in effect for word in ("超光速提拔", "脱颖而出", "1费角色升星", "1费角色获得"))
        score += 5 * any(word in effect for word in ("连击星徽", "免费刷新", "初始能量", "小小巨人星徽"))
        score += 4 * any(word in effect for word in ("武装箱", "进阶装备", "立刻获得", "立即获得"))
    score += 2 * any(word in effect for word in ("伤害增幅", "恢复能量", "速度增幅提高"))
    score += 3 * bool(re.search(
        r"我方(?:小队|全体|角色|队友)(?:均|额外|立即|将)?(?:恢复|回复|获得)[^，。！？；]{0,20}能量", effect
    ))
    score += bool(re.search(r"获得(?:\d+|[一二两三四五六七八九十]+)(个|件|金币)", effect))
    score += 3 * any(name in effect for name in priorities)
    return score, restricted


def supply_choice(cards, *, default, board, priorities):
    eligible = [card for card in cards if card[0].text not in cw.SPECIAL
                and (default or card[1] or card[0].text in priorities)]
    if default and (board is None or not board.front_count):
        eligible = [card for card in eligible if card[2]] or eligible
    best = min(eligible, key=lambda card: (
        priorities.index(card[0].text) if card[0].text in priorities else len(priorities),
        SUPPLY_ITEMS.index(card[1]) if card[1] in SUPPLY_ITEMS else len(SUPPLY_ITEMS),
        not card[2], card[0].point[0],
    ), default=None)
    return best[0] if best else None


def environments_for(default, lineup):
    environments = NEUTRAL_ENVIRONMENTS
    if default:
        environments = ("增发货币", "人身意外险", "蓝钻贵族", "连击概念股", "能量概念股")
    if lineup:
        environments = ("连击概念股", "人才下沉", "青梅牛马", "银·金·彩", "头彩",
                        "长线利好", "增发货币", "人身意外险")
    return environments


def emblem_choice(emblems, lineup):
    order = (
        (*lineup.emblems, *EMBLEM_PREFERENCES) if lineup else EMBLEM_PREFERENCES
    )
    return min(emblems, key=lambda label: (
        order.index(label.text) if label.text in order else len(order), label.point[0]
    ), default=None)


def _investment(state, lineup):
    environments = environments_for(lineup is None, lineup) if state.title == "投资环境" else ()
    scores, catalog, preferred = [], [], []

    def normalized(value):
        return re.sub(r"\s+", "", value).replace("!", "！").replace(":", "：").replace(",", "，")

    by_index = {c.index: cw.DialogCard(c.index, normalized(c.title), normalized(c.effect_text),
                                       uncollected=c.uncollected) for c in state.cards}
    groups = state.groups or tuple((c.index,) for c in state.cards)
    allowed = []
    for group in groups:
        cards = [by_index[i] for i in group if i in by_index]
        if len(cards) != len(group) or any(any(word in (c.title + c.effect_text) for word in
                                                  INVESTMENT_BLACKLIST) for c in cards):
            continue
        allowed.append(group)
        for card in cards:
            if card.title in environments:
                preferred.append((environments.index(card.title), group))
        effects = "。".join(c.effect_text for c in cards)
        costs = [c.effect_text for c in cards if environments or c.title not in INVESTMENT_WHITELIST]
        result = investment_score(effects, "。".join(costs), known_score=0, lineup=lineup,
                                  stage=state.stage or "1-1", board=state.board,
                                  priorities=lineup.preferences if lineup else ())
        if result is None:
            continue
        score, restricted = result
        if score or not costs:
            scores.append((score, group))
        if restricted or lineup and not state.catalog_first or re.search(
                r"从商店中移除|交换[^。；]{0,24}(?:生命值|金币)|移除[^。；]{0,24}角色", effects):
            continue
        for card in cards:
            if card.uncollected and (card.title or not lineup and not any(w in effects for w in EVENT_RISKS)):
                rank = len(environments) - environments.index(card.title) if card.title in environments else 0
                catalog.append((rank, score, group))

    def select(group):
        # 只在候选缺读且尚未确认提交时，允许原牌面上未禁选的固定栏。
        columns = ()
        if not all(c.title for c in state.cards):
            columns = group if lineup is None else tuple(i for g in allowed for i in g)
        return cw.SelectDialogIndicesAction(group, fixed_columns=columns)

    if catalog:
        return select(max(catalog, key=lambda v: v[:2])[2])
    if preferred:
        return select(min(preferred)[1])
    if scores:
        return select(max(scores, key=lambda v: v[0])[1])
    if lineup and not environments and state.refresh_available and all(c.title for c in state.cards):
        counts = dict(state.investment_refresh_counts)
        for group in state.refreshable_groups:
            if counts.get(group) == 1:
                return cw.RefreshDialogAction((group,))
    group = next((g for i in (1, 0, 2) for g in allowed if i in g), None)
    return select(group) if group else cw.SkipDialogAction()


def decide_dialog(state: cw.DialogSnapshot, lineup: cw.Lineup | None) -> cw.DialogAction:
    title, page = state.title, state.page
    cards = tuple(c for c in state.cards if c.index not in state.attempted_indices)
    priorities = lineup.preferences if lineup else ()

    def rank(name, order=priorities):
        return order.index(name) if name in order else len(order)

    if page == cw.Page.TREASURY and state.claim_point:
        return cw.ClickDialogPointAction(state.claim_point, "领取宝库")
    if title in ("投资环境", "投资策略", "请选择投资策略"):
        return _investment(state, lineup)
    if title == "补给阶段":
        eligible = tuple(c for c in cards if c.title not in cw.SPECIAL
                         and (not lineup or c.supply_item or c.title in priorities))
        if not lineup and (state.board is None or not state.board.front_count):
            eligible = tuple(c for c in eligible if c.supply_front) or eligible
        chosen = min(eligible, key=lambda c: (rank(c.title), rank(c.supply_item, SUPPLY_ITEMS),
                                               not c.supply_front, c.index), default=None)
        if not chosen:
            chosen = sorted(cards, key=lambda c: c.index)[(len(cards) - 1) // 2] if cards else None
    elif title in ("员工招募书", "员工聘用书", "专家邀请函") or re.fullmatch(r"[1-5]费聘用书", title):
        chosen = min(cards, key=lambda c: (c.title in cw.SPECIAL, rank(c.title), c.title not in cw.SUSTAIN,
                                           c.index), default=None)
    elif title == "遭遇节点":
        levels = "一二三四五六七八九"

        def level(card):
            match = re.fullmatch(r"遭遇其([一二三四五六七八九1-9])", card.title)
            if match:
                return levels.index(match[1]) + 1 if match[1] in levels else int(match[1])
            return 10 if card.title in ("普通遭遇", "普通挑战", "稳妥迎战") else 11

        chosen = min(cards, key=lambda c: (level(c), c.index), default=None)
    elif title == "星徽秘典":
        order = (*lineup.emblems, *EMBLEM_PREFERENCES) if lineup else EMBLEM_PREFERENCES
        chosen = min((c for c in cards if c.title.endswith("星徽")),
                     key=lambda c: (rank(c.title, order), c.index), default=None)
    elif title in cw.ITEM_CHOICES:
        chosen = min(cards, key=lambda c: (rank(c.title, (*priorities, *SUPPLY_ITEMS)), c.index),
                     default=None)
        if not chosen and state.detail_points:
            return cw.ClickDialogPointAction(min(state.detail_points), "奖励详情上方")
        if not chosen and state.fallback_point:
            return cw.ClickDialogPointAction(state.fallback_point, "单选装备中栏")
    else:
        return lineup_event(state, lineup)
    return cw.SelectDialogIndicesAction((chosen.index,)) if chosen else cw.SkipDialogAction()


def halo_effect_score(card, *, preferred_titles=(), support=False, limit=0):
    text = card.effect_text
    if not card.title or not text or any(risk in text for risk in cw.HALO_RISKS):
        return None
    if card.difficulty is None and "敌人难度" in text or (card.difficulty or 0) > limit:
        return None
    bonuses = ("前台强度", "前/后台强度", "伤害增幅", "施放战技", "暴击", "恢复能量",
               "速度增幅", "额外伤害", "真实伤害", "幸运一击率", "幸运一击伤害")
    resources = ("商店内概率刷出2星", "必定出现1个与该角色任一羁绊相同", "获得自身的一个复制")
    score = 2 * sum(word in text for word in bonuses) + sum(word in text for word in resources)
    score += bool(re.search(r"获得\d*金币", text))
    preferred = card.title in preferred_titles
    if preferred:
        score += 14 - preferred_titles.index(card.title)
    if support and not score:
        healing = "获得" in text and "分摊" not in text and ("治疗强度" in text or "护盾强度" in text)
        extending = all(word in text for word in ("倒计时延后", "行动值", "终结技"))
        score = int(healing or extending)
    if score:
        return score * 10 - (card.difficulty or 0) + 1000 * preferred


def lineup_event(state, lineup):
    """共舞、游侠、改装等使用阵容声明的共同偏好。"""
    title, page = state.title, state.page
    cards = tuple(c for c in state.cards if c.index not in state.attempted_indices)
    priorities = lineup.preferences if lineup else ()

    def rank(name, order=priorities):
        return order.index(name) if name in order else len(order)

    if page in (cw.Page.RANGER, cw.Page.DANCE) or title in ("请选择主角", "选择主角"):
        order = lineup.front if lineup and page == cw.Page.CHOICE else priorities
        if lineup and page == cw.Page.DANCE:
            order = (*lineup.dancers, *priorities)
        chosen = min((c for c in cards if not c.selected), key=lambda c: (rank(c.title, order), c.index),
                     default=None)
    elif page == cw.Page.SVAROG_MODIFICATION:
        chosen = next((c for c in cards if c.price == 0), None)
    elif page == cw.Page.DRAGON_BOND:
        bond = lineup and lineup.dragon_bond
        order = (bond,) if bond else DRAGON_BOND_PREFERENCES
        chosen = min((c for c in cards if c.title in order), key=lambda c: rank(c.title, order), default=None)
    elif page in (cw.Page.GARDEN, cw.Page.HACK):
        benefits = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升", "幸运一击伤害提升",
                    *SAFE_BENEFITS, "获得更多", "获得额外")

        def value(card):
            text = card.effect_text
            risk = any(word in text for word in cw.EVENT_RISKS) or bool(re.search(
                r"(?:敌人|敌方(?:小队|全体|目标)?)(?:获得|提高|提升|增加)", text))
            bonus = next((i for i, word in enumerate(benefits) if word in text), None)
            if bonus is None:
                bonus = len(benefits) + int(not re.search(r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", text))
            return risk, bonus, card.index

        chosen = min(cards, key=value, default=None)
    elif title in ("奇遇伙伴", "选择奇遇", "奇遇效果", "伙伴事件"):
        scores = []
        for card in cards:
            text = card.effect_text.replace("。", "")
            result = investment_score(text, text, known_score=0, lineup=lineup,
                                            stage=state.stage or "1-1", board=state.board, priorities=priorities)
            if result and result[0]:
                scores.append((result[0], card))
        chosen = max(scores, key=lambda v: v[0])[1] if scores else None
    else:
        chosen = next(iter(cards), None)
    return cw.SelectDialogIndicesAction((chosen.index,)) if chosen else cw.SkipDialogAction()
