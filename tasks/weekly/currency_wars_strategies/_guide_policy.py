"""L5 默认攻略和旧阵容的奖励偏好。仅对给定候选排序，不访问游戏画面。"""

import re

from tasks.weekly import currency_wars_driver as cw


NEUTRAL_ENVIRONMENTS = ("连击概念股", "增发货币", "能量概念股", "人身意外险", "蓝钻贵族")
SUPPLY_ITEMS = ("火力风暴潮", "反螺旋舞步", "永动机", "电磁弹射器", "轮滑鞋", "折叠小刀",
                "生命之花", "和平手枪", "幸运星", "光能电池", "以太钻头", "量产型装甲",
                "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪")
A820_SUPPLY_ITEMS = ("梦境交织星徽", "火力风暴潮", "红钻", "反螺旋舞步", "高周波电锯", "电磁弹射器", "轮滑鞋", "生命之花",
                     "折叠小刀", "痛觉阻断芯片", "蓄能帆", *SUPPLY_ITEMS)
EMBLEM_PREFERENCES = ("连击星徽", "治疗星徽", "开拓银轨星徽", "奇兽花园星徽")
DRAGON_BOND_PREFERENCES = ("连击", "治疗", "召唤", "反击")
A820_EMBLEM_PREFERENCES = ("梦境交织星徽", "连击星徽", "奇兽花园星徽", "治疗星徽", "小小巨人星徽")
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


def investment_score(effect, cost_text, *, known_score, lineup, a820, stage, board, priorities):
    cost_text = cost_text.replace("消耗品", "").replace("未损失小队生命值", "")
    if a820:
        cost_text = re.sub(r"敌人难度(?:降低|[-－−])[1-9]\d*", "", cost_text.replace("已损失小队生命值", ""))
    elif lineup is not None and re.search(r"敌人难度降低[1-9]", effect):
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


def emblem_choice(emblems, lineup, a820):
    order = A820_EMBLEM_PREFERENCES if a820 else (
        (*lineup.emblems, *EMBLEM_PREFERENCES) if lineup else EMBLEM_PREFERENCES
    )
    return min(emblems, key=lambda label: (
        order.index(label.text) if label.text in order else len(order), label.point[0]
    ), default=None)


def excluded_investments(a820):
    if a820:
        return (*INVESTMENT_BLACKLIST, "买断制", "好运来", "分解万物", *INVESTMENT_RESTRICTIONS)
    return INVESTMENT_BLACKLIST
