"""L5 共用查表决策。阵容、分数、佩戴角色和本局记录由调用策略提供。"""

import random
import re
from collections.abc import Callable, Set
from typing import TypeVar

from tasks.weekly.currency_wars_driver import (
    NON_CHARACTERS, SPECIAL, DecisionTrace, DialogAction, DialogCard, DialogSnapshot,
    HaloOptionAction, HaloOptionCard, HaloSnapshot, RefreshEncounterAction, RefreshDialogAction, RefreshHaloAction,
    ClickDialogPointAction, SelectDialogIndicesAction, SelectHaloOptionAction, SkipDialogAction, SkipHaloAction, Slot, Unit,
)
from tasks.weekly.currency_wars_s2_card_catalog import resolve_environment, resolve_halo, resolve_investment
from tasks.weekly.currency_wars_strategies._facts import employee_name as _name, halo_capacity_available


ZONE_NAMES = {"front": "前台", "back": "后台", "bench": "备战席"}
ActionT = TypeVar("ActionT")


class ChoiceTrace:
    def __init__(self, stage: str, section: str, strategy: str) -> None:
        self.prefix = f"{stage or '未知节点'} [{strategy}·{section}]"
        self.info: list[str] = []
        self.debug: list[str] = []
        self.stage = stage
        self.once: list[tuple[int, str, str]] = []
        self.milestones: list[str] = []

    def status(self, key: str, message: str) -> None:
        self.once.append((len(self.info), key, message))
        self.info.append(message)

    def choose(self, action: ActionT, choice: str, reason: str) -> ActionT:
        self.info.append(f"选择 {choice}，理由：{reason}")
        return action

    def pick(self, chosen: tuple[DialogCard, ...], reason: str) -> SelectDialogIndicesAction:
        return self.choose(SelectDialogIndicesAction(tuple(c.index for c in chosen)),
                           items_text(map(dialog_card_text, chosen)) if chosen else "暂不点选", reason)

    def freeze(self) -> DecisionTrace:
        return DecisionTrace(
            tuple(f"{self.prefix} {line}" for line in self.info),
            tuple(f"{self.prefix} {line}" for line in self.debug),
            self.stage, tuple(self.once), tuple(self.milestones),
        )


def items_text(values) -> str:
    return "、".join(map(str, values)) or "无"


def known_text(value) -> str:
    return str(value) if value is not None else "未识别"


def seat_text(slot: Slot) -> str:
    return f"{ZONE_NAMES[slot.zone]}{slot.index + 1}"


def slot_text(slot: Slot) -> str:
    name = slot.unit.name if slot.unit else "未识别角色" if slot.occupied else "空位"
    return f"{seat_text(slot)} {name}"


HALO_RISKS = (
    "熄火", "只能造成1", "变为", "无法", "献祭", "离场", "乱披风拳法", "优先施放普攻", "优先施放普通攻击",
    "自伤", "退回备战席", "同名角色不可上阵", "消耗自身生命", "损失生命", "失去生命",
    "扣除生命", "受到伤害提高", "受到伤害增加", "强度降低", "伤害分摊", "替罪羊", "薪火相传", "救世主", "闭关", "炼金术",
    "枯海行者", "风眼骑士", "共生战衣", "意志传承",
)
HALO_RISK_PATTERN = (
    r"(?:强制|只能|优先)(?:施放|使用)?(?:普通攻击|普攻)|"
    r"自身[^。；]{0,12}(?:扣除|消耗|流失)[^。；]{0,8}生命|"
    r"(?<!受到)(?<!承受)(?:伤害|暴击率|速度)(?:降低|下降|减少)"
)
HALO_DAMAGE = ("前台强度", "前/后台强度", "前后台强度", "伤害增幅", "施放战技", "暴击", "恢复能量",
               "速度增幅", "额外伤害", "真实伤害", "幸运一击", "商店刷2星", "商店内概率刷出2星",
               "自身复制", "自身的一个复制", "任一羁绊相同", "金币")
HALO_SUPPORT = ("治疗", "护盾", "回复生命", "延后倒计时", "倒计时延后", "减伤")
HALO_OUTPUT_HAZARDS = ("薪火相传", "共生战衣", "熄火", "卸下所有装备")


def risk_matches(text: str, words: tuple[str, ...], pattern: str) -> list[str]:
    matches = [f"风险词「{word}」" for word in words if word in text]
    if match := re.search(pattern, text):
        matches.append(f"风险正则「{match[0]}」")
    return matches


def halo_candidate(slot: Slot) -> bool:
    return (slot.zone in ("front", "back") and slot.occupied and not slot.blocked
            and (slot.unit is None or not slot.unit.has_halo and _name(slot.unit.name) not in SPECIAL))


def dialog_card_text(card: DialogCard) -> str:
    return f"{card.index}:{card.title or '未识别'}{'（未收录）' if card.uncollected else ''}"


def decide_encounter(state: DialogSnapshot, trace: ChoiceTrace) -> DialogAction:
    cards = tuple(sorted(state.cards, key=lambda c: c.index))
    trace.info.append(f"遭遇刷新余次 {known_text(state.refresh_remaining)}")
    trace.debug.extend(f"{dialog_card_text(c)}，排序键={(c.title != '遭遇其一', c.index)}" for c in cards)
    first = next((c for c in cards if c.title == "遭遇其一"), None)
    if first:
        return trace.pick((first,), "优先遭遇其一")
    if not cards:
        return trace.choose(SkipDialogAction(), "离开" if state.can_skip else "停止点选", "未读到遭遇标题")
    if (tuple(c.index for c in cards) == (0, 1) and state.refresh_available
            and state.refresh_remaining is not None and state.refresh_remaining > 0):
        return trace.choose(RefreshEncounterAction(state.stage, state.cards, state.refresh_remaining),
                            "刷新遭遇", "两侧都没有遭遇其一，已确认有刷新次数")
    return trace.pick(cards[:1], "没有可用刷新，取左侧" if len(cards) == 2 else "仅有一侧标题可辨认")


def pick_supply(cards, trace: ChoiceTrace, rank, reason: str, *, reverse=False) -> SelectDialogIndicesAction:
    """每批只手选一张。角色、装备任一可读就按当前策略评分。"""
    if any(c.selected for c in cards):
        return trace.pick((), "已有选中卡，不再点卡")
    if not cards:
        return trace.pick((), "没有可核对的卡位")
    ranked = []
    for card in cards:
        if not card.supply_item and card.title in ("", "角色未辨认"):
            trace.debug.append(f"{dialog_card_text(card)}，角色和装备都未读到")
            continue
        key = rank(card)
        trace.debug.append(f"{dialog_card_text(card)}，装备={card.supply_item}，补给排序键={key}")
        ranked.append((key, card))
    if not ranked:
        return trace.pick((min(cards, key=lambda c: c.index),), "整排补给均未识别，按最左项兜底")
    best = (max if reverse else min)(ranked, key=lambda pair: pair[0])[1]
    return trace.pick((best,), reason)


def decide_tea(state: DialogSnapshot, trace: ChoiceTrace) -> DialogAction:
    item = next((c for c in state.cards if c.selected), None) or next(iter(state.cards), None)
    for card in state.cards:
        trace.debug.append(f"{dialog_card_text(card)}，菜单顺序={card.index}，已选={card.selected}")
    if item and item.point:
        return trace.choose(ClickDialogPointAction(item.point, item.title, allow_menu_change=False),
                            item.title, "优先已选项，否则按茶歇菜单顺序")
    return trace.choose(SkipDialogAction(), "停止点选", "未识别到茶歇菜单")


def decide_investment(state: DialogSnapshot, trace: ChoiceTrace, *,
                      environments: dict[str, int], investments: dict[str, int]) -> DialogAction:
    cards = {card.index: card for card in state.cards}
    groups = state.groups or tuple((index,) for index in sorted(cards))
    trace.info.append("投资分组 " + items_text(
        f"组{group[0]}［{items_text(dialog_card_text(cards[i]) if i in cards else f'{i}:未识别' for i in group)}］"
        for group in groups
    ) + f"；收录优先={'是' if state.catalog_first else '否'}，可刷新={'是' if state.refresh_available else '否'}，"
        f"可跳过={'是' if state.can_skip else '否'}")
    is_environment = state.title == "投资环境"
    resolve = resolve_environment if is_environment else resolve_investment
    score_table = environments if is_environment else investments
    readable = {i: card for i, card in cards.items() if card.title.strip()}
    scores = {i: score_table[entry.name] for i, card in readable.items()
              if (entry := resolve(card.title)) is not None and entry.name in score_table}
    unmatched = readable.keys() - scores.keys()
    if is_environment:
        scores.update(dict.fromkeys(unmatched, -0.5))

    def score_text(index: int) -> str:
        if index not in readable:
            return f"{index}:未完整识别"
        if index in unmatched:
            value = "图鉴未匹配，按 -0.5 分" if is_environment else "图鉴未匹配"
        else:
            value = f"{scores[index]} 分"
        return f"{dialog_card_text(cards[index])}={value}"

    indices = cards.keys() | {index for group in groups for index in group}
    trace.info.append("单卡评分 " + items_text(map(score_text, sorted(indices))))
    ranked = []
    unsafe = set()
    for group in groups:
        if not all(index in scores for index in group):
            unsafe.add(group)
            trace.debug.append(f"投资组 {group}，组内卡名未全部确认")
            if len(group) > 1:
                trace.info.append(f"投资组 {group}，组评分=未完整识别")
            continue
        values = tuple(scores[index] for index in group)
        score = min(values) if min(values) < 0 else sum(values)
        if len(group) > 1:
            trace.info.append(f"投资组 {group}，组评分={score} 分")
        trace.debug.append(f"投资组 {group} {items_text(cards[i].title for i in group)}，单卡评分={values}，组评分={score}")
        if score == -1:
            unsafe.add(group)
            continue
        ranked.append((score, -min(group), group))

    best = max(ranked, default=None)
    if state.refresh_available:
        if is_environment and (best is None or best[0] <= 1):
            reason = "没有安全环境" if best is None else f"当前最高分为 {best[0]} 分"
            return trace.choose(RefreshDialogAction(), "免费重选投资环境", reason)
        if not is_environment:
            available = (g for g in (state.refreshable_groups or groups) if best is None or g != best[2])
            refresh = tuple(sorted(available, key=lambda g: g not in unsafe))
            if refresh:
                reason = "没有安全投资组" if best is None else f"保留当前最高分组 {best[2]}（{best[0]} 分）"
                return trace.choose(RefreshDialogAction(refresh), f"刷新投资组 {items_text(refresh)}", reason)
    if best is None:
        if not groups:
            return trace.choose(SkipDialogAction(), "停止投资点选", "未确认投资卡位")
        left = min(groups, key=min)
        return trace.choose(SelectDialogIndicesAction(left), f"选择最左组 {left}", "无安全候选且无法刷新，按最左项兜底")
    score, _, group = best
    return trace.choose(SelectDialogIndicesAction(group),
                        f"投资组 {items_text(dialog_card_text(cards[i]) for i in group)}",
                        f"查表最高分 {score} 分，同分取最左组")


def decide_halo(state: HaloSnapshot, trace: ChoiceTrace, *, core_name: str, previous_halo: str | None,
                scores: dict[str, int], roles_by_card: dict[str, tuple[str, ...]],
                outputs_by_name: Set[str], restricted_stages: frozenset[str],
                score_for: Callable[[str, Unit], int | None] | None = None) -> HaloOptionAction:
    required = True if state.stage.startswith("1-") else False if state.stage.startswith("2-") else None
    provided = state.candidates or ((state.target,) if state.target else ())
    candidates = tuple(s for s in provided if s.point not in state.excluded and halo_candidate(s))
    outputs = {s for s in candidates if s.unit and (s.unit.is_output or _name(s.unit.name) in outputs_by_name)}
    roles = "任选" if required is None else "主 C" if required else "辅助"

    def rating(name: str, holder: Slot | None) -> int:
        if score_for and holder and holder.unit and scores[name] > 0:
            return score_for(name, holder.unit) or 0
        return scores[name]

    def title(card: HaloOptionCard) -> str:
        return f"{card.index + 1}:{card.title or '未识别'}"

    def select(card, target, reason):
        return trace.choose(SelectHaloOptionAction(card.index, target), f"{title(card)} → {slot_text(target)}", reason)

    trace.info.append("光环卡 " + items_text(
        f"{title(c)}（{'占额外人口' if c.uses_extra_capacity else '不占额外人口'}）" for c in state.options
    ) + f"；刷新报价 {known_text(state.refresh_price)}，余次 {known_text(state.refresh_remaining)}，"
        f"光环金币 {known_text(state.gold)}，可跳过={'是' if state.can_skip else '否'}，本位面要求 {roles}")
    trace.debug.append(f"授予对象候选 {items_text(slot_text(s) for s in candidates)}")

    ranked = []
    refreshable = []
    forced_cards = []
    other_cards = []
    for card in state.options:
        entry = resolve_halo(card.title)
        if entry is None:
            trace.debug.append(f"{title(card)}，未匹配图鉴，禁止授予")
            if card.title.strip():
                refreshable.append(((), card))
            continue
        name = entry.name
        score = scores[name]
        if score < 0:
            trace.debug.append(f"{title(card)}，排除理由=策略禁用（{score} 分）")
            refreshable.append(((False,), card))
            continue

        allowed_names = roles_by_card.get(name, ())
        # 同一词条可兼顾两个位面。角色名单的先后顺序就是该位面的佩戴优先级。
        eligible_names = tuple(n for n in allowed_names if required is None or (n == core_name) == required)
        plane_ok = not allowed_names or bool(eligible_names)
        effect = re.sub(r"\s|[*＊]", "", entry.effect)
        text = f"{name}。{effect}"
        has_space = halo_capacity_available(card, state.board, effect)
        can_pay = "炼金术" not in name or state.gold is not None and state.gold >= 20
        output_hazard = any(term in text for term in HALO_OUTPUT_HAZARDS)
        eligible = (s for s in candidates if s.unit and _name(s.unit.name) in (eligible_names or allowed_names)
                    and not (output_hazard and s in outputs))
        preferred = sorted(eligible, key=lambda s: (
            allowed_names.index(_name(s.unit.name)), -(s.unit.stars or 0), s.zone != "front", s.index,
        ))
        target = None
        for holder in preferred:
            score = rating(name, holder)
            if score > 0:
                target = holder
                break
            trace.debug.append(f"{title(card)}，{slot_text(holder)} 当前为 {score} 分，继续核对下一位")
        exclusions = [reason for excluded, reason in (
            (score <= 0, "图鉴未匹配或评分不为正"),
            (not plane_ok, f"位面要求{roles}光环"),
            (target is None, "推荐角色没有可用卡位"),
            (not has_space, "额外人口不足"),
            (not can_pay, "炼金术至少需要 20 金币"),
        ) if excluded]
        trace.debug.append(f"{title(card)} 图鉴效果={effect}，基础分={scores[name]}，策略评分={score}，"
                           f"对象={slot_text(target) if target else '无'}，排除理由={items_text(exclusions)}")
        if not exclusions:
            ranked.append((score, card, target))
        viable = has_space and can_pay
        refreshable.append(((True, plane_ok, viable, target is not None, score), card))
        if viable:
            forced_cards.append((card, entry, text, output_hazard))
            if not plane_ok:
                other_cards.append((score, card))

    if ranked:
        score, card, target = max(ranked, key=lambda item: (item[0], -item[1].index))
        return select(card, target, f"可选词条中评分最高（{score} 分），立即停止刷新")

    if state.probe_only:
        return SkipHaloAction()

    # 空白栏无法核对刷新回执，也不能因此刷掉另一栏保留的高分词条。
    if other_cards and len(state.options) > 1:
        _, kept = max(other_cards, key=lambda pair: (pair[0], -pair[1].index))
        refreshable = [(key, card) for key, card in refreshable if card != kept]

    limit = min(10, state.refresh_limit)
    if state.attempt_round >= limit:
        refresh_block = f"已达刷新上限 {limit}"
    elif state.refresh_remaining == 0:
        refresh_block = "刷新余次为 0"
    elif state.refresh_price is None or state.gold is None or state.refresh_price < 0:
        refresh_block = "刷新报价或光环金币未核对"
    elif state.stage in restricted_stages and state.refresh_price > 0:
        refresh_block = "限消费节点禁止付费刷新光环"
    elif state.refresh_price > state.gold:
        refresh_block = "光环金币不足"
    elif refreshable:
        _, card = min(refreshable, key=lambda item: (item[0], item[1].index != state.attempt_round % 2))
        return trace.choose(RefreshHaloAction(card.index), f"刷新 {title(card)}",
                            "两侧均不可选，优先刷新潜力较低的一侧")
    else:
        refresh_block = "没有核对到可刷新的卡标题"
    trace.debug.append(f"本轮停止刷新：{refresh_block}")
    if required is not None:
        free = tuple(s for s in candidates if s.unit and _name(s.unit.name) not in NON_CHARACTERS)
        if not required:
            # 只有实盘确认原光环且评分严格提升时，才可向执行层申请替换。
            old = previous_halo
            for core in provided:
                if (core.point in state.excluded or not core.unit or _name(core.unit.name) != core_name or core.blocked
                        or not core.occupied or core.zone not in ("front", "back")):
                    continue
                # 新旧词条必须基于同一名角色和同一盘面重新估分。
                upgrades = [(rating(entry.name, core), card) for card, entry, _, hazard in forced_cards
                            if not hazard and core_name in roles_by_card.get(entry.name, ())]
                for score, card in sorted(upgrades, key=lambda row: (-row[0], row[1].index)):
                    if score <= 0:
                        continue
                    if core in free and not old:
                        return select(card, core, f"{refresh_block}，{core_name}尚无光环")
                    if core.unit.has_halo and old in scores and score > rating(old, core):
                        return trace.choose(SelectHaloOptionAction(card.index, core, replaces=old),
                                            f"{title(card)} → {core_name}", f"{refresh_block}，评分高于原光环《{old}》")
        choices = []
        for card, entry, _, hazard in forced_cards:
            safe = tuple(s for s in free if not (hazard and s in outputs)
                         and (required or _name(s.unit.name) != core_name))
            if not safe:
                continue
            core = tuple(s for s in safe if _name(s.unit.name) == core_name)
            targets = core or safe
            best = max(rating(entry.name, s) for s in targets)
            targets = tuple(s for s in targets if rating(entry.name, s) == best)
            choices.append(((bool(core), best, -card.index), card, targets))
        if choices:
            _, card, targets = max(choices, key=lambda row: row[0])
            return select(card, random.choice(targets), f"{refresh_block}，按最高分安全兜底")
        return trace.choose(SkipHaloAction(), "停止点选", f"{refresh_block}，无安全对象或词条，禁止跳过")

    if state.can_skip:
        return trace.choose(SkipHaloAction(), "跳过光环", f"{refresh_block}，没有可选词条")

    fallback = []
    for card, entry, text, output_hazard in forced_cards:
        risks = risk_matches(text, HALO_RISKS, HALO_RISK_PATTERN)
        transfer_risks = any(word in text for word in ("不可脱下", "不可修改", "重选主角光环"))
        difficulty = entry.difficulty_delta
        benefits = sum(word in text for word in (*HALO_DAMAGE, *HALO_SUPPORT))
        safe = not risks and difficulty <= 5
        for target in candidates:
            score = rating(entry.name, target)
            tier = (0 if score == 0 and safe else
                    1 if score > 0 and safe and difficulty == 0 and not transfer_risks else 2)
            if target.unit is None:
                if tier != 0:
                    continue
            elif output_hazard and target in outputs:
                continue
            key = (tier, len(risks), difficulty, -score, -benefits, card.index,
                   target.unit is None, target.unit is not None and _name(target.unit.name) == core_name,
                   target in outputs, target.index)
            fallback.append((key, card, target))
            trace.debug.append(f"{title(card)} {slot_text(target)} 兜底档={tier}，风险={items_text(risks)}，"
                               f"敌人难度={known_text(difficulty)}")

    if fallback:
        _, card, target = min(fallback, key=lambda item: item[0])
        return select(card, target, f"{refresh_block}且不可跳过，按安全优先级兜底")
    return trace.choose(SkipHaloAction(), "停止点选", f"{refresh_block}且不可跳过，没有允许授予的词条与角色")
