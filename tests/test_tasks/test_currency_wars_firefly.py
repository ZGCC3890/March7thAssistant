"""货币战争入画奇航的策略、画面判定与流程模拟。"""

from copy import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw
import pytest

from tasks.weekly.currency_wars_strategies import _workflow as task
from tasks.weekly import currency_wars_catalog as registry
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_catalog import load_strategy

from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_ui import Label, Page
from tasks.weekly.currency_wars_strategies import _facts
from utils.pause import RunStopRequested


policy = load_strategy(registry.HIGH_FIREFLY)
LINEUP = policy.FireflyAutonomousStrategy().decide_battle(cw.Board(
    "1-1", 0, 100, 0, 1, 1, None, (), None, "3-7")).lineup


def firefly_frame(image, rows):
    return ui.Frame(image, rows, options=policy.FireflyRunner.frame_options)


def probe_halos(frame, holder):
    target = slot("front", 0, holder)
    team = board(target, stage="1-9" if holder.name == "流萤" else "2-7", lineup=LINEUP)
    state = cw.HaloSnapshot(team.stage, team, team.gold, candidates=(target,), probe_only=True,
                            options=_facts.halo_options(frame, ui.HALO_OPTION_POINTS))
    action = policy.FireflyAutonomousStrategy().decide_halo_option(state)
    if isinstance(action, cw.SelectHaloOptionAction):
        assert action.target == target
        return state.options[action.index].title


CANVAS = Image.new("RGB", (1920, 1080), (35, 30, 74))


def labels(*entries):
    return tuple(Label(text, (x, y)) for text, x, y in entries)


def page(kind, *entries, **properties):
    frame = firefly_frame(CANVAS, labels(*entries))
    frame.__dict__.update(page=kind, **properties)
    if "offers" in properties:
        # 直接注入货架的流程测试不含像素，模拟同一栏的独立报价。
        frame._local_shop_price = lambda col, **_: next((o.cost for o in frame.offers if o.column == col), None)
    return frame


def exp_action(runner, team, price):
    strategy = runner.autonomous_strategy
    strategy._node(team.stage)
    return strategy._experience(strategy._view(runner._experience_board(team, price)), price, ())


def selected_card(runner, frame):
    state = runner._autonomous_dialog_snapshot(frame)
    action = runner.autonomous_strategy.decide_dialog(replace(state, refresh_available=False))
    if isinstance(action, cw.SelectDialogIndicesAction) and action.indices:
        card = next(c for c in state.cards if c.index == action.indices[0])
        return Label(card.title, card.point)


def ranked_supply(runner, frame):
    frame.__dict__.update(page=Page.CHOICE, choice="补给阶段")
    state = runner._autonomous_dialog_snapshot(frame)
    cards = {card.index: card for card in state.cards}
    action = runner.autonomous_strategy.decide_dialog(replace(state, refresh_available=False))
    return [Label(cards[i].title, cards[i].point) for i in action.indices]


def refresh_dialog(runner, frame):
    state = runner._autonomous_dialog_snapshot(frame)
    action = runner.autonomous_strategy.decide_dialog(state)
    if isinstance(action, cw.RefreshEncounterAction):
        return runner._refresh_encounter(frame, state, action)
    if isinstance(action, cw.RefreshDialogAction):
        return runner._refresh_autonomous_investment(frame, state, action)
    return frame


def inventory_frame(frame, *, bag=None, advanced=()):
    if bag is None:
        bag = frame.visible_inventory_equipment()
    frame.inventory_cells = tuple(
        cw.InventoryCell(point, True, item, point in advanced, frame.inventory_item_mark(point) is not None)
        for point, item in bag)
    frame.card_stars = lambda slot, **kw: slot.unit.stars
    return frame


def scan_equipped(monkeypatch, runner, frame, team, target):
    frame.__dict__.update(stage=team.stage, capacity=(team.used, team.capacity), gold=team.gold,
                          squad_health=team.hp, level=team.level, experience=team.exp)
    frame.card_stars = lambda *a, **kw: target.unit.stars
    frame.assigned_halo = lambda _: False
    frame.card_role = lambda _: (target.unit.front, target.unit.back)
    frame.card_cost = lambda _: target.unit.cost
    monkeypatch.setattr(runner, "_board_layout", lambda f, **kw: (f, (target,)))
    monkeypatch.setattr(runner, "_settle_identities", lambda f, slots, **kw: (f, slots))
    identity = task.SlotIdentity(None, target.unit.name, target.unit.output, None, target.unit.stars)
    monkeypatch.setattr(runner, "_cached_identity", lambda *_: identity)
    monkeypatch.setattr(runner, "_wait", lambda *_: None)
    _, observed = task.StrategyRunner._read_board(runner, frame)
    worn, missing = runner._autonomous_loadouts(observed, inventory=("轮滑鞋",))
    if missing:
        assert runner._run_autonomous_inventory_equip(frame, observed, sync_slot=missing[0]) is frame
        worn, _ = runner._autonomous_loadouts(observed, inventory=("轮滑鞋",))
    return worn


def loadout(runner, frame, slot, worn):
    runner._remember_autonomous_worn(slot, worn)
    runner._gear_marks[slot.point] = frame.gear_icon_marks(slot, len(worn))


def enable_investment_confirm(frame):
    x, y = frame.investment_confirm().point
    frame.image = frame.image.copy()
    ImageDraw.Draw(frame.image).rectangle((x - 57, y - 10, x + 57, y + 10), fill=(235, 235, 235))
    return frame


def slot(zone, index, unit=None, *, occupied=False):
    return policy.Slot(zone, index, (735 + index * 140, {"front": 405, "back": 670, "bench": 910}[zone]),
                       occupied or unit is not None, unit)


CORE = policy.Unit("那刻夏", True, False, 2, equipment=0)
# 只改变主核，隔离另外一套策略的注册和实现。
OTHER_LINEUP = replace(LINEUP, cores=(CORE.name,))


BAILU = policy.Unit("白露", False, True, 1)


CER = policy.Unit("刻律德菈", False, True, 1)


FILLER = policy.Unit("瓦尔特", True, True, 1)


EVERNIGHT = policy.Unit("长夜月", True, True, 2, output=True, equipment=0)


def board(*slots, **kwargs):
    defaults = dict(stage="1-3", gold=16, hp=75, used=2, capacity=3, level=3, exp=(0, 4), slots=slots)
    return policy.Board(**(defaults | kwargs))


@pytest.fixture
def world(monkeypatch):
    now = [0.0]
    cfg = SimpleNamespace(currencywars_type="normal", currencywars_rank_difficulty="current",
                          currencywars_fast_mode=False, currencywars_bonus_enable=False,
                          currencywars_strategy=registry.HIGH_FIREFLY, save_timestamp=Mock(), currencywars_timestamp=1,
                          refresh_hour=4)
    cfg.get_value = lambda key, default=None: getattr(cfg, key, default)
    fake_auto = Mock()
    fake_auto.get_single_line_text.return_value = None
    fake_auto.find_element.side_effect = lambda target, *args, **kwargs: tuple(
        round(value * scale) for value, scale in zip(target[:2], (1920, 1080))
    )
    monkeypatch.setattr(task, "cfg", cfg)
    monkeypatch.setattr(task.io, "auto", fake_auto)
    monkeypatch.setattr(task, "get_ui_profile", lambda _: SimpleNamespace(name="pc_1080"))
    monkeypatch.setattr(task, "pause_ctl", Mock())
    monkeypatch.setattr(task.io, "pause_ctl", task.pause_ctl)
    monkeypatch.setattr(task, "Base", Mock())
    monkeypatch.setattr(task, "save_error_screenshot", Mock())
    monkeypatch.setattr(task, "time", SimpleNamespace(
        monotonic=lambda: now[0], time=lambda: 1794405000, sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    ))
    monkeypatch.setattr(task.io, "time", task.time)
    from tasks.weekly import currency_wars as entry
    monkeypatch.setattr(entry, "cfg", cfg)
    war = entry.selected_runner()()
    assert isinstance(war, policy.RUNNER)
    war.mode = "normal"
    war.mode_confirmed = True
    war.configured_strategy = registry.HIGH_FIREFLY
    war._set_strategy_for_mode(war.mode)
    assert war.lineup is war.equipment_focus is None
    assert isinstance(war.autonomous_strategy, policy.FireflyAutonomousStrategy)
    return SimpleNamespace(war=war, auto=fake_auto, cfg=cfg, now=now)


def drive(monkeypatch, world, initial, on_click=None, after_capture=None):
    state = SimpleNamespace(frame=initial, clicks=[], keys=[])
    def observe(*, until=None):
        world.war._check_budget()
        if after_capture is not None:
            after_capture(state)
        world.war.frame = state.frame
        return state.frame

    def click(point, *, press_duration):
        state.clicks.append((state.frame.page, point))
        if on_click is not None:
            return on_click(state, point) is not False
        return True

    monkeypatch.setattr(world.war, "_observe", observe)
    world.auto.click_element_with_pos.side_effect = click
    world.auto.press_key.side_effect = lambda key: state.keys.append((state.frame.page, key))
    observe()
    return state


def apply_deployment(board_before, move, *, replacing_same_name=False):
    source, target = move
    assert policy.can_move(board_before, source, target, replacing_same_name=replacing_same_name)
    changed = tuple(
        replace(current, occupied=False, unit=None) if current == source
        else replace(current, occupied=True, unit=source.unit) if current == target
        else current for current in board_before.slots
    )
    used = board_before.used + (source.zone == "bench") - (target.zone == "bench")
    return replace(board_before, slots=changed, used=used)


def home():
    return page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961))


def mode(*extra):
    return page(Page.MODES, ("标准博弈", 160, 224), ("超频博弈", 160, 420), *extra)


def battle(auto_on):
    return page(Page.BATTLE, auto_off=not auto_on)


def test_firefly_highest_uses_current_rank_without_extra_read(monkeypatch, world, tmp_path):
    from utils import paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paths, "_layout", paths.select(tmp_path, tmp_path / "userdata"))
    world.cfg.currencywars_rank_difficulty = "highest"
    mode = ("标准博弈", 154, 884)
    start = ("开始对局", 1682, 966)
    flicker = page(Page.RANK, mode, start, enemy_rank=7)
    stable = page(Page.RANK, mode, start, enemy_rank=67)
    drive(monkeypatch, world, flicker, after_capture=lambda s: setattr(s, "frame", stable))
    assert world.war._select_rank(flicker) is flicker
    assert not list(tmp_path.rglob("*-rank.png"))


def test_firefly_highest_keeps_current_mode_on_recoverable_adjustment_error(monkeypatch, world):
    world.cfg.currencywars_rank_difficulty = "highest"
    current = page(Page.RANK, ("标准博弈", 154, 884), ("返回最高职级", 1380, 960),
                   ("开始对局", 1682, 966), enemy_rank=7)
    entered = page(Page.BOARD, stage="1-1")
    state = drive(monkeypatch, world, current, lambda s, p: setattr(s, "frame", entered))
    monkeypatch.setattr(world.war, "_select_rank", Mock(side_effect=task.CurrencyWarsActionUnready("职级未核实")))
    assert world.war._launch(current, False) is entered
    assert state.clicks == [(Page.RANK, (1682, 966))]


@pytest.mark.parametrize(("worn", "bag", "owner", "expected"), [
    (("反重力皮靴",), ("轮滑鞋",), "流萤", "以太钻头"),
    (("反重力皮靴", "光速螺旋桨"), ("轮滑鞋",), "流萤", "轮滑鞋"),
    (("反重力皮靴",), ("轮滑鞋", "以太钻头"), "流萤", "轮滑鞋"),
    (("反重力皮靴",), ("轮滑鞋",), "乱破", "轮滑鞋"),
])
def test_firefly_box_selects_the_missing_propeller_material(world, monkeypatch, worn, bag, owner, expected):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=len(worn)))
    war.last_board = board(fly, stage="2-7", lineup=LINEUP)
    unopened = page(Page.BOARD, ("开启", 564, 953), stage="2-7")
    choice = page(Page.CHOICE, ("轮滑鞋", 450, 530), ("以太钻头", 850, 530), choice="简易武装箱", stage="2-7")
    detail = page(Page.DETAIL, stage="2-7")
    monkeypatch.setattr(unopened, "visible_inventory_equipment", lambda: tuple(((1820, 220 + i * 70), n) for i, n in enumerate(bag)))
    inventory_frame(unopened)
    monkeypatch.setattr(unopened, "card_equipment", lambda s: len(worn))
    monkeypatch.setattr(detail, "employee_name", lambda **kw: owner)
    monkeypatch.setattr(detail, "equipped_names", lambda: worn)
    if detail.employee_name() == fly.unit.name:
        war._remember_autonomous_worn(fly, detail.equipped_names())
    drive(monkeypatch, world, unopened, lambda s, p: setattr(s, "frame", choice))
    assert war._open_box(unopened, unopened.find("开启")) is choice
    assert selected_card(war, choice).text == expected


@pytest.mark.parametrize("boxes_decrease", (True, False))
def test_firefly_opens_many_boxes_before_normal_preparation(monkeypatch, world, boxes_decrease):
    war = world.war
    boxes = [page(Page.BOARD, stage="1-3") for _ in range(11)]
    choice = page(Page.CHOICE, stage="1-3", choice="简易武装箱")
    lobby = home()
    remaining = {id(f): 10-i if boxes_decrease else 10 for i, f in enumerate(boxes)}
    monkeypatch.setattr(war, "_box_count", lambda f: remaining[id(f)])
    opened = []
    def step(f):
        if f is choice:
            return boxes[len(opened)]
        if f is boxes[-1]:
            return lobby
        opened.append(f)
        war._box_assets = f.stage, (564, 953), ((), ())
        return choice

    monkeypatch.setattr(war, "_play_step", step)
    monkeypatch.setattr(war, "_wait", lambda *args: None)
    assert war._play(boxes[0]) is lobby
    assert opened == boxes[:-1]


def test_firefly_prefers_real_enemy_execute_over_the_weapon_master_buff(world):
    cards = page(Page.CHOICE, ("爆仓", 460, 490),
                 ("我方小队攻击敌方目标后，若其生命值百分比少于16%，将其【斩杀】。", 460, 535),
                 ("全武行", 960, 490), ("获得1个武器大师，武器大师额外提供5%速度增幅。", 960, 535),
                 ("采购专员·金", 1460, 490), ("每7次刷新，商店会刷出5张费用相同的角色。", 1460, 535),
                 stage="1-3", choice="请选择投资策略")
    assert selected_card(world.war, cards).text == "爆仓"


def test_firefly_spends_rail_power_on_core_material_and_requires_a_receipt(monkeypatch, world):
    war = world.war
    entry = page(Page.BOARD, ("打开商店", 550, 282), ("有商品可购买", 452, 352), stage="1-2")
    assert entry.rail_entry().text == "打开商店"
    faded = page(Page.BOARD, ("打开商店", 551, 286), ("×20", 558, 312), stage="1-2")
    assert faded.rail_entry().text == "打开商店"
    empty = page(Page.BOARD, ("打开商店", 551, 286), ("×0", 558, 312), stage="1-2")
    assert empty.rail_entry() is None
    details = tuple(("详情", x, 442) for x in ui.RAIL_COLUMNS)
    def catalog(power, left):
        return page(Page.RAIL_SHOP, *details, ("累计消耗解锁", 1552, 333), (str(power), 637, 109),
                    (left, 498, 382), ("20", 634, 382), ("员工投影仪", 760, 382), ("60", 890, 382),
                    stage="1-2")
    before = catalog(20, "轮滑鞋")
    spent = catalog(0, "已售罄")
    state = drive(monkeypatch, world, before, lambda s,p: setattr(s, "frame", spent if s.frame is before else entry))
    team = board(stage="1-2")
    war.last_board = team
    assert war._rail_shop(before) is entry
    assert state.clicks == [(Page.RAIL_SHOP, (498, 382)), (Page.RAIL_SHOP, (12, 12))]
    state = cw.ShopSnapshot(team, None, (), rail_catalog=catalog(19, "轮滑鞋").rail_catalog)
    assert isinstance(war.autonomous_strategy.decide_shop(state), cw.CloseShopAction)


@pytest.mark.parametrize("before_click", (True, False))
def test_rail_shop_entry_interrupted_by_node_choice(world, monkeypatch, before_click):
    war = world.war
    war.pointer_parked_stage = "1-7"
    ready = page(Page.BOARD, ("打开商店", 550, 282), ("有商品可购买", 452, 352),
                 stage="1-7", active_reward_node=False, inventory_craft_buttons=())
    choice = page(Page.CHOICE, stage="1-7", choice="请选择投资策略")
    team = board(stage=ready.stage)
    action = war.autonomous_strategy.decide_prep(cw.PrepSnapshot(team, rail_entry=ready.rail_entry().point))
    state = drive(monkeypatch, world, ready, lambda s, _: setattr(s, "frame", choice))
    if before_click:
        state.frame = choice
    assert war._open_rail_shop(ready, team, action) is choice
    assert state.clicks == ([] if before_click else [(Page.BOARD, (550, 282))])
    assert (("1-7", "开拓商店查看") in war.deferred_operations) is not before_click
    assert not war._rail_boards


def test_four_to_five_after_a_loss_requires_an_immediate_fifth_member():
    fly = replace(CORE, name="流萤", stars=1)
    fifth = slot("bench", 0, replace(CER, name="忘归人"))
    early = board(slot("front", 0, fly), slot("front", 1, FILLER),
                  slot("back", 0, replace(CER, name="三月七")), slot("back", 1, BAILU),
                  slot("back", 2), fifth, stage="1-4", hp=76, used=4, capacity=4, level=4,
                  gold=10, exp=(0, 8), recent_loss=8, lineup=LINEUP)
    assert policy.should_buy_exp(early, 4)
    assert not policy.should_buy_exp(replace(early, gold=9), 4)
    assert not policy.should_buy_exp(replace(early, recent_loss=0), 4)
    assert not policy.should_buy_exp(replace(early, slots=early.slots[:-1]), 4)
    assert not policy.should_buy_exp(replace(early, level=5), 4)


def test_firefly_refreshes_other_columns_and_protects_the_new_best_card(monkeypatch, world):
    war = world.war
    money = ("长期主义+", "立刻获得9金币，接下来3个节点再获得9金币。")
    gear = ("击破星徽套组", "获得反重力皮靴和光速螺旋桨。")
    weak = ("绕口令", "前后台第一名角色各获得属性。")
    luck = ("超额幸运", "获得幸运一击率。")
    def catalog(cards, quotas):
        entries = []
        for x, (name, effect), count in zip((460, 960, 1460), cards, quotas):
            entries.extend(((name, x, 490), (effect, x, 535), (f"刷新次数{count}", x + 17, 856)))
        return page(Page.CHOICE, *entries, stage="3-2", choice="请选择投资策略")

    first = catalog((money, weak, luck), (1, 1, 1))
    better = catalog((money, gear, luck), (1, 0, 1))
    left = catalog((weak, gear, luck), (0, 0, 1))
    end = catalog((weak, gear, money), (0, 0, 0))
    assert selected_card(war, first).text == money[0]
    following = iter((better, left, end))
    state = drive(monkeypatch, world, first, lambda s, _: setattr(s, "frame", next(following)))
    assert refresh_dialog(war, first) is better
    assert refresh_dialog(war, better) is left
    assert refresh_dialog(war, left) is end
    assert selected_card(war, end).text == gear[0]
    points = first.investment_refresh_points
    assert state.clicks == [(Page.CHOICE, points[i]) for i in (1, 0, 2)]

    selected = enable_investment_confirm(catalog((money, weak, luck), (1, 1, 1)))
    assert selected.investment_confirm(enabled_only=True)
    for protected in (selected, catalog((money, weak, luck), (1, 0, 0))):
        state = drive(monkeypatch, world, protected)
        assert refresh_dialog(war, protected) is protected
        assert not state.clicks


def test_firefly_white_silver_investment_reads_three_free_redraws_and_stops_on_usable_card(monkeypatch, world):
    common = (("节省工位", 960, 490), ("只有3个备战席位置。", 960, 535), ("刷新次数3", 976, 856),
              ("公司军火更新·银", 1460, 490), ("背包装备变为其他装备。", 1460, 535), ("刷新次数3", 1477, 856))
    def catalog(quota, name, effect):
        return page(Page.CHOICE, *common, (name, 460, 490), (effect, 460, 535),
                    (f"刷新次数{quota}", 477, 856), choice="请选择投资策略")
    before = catalog(3, "先亏后盈", "损失10点小队生命值。")
    second = catalog(2, "回收计划", "获得金币。")
    third = catalog(1, "正能量", "我方小队恢复能量。")
    following = iter((second, third))
    state = drive(monkeypatch, world, before, lambda s, _: setattr(s, "frame", next(following)))
    assert refresh_dialog(world.war, before) is second
    assert refresh_dialog(world.war, second) is third
    assert selected_card(world.war, third).text == "正能量"
    assert state.clicks == [(Page.CHOICE, (389, 856))] * 2


SPARKLE = policy.Unit("花火", True, False, 1)


SUNDAY = policy.Unit("星期日", True, True, 1)


def settle_deployment(current):
    """按部署方案逐步执行，直到不再有移动。"""
    for _ in range(6):
        moves = policy.deployment(current)
        if not moves:
            return current
        for move in moves:
            current = apply_deployment(current, move)
    raise AssertionError("部署没有收敛")


@pytest.mark.parametrize("scenario", (
    "late-shoes", "late-core", "button-late", "new-cards", "quota-only", "no-refresh-partial",
    "no-button-shoes", "review-timeout", "receipt-timeout", "slow-receipt",
))
def test_firefly_supply_refresh_uses_latest_cards_and_keeps_strategy_priority(world, monkeypatch, scenario):
    war = world.war
    stage = "1-5"
    layout = ui.SUPPLY_FOUR_CENTERS
    button_point = (940, 980)
    quota_point = (1420, 984)
    original = (("风堇", "生命之花"), ("白露", "折叠小刀"),
                ("寒鸦", "光能电池"), ("瓦尔特", "幸运星"))

    def supply(cards, *, button=True, remaining="1"):
        words = [("已选择0/1", 1670, 910)]
        if button:
            words.append(("免费刷新", *button_point))
        if remaining is not None:
            words.append((f"剩余刷新次数{remaining}次", *quota_point))
        for x, (name, item) in zip(layout, cards):
            words.append((name, x, 566))
            if item:
                words.append((item, x, 698))
        return page(Page.CHOICE, *words, stage=stage, choice="补给阶段", supply_layout=layout)

    old = supply(original)
    initial = old
    before = []
    after = [supply(original[:1] + (("雪衣", "生命之花"),) + original[2:], button=False, remaining="0")] * 2
    expected = "雪衣"
    if scenario == "late-shoes":
        before = [supply(original[:1] + (("白露", ""),) + original[2:]),
                  *[supply(original[:1] + (("白露", "轮滑鞋"),) + original[2:])] * 2]
        expected = "白露"
    if scenario == "late-core":
        fly = policy.Unit("流萤", True, False, 1)
        war.last_board = board(slot("front", 0, fly), slot("bench", 0, fly), stage=stage,
                               lineup=LINEUP)
        war.autonomous_strategy.combat_losses.append(2)
        before = [supply(original[:1] + (("流萤", "折叠小刀"),) + original[2:])] * 2
        expected = "风堇"  # 看到可合成的流萤时不刷新，选卡仍优先补当前缺少的生存位。
    if scenario == "button-late":
        initial = supply(original, button=False, remaining=None)
        before = [old, old]
    if scenario == "quota-only":
        initial = supply(original, button=False)
    if scenario == "no-refresh-partial":
        initial = supply(original[:1] + (("白露", ""),) + original[2:], button=False, remaining=None)
        expected = "风堇"
    if scenario == "no-button-shoes":
        initial = supply(original, button=False, remaining=None)
        before = [supply(original[:1] + (("白露", "轮滑鞋"),) + original[2:], button=False, remaining=None)] * 2
        expected = "白露"
    if scenario == "review-timeout":
        initial = supply(original, button=False, remaining=None)
        expected = "风堇"

    clicks = []
    picks = []

    def observe(*, until=None):
        world.now[0] += 12 if clicks and scenario == "slow-receipt" else 1
        if scenario == "review-timeout" and world.now[0] == 3:
            assert until == 60
            world.now[0] = until
            raise task.CurrencyWarsReadTimeout("读取补给超时")
        if scenario == "receipt-timeout" and clicks:
            raise task.CurrencyWarsReadTimeout("等待回执超时")
        frames = after if clicks else before
        if frames:
            war.frame = frames.pop(0)
        return war.frame

    def click(point, *, press_duration):
        clicks.append(point)
        return True

    def choose_supply(frame, centers, card, *, on_confirm):
        assert centers == layout
        picks.append(card.title)
        on_confirm()
        return page(Page.BOARD, stage=stage)

    war.frame = initial
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_choose_supply", choose_supply)
    world.auto.click_element_with_pos.side_effect = click
    if scenario == "receipt-timeout":
        with pytest.raises(task.CurrencyWarsPageBlocked, match="已发出，回执未确认"):
            war._run_autonomous_dialog(initial)
        assert clicks == [button_point] and not picks
        return
    assert war._run_autonomous_dialog(initial).page == Page.BOARD
    expected_clicks = {"new-cards": [button_point], "button-late": [button_point], "quota-only": [quota_point],
                       "slow-receipt": [button_point]}
    assert clicks == expected_clicks.get(scenario, [])
    assert picks == [expected]
    if scenario == "slow-receipt":
        assert not after and 25 <= world.now[0] < 26
    if scenario == "no-refresh-partial":
        assert world.now[0] == 5
    if scenario == "no-button-shoes":
        assert world.now[0] == 2
    if scenario == "review-timeout":
        assert world.now[0] == 60


def test_firefly_supply_reads_character_and_equipment_for_each_card(world):
    war = world.war
    xs = ui.SUPPLY_CENTERS[:3]
    names = ("白露", "流萤", "寒鸦")
    items = ("反重力皮靴", "生命之花", "轮滑鞋")
    words = [(name, x, 566) for x, name in zip(xs, names)] + [(item, x, 698) for x, item in zip(xs, items)]
    frame = firefly_frame(CANVAS, labels(*words))
    war.supply_layout = xs
    assert [label.text for label in ranked_supply(war, frame)] == ["寒鸦"]
    war.last_board = board(slot("front", 0, policy.Unit("流萤", True, False, 2)),
                           slot("back", 0, policy.Unit("寒鸦", False, True, 1)), lineup=LINEUP)
    assert [label.text for label in ranked_supply(war, frame)] == ["寒鸦"]


@pytest.mark.parametrize("fresh_resume", (True, False))
def test_firefly_third_supply_sixth_break_before_equipped_duplicate(world, fresh_resume):
    war = world.war
    war.supply_stage = "3-3"
    xs = war.supply_layout = ui.SUPPLY_CENTERS[:2]
    words = [("大丽花", xs[0], 566), ("雪衣", xs[1], 566),
             ("反重力皮靴", xs[0], 698), ("反螺旋舞步", xs[1], 698)]
    frame = firefly_frame(CANVAS, labels(*words))
    if not fresh_resume:
        war.last_board = board(*(slot("front" if i < 3 else "back", i, replace(CORE, name=n))
                                 for i, n in enumerate(("流萤", "波提欧", "大丽花", "乱破", "忘归人"))),
                               stage="3-2", lineup=LINEUP)
    assert ranked_supply(war, frame)[0].text == "雪衣"


def test_firefly_secures_own_boots_and_propeller_slot_before_hanya():
    Equipment, EquipmentOption, equipment_order = policy.Equipment, policy.EquipmentOption, policy.equipment_order
    firefly = slot("front", 0, policy.Unit("流萤", True, False, 2))
    hanya = slot("back", 0, policy.Unit("寒鸦", False, True, 1))
    state = board(firefly, hanya, lineup=LINEUP, final_node="3-7")
    boots = Equipment("反重力皮靴")
    choices = EquipmentOption(firefly, boots, ()), EquipmentOption(hanya, boots, ("反重力皮靴",))
    assert equipment_order(state, choices)[0] == choices[0]
    geared = replace(choices[0], worn=("光速螺旋桨",))
    assert equipment_order(state, (geared, choices[1]))[0] == geared
    second = replace(choices[0], worn=("光速螺旋桨", "反重力皮靴"))
    assert equipment_order(state, (second, choices[1]))[0] == second
    prop = EquipmentOption(firefly, Equipment("光速螺旋桨"), ())
    assert equipment_order(state, (prop, choices[0]))[0] == choices[0]
    assert equipment_order(state, (replace(prop, worn=("反重力皮靴",)),
                                  replace(choices[0], worn=("反重力皮靴",))))[0].action == prop.action
    shoes_recipe = EquipmentOption(firefly, Equipment("星航履", ("光能电池", "轮滑鞋")), ())
    assert not equipment_order(state, (shoes_recipe,))
    full_boots = replace(choices[0], worn=("反重力皮靴", "反重力皮靴"))
    assert not equipment_order(state, (full_boots, choices[1]))
    assert equipment_order(replace(state, firefly_core_gear_ready=True), (full_boots, choices[1])) == (choices[1],)
    frame = firefly_frame(CANVAS, labels(("前台专家", 420, 430), ("击破效率提高", 420, 520),
                                  ("伤痕击破者", 1500, 430), ("前台强度提高", 1500, 520)))
    assert probe_halos(frame, firefly.unit) == "伤痕击破者"


def test_firefly_spends_on_a_playable_level_before_paid_searches():
    lineup = LINEUP
    unit = policy.Unit("流萤", True, False, 1)
    state = board(slot("front", 0, unit), slot("back", 0, policy.Unit("忘归人", True, True, 1)), slot("front", 1),
                  slot("bench", 0, FILLER), slot("bench", 1, unit), slot("bench", 2), slot("bench", 3),
                  lineup=lineup, stage="1-2", used=2, capacity=2, gold=16, exp=(2, 6), final_node="3-7")
    assert policy.should_buy_exp(state, 4)
    assert not policy.should_refresh(state, 2, 0, experience_price=4)
    assert not policy.should_refresh(state, 0, 0, experience_price=4)
    waiting = replace(state, stage="1-8", level=5, exp=(0, 40), hp=54, gold=14)
    assert not policy.should_refresh(waiting, 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(waiting, gold=26), 2, 2, experience_price=4)
    assert not policy.should_refresh(replace(waiting, gold=3), 2, 0, experience_price=4)
    no_pair = replace(waiting, slots=tuple(s for s in waiting.slots if s.zone != "bench" or s.index != 1))
    assert not policy.should_refresh(no_pair, 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(no_pair, hp=26, recent_loss=28), 2, 0, experience_price=4)


def test_firefly_healthy_opening_spends_rolls_at_first_boss_or_after_a_loss():
    lineup = LINEUP
    boothill = slot("front", 0, replace(CORE, name="波提欧"))
    fugue = slot("back", 0, replace(CER, name="忘归人", stars=1, equipment=0))
    state = board(boothill, fugue, slot("bench", 0), slot("bench", 1), lineup=lineup,
                  stage="1-3", used=2, capacity=2, level=4, hp=84, gold=32)
    assert not policy.should_refresh(state, 2, 0)
    assert not policy.should_refresh(replace(state, gold=65), 2, 0)
    pressured = replace(state, hp=73, stage="1-4", recent_loss=11)
    assert policy.should_refresh(pressured, 2, 1)
    assert not policy.should_refresh(pressured, 2, 2)
    for boss in ("1-6", "1-9"):
        b = replace(state, stage=boss, first_boss=boss)
        assert policy.should_refresh(b, 2, 6)
        assert not policy.should_refresh(replace(b, gold=3), 2, 6)
        fly = replace(boothill, unit=replace(CORE, name="流萤"))
        assert not policy.should_refresh(replace(b, slots=(fly, *b.slots[1:])), 2, 6)


def test_firefly_keeps_boothill_and_healer_when_xueyi_replaces_rappa():
    names = ("流萤", "大丽花", "波提欧", "花火", "灵砂", "乱破", "忘归人", "寒鸦")
    team = [slot("front" if i < 4 else "back", i % 4,
                 policy.Unit(name, i < 4, i >= 4 or name == "大丽花", 2 if name in {"流萤", "大丽花", "波提欧", "乱破", "忘归人"} else 1,
                             output=name == "流萤", equipment=1 if name == "寒鸦" else 0))
            for i, name in enumerate(names)]
    xueyi = slot("bench", 0, policy.Unit("雪衣", True, False, 1, equipment=1))
    state = board(*team, slot("back", 4), xueyi, slot("bench", 1), slot("bench", 2),
                  used=8, capacity=8, stage="3-4", hp=59, lineup=LINEUP)
    moves = policy.deployment(state)
    assert moves and moves[-1][0] == xueyi
    assert all(src.unit.name != "灵砂" for src, dst in moves if dst.zone == "bench")
    assert [src.unit.name for src, dst in moves if dst.zone == "bench"] == ["乱破"]
    assert any(s.zone == "front" and s.unit.name == "波提欧" for s in _facts.after_moves(state, moves).field)


@pytest.mark.parametrize("stage", ["3-5", "3-6", "3-7"])
@pytest.mark.parametrize("rappa_stars", [1, 2])
def test_jade_beats_six_break_with_nine_members_and_a_fixed_partner(stage, rappa_stars):
    front = [slot("front", i, replace(CORE, name=name, stars=stars, equipment=3 if not i else 0))
             for i, (name, stars) in enumerate((("流萤", 3), ("花火", 2), ("波提欧", 2), ("雪衣", 1)))]
    back = [slot("back", i, replace(CER, name=name, stars=stars, equipment=0))
            for i, (name, stars) in enumerate((("风堇", 1), ("乱破", rappa_stars), ("忘归人", 1),
                                              ("寒鸦", 1), ("大丽花", 2)))]
    fixed = replace(slot("back", 6, occupied=True), blocked=True)
    bench = [slot("bench", i, replace(CER, name=name, equipment=0) if name else None)
             for i, name in enumerate(("雪衣", "风堇", "大丽花", None, None, "姬子", "砂金", "乱破", "克拉拉"))]
    state = board(*front, *back, slot("back", 5), fixed, *bench, stage=stage, used=10, capacity=10, level=9,
                  hp=71, gold=11, lineup=LINEUP, final_node="3-7", break_formation_established=True)
    jade = policy.Offer("翡翠", 5, (0, 0), 3, back=True)
    rappa = policy.Offer("乱破", 3, (0, 0), 2, back=True)
    assert policy.shop_purchase(state, (rappa, jade)) == jade
    incoming = slot("bench", 3, replace(CER, name="翡翠", equipment=0))
    state = replace(state, slots=tuple(incoming if s == bench[3] else s for s in state.slots))
    moves = policy.deployment(state)
    assert moves == ((back[1], bench[4]), (incoming, policy._empty(back[1])))
    interrupted = apply_deployment(state, moves[0])
    assert policy.deployment(interrupted) == moves[1:]
    final = settle_deployment(state)
    names = {s.unit.name for s in final.field if s.unit}
    assert names == {"流萤", "花火", "波提欧", "雪衣", "风堇", "翡翠", "忘归人", "寒鸦", "大丽花"}
    assert final.used == 10 and not policy.shop_purchase(final, (rappa,))
    assert not policy.allowed_xueyi_exchange(final, "乱破", "翡翠", names)
    expanded = settle_deployment(replace(state, capacity=11))
    assert {s.unit.name for s in expanded.field if s.unit} == names | {"乱破"}


def test_firefly_jade_replaces_rappa_and_keeps_boothill_at_full_population():
    names = ("流萤", "花火", "雪衣", "波提欧", "大丽花", "忘归人", "乱破", "灵砂")
    lineup = LINEUP
    team = [slot("front" if i < 4 else "back", i % 4,
                 policy.Unit(name, i < 4 or name == "大丽花", i >= 4, 2 if name in {"流萤","大丽花"} else 1,
                             output=name == "流萤", equipment=0)) for i, name in enumerate(names)]
    jade = slot("bench", 0, policy.Unit("翡翠", False, True, 1, equipment=0))
    b = board(*team, slot("back", 4), jade, slot("bench", 1), slot("bench", 2),
              used=8, capacity=8, stage="3-1", hp=31, lineup=lineup)
    moves = policy.deployment(b)
    assert moves[0][0].unit.name == "乱破" and moves[-1][0] == jade
    assert any(s.zone == "front" and s.unit.name == "波提欧" for s in _facts.after_moves(b, moves).field)
    expanded = replace(b, capacity=9)
    assert any(src == jade and dest.zone == "back" for src, dest in policy.deployment(expanded))


@pytest.mark.parametrize("stage", ["1-7", "2-7", "3-7"])
def test_boothill_returns_from_reserve_and_stays_through_the_boss(stage):
    fly = slot("front", 0, replace(CORE, name="流萤"))
    borrowed = slot("front", 1, replace(FILLER, name="瓦尔特"))
    cowboy = slot("bench", 0, replace(CORE, name="波提欧"))
    team = board(fly, borrowed, slot("back", 0, BAILU), cowboy, slot("bench", 1),
                 stage=stage, used=3, capacity=3, lineup=LINEUP)
    final = settle_deployment(team)
    assert {s.unit.name for s in final.field} == {"流萤", "白露", "波提欧"}
    assert any(s.zone == "front" and s.unit.name == "波提欧" for s in final.field)


def test_dance_after_landing_returns_to_choice_before_drag_and_replans(world, monkeypatch):
    war = world.war
    source = slot("front", 3, replace(FILLER, name="花火"))
    spare = slot("bench", 2)
    incoming = slot("bench", 0, replace(FILLER, name="忘归人"))
    state = board(source, spare, incoming, stage="1-9", used=6, capacity=6, lineup=LINEUP)
    before = page(Page.BOARD, stage=state.stage, capacity=(6, 6))
    dance = page(Page.DANCE, stage=state.stage)
    war.moved_identities[(source.zone, source.index)] = (state.stage, None)
    war._hold_move(state, (source, spare))
    plan = war.deployment_moves = ((source, spare), (incoming, policy._empty(source)))
    before.slot_occupied = lambda p: p == source.point
    before.slot_portrait_matches = lambda *_: True
    before.card_stars = lambda *a, **kw: 1
    monkeypatch.setattr(war, "_landed_card", lambda f, s: dance)
    assert war._move(before, state, source, spare, action=cw.MoveUnitAction(source, spare)) is dance
    assert not war._move_dispatched
    monkeypatch.setattr(war, "_observe", lambda: dance)
    assert war._reread_autonomous(dance, state.stage) is dance
    # 在共舞页不能判断调位结果，保留计划。回场确认第一人仍在原位才撤销暂存。
    assert war.deployment_moves == plan and war.held_deployment == (source, spare)
    monkeypatch.setattr(war, "_observe", lambda: before)
    monkeypatch.setattr(war, "_read_board", lambda f: (f, state))
    assert war._resume_deployment(before, state) is before
    assert not war.deployment_moves and not war.held_deployment
    world.auto.drag_element_with_pos.assert_not_called()


def test_first_boss_considers_fugues_final_position_when_comparing_sparkle_and_rappa():
    def card(zone, index, name, front, back):
        return slot(zone, index, policy.Unit(name, front, back, 1, name in {"流萤", "波提欧", "乱破"}, 0))
    state = board(card("front", 0, "流萤", True, False), card("front", 1, "波提欧", True, False),
                  card("front", 2, "大丽花", True, True), card("front", 3, "花火", True, True),
                  card("back", 0, "白露", False, True), card("back", 1, "忘归人", True, True),
                  slot("back", 2), card("bench", 0, "乱破", False, True), slot("bench", 1),
                  stage="1-9", used=6, capacity=6, lineup=LINEUP)
    final = settle_deployment(state)
    assert final.front_count == 4
    assert {"波提欧", "流萤", "大丽花", "忘归人", "白露"} <= {s.unit.name for s in final.field}


@pytest.mark.parametrize("first_boss,stage,spend", [
    ("1-9", "2-6", False), ("1-9", "2-7", True), ("1-9", "3-1", True), ("1-6", "2-5", True),
])
def test_level_seven_spends_interest_at_second_boss_only_for_an_actual_eighth(first_boss, stage, spend):
    field = [slot("front", i, replace(CORE, name=n)) for i,n in enumerate(("流萤", "波提欧", "大丽花", "花火"))]
    field.extend(slot("back", i, replace(BAILU, name=n)) for i,n in enumerate(("风堇", "忘归人", "乱破")))
    hanya = slot("bench", 0, replace(BAILU, name="寒鸦"))
    team = board(*field, slot("back", 3), hanya, slot("bench", 1), stage=stage, first_boss=first_boss,
                 used=7, capacity=7, level=7, exp=(8, 52), gold=44, hp=81, lineup=LINEUP)
    assert policy.should_buy_exp(team, 4) == spend
    assert not policy.should_buy_exp(replace(team, gold=43), 4)
    assert not policy.should_buy_exp(replace(team, slots=tuple(s for s in team.slots if s != hanya)), 4)


def test_boothill_can_buy_a_natural_pair_without_spending_interest_or_the_eighth_seat():
    cowboy = slot("front", 1, replace(CORE, name="波提欧", stars=1))
    field = [slot("front", 0, replace(CORE, name="流萤")), cowboy, slot("front", 2, replace(CORE, name="大丽花")),
             slot("front", 3, replace(CORE, name="花火"))]
    field.extend(slot("back", i, replace(BAILU, name=n)) for i,n in enumerate(("风堇","忘归人","乱破")))
    field.append(slot("back", 3))
    team = board(*field, slot("bench", 0, replace(BAILU, name="寒鸦")), slot("bench", 1), slot("bench", 2),
                 stage="2-7", first_boss="1-9", used=7, capacity=7, level=7, exp=(8,52),
                 gold=46, hp=81, lineup=LINEUP)
    offer = policy.Offer("波提欧", 1, (0, 0), 0, front=True)
    assert policy.shop_purchase(team, (offer,), experience_price=4) == offer
    for gold in (44, 50):
        assert policy.shop_purchase(replace(team, gold=gold), (offer,), experience_price=4) is None
    promoted = replace(cowboy, unit=replace(cowboy.unit, stars=2))
    assert policy.shop_purchase(replace(team, slots=tuple(promoted if s==cowboy else s for s in team.slots)),
                                (offer,), experience_price=4) is None


def test_firefly_final_levels_before_paid_rerolls_then_uses_remaining_gold():
    lineup = LINEUP
    fly = policy.Unit("流萤", True, False, 2, True)
    state = board(slot("front", 0, fly), slot("back", 0, BAILU), slot("front", 1), slot("bench", 0, FILLER),
                  slot("bench", 1), slot("bench", 2), lineup=lineup, stage="3-7", final_node="3-7",
                  used=2, capacity=2, hp=3, gold=47, level=7, exp=(44, 52))
    assert policy.should_buy_exp(state, 4)
    assert not policy.should_refresh(state, 2, 0, experience_price=4)
    leveled = replace(state, gold=21, level=8, exp=(0, 72))
    assert policy.should_refresh(leveled, 2, 8, experience_price=4)
    assert policy.should_refresh(replace(leveled, gold=4), 2, 24, experience_price=4)
    assert policy.should_refresh(replace(leveled, gold=2), 2, 25, experience_price=4)
    assert not policy.should_refresh(replace(leveled, gold=1), 2, 26, experience_price=4)


def test_firefly_transition_keeps_gold_when_a_new_seat_would_be_empty():
    lineup = LINEUP
    fly = slot("front", 0, replace(CORE, name="流萤", stars=1))
    state = board(fly, slot("back", 0, BAILU), slot("front", 1), slot("bench", 0), slot("bench", 1),
                  lineup=lineup, stage="1-3", hp=84, used=2, capacity=2, level=4, gold=32, exp=(0, 6))
    assert not policy.should_buy_exp(state, 4)
    without_break = replace(state, slots=(*state.slots, slot("bench", 2, FILLER)),
                            stage="1-9", level=6, hp=49, gold=65, exp=(4, 40))
    assert not policy.should_buy_exp(without_break, 4)
    with_dahlia = replace(without_break, slots=(*without_break.slots, slot("bench", 3, replace(CER, name="大丽花"))),
                          gold=66)
    assert not policy.should_buy_exp(with_dahlia, 4)
    lacking_core = replace(state, stage="2-5", level=7, hp=38, gold=65)
    assert not policy.should_refresh(lacking_core, 2, 3)
    assert policy.should_buy_exp(lacking_core, 4)


def test_firefly_final_places_last_component_before_unknown_in_last_slot(monkeypatch, world):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=2))
    b = board(fly, stage="3-7", final_node="3-7", used=1, capacity=1, lineup=LINEUP)
    before, after = (page(Page.BOARD, stage=b.stage, capacity=(1, 1), gold=1) for _ in range(2))
    point = (1844, 248)
    unknown = ((1844, 325), None)
    for frame in (before, after):
        monkeypatch.setattr(frame, "slot_occupied", lambda _: True)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *_: True)
    monkeypatch.setattr(before, "card_equipment", lambda _: 2)
    monkeypatch.setattr(after, "card_equipment", lambda _: 3)
    monkeypatch.setattr(before, "visible_inventory_equipment", lambda: ((point, "折叠小刀"), unknown))
    monkeypatch.setattr(after, "visible_inventory_equipment", lambda: (unknown,))
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_args, **_kwargs: setattr(state, "frame", after)
    inventory_frame(before, advanced=(unknown[0],))
    inventory_frame(after, advanced=(unknown[0],))
    loadout(world.war, before, fly, ("光速螺旋桨", "反重力皮靴"))
    assert world.war._run_autonomous_inventory_equip(before, b) is after
    world.auto.drag_mouse.assert_called_once()


@pytest.mark.parametrize(("name", "worn", "after_count", "has_icon", "accepted"),
                         ((None, 1, 2, True, False), (None, 0, 1, False, False),
                          ("随便骰子", 0, 3, True, True), ("随便骰子", 1, 2, True, False)))
def test_firefly_final_verifies_unknown_icons_and_dice_slots(monkeypatch, world, name, worn, after_count, has_icon, accepted):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=worn))
    b = board(fly, stage="3-7", final_node="3-7", used=1, capacity=1, lineup=LINEUP)
    before, after = (page(Page.BOARD, stage=b.stage, capacity=(1, 1), gold=0) for _ in range(2))
    point = (1844, 248)
    if has_icon:
        before.image = before.image.copy()
        ImageDraw.Draw(before.image).rectangle((1826, 230, 1844, 246), fill=(230, 130, 20))
    for frame in (before, after):
        monkeypatch.setattr(frame, "slot_occupied", lambda _: True)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *_: True)
    monkeypatch.setattr(before, "card_equipment", lambda _: worn)
    monkeypatch.setattr(after, "card_equipment", lambda _: after_count)
    monkeypatch.setattr(before, "visible_inventory_equipment", lambda: ((point, name),))
    monkeypatch.setattr(after, "visible_inventory_equipment", lambda: ())
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_a, **_k: setattr(state, "frame", after)
    inventory_frame(before, advanced=(point,) if has_icon else ())
    inventory_frame(after)
    if worn:
        loadout(world.war, before, fly, ("反重力皮靴",))
    assert world.war._run_autonomous_inventory_equip(before, b) is (after if accepted else before)
    assert world.auto.drag_mouse.call_count == int(accepted)


def test_firefly_final_can_start_a_two_card_upgrade_on_field():
    lineup = LINEUP
    fly = replace(CORE, name="流萤")
    fugue = replace(CER, name="忘归人", stars=1, equipment=0)
    state = board(slot("front", 0, fly), slot("back", 0, fugue), slot("bench", 0), slot("bench", 1),
                  lineup=lineup, stage="3-7", final_node="3-7", used=2, capacity=2, hp=3, gold=12, level=8)
    offer = policy.Offer("忘归人", 1, (0, 0), 0)
    assert policy.shop_purchase(state, (offer,)) == offer
    assert policy.shop_purchase(replace(state, gold=1), (offer,)) is None
    fly_offer = replace(offer, name="流萤", cost=2)
    assert policy.shop_purchase(state, (fly_offer,)) == fly_offer


def test_firefly_full_team_fills_front_with_dual_role_fugue():
    lineup = LINEUP
    firefly = slot("front", 0, policy.Unit("流萤", True, False, 2, True))
    fugue = slot("back", 0, policy.Unit("忘归人", True, True, 1))
    state = board(firefly, slot("front", 1), fugue, slot("back", 1), slot("bench", 0),
                  lineup=lineup, used=2, capacity=2, stage="1-9")
    assert policy.deployment(state) == ((fugue, state.slots[1]),)


def test_firefly_uses_environment_catalog_only(world):
    frame = page(Page.CHOICE, ("火药味", 460, 393), ("获得简易武装箱", 460, 483),
                 ("自由市场", 960, 393), ("获得简易装备时转换为集装箱", 960, 483),
                 ("连击概念股", 1460, 393), ("获得连击角色", 1460, 483), choice="投资环境")
    assert policy.FIREFLY_INVESTMENT_SCORES["自由市场"] == 5
    assert "自由市场" not in policy.FIREFLY_ENVIRONMENT_SCORES
    assert selected_card(world.war, frame).text == "火药味"


def test_firefly_compares_a_known_opening_with_a_random_environment(world):
    frame = page(Page.CHOICE, ("人才储备", 460, 393), ("开局补给替换为3个随机3费角色", 460, 483),
                 ("蓝海", 960, 393), ("随机投资环境，额外获得6金币", 960, 483),
                 ("群攻概念股", 1460, 393), ("获得群攻角色和初始简易装备", 1460, 483), choice="投资环境")
    assert selected_card(world.war, frame).text == "群攻概念股"


@pytest.mark.parametrize("selected,other", [(False, None), (True, "花团锦蔟")])
def test_firefly_halo_partial_title_and_confirmation_without_body(world, monkeypatch, selected, other):
    war = world.war
    holder = slot("front", 0, replace(CORE, name="流萤", stars=2))
    before = page(Page.HALO, ("从师", 420, 430), ("确认", 969, 954), ("免费刷新还剩2次", 958, 134),
                  *(((other, 1500, 430), ("刷新", 1460, 770)) if other else ()), stage="1-9", halo_gold=35,
                  halo_effect_selected=lambda i: i == 0 and selected,
                  halo_effect_texts=lambda: pytest.fail("不得读取光环正文"),
                  halo_options=lambda *_: pytest.fail("不得从正文评分"))
    after = page(Page.BOARD, stage="1-9", halo_preview=lambda: False)
    war.halo_candidate = task.HaloSelection("1-9", ((holder, None),), before.crop(ui.HALO_TARGET_FACE),
                                             board=board(holder, stage="1-9"), target=holder)
    monkeypatch.setattr(war, "_select_halo_target", lambda f: f)
    already_selected = selected

    def clicked(state, p):
        nonlocal selected
        if p == (420, 430):
            selected = True
        else:
            assert selected and p == (969, 954)
            state.frame = after

    state = drive(monkeypatch, world, before, on_click=clicked)
    assert war._run_autonomous_halo(before) is after
    assert war._halo_rereads == 5
    assert state.clicks == ([] if already_selected else [(Page.HALO, (420, 430))]) + [(Page.HALO, (969, 954))]
    assert war.autonomous_strategy.firefly_halo == "从师"


def test_firefly_empty_titles_do_not_switch_holders_or_click_blindly(world, monkeypatch):
    war = world.war
    holder = slot("front", 0, replace(CORE, name="流萤", stars=2))
    other = slot("back", 0, BAILU)
    f = page(Page.HALO, stage="1-9", halo_gold=35)
    war.halo_candidate = task.HaloSelection("1-9", ((holder, None), (other, None)), f.crop(ui.HALO_TARGET_FACE),
                                             board=board(holder, other, stage="1-9"), target=holder)
    monkeypatch.setattr(war, "_select_halo_target", lambda f: f)
    state = drive(monkeypatch, world, f)
    with pytest.raises(task.CurrencyWarsUnavailable, match="没有可安全授予的光环"):
        war._run_autonomous_halo(f)
    assert war._halo_rereads == 5 and not state.clicks and not war.halo_excluded


@pytest.mark.parametrize("change", ["title", "side", "face", "blank", "node", "pending"])
def test_catalog_halo_confirmation_checks_same_holder_title_column_and_receipt(world, monkeypatch, change):
    war = world.war
    title = "刷新视界·进阶"
    label = ("刷新视界" if change == "title" else "刷新视界 · 进阶", 1500 if change == "side" else 420, 430)
    before = page(Page.HALO, *(() if change == "blank" else (label,)), ("确认", 969, 954),
                  stage="2-6" if change == "node" else "2-7", halo_gold=35, halo_effect_selected=lambda _: True)
    face = before.crop(ui.HALO_TARGET_FACE).copy()
    if change == "face":
        face[:] = 255
    selection = task.HaloSelection("2-7", (), face)
    state = drive(monkeypatch, world, before)
    error = task.CurrencyWarsUnavailable if change == "pending" else task.CurrencyWarsActionUnready
    with pytest.raises(error):
        war._choose_catalog_halo(before, selection, 0, title, lambda f: f.page == Page.BOARD)
    assert state.clicks == ([(Page.HALO, (969, 954))] if change == "pending" else [])


@pytest.mark.parametrize("confirmed", [True, False])
def test_catalog_halo_refresh_bounded_receipt_and_new_review_budget(world, monkeypatch, confirmed):
    war = world.war
    before = page(Page.HALO, ("闭关", 420, 430), ("刷新", 468, 770), ("1刷新还剩6次", 958, 134),
                  stage="1-9", halo_gold=38)
    after = page(Page.HALO, ("前台专家", 420, 430), ("1刷新还剩5次", 958, 134), stage="1-9", halo_gold=37)
    holder = slot("front", 0, replace(CORE, name="流萤"))
    war.halo_candidate = task.HaloSelection("1-9", ((holder, None),), before.crop(ui.HALO_TARGET_FACE),
                                             board=board(holder, stage="1-9"), target=holder)
    reads = []

    def capture(state):
        if state.clicks:
            reads.append(world.now[0])
            if confirmed:
                state.frame = after

    state = drive(monkeypatch, world, before, after_capture=capture)
    war._review_halo(before, "1-9", lambda _: True)
    assert war._halo_rereads == 5
    if confirmed:
        assert war._refresh_halo(before, (1, 6)) is after
        assert len(reads) == 2
        war._review_halo(after, "1-9", lambda _: True)
        assert len(reads) == 7
    else:
        with pytest.raises(task.CurrencyWarsReceiptTimeout) as exc:
            war._refresh_halo(before, (1, 6))
        assert war._stop_halo_refresh("1-9", exc.value) is before
        assert ("1-9", "光环刷新") in war.deferred_operations
        war._review_halo(before, "1-9", lambda _: True)
        assert len(reads) == 5
    assert state.clicks == [(Page.HALO, (468, 770))]


def test_one_cost_promotion_uses_the_holder_of_the_observed_halo():
    frame = firefly_frame(CANVAS, labels(("一瞬提拔", 420, 430), ("1费角色进入战斗前升1星", 420, 520)))
    boothill = policy.Unit("波提欧", True, False, 1)
    for stars in (1, 2, 3):
        choice = probe_halos(frame, replace(boothill, stars=stars))
        assert choice == "一瞬提拔"
    for holder in (replace(boothill, stars=4), replace(boothill, name="流萤")):
        assert probe_halos(frame, holder) is None


def test_firefly_halo_checks_which_employee_can_trigger_action_advance():
    frame = firefly_frame(CANVAS, labels(("强化激素", 420, 430), ("该角色使我方角色行动提前后获得40%伤害增幅", 420, 520),
                                 ("虚弱猎手", 1500, 430), ("该角色在场时敌人造成的伤害降低", 1500, 520)))
    boothill = policy.Unit("波提欧", True, False, 2)
    assert probe_halos(frame, boothill) == "虚弱猎手"
    only_stimulant = firefly_frame(CANVAS, labels(("强化激素", 420, 430), ("该角色使我方角色行动提前后获得40%伤害增幅", 420, 520)))
    assert probe_halos(only_stimulant, boothill) is None
    assert probe_halos(only_stimulant, replace(boothill, name="花火")) == "强化激素"
    fly = replace(boothill, name="流萤")
    stars = firefly_frame(CANVAS, labels(("双数跃迁", 420, 430), ("2费角色进入战斗前临时升至3星", 420, 520),
                                 ("前台专家", 1500, 430), ("获得40%前台强度", 1500, 520)))
    assert probe_halos(stars, fly) == "双数跃迁"
    assert probe_halos(stars, replace(fly, stars=3)) == "前台专家"


@pytest.mark.parametrize("failure", [task.CurrencyWarsReadTimeout, task.CurrencyWarsReceiptTimeout])
def test_firefly_reports_equipment_navigation_failure(world, monkeypatch, failure):
    war = world.war
    team = board(lineup=LINEUP, stage="3-2")
    frame = page(Page.BOARD, stage=team.stage)
    attempt = Mock(side_effect=failure("装备推荐层未就绪"))
    monkeypatch.setattr(war, "_run_autonomous_inventory_equip", attempt)
    monkeypatch.setattr(war, "_stable_preparation", Mock(return_value=frame))
    if failure is task.CurrencyWarsReceiptTimeout:
        with pytest.raises(task.CurrencyWarsUnavailable, match="已派发"):
            war._execute_autonomous_prep(frame, team, cw.RunEquipAction())
    else:
        assert war._execute_autonomous_prep(frame, team, cw.RunEquipAction()) is frame
        assert (team.stage, "配装") in war.deferred_operations
    attempt.assert_called_once_with(frame, team, before_battle=False)


def test_firefly_last_copy_with_one_hp_and_a_full_bench():
    fly = policy.Unit("流萤", True, False, 2, True)
    one = replace(fly, stars=1)
    group = (slot("front", 0, fly), slot("front", 1, FILLER), slot("back", 0, BAILU),
             slot("bench", 0, fly), slot("bench", 1, one), slot("bench", 2, one))
    state = board(*group, lineup=LINEUP, stage="3-5", gold=5, hp=1,
                  level=8, capacity=3, used=3, exp=(6, 72))
    assert policy.should_refresh(state, 2, 3, experience_price=4)
    assert not policy.should_refresh(replace(state, gold=3), 2, 3, experience_price=4)
    offer = policy.Offer("流萤", 2, (400, 480), 0)
    assert policy.shop_purchase(replace(state, gold=3), (offer,), experience_price=4) == offer
    seven = replace(state, stage="3-1", level=7, exp=(0, 52), gold=59, hp=32,
                    slots=(*group[:-1], slot("bench", 2)))
    assert policy.should_buy_exp(seven, 4)
    assert not policy.should_refresh(seven, 2, 0, experience_price=4)


def test_firefly_replaces_combo_with_dahlia_at_full_capacity():
    lineup = LINEUP
    fly = policy.Unit("流萤", True, False, 2, True)
    hanya = policy.Unit("寒鸦", False, True, 2)
    dahlia = policy.Unit("大丽花", True, True, 1, True)
    state = board(slot("front", 0, fly), slot("back", 0, CER), slot("back", 1, BAILU),
                  slot("back", 2, hanya), slot("bench", 0, dahlia), slot("bench", 1),
                  lineup=lineup, stage="2-5", used=4, capacity=4)
    assert not policy.search_settled(state)
    moves = policy.deployment(state)
    assert moves[-1][0].unit == dahlia
    assert moves[0][0].unit.name in {"刻律德菈", "白露"}
    field = tuple(replace(s, unit=dahlia) if s == moves[0][0] else s for s in state.slots)
    assert policy.search_settled(replace(state, slots=field))
    assert not policy.search_settled(replace(state, slots=field, capacity=6))


def test_firefly_buys_second_break_before_combo_support():
    state = board(slot("front", 0, policy.Unit("流萤", True, False, 2)),
                  slot("back", 0, BAILU), slot("bench", 0), slot("bench", 1),
                  lineup=LINEUP, used=2, capacity=2)
    offers = tuple(policy.Offer(n, c, (0, 0), i) for i, (n, c) in
                   enumerate((("寒鸦", 4), ("波提欧", 1), ("刻律德菈", 1))))
    assert policy.shop_purchase(state, offers) == offers[1]


def test_firefly_keeps_last_sustain_and_core_while_adding_dahlia():
    fly = policy.Unit("流萤", True, False, 2, True)
    dahlia = policy.Unit("大丽花", True, True, 1, True)
    state = board(slot("front", 0, fly), slot("front", 1), slot("back", 0, CER),
                  slot("back", 1, BAILU), slot("bench", 0, dahlia), slot("bench", 1),
                  lineup=LINEUP, used=3, capacity=3, hp=13)
    moves = policy.deployment(state)
    assert moves[0][0].unit == CER
    assert moves[-1][0].unit == dahlia


def test_firefly_restores_sustain_without_breaking_active_bond():
    fly = policy.Unit("流萤", True, False, 2, True)
    fugue = policy.Unit("忘归人", True, True, 1)
    state = board(slot("front", 0, fly), slot("back", 0, fugue), slot("back", 1, CER),
                  slot("bench", 0, BAILU), slot("bench", 1),
                  lineup=LINEUP, used=3, capacity=3, hp=13)
    moves = policy.deployment(state)
    assert moves[0][0].unit == CER and moves[-1][0].unit == BAILU


def test_firefly_late_supports_follow_four_break_and_eight_capacity():
    units = (policy.Unit("流萤", True, False, 2), policy.Unit("波提欧", True, False, 2),
             policy.Unit("忘归人", True, True, 2), policy.Unit("大丽花", True, True, 2))
    state = board(*(slot("front", i, u) for i, u in enumerate(units[:2])),
                  *(slot("back", i, u) for i, u in enumerate(units[2:])),
                  lineup=LINEUP, capacity=8)
    blade = policy.Unit("千冶·刃", False, True, 1)
    hanya = policy.Unit("寒鸦", False, True, 1)
    assert policy.slot_priority(state, blade, "back") > policy.slot_priority(state, hanya, "back")
    early = replace(state, capacity=6)
    assert policy.slot_priority(early, blade, "back") < policy.slot_priority(early, hanya, "back")


def test_firefly_reward_advances_before_shop_exp_or_equipment(world, monkeypatch):
    war = world.war
    war.pointer_parked_stage = "2-6"
    war.shop_catalog = task.ShopCatalog("2-6", (), 0, 0)
    f = page(Page.BOARD, ("奖励", 1228, 91), stage="2-6")
    monkeypatch.setattr(war, "_settle_board", lambda frame: frame)
    monkeypatch.setattr(f, "halo_preview", lambda: False)
    final = page(Page.BATTLE, stage="2-6")
    advance = Mock(return_value=final)
    monkeypatch.setattr(war, "_advance_autonomous_board", advance)
    for method in ("_gather", "_run_autonomous_shop", "_buy_exp", "_run_autonomous_inventory_equip",
                   "_disassemble_authorized"):
        monkeypatch.setattr(war, method, Mock(side_effect=AssertionError(method)))
    checked = board(slot("front", 0, CORE), slot("back", 0, BAILU), stage="2-6", lineup=LINEUP)
    action = war.autonomous_strategy.decide_prep(cw.PrepSnapshot(
        checked, is_reward_node=True, advance_text="出战", cached_shop=war.shop_catalog))
    assert isinstance(action, cw.AdvanceBoardAction)
    assert war._execute_autonomous_prep(f, checked, action) is final
    advance.assert_called_once_with(f)


def test_xueyi_handoff_checks_one_bag_icon_and_waits_for_her_own_gear_slot(monkeypatch, world):
    snow = slot("front", 1, replace(CORE, name="雪衣", stars=1, equipment=0))
    team = board(snow, stage="3-4", used=1, capacity=1, lineup=LINEUP, firefly_full_set=True)
    point, item = (1844, 325), "杀红眼"
    before = page(Page.BOARD, stage=team.stage, capacity=(1, 1))
    pending = page(Page.BOARD, stage=team.stage, capacity=(1, 1))
    after = page(Page.BOARD, stage=team.stage, capacity=(1, 1))
    mark = np.full((35, 35, 3), 110, dtype=np.uint8)
    for f, count in ((before, 0), (pending, 0), (after, 1)):
        monkeypatch.setattr(f, "slot_occupied", lambda _: True)
        monkeypatch.setattr(f, "slot_portrait_matches", lambda *args: True)
        monkeypatch.setattr(f, "card_equipment", lambda _, count=count: count)
        monkeypatch.setattr(f, "inventory_item_mark", lambda p: mark if p == point else None)
    monkeypatch.setattr(before, "visible_inventory_equipment", lambda: ((point, item),))
    monkeypatch.setattr(pending, "visible_inventory_equipment", Mock(side_effect=AssertionError("整包扫描")))
    monkeypatch.setattr(after, "visible_inventory_equipment", lambda: ())

    def action(frame, locate, received, *args, **kwargs):
        assert locate(pending) == (point, snow.point)
        kwargs["before_drag"]()
        assert not received(pending)
        assert received(after)
        return after

    inventory_frame(before)
    inventory_frame(pending, bag=((point, item),))
    inventory_frame(after)
    monkeypatch.setattr(world.war, "_drag_to", action)
    equip = cw.EquipInventoryItemAction(snow, item, source_cell=point)
    assert world.war._equip_directed(before, team, equip, ()) is after


def emblem_board(team, item, *, refusal=False, equipped=None, consumed=False, same=True, breaks=1):
    entries = (("当前装备不符合穿戴条件", 960, 300),) if refusal else ()
    f = page(Page.BOARD, *entries, stage=team.stage, capacity=(team.used, team.capacity),
             active_break_count=breaks)
    f.visible_inventory_equipment = lambda: () if consumed else (((1844, 479), item),)
    f.slot_occupied = lambda _: True
    f.slot_portrait_matches = lambda *_: same
    f.card_equipment = lambda s: int(s == equipped)
    f.field_equipment = lambda s: (item,) if s == equipped else ()
    f.active_bond_count = lambda bond: breaks if bond == "击破" else None
    return inventory_frame(f)


@pytest.mark.parametrize("item", ["欢愉星徽", "小小巨人星徽", "击破星徽"])
@pytest.mark.parametrize("refusal", [True, False])
def test_firefly_emblem_reselects_once_after_confirmed_failure(monkeypatch, world, item, refusal):
    first = slot("back", 0, replace(CER, name="寒鸦", equipment=0))
    second = slot("back", 1, replace(BAILU, equipment=0))
    team = board(first, second, lineup=LINEUP)
    monkeypatch.setattr(policy, "deployment", lambda _: ())
    before = emblem_board(team, item)
    failed = emblem_board(team, item, refusal=refusal)
    accepted = emblem_board(team, item, equipped=second, consumed=True, breaks=2)
    state = drive(monkeypatch, world, before)
    targets = []

    def drag(src, dst, **kwargs):
        targets.append((round(dst[0] * 1920), round(dst[1] * 1080)))
        state.frame = failed if len(targets) <= (1 if refusal else 2) else accepted

    world.auto.drag_mouse.side_effect = drag
    failed_again = emblem_board(team, item, refusal=refusal)
    state_frames = iter((failed, failed_again))
    def observe(*, until=None):
        if len(targets) in (1, 2) and not refusal:
            state.frame = next(state_frames, failed_again if state.frame is failed else failed)
        world.war.frame = state.frame
        return state.frame
    monkeypatch.setattr(world.war, "_observe", observe)
    retry = world.war._run_autonomous_inventory_equip(before, team)
    assert retry in (failed, failed_again)
    assert world.war._run_autonomous_inventory_equip(retry, team) is accepted
    assert targets == [first.point] * (1 if refusal else 2) + [second.point]
    plan = world.war.autonomous_strategy.emblems
    assert not plan.eligible(team.stage, first, item, ())
    assert plan.eligible("2-1", first, item, ()) is (not refusal)
    assert plan.eligible(team.stage, second, item, ())
    world.war._reset_match_state()
    assert world.war.autonomous_strategy.emblems.eligible(team.stage, first, item, ())


@pytest.mark.parametrize("final", [True, False])
def test_firefly_emblem_excludes_native_duplicate_and_exhausted_targets(monkeypatch, world, final):
    item = "欢愉星徽"
    native = slot("front", 0, replace(CORE, name="火花"))
    duplicate = slot("back", 0, replace(BAILU, equipment=1))
    last = slot("back", 1, replace(CER, equipment=0))
    team = board(native, duplicate, last, lineup=LINEUP, used=3, stage="3-7" if final else "1-3")
    monkeypatch.setattr(policy, "deployment", lambda _: ())
    before = emblem_board(team, item, equipped=duplicate)
    failed = emblem_board(team, item, equipped=duplicate, refusal=True)
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *a, **kw: setattr(state, "frame", failed)
    team = replace(team, final_node="3-7")
    loadout(world.war, before, duplicate, (item,))
    equip = world.war._run_autonomous_inventory_equip
    assert equip(before, team) is failed
    assert equip(failed, team) is failed
    assert world.auto.drag_mouse.call_count == 1
    assert world.war.autonomous_strategy.emblems.conflicts == {("刻律德菈", item)}
    assert not world.war.autonomous_strategy.emblems.eligible(team.stage, last, "小小巨人星徽", ())


@pytest.mark.parametrize("change", ["星徽消失", "目标变化", "装备数变化", "击破人数未增加"])
def test_firefly_emblem_ambiguous_receipt_does_not_retarget(monkeypatch, world, change):
    first = slot("back", 0, replace(CER, name="寒鸦", equipment=0))
    second = slot("back", 1, replace(BAILU, equipment=0))
    team = board(first, second, lineup=LINEUP)
    item = "击破星徽" if change == "击破人数未增加" else "欢愉星徽"
    before = emblem_board(team, item)
    uncertain = emblem_board(team, item, consumed=change in ("星徽消失", "击破人数未增加"),
                             same=change != "目标变化",
                             equipped=first if change in ("装备数变化", "击破人数未增加") else None)
    monkeypatch.setattr(policy, "deployment", lambda _: ())
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *a, **kw: setattr(state, "frame", uncertain)
    if change == "击破人数未增加":
        assert world.war._run_autonomous_inventory_equip(before, team) is uncertain
        assert world.auto.drag_mouse.call_count == 1
        return
    with pytest.raises(task.CurrencyWarsUnavailable, match="结果未知") as exc:
        world.war._run_autonomous_inventory_equip(before, team)
    assert isinstance(exc.value.__cause__, task.CurrencyWarsReceiptTimeout)
    assert world.auto.drag_mouse.call_count == 1
    assert world.war.autonomous_strategy.emblems.eligible(team.stage, first, item, ())


def test_firefly_emblem_waits_for_late_receipt_despite_old_refusal(monkeypatch, world):
    notified = Mock(wraps=world.war.autonomous_strategy.record_equipment_progress)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_equipment_progress", notified)
    holder = slot("back", 0, replace(BAILU, equipment=0))
    team = board(holder, lineup=LINEUP, used=1)
    item = "欢愉星徽"
    before = emblem_board(team, item, refusal=True)
    after = emblem_board(team, item, equipped=holder, consumed=True)

    def observe(state):
        if world.now[0] >= 11:
            state.frame = after

    drive(monkeypatch, world, before, after_capture=observe)
    assert world.war._run_autonomous_inventory_equip(before, team) is after
    assert notified.call_args.args[0].action.slot == holder
    assert world.auto.drag_mouse.call_count == 1
    assert world.war.autonomous_strategy.emblems.eligible(team.stage, holder, item, ())


def test_firefly_emblem_one_unchanged_frame_is_not_a_rejection(monkeypatch, world):
    holder = slot("back", 0, replace(BAILU, equipment=0))
    team = board(holder, lineup=LINEUP, used=1)
    before = emblem_board(team, "欢愉星徽")

    def observe(state):
        if world.auto.drag_mouse.called:
            world.now[0] += 30

    drive(monkeypatch, world, before, after_capture=observe)
    with pytest.raises(task.CurrencyWarsUnavailable, match="结果未知") as exc:
        world.war._run_autonomous_inventory_equip(before, team)
    assert isinstance(exc.value.__cause__, task.CurrencyWarsReceiptTimeout)
    assert world.auto.drag_mouse.call_count == 1
    assert world.war.autonomous_strategy.emblems.eligible(team.stage, holder, "欢愉星徽", ())


@pytest.mark.parametrize("outcome", ["retry", "duplicate", "moved", "equipped", "timeout"])
def test_targeted_gear_retries_once_only_with_the_original_empty_slot(monkeypatch, world, outcome):
    healer = slot("back", 0, replace(BAILU, equipment=0))
    team = board(healer, stage="1-3", used=1, capacity=1, lineup=LINEUP)
    point, item = (1844, 325), "蓄能帆"
    bag = ((point, item),)
    if outcome == "duplicate":
        bag += (((1844, 402), item),)
    before, pending, after = (page(Page.BOARD, stage=team.stage, capacity=(1, 1)) for _ in range(3))
    for frame, count, items in ((before, 0, bag), (pending, int(outcome == "equipped"), bag), (after, 1, bag[1:])):
        monkeypatch.setattr(frame, "slot_occupied", lambda _: True)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *args: True)
        monkeypatch.setattr(frame, "card_equipment", lambda _, n=count: n)
        monkeypatch.setattr(frame, "inventory_item_mark", lambda _: None)
        monkeypatch.setattr(frame, "visible_inventory_equipment", lambda items=items: items)
    if outcome == "moved":
        monkeypatch.setattr(pending, "visible_inventory_equipment", lambda: (((1844, 402), item),))
    state = drive(monkeypatch, world, before)

    def drag(*args, **kwargs):
        state.frame = after if outcome in ("retry", "duplicate") and state.frame in (pending, repeated) else pending

    world.auto.drag_mouse.side_effect = drag
    for frame in (before, after, pending):
        inventory_frame(frame)
    repeated = inventory_frame(page(Page.BOARD, stage=team.stage, capacity=(1, 1)),
                               bag=pending.visible_inventory_equipment())
    repeated.slot_occupied = pending.slot_occupied
    repeated.slot_portrait_matches = pending.slot_portrait_matches
    repeated.card_equipment = pending.card_equipment

    def capture(*, until=None):
        if state.frame in (pending, repeated):
            state.frame = repeated if state.frame is pending else pending
        world.war.frame = state.frame
        return state.frame

    monkeypatch.setattr(world.war, "_observe", capture)
    action = cw.EquipInventoryItemAction(healer, item, source_cell=point, allow_retry_once=True)
    if outcome == "timeout":
        assert world.war._equip_directed(before, team, action, ()) in (pending, repeated)
        assert action.key in world.war.autonomous_equip_failed
    elif outcome in ("retry", "duplicate"):
        assert world.war._equip_directed(before, team, action, ()) is after
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="结果未知") as exc:
            world.war._equip_directed(before, team, action, ())
        assert isinstance(exc.value.__cause__, task.CurrencyWarsReceiptTimeout)
    assert world.auto.drag_mouse.call_count == (2 if outcome in ("retry", "duplicate", "timeout") else 1)


def test_refit_keeps_last_slot_for_craftable_second_boot(monkeypatch, world):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=2))
    b = board(fly, used=1, capacity=1, lineup=LINEUP)
    f = page(Page.BOARD, stage=b.stage)
    monkeypatch.setattr(f, "slot_occupied", lambda _: True)
    monkeypatch.setattr(f, "card_equipment", lambda _: 2)
    monkeypatch.setattr(f, "visible_inventory_equipment", lambda: (((1844, 248), "星航履"),
                                                       ((1844, 325), "轮滑鞋"), ((1844, 402), "轮滑鞋")))
    inventory_frame(f)
    snapshot = cw.InventoryEquipSnapshot(b, tuple(c.item for c in f.inventory_cells),
                                         ((fly.point, ("光速螺旋桨", "反重力皮靴")),),
                                         inventory_cells=f.inventory_cells)
    action = world.war.autonomous_strategy.decide_inventory_equip(snapshot)
    assert isinstance(action, cw.CraftEquipmentAction) and action.result == "反重力皮靴"
    world.auto.drag_mouse.assert_not_called()


def test_firefly_refit_compares_every_possible_unread_equipment_slot():
    firefly_refit_improves = policy.firefly_refit_improves
    goal = {"反重力皮靴"}
    assert firefly_refit_improves(("光速螺旋桨", "星航履", None), goal)
    assert not firefly_refit_improves(("光速螺旋桨", "反重力皮靴", None), goal)
    assert not firefly_refit_improves((None, None, None), goal)


def test_firefly_saves_skates_while_transition_units_hold_the_board():
    Equipment, EquipmentOption, equipment_order = policy.Equipment, policy.EquipmentOption, policy.equipment_order
    supporter = slot("back", 0, CER)
    b = board(slot("front", 0, CORE), supporter, lineup=LINEUP, final_node="3-7")
    craft = EquipmentOption(supporter, Equipment("电磁弹射器", ("和平手枪", "轮滑鞋")), ())
    finished_boot = EquipmentOption(supporter, Equipment("反重力皮靴"), ())
    finished_other = EquipmentOption(supporter, Equipment("电磁弹射器"), ())
    assert equipment_order(b, (craft, finished_boot, finished_other)) == (finished_other,)
    assert not equipment_order(replace(b, stage="3-7"), (craft,))


@pytest.mark.parametrize("healer_on_field", (False, True))
def test_firefly_opening_fields_one_sustain_even_if_three_dot_needs_all_seats(healer_on_field):
    kafka = policy.Unit("卡芙卡", True, False, 1, output=True)
    swan = policy.Unit("黑天鹅", False, True, 1)
    gui = policy.Unit("桂乃芬", False, True, 1)
    on_field, reserve = (BAILU, gui) if healer_on_field else (gui, BAILU)
    current = board(slot("front", 0, kafka), slot("back", 0, swan), slot("back", 1, on_field),
                    slot("bench", 0, reserve), slot("bench", 1), used=3, capacity=3, stage="1-6",
                    lineup=LINEUP)
    opening = settle_deployment(current)
    names = {s.unit.name for s in opening.field}
    assert names & opening.sustain == {"白露"}
    assert "卡芙卡" in names
    encounter = settle_deployment(replace(opening, stage="1-7"))
    assert any(s.unit == BAILU for s in encounter.field)


@pytest.mark.parametrize("support", ("忘归人", "大丽花"))
def test_two_star_firefly_keeps_boothill_and_both_opening_damage_bonds_until_room_for_support(support):
    current = board(slot("front", 0, replace(FILLER, name="灵砂")),
                    slot("front", 1, replace(FILLER, name="桂乃芬")),
                    slot("front", 2, replace(CORE, name="波提欧", stars=1)),
                    slot("front", 3, replace(CORE, name="流萤")),
                    slot("back", 0, FILLER), slot("back", 1),
                    slot("bench", 0, replace(CER, name=support)), slot("bench", 1),
                    used=5, capacity=5, stage="1-7", hp=59, consecutive_losses=3,
                    lineup=LINEUP)
    final = settle_deployment(current)
    field = {s.unit.name for s in final.field}
    assert {"流萤", "波提欧", "灵砂"} <= field
    assert {"群攻", "仙舟舰队", "击破"} <= set(policy.opening_bonds(field))
    assert any(s.zone == "front" and s.unit.name == "流萤" for s in final.field)
    expanded = settle_deployment(replace(final, capacity=6))
    assert field | {support} == {s.unit.name for s in expanded.field}


@pytest.mark.parametrize("charges", (1, 2))
def test_firefly_reclaims_sundays_bench_item_before_firefly_is_recruited(world, monkeypatch, charges):
    war = world.war
    sunday = slot("bench", 1, replace(SUNDAY, equipment=1))
    boothill = slot("front", 0, replace(CORE, name="波提欧", equipment=0))
    fugue = slot("back", 1, replace(CER, name="忘归人", equipment=0))
    b = board(sunday, boothill, fugue, stage="1-3", hp=84, used=2, capacity=2, lineup=LINEUP)
    frame = page(Page.BOARD, stage=b.stage)
    tool = (1844, 165)
    monkeypatch.setattr(frame, "disassembly_tool", lambda: tool)
    monkeypatch.setattr(frame, "wrench_charges", lambda _: charges)
    assert frame.disassembly_tool() == tool
    state = _p4_bag(b, gear=((sunday.point, ("武器大师",)),), charges=frame.wrench_charges(tool))
    action = war.autonomous_strategy.decide_inventory_equip(state)
    if charges == 2:
        assert isinstance(action, cw.DisassembleAction) and action.slot == sunday
        assert action.purpose == "reclaim" and action.min_charges <= charges
    else:
        assert isinstance(action, cw.SkipEquipAction)


def test_firefly_holds_support_equipment_while_filling_an_opening_slot(world, monkeypatch):
    sunday = slot("front", 0, replace(SUNDAY, equipment=0))
    bailu = slot("bench", 0, replace(BAILU, equipment=0))
    spare = slot("back", 0)
    b = board(sunday, bailu, spare, stage="1-3", used=1, capacity=2, lineup=LINEUP)
    frame = page(Page.BOARD, stage=b.stage)
    monkeypatch.setattr(frame, "visible_inventory_equipment", lambda: (((1820, 215), "武器大师"),))
    monkeypatch.setattr(policy, "deployment", lambda _: ((bailu, spare),))
    inventory_frame(frame)
    action = world.war.autonomous_strategy.decide_inventory_equip(
        cw.InventoryEquipSnapshot(b, ("武器大师",), inventory_cells=frame.inventory_cells))
    assert isinstance(action, cw.SkipEquipAction)
    send = world.auto.drag_mouse
    send.assert_not_called()


def test_firefly_buys_the_fourth_break_member_before_a_temporary_welt():
    field = (slot("front", 0, replace(CORE, name="波提欧")), slot("front", 1, replace(CER, name="灵砂")),
             slot("front", 2, replace(CER, name="绯英")), slot("back", 0, replace(CER, name="忘归人")),
             slot("back", 1, replace(CER, name="桂乃芬")))
    reserves = (slot("bench", 0, BAILU), slot("bench", 1, replace(CER, name="大丽花")),
                slot("bench", 2), slot("bench", 3), slot("bench", 4))
    b = board(*field, *reserves, lineup=LINEUP, used=5, capacity=5, level=5, hp=43, gold=27, stage="1-6")
    welt = policy.Offer("瓦尔特", 1, (300, 460), 2, True, True)
    rappa = policy.Offer("乱破", 3, (600, 460), 3, True, True)
    assert policy.shop_purchase(b, (welt, rappa)) == rappa


def test_firefly_adds_a_second_damage_bond_after_the_real_25_hp_loss():
    def member(zone, i, name, front, back, gear=0):
        return slot(zone, i, policy.Unit(name, front, back, 1, equipment=gear))
    b = board(member("front", 0, "波提欧", True, False), member("front", 1, "那刻夏", True, False),
              member("front", 2, "绯英", True, True), slot("front", 3),
              member("back", 0, "忘归人", False, True), member("back", 1, "白露", False, True, 1),
              slot("back", 2), slot("back", 3), member("bench", 0, "灵砂", True, True),
              member("bench", 1, "大丽花", True, True), *(slot("bench", i) for i in range(2, 8)),
              stage="1-4", used=5, capacity=5, level=5, exp=(0, 20), hp=59, gold=18,
              recent_loss=25, consecutive_losses=1, lineup=LINEUP)
    cloud = policy.Offer("云璃", 2, (330, 460), 1, False, True)
    gui = policy.Offer("桂乃芬", 1, (600, 460), 4, True, False)
    offers = (cloud, gui)
    assert policy.shop_purchase(b, offers) in offers
    assert policy.shop_purchase(replace(b, recent_loss=0, consecutive_losses=0), offers) is None
    assert policy.shop_purchase(replace(b, gold=0), offers) is None


def test_firefly_only_recovers_outsiders_and_replaced_duplicates():
    lineup = LINEUP
    fly = replace(CORE, name="流萤", equipment=1)
    upgraded = replace(CORE, name="大丽花", stars=2, equipment=2)
    sunday = slot("bench", 0, replace(SUNDAY, equipment=2))
    spare = slot("bench", 1, replace(upgraded, stars=1, equipment=1))
    protected = [replace(fly, stars=1), replace(BAILU, equipment=2), upgraded,
                 replace(FILLER, name="叽米", equipment=2), replace(FILLER, equipment=None)]
    b = board(slot("front", 0, fly), slot("back", 0, upgraded), spare, sunday,
              *(slot("bench", i + 2, u) for i, u in enumerate(protected)),
              replace(sunday, blocked=True), lineup=lineup, capacity=2)
    assert policy.retired_gear_holders(b) == (sunday, spare)
    assert not policy.retired_gear_holders(replace(b, used=1))
    assert not policy.retired_gear_holders(replace(b, lineup=OTHER_LINEUP))


@pytest.mark.parametrize(("name", "worn", "retained"), [("星期日", 1, 0), ("赛飞儿", 2, 1)])
def test_firefly_wrench_reclaims_only_detachable_gear_from_bench(monkeypatch, world, name, worn, retained):
    war = world.war
    holder = slot("bench", 0, replace(SUNDAY, name=name, equipment=worn))
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=2))
    b = board(fly, holder, stage="3-2", used=1, capacity=1, lineup=LINEUP)
    before, after = (page(Page.BOARD, stage=b.stage, capacity=(1, 1)) for _ in range(2))
    tool = (1844, 163)
    for frame in (before, after):
        monkeypatch.setattr(frame, "disassembly_tool", lambda: tool)
        monkeypatch.setattr(frame, "slot_occupied", lambda _: True)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *_: True)
        monkeypatch.setattr(frame, "card_stars", lambda s, **_: s.unit.stars)
    monkeypatch.setattr(before, "inventory_items", lambda: ())
    monkeypatch.setattr(after, "inventory_items", lambda: ((1844, 248),))
    monkeypatch.setattr(before, "card_equipment", lambda s: s.unit.equipment)
    monkeypatch.setattr(after, "card_equipment", lambda s: retained if s == holder else s.unit.equipment)
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_args, **_kwargs: setattr(state, "frame", after)
    gear = ("星航履",) + ("翻飞之币",) * retained
    before.wrench_charges = lambda _: 2
    inventory_frame(before, bag=())
    inventory_frame(after, bag=(((1844, 248), "星航履"),))
    loadout(war, before, holder, gear)
    snapshot = _p4_bag(b, gear=((holder.point, gear),), charges=2)
    strategy = war.autonomous_strategy
    if retained:
        coin_only = replace(holder, unit=replace(holder.unit, equipment=retained))
        assert isinstance(strategy.decide_inventory_equip(replace(
            snapshot, board=replace(b, slots=(fly, coin_only)), worn_gear=((holder.point, ("翻飞之币",)),))),
            cw.SkipEquipAction)
        world.auto.drag_mouse.assert_not_called()
    full = replace(fly, unit=replace(fly.unit, equipment=3))
    assert isinstance(strategy.decide_inventory_equip(replace(snapshot, board=replace(b, slots=(full, holder)))),
                      cw.SkipEquipAction)
    world.auto.drag_mouse.assert_not_called()
    action = strategy.decide_inventory_equip(snapshot)
    assert action.slot == holder and action.retained == ("翻飞之币",) * retained
    by_count = strategy.decide_inventory_equip(replace(snapshot, worn_gear=()))
    assert by_count.slot == holder and by_count.inherit_to is None
    assert war._disassemble_authorized(before, b, action) is after
    assert isinstance(strategy.decide_inventory_equip(snapshot), cw.SkipEquipAction)
    world.auto.drag_mouse.assert_called_once()


def test_firefly_level_six_natural_copies_and_savings_for_last_pair():
    lineup = LINEUP
    fly = policy.Unit("流萤", True, False, 2, True)
    fugue = policy.Unit("忘归人", True, True, 2)
    state = board(slot("front", 0, fly), slot("back", 0, fugue), slot("bench", 0, fly),
                  slot("bench", 1, replace(fly, stars=1)), slot("bench", 2), slot("bench", 3),
                  lineup=lineup, stage="2-4", level=6, gold=34, hp=80, used=2, capacity=2)
    offer = policy.Offer("流萤", 2, (900, 800), 0)
    assert policy.shop_purchase(state, (offer,)) == offer
    assert not policy.should_refresh(state, 2, 0)
    assert policy.should_refresh(replace(state, gold=54), 2, 0)  # 自然货架缺生存，有预算时补战力
    assert not policy.should_refresh(state, 2, 4)
    assert not policy.should_refresh(replace(state, gold=33), 2, 0)
    assert policy.shop_purchase(replace(state, gold=2), (offer,)) == offer
    assert not policy.should_refresh(replace(state, slots=tuple(s for s in state.slots
                                   if s.zone != "bench" or s.index != 1)), 2, 0)


def test_plane_two_levels_even_after_natural_seventh_firefly_copy():
    fly = replace(CORE, name="流萤", stars=2)
    field = (slot("front", 0, fly), slot("front", 1, replace(FILLER, name="波提欧")),
             slot("front", 2, replace(FILLER, name="花火")), slot("back", 0, BAILU),
             slot("back", 1, replace(CER, name="忘归人")), slot("back", 2, replace(CER, name="大丽花")))
    seats = (*field, slot("back", 3), slot("bench", 0, fly), slot("bench", 1), slot("bench", 2))
    state = board(*seats, stage="2-4", level=6, used=6, capacity=6, exp=(20, 40),
                  gold=70, hp=80, lineup=LINEUP)
    assert policy.should_buy_exp(state, 4)
    assert not policy.should_buy_exp(replace(state, gold=19), 4)
    assert not policy.should_refresh(replace(state, gold=19), 2, 0, experience_price=4)
    assert policy.should_refresh(replace(state, gold=19), 0, 0, experience_price=4)
    assert policy.should_buy_exp(replace(state, recent_loss=10), 4)
    assert policy.should_buy_exp(replace(state, slots=(*seats[:-1], slot("bench", 2, occupied=True))), 4)
    offer = policy.Offer("流萤", 2, (900, 800), 0)
    assert policy.shop_purchase(state, (offer,), experience_price=4) == offer

    close = replace(state, slots=(*seats[:-2], slot("bench", 1, replace(fly, stars=1)),
                                  slot("bench", 2), slot("bench", 3)))
    assert policy.should_buy_exp(close, 4)
    assert not policy.should_refresh(replace(close, gold=54), 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(close, gold=53), 2, 0, experience_price=4)


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
@pytest.mark.parametrize(("kind", "icon"), (("员工投影仪", "projector"), ("完美投影仪", "projector2"), ("好运令牌", "token")))
def test_firefly_consumable_inventory_icons(frame_type, kind, icon):
    image = CANVAS.copy()
    glyph = Image.open(f"assets/images/share/aglaea/{icon}.png")
    image.paste(glyph, (1745, 143))
    assert frame_type(image, ()).consumable_positions == {kind: (1745 + glyph.width // 2, 143 + glyph.height // 2)}
    assert not frame_type(CANVAS, ()).consumable_positions


def test_firefly_projectors_respect_cost_bench_and_merge():
    lineup = LINEUP
    fly = slot("front", 0, replace(CORE, name="流萤", stars=2, cost=2, equipment=3))
    support = slot("back", 0, replace(BAILU, name="大丽花", cost=4, equipment=1))
    pair = slot("bench", 0, support.unit)
    b = board(fly, support, pair, slot("bench", 1), lineup=lineup, stage="2-1")
    assert policy.firefly_tool_target(replace(b, stage="1-9"), "完美投影仪") is None
    assert policy.firefly_tool_target(b, "员工投影仪") == fly
    assert policy.firefly_tool_target(b, "完美投影仪") == support
    assert policy.firefly_tool_target(b, "好运令牌") == support
    full = replace(b, slots=b.slots[:-1])
    assert policy.firefly_tool_target(full, "员工投影仪") is None
    assert policy.firefly_tool_target(full, "完美投影仪") == support
    assert policy.firefly_tool_target(replace(b, lineup=None), "好运令牌") is None


@pytest.mark.parametrize("outcome", ["merge", "twice", "unreadable", "timeout", "late_count"])
def test_firefly_projector_replans_only_unsent_drag(monkeypatch, world, outcome):
    war = world.war
    kind = "员工投影仪"
    unit = replace(CORE, name="流萤", stars=1, cost=2, equipment=0)
    fly = slot("front", 0, unit)
    b = board(fly, slot("bench", 0, unit), slot("bench", 1), used=1, capacity=1, lineup=LINEUP)
    merged = replace(b, slots=(replace(fly, unit=replace(unit, stars=2)), slot("bench", 0), slot("bench", 1)))
    key = b.stage, kind
    point = (1766, 163)
    shop = page(Page.SHOP, stage=b.stage)
    readings = Mock(return_value=None if outcome == "unreadable" else 1)
    if outcome == "late_count":
        readings.side_effect = [None, None, 1, 1]

    def observe(team):
        f = page(Page.BOARD, stage=team.stage, capacity=(1, 1), employee_projectors=(),
                 consumable_positions={kind: point} if team is b else {}, good_fortune_tokens=(),
                 locked_bench_slots=set(), black_hole_slots=set(), slot_portrait_matches=lambda *_: True)
        f._projector_charges = readings
        f.slot_occupied = lambda p: any(s.point == p and s.unit for s in team.slots)
        f.card_stars = lambda s, **kw: next(q.unit.stars for q in team.slots if q.point == s.point)
        return f

    before, after = observe(b), observe(merged)
    state = drive(monkeypatch, world, shop)
    def plan(frame):
        return war.autonomous_strategy.decide_prep(_p4_prep(b, consumables=frame.s2_consumables))
    if outcome in ("late_count", "unreadable"):
        for _ in range(2):
            assert not isinstance(plan(before), cw.UseConsumableAction)
            before = observe(b)
        if outcome == "unreadable":
            assert not isinstance(plan(before), cw.UseConsumableAction)
            assert readings.call_count == 3
            world.auto.drag_mouse.assert_not_called()
            return
    action = plan(before)
    assert action == cw.UseConsumableAction(kind, fly)
    monkeypatch.setattr(war, "_stable_preparation", Mock(return_value=before))
    assert war._execute_autonomous_prep(before, b, action) is before
    world.auto.drag_mouse.assert_not_called()
    assert key in war._projector_replans and key not in war._pending_consumables
    fresh = observe(b)
    state.frame = shop if outcome == "twice" else fresh
    if outcome in ("merge", "late_count"):
        world.auto.drag_mouse.side_effect = lambda *a, **k: setattr(state, "frame", after)
        assert war._execute_autonomous_prep(fresh, b, action) is after
        assert key not in war._pending_consumables
    else:
        assert war._execute_autonomous_prep(fresh, b, action) is before
        assert key in war.deferred_operations and key not in war._pending_consumables
        with pytest.raises(task.CurrencyWarsUnavailable):
            war._use_autonomous_consumable(fresh, b, action)
    assert world.auto.drag_mouse.call_count == int(outcome in ("merge", "late_count", "timeout"))
    war._reset_match_state()
    assert not war._projector_replans and not war._pending_consumables


@pytest.mark.parametrize("receipt", ("merge", "ambiguous", "token", "token_worn", "token_missing"))
def test_firefly_consumable_drag_and_receipt(monkeypatch, world, receipt):
    notified = Mock(wraps=world.war.autonomous_strategy.record_equipment_reward)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_equipment_reward", notified)
    war = world.war
    token = receipt.startswith("token")
    kind = "好运令牌" if token else "员工投影仪"
    unit = replace(CORE, name="流萤", stars=1, cost=2, equipment=2 if receipt in ("token_worn", "token_missing") else 0)
    fly = slot("front", 0, unit)
    b = board(fly, slot("bench", 0, unit), slot("bench", 1), used=1, capacity=1, lineup=LINEUP)
    merged = replace(b, slots=(replace(fly, unit=replace(unit, stars=2)), slot("bench", 0), slot("bench", 1)))
    point = (1766, 163)
    before = page(Page.BOARD, stage=b.stage, capacity=(1, 1), consumable_positions={kind: point})
    after = page(Page.BOARD, stage=b.stage, capacity=(1, 1), consumable_positions={})
    inventory_frame(before, bag=())
    reward = (((1844, 248), "反重力皮靴"),)
    inventory_frame(after, bag=reward if token and receipt != "token_missing" else ())
    actual = merged if receipt == "merge" else b
    for f, team in ((before, b), (after, actual)):
        f.locked_bench_slots = f.black_hole_slots = set()
        f.slot_occupied = lambda p, team=team: any(q.point == p and q.unit for q in team.slots)
        f.slot_portrait_matches = lambda *_: True
        f.card_equipment = lambda _: unit.equipment
        f.card_stars = lambda s, team=team, **kw: next(q.unit.stars for q in team.slots if q.point == s.point)
    before.s2_consumables = ((cw.Consumable(kind, point, None), cw.Consumable(kind, (1810, 163), None))
                             if token else (cw.Consumable(kind, point, 1),))
    after.s2_consumables = ()
    choose = page(Page.CHOICE, ("星航履", 593, 325), ("反重力皮靴", 1464, 325), ("光速螺旋桨", 883, 325),
                  ("确认", 960, 980), choice=ui.EQUIPMENT_REWARD)
    war.last_board = b
    if receipt == "token_worn":
        loadout(war, before, fly, ("反重力皮靴", "光速螺旋桨"))
    state = drive(monkeypatch, world, before, on_click=lambda state, _: setattr(state, "frame", after))
    world.auto.drag_mouse.side_effect = lambda *_a, **_k: setattr(state, "frame", choose if token else after)
    if not token:
        war._verify_board_stars(before, b)
    action = war.autonomous_strategy.decide_prep(_p4_prep(b, consumables=before.s2_consumables))
    assert action == cw.UseConsumableAction(kind, fly)
    if receipt == "ambiguous":
        monkeypatch.setattr(war, "_stable_preparation", Mock(return_value=after))
        assert war._execute_autonomous_prep(before, b, action) is after
        assert (b.stage, kind) in war.deferred_operations
        with pytest.raises(task.CurrencyWarsUnavailable):
            war._use_autonomous_consumable(before, b, action)
    elif token:
        assert war._use_autonomous_consumable(before, b, action) is choose
        assert kind not in war.autonomous_strategy.consumed
        assert war._run_autonomous_dialog(choose) is after
        assert (kind in war.autonomous_strategy.consumed) == (receipt != "token_missing")
        assert (Page.CHOICE, (1464, 325)) in state.clicks
        if receipt == "token_missing":
            assert (b.stage, kind) in war.deferred_operations
            notified.assert_not_called()
            assert kind not in war._autonomous_deferred("3-8")
            with pytest.raises(task.CurrencyWarsUnavailable):
                war._use_autonomous_consumable(before, b, action)
        else:
            notified.assert_called_once_with(("反重力皮靴",))
    else:
        assert war._use_autonomous_consumable(before, b, action) is after
    assert (b.stage, kind) not in war._pending_consumables
    if not token:
        assert war.confirmed_copies == {"流萤": 3 if receipt == "merge" else 2}
    world.auto.drag_mouse.assert_called_once()


@pytest.mark.parametrize("wrench,reward", [(True, False), (False, False), (True, True)])
def test_firefly_assigns_spare_finished_items_in_one_loop(monkeypatch, world, wrench, reward):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=1))
    support = slot("back", 0, replace(BAILU, equipment=0))
    b = board(fly, support, stage="2-3", used=2, capacity=2, lineup=LINEUP)
    items = (((1766, 325), "火力风暴潮"), ((1766, 248), "杀红眼"), ((1844, 248), "折叠小刀"))
    frames = [page(Page.BOARD, stage=b.stage, capacity=(2, 2), active_reward_node=reward) for _ in range(3)]
    for n, f in enumerate(frames):
        monkeypatch.setattr(f, "visible_inventory_equipment", lambda n=n: items[n:])
        monkeypatch.setattr(f, "disassembly_tool", lambda: (1844, 163) if wrench else None)
        monkeypatch.setattr(f, "slot_occupied", lambda _: True)
        monkeypatch.setattr(f, "slot_portrait_matches", lambda *_: True)
        def count(s, n=n):
            if s.point == fly.point:
                return 1 + n if wrench else 1 + min(n, 1)
            return int(not wrench and n == 2)
        monkeypatch.setattr(f, "card_equipment", count)
        f.wrench_charges = lambda _: 1 if wrench else None
        inventory_frame(f)
    recommended = Mock(side_effect=lambda f, *_a, **_k: f)
    monkeypatch.setattr(world.war, "_equip_team", recommended)
    state = drive(monkeypatch, world, frames[0])
    def drag(src, dst, **_args):
        assert src in ((1766/1920, 325/1080), (1766/1920, 248/1080))
        target = fly if wrench or state.frame is frames[0] else support
        assert dst == (target.point[0]/1920, target.point[1]/1080)
        state.frame = frames[frames.index(state.frame) + 1]
    world.auto.drag_mouse.side_effect = drag
    # 没有扳手时，第二件按原策略交给其他队员，不给流萤占临时装备位。
    loadout(world.war, frames[0], fly, ("反螺旋舞步",))
    record = Mock(wraps=world.war.autonomous_strategy.record_equipment_progress)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_equipment_progress", record)
    current = world.war._run_autonomous_inventory_equip(frames[0], b)
    assert [call.args[0].action.item for call in record.call_args_list] == ["火力风暴潮", "杀红眼"]
    if not wrench:
        holder = replace(fly, unit=replace(fly.unit, equipment=2))
        team = replace(b, slots=(holder, support))
        gear = ((fly.point, ("反螺旋舞步", "火力风暴潮")),)
        bag = _p4_bag(team, ("杀红眼", "折叠小刀"), gear)
        assert policy._FireflyGear(world.war.autonomous_strategy, team, bag)._core() is None
    assert current is frames[2]
    assert world.auto.drag_mouse.call_count == 2
    assert record.call_args.args[0].action.slot.point == (fly if wrench else support).point
    recommended.assert_not_called()


@pytest.mark.parametrize("worn, goal, refit", [
    (("光速螺旋桨", "反重力皮靴", "杀红眼"), "反重力皮靴", True),
    (("反重力皮靴", "杀红眼", "火力风暴潮"), "光速螺旋桨", True),
    (("光速螺旋桨", "反重力皮靴", "星航履"), "反重力皮靴", True),
    (("光速螺旋桨", "反重力皮靴", "反重力皮靴"), "星航履", False),
    (("光速螺旋桨", "反重力皮靴", "杀红眼"), "光速螺旋桨", False),
    (("光速螺旋桨", None, None), ("轮滑鞋", "轮滑鞋"), True),
    (("光速螺旋桨", None, None), ("轮滑鞋",), False),
    (("反重力皮靴", "星航履", "火力风暴潮"), ("轮滑鞋", "以太钻头"), True),
    (("光速螺旋桨", "反重力皮靴", "星航履"), ("轮滑鞋", "轮滑鞋"), True),
])
def test_firefly_refit_only_for_real_improvement(monkeypatch, world, worn, goal, refit):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    b = board(fly, stage="2-4", used=1, capacity=1, lineup=LINEUP)
    strategy = war.autonomous_strategy
    bag = (goal,) if isinstance(goal, str) else goal
    product = goal if isinstance(goal, str) else "反重力皮靴" if len(set(goal)) == 1 else "光速螺旋桨"
    assert policy.firefly_refit_improves(worn, {product} if len(bag) == 2 else set(bag),
                                         temporary=None in worn) == refit
    if None in worn:
        assert isinstance(strategy.decide_inventory_equip(_p4_bag(b, bag, ((fly.point, worn),), 1)), cw.SkipEquipAction)
        worn = tuple(item or "杀红眼" for item in worn)
    action = strategy.decide_inventory_equip(_p4_bag(b, bag, ((fly.point, worn),), 1))
    if not refit:
        assert isinstance(action, cw.SkipEquipAction)
        return
    assert action.same_owner_refit and action.slot == action.replacement == fly and action.expected_worn == worn
    strategy.record_equipment_progress(cw.EquipmentReceipt(b.stage, action, gained=worn))
    bare = replace(fly, unit=replace(fly.unit, equipment=0))
    b = replace(b, slots=(bare,))
    next_action = strategy.decide_inventory_equip(_p4_bag(b, bag))
    if len(bag) == 2:
        assert isinstance(next_action, cw.CraftEquipmentAction) and next_action.result == product
        assert set(next_action.ingredients) == set(bag)
        next_action = strategy.decide_inventory_equip(_p4_bag(b, (product,)))
    assert next_action.slot == bare and next_action.item == product and next_action.same_owner_refit


def test_firefly_crafts_after_last_wrench_and_leaves_other_slots_open(monkeypatch, world):
    strategy = world.war.autonomous_strategy
    fly = _p4_slot("front", 0, "流萤", equipment=3)
    b = _p4_board(fly, stage="3-2")
    pair = ("轮滑鞋", "轮滑鞋")
    ambiguous = _p4_bag(b, pair, ((fly.point, (None, None, "光速螺旋桨")),), 1)
    assert isinstance(strategy.decide_inventory_equip(ambiguous), cw.SkipEquipAction)
    worn = ("杀红眼", "星航履", "光速螺旋桨")
    take_off = strategy.decide_inventory_equip(replace(ambiguous, worn_gear=((fly.point, worn),)))
    assert take_off.slot == fly and take_off.same_owner_refit and take_off.min_charges == 1
    strategy.record_equipment_progress(cw.EquipmentReceipt(b.stage, take_off, gained=worn))
    bare = replace(fly, unit=replace(fly.unit, equipment=0))
    b = replace(b, slots=(bare,))
    empty = _p4_bag(b, pair)
    craft = strategy.decide_inventory_equip(empty)
    assert craft.result == "反重力皮靴" and craft.source_cells == tuple(c.point for c in empty.inventory_cells)
    equip = strategy.decide_inventory_equip(_p4_bag(b, ("反重力皮靴",)))
    assert equip.slot == bare and equip.item == "反重力皮靴"
    assert isinstance(strategy.decide_inventory_equip(_p4_bag(b, ("杀红眼",))), cw.SkipEquipAction)
    world.auto.click_element_with_pos.assert_not_called()


def _refit_after_boot(world, *, partial=False):
    strategy = world.war.autonomous_strategy
    fly = _p4_slot("front", 0, "流萤", equipment=3)
    team = _p4_board(fly, _p4_slot("bench", 0, "流萤", stars=1), stage="2-4")
    worn = ("光速螺旋桨", "武器大师", "幻造巨铠")
    action = strategy.decide_inventory_equip(_p4_bag(team, ("轮滑鞋", "轮滑鞋"), ((fly.point, worn),), 1))
    assert action.same_owner_refit and strategy.core_refit is None
    strategy.record_equipment_progress(cw.EquipmentReceipt(team.stage, action, gained=worn[:2] if partial else worn))
    fly = replace(fly, unit=replace(fly.unit, equipment=1))
    team = replace(team, slots=(fly, team.slots[1]))
    bag = _p4_bag(team, worn, ((fly.point, ("反重力皮靴",)),))
    return strategy, fly, team, bag


def test_core_refit_authority_requires_same_owner_complete_receipt_and_node(world):
    strategy, fly, team, bag = _refit_after_boot(world)
    assert set(strategy.core_refit.required) == policy.FIREFLY_CORE_GEAR
    prep = _p4_prep(team, equip_done=True, inventory_items=bag.inventory, worn_gear=bag.worn_gear)
    assert strategy.decide_prep(prep) == cw.RunEquipAction()
    action = strategy.decide_inventory_equip(bag)
    assert action.slot == fly and action.item == "光速螺旋桨" and action.unsent_reviews == 5
    assert not strategy.decide_battle(team, returned_to_prep=True).blocked
    moved = replace(fly, point=(999, 405))
    shifted = _p4_bag(replace(team, slots=(moved,)), bag.inventory, ((moved.point, ("反重力皮靴",)),))
    assert not strategy.decide_inventory_equip(shifted).unsent_reviews
    assert strategy.core_refit is None
    strategy.reset_match()
    strategy, _, _, bag = _refit_after_boot(world, partial=True)
    assert not strategy.decide_inventory_equip(bag).unsent_reviews
    strategy.reset_match()
    strategy, _, team, bag = _refit_after_boot(world)
    assert not strategy.decide_inventory_equip(replace(bag, board=replace(team, stage="2-5"))).unsent_reviews


@pytest.mark.parametrize("success_at", [1, 5, None])
def test_core_refit_only_retries_unsent_and_reauthorizes_changed_cell(world, monkeypatch, success_at):
    strategy, fly, team, bag = _refit_after_boot(world)
    war = world.war
    target = strategy.decide_inventory_equip(bag)
    a, b = (1844, 325), (1766, 402)
    worn = ("反重力皮靴",)

    def view(origin):
        f = page(Page.BOARD, stage=team.stage, capacity=(1, 1), s2_consumables=(),
                 slot_occupied=lambda _: True, slot_portrait_matches=lambda *_: True,
                 card_equipment=lambda _: 1 if origin else 2, disassembly_tool=lambda: None,
                 smelting_furnace=None, black_hole_slots=set(), locked_bench_slots=set(),
                 same_inventory_item=lambda *_: True, gear_icon_marks=lambda _, n: ("新图标",) * n,
                 worn_icons_match=lambda _, current, saved: current == saved)
        return inventory_frame(f, bag=((origin, target.item),) if origin else ())

    initial, moved, applied = view(a), view(b), view(None)
    state = drive(monkeypatch, world, initial)
    war._remember_autonomous_worn(fly, worn)
    war._gear_marks[fly.point] = ("旧图标",)
    attempts, drags = [], []
    issues = Mock()
    monkeypatch.setattr(war._run_log, "issue", issues)

    def inspect(frame, slot):
        assert slot == fly
        attempts.append(war._run_log.review)
        state.frame = moved
        war.frame = view(b)
        return war.frame, worn if len(attempts) == success_at else None

    def drag(frame, start, end, *, before_drag, mark_sent, **kwargs):
        drags.append((start, end))
        mark_sent()
        before_drag()
        state.frame = applied
        return True

    monkeypatch.setattr(war, "_inspect_slot_gear", inspect)
    monkeypatch.setattr(war, "_drag", drag)
    result = war._run_autonomous_inventory_equip(initial, team)
    assert attempts == list(range(1, (success_at or 5) + 1))
    assert war._run_log.review == 0
    failures = [c.kwargs["attempt"] for c in issues.call_args_list if c.args[0] == "回穿未派发"]
    assert failures == list(range(success_at or 6))
    if success_at:
        assert result is applied and drags == [(b, fly.point)]
        assert war.autonomous_worn_gear[fly.point, "流萤", fly.unit.stars] == (*worn, "光速螺旋桨")
    else:
        assert not drags and result is war.frame
        assert target.key in war._unavailable_equipment(team.stage, ((a, target.item),))
        war._retry_autonomous_item_actions()
        assert war._run_autonomous_inventory_equip(moved, team) is moved
        assert len(attempts) == 5 and not drags
        assert not strategy.core_refit and not strategy.decide_battle(team, returned_to_prep=True).blocked


def test_firefly_reserves_last_wrench_for_core(monkeypatch, world):
    b = board(slot("front", 0, replace(CORE, name="流萤", equipment=3)),
              lineup=LINEUP, stage="2-4", final_node="3-7")
    worn = ((b.slots[0].point, ("光速螺旋桨", "星航履", "杀红眼")),)
    for charges, expected in ((1, True), (2, False), (None, True)):
        gear = policy._FireflyGear(world.war.autonomous_strategy, b, _p4_bag(b, gear=worn, charges=charges))
        assert (gear._keep_wrench() and gear.charges <= 1) == expected


def test_firefly_wrench_refit_verifies_full_card_and_returned_inventory(monkeypatch, world):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    b = board(fly, used=1, capacity=1, stage="2-4", lineup=LINEUP)
    tool = (1844, 163)
    before, after = (page(Page.BOARD, stage=b.stage, capacity=(1, 1)) for _ in range(2))
    for f in (before, after):
        monkeypatch.setattr(f, "slot_occupied", lambda _: True)
        monkeypatch.setattr(f, "slot_portrait_matches", lambda *_: True)
        monkeypatch.setattr(f, "card_stars", lambda s, **_: s.unit.stars)
        monkeypatch.setattr(f, "disassembly_tool", lambda: tool)
    monkeypatch.setattr(before, "card_equipment", lambda _: 3)
    monkeypatch.setattr(after, "card_equipment", lambda _: 0)
    monkeypatch.setattr(before, "inventory_items", lambda: ((1844,248),))
    monkeypatch.setattr(after, "inventory_items", lambda: ((1844,248), (1844,325), (1844,402), (1844,479)))
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_a, **_k: setattr(state, "frame", after)
    gear = ("火力风暴潮", "星航履", "杀红眼")
    before.wrench_charges = lambda _: 1
    inventory_frame(before, bag=tuple(zip(before.inventory_items(), ("反重力皮靴",))))
    inventory_frame(after, bag=tuple(zip(after.inventory_items(), ("反重力皮靴", *gear))))
    loadout(war, before, fly, gear)
    action = war.autonomous_strategy.decide_inventory_equip(_p4_bag(b, ("反重力皮靴",), ((fly.point, gear),), 1))
    assert action.same_owner_refit and action.slot == action.replacement == fly
    assert war._disassemble_authorized(before, b, action) is after
    world.auto.drag_mouse.assert_called_once()
    assert b.core in war.autonomous_strategy.disassembled


def test_firefly_missing_core_keeps_roll_budget_before_filler_level_six():
    lineup = LINEUP
    boothill = slot("front", 0, replace(CORE, name="波提欧", stars=1))
    healer = slot("back", 0, replace(BAILU, name="灵砂"))
    filler = slot("bench", 0, replace(FILLER, name="烛光璀璨"))
    b = board(boothill, healer, filler, slot("bench", 1), slot("bench", 2), slot("back", 1),
              *(slot("front", i, replace(FILLER, name=n)) for i,n in enumerate(("托帕&账账","桂乃芬","花火"), 1)), lineup=lineup,
              stage="1-4", used=5, capacity=5, level=5, hp=75, gold=28, exp=(4, 20))
    assert not policy.should_buy_exp(b, 4)
    assert "仙舟舰队" in policy.opening_bonds({s.unit.name for s in b.field if s.unit})
    assert not policy.should_refresh(b, 3, 0, experience_price=4)
    weak = replace(b, slots=tuple(replace(s, unit=replace(s.unit, name="虎克"))
                                  if s.unit and s.unit.name == "桂乃芬" else s for s in b.slots))
    assert policy.should_refresh(weak, 3, 0, experience_price=4)
    assert not policy.should_refresh(b, 3, 1, experience_price=4)
    assert not policy.should_refresh(replace(b, gold=18), 3, 0, experience_price=4)
    danger = replace(b, hp=47, gold=13, stage="1-7", level=6, exp=(4, 40))
    assert policy.should_refresh(danger, 3, 1, experience_price=4)
    assert not policy.should_refresh(replace(danger, gold=4), 3, 1, experience_price=4)
    assert policy.should_refresh(danger, 3, 32, experience_price=4)
    fugue = replace(filler, unit=replace(filler.unit, name="忘归人"))
    assert not policy.should_buy_exp(replace(b, gold=70, slots=(boothill, healer, fugue, *b.slots[3:])), 4)


@pytest.mark.parametrize("stage", ("1-1", "1-5", "1-9", "2-1"))
@pytest.mark.parametrize("stars", (1, 2))
def test_firefly_team_duplicates_wait_until_second_plane(stage, stars):
    ally = replace(FILLER, name="波提欧", stars=1)
    fly = replace(CORE, name="流萤", stars=1)
    b = board(slot("front", 0, ally), slot("front", 1, fly), slot("bench", 0, ally),
              slot("bench", 1), slot("bench", 2), stage=stage, gold=70,
              lineup=LINEUP)
    card = policy.Offer("波提欧", 3 if stars == 2 else 1, (0, 0), 0, stars=stars)
    assert policy.shop_purchase(b, (card,)) == (card if stage == "2-1" else None)
    main = policy.Offer("流萤", 2, (0, 0), 0, front=True)
    assert policy.shop_purchase(b, (main,)) == main


DAHLIA = policy.Offer("大丽花", 3, (800, 194), 1)


def dahlia_team(*stars, firefly=2, empty=3, **changes):
    """六人口四击破，第一张大丽花在场，后续同名卡在候补。"""
    fly = slot("front", 0, replace(CORE, name="流萤", stars=firefly))
    other = [slot("front", 1, replace(CORE, name="波提欧")), slot("front", 2, replace(CORE, name="花火")),
             slot("back", 0, replace(CER, name="忘归人", stars=2)), slot("back", 1, replace(BAILU, stars=2))]
    flower = replace(FILLER, name="大丽花", cost=3, equipment=0)
    field = slot("back", 2, replace(flower, stars=stars[0]) if stars else replace(CER, name="乱破", stars=2))
    bench = [slot("bench", i, replace(flower, stars=n)) for i, n in enumerate(stars[1:])]
    return replace(board(fly, *other, field, *bench, *(slot("bench", len(bench) + i) for i in range(empty)),
                         lineup=LINEUP, stage="2-1", final_node="3-7", used=6, capacity=6,
                         level=6, exp=(0, 40), gold=65), **changes)


@pytest.mark.parametrize("firefly", [None, 1, 2, 3])
def test_dahlia_pair_starts_after_two_star_firefly(firefly):
    state = dahlia_team(1, firefly=firefly, stage="1-7", gold=38)
    assert policy.shop_purchase(state, (DAHLIA,)) == (DAHLIA if firefly in (2, 3) else None)
    assert policy.shop_purchase(replace(state, gold=5), (DAHLIA,)) is None
    assert policy.shop_purchase(state, (replace(DAHLIA, cost=2),)) is None


def test_dahlia_natural_pair_and_immediate_upgrade_before_nine():
    # 3-1 曾在 50 金时跳过第二张，随后免费刷新，直到 3-2 才重新凑齐三张。
    state = dahlia_team(1, stage="3-1", level=8, gold=50, exp=(4, 72), hp=52)
    state = replace(state, used=8, capacity=8, slots=(*state.slots, slot("back", 3, replace(CER, name="寒鸦")),
                                                     slot("back", 4, replace(CER, name="乱破"))))
    assert policy.shop_purchase(state, (DAHLIA,), experience_price=4) == DAHLIA
    assert policy.shop_purchase(dahlia_team(1, gold=90), (DAHLIA,), experience_price=4) is None
    assert policy.shop_purchase(dahlia_team(1, empty=1), (DAHLIA,)) is None
    both = (DAHLIA, replace(DAHLIA, column=2))
    assert policy.shop_purchase(dahlia_team(1, empty=1, gold=6, stage="1-9"), both) == DAHLIA
    ally = replace(DAHLIA, name="流萤", cost=2, column=3)
    assert policy.shop_purchase(dahlia_team(1, 1, gold=3), (ally, DAHLIA)) == DAHLIA
    assert policy.shop_purchase(dahlia_team(1, 1, empty=0, gold=3), (DAHLIA,)) == DAHLIA


def test_dahlia_rolls_after_three_star_firefly_on_1_7(world):
    state = dahlia_team(1, 1, stage="1-7", firefly=3, gold=35, empty=0)
    assert policy.should_refresh(state, 2, 2, experience_price=4)
    assert not policy.should_refresh(replace(state, gold=34), 2, 0, experience_price=4)
    assert not policy.should_refresh(state, 2, 3, experience_price=4)
    assert not policy.should_refresh(dahlia_team(2, stage="1-7", firefly=3), 2, 0)
    world.war.shop_catalog = task.ShopCatalog(state.stage, (), 2, 2)
    snapshot = cw.PrepSnapshot(state, experience_cost=4, refreshes_used=2, cached_shop=world.war.shop_catalog)
    assert world.war.autonomous_strategy._shop_visit(snapshot, state, "normal")


@pytest.mark.parametrize("stars, cost", [((), 9), ((1,), 6), ((1, 1), 3), ((2, 2), 9), ((2, 2, 1, 1), 3)])
def test_dahlia_short_search_reserves_purchase_and_stops_for_level(stars, cost):
    state = dahlia_team(*stars, gold=50 + 2 + cost)
    assert policy.should_refresh(state, 2, 2, experience_price=4)
    assert not policy.should_refresh(state, 2, 3, experience_price=4)
    assert not policy.should_refresh(replace(state, gold=state.gold - 1), 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(state, gold=90), 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(state, stage="2-6"), 0, 0)


def test_dahlia_does_not_roll_for_intermediate_copies_or_sell_them():
    for stars in ((2,), (2, 1), (2, 1, 1)):
        state = dahlia_team(*stars, gold=72)
        assert policy.shop_purchase(state, (DAHLIA,)) == DAHLIA
        assert policy.shop_purchase(replace(state, gold=52), (DAHLIA,)) is None
        assert not policy.should_refresh(state, 2, 0, experience_price=4)
        assert not policy.surplus_support_copies(state)
        assert not policy.overflow_reserves(state)
    assert policy.shop_purchase(dahlia_team(2, 2, 1, 1, empty=0, gold=3), (DAHLIA,)) == DAHLIA
    assert policy.shop_purchase(dahlia_team(3), (DAHLIA,)) is None
    assert policy.surplus_support_copies(dahlia_team(3, 1))[0].unit.name == "大丽花"
    assert policy.surplus_support_copies(dahlia_team(2, 1, stage="3-7"))[0].unit.name == "大丽花"


def test_dahlia_stockpiling_leaves_room_and_gold_for_firefly():
    # 流萤还缺六张，50 金之外还要有 12 金给流萤、9 金给第二个二星大丽花。
    assert policy.shop_purchase(dahlia_team(2, gold=70), (DAHLIA,)) is None
    assert policy.shop_purchase(dahlia_team(2, gold=71), (DAHLIA,)) == DAHLIA
    assert policy.shop_purchase(dahlia_team(2, gold=80, empty=2), (DAHLIA,)) is None
    state = dahlia_team(2, 2, empty=3)
    fly = state.slots[0].unit
    state = replace(state, slots=(*state.slots, slot("bench", 4, fly)))
    assert policy.shop_purchase(state, (DAHLIA,)) is None
    assert not policy.should_refresh(state, 2, 0, experience_price=4)
    assert policy.shop_purchase(replace(state, slots=(*state.slots, slot("bench", 5))), (DAHLIA,)) == DAHLIA


def test_last_firefly_survives_the_dahlia_upgrade_and_other_pairs():
    # 3-5 双方各差最后一张。满席可先合大丽花，剩余金币先留给流萤。
    state = dahlia_team(2, 2, 1, 1, empty=0, level=8, stage="3-5", hp=18, recent_loss=33, gold=12)
    fly = state.slots[0].unit
    reserves = [slot("bench", i, replace(fly, stars=n)) for i, n in enumerate((2, 1, 1), 3)]
    state = replace(state, slots=(*state.slots, *reserves))
    fly_offer = replace(DAHLIA, name="流萤", cost=2, column=2)
    assert policy.shop_purchase(state, (DAHLIA, fly_offer)) == fly_offer
    assert policy.shop_purchase(state, (DAHLIA,)) == DAHLIA
    upgraded = dahlia_team(3, empty=3, stage="3-5", level=8, hp=18, recent_loss=33, gold=9)
    upgraded = replace(upgraded, slots=(*upgraded.slots, *reserves, slot("back", 3, replace(CER, name="寒鸦"))),
                       used=7, capacity=7)
    assert policy.shop_purchase(upgraded, (replace(DAHLIA, name="寒鸦", cost=4),)) is None
    assert policy.should_refresh(replace(upgraded, gold=4), 2, 9)
    assert policy.shop_purchase(replace(upgraded, gold=2), (fly_offer,)) == fly_offer


def test_chasing_both_three_stars_does_not_block_first_hanya():
    state = dahlia_team(2, 2, empty=2, stage="3-5", level=8, gold=24)
    fly = state.slots[0].unit
    bench = [slot("bench", i, replace(fly, stars=n)) for i, n in enumerate((2, 1, 1), 3)]
    state = replace(state, slots=(*state.slots, *bench, slot("bench", 6, replace(CER, name="翡翠"))))
    hanya = replace(DAHLIA, name="寒鸦", cost=4)
    assert policy.shop_purchase(state, (hanya,)) == hanya
    full = replace(state, slots=tuple(s for s in state.slots if s.occupied))
    assert policy.shop_purchase(full, (hanya,)) is None


def test_dahlia_stockpile_keeps_a_seat_for_first_hanya_at_eight():
    state = dahlia_team(2, empty=3, stage="3-4", level=8, gold=80)
    assert policy.shop_purchase(state, (DAHLIA,)) is None
    assert policy.shop_purchase(replace(state, slots=(*state.slots, slot("bench", 3))), (DAHLIA,)) == DAHLIA
    only_three = replace(state, slots=(*state.slots, slot("bench", 3, replace(CER, name="寒鸦"))))
    assert policy.shop_purchase(only_three, (DAHLIA,)) == DAHLIA


def test_danger_with_a_crowded_bench_can_still_buy_first_hanya():
    # 3-5 还有三个空格，旧逻辑把待合星的三张流萤都当成不同的待上阵角色。
    state = dahlia_team(2, 1, empty=3, stage="3-5", level=8, hp=18, recent_loss=33, gold=21)
    fly = state.slots[0].unit
    bench = [slot("bench", i, replace(fly, stars=n)) for i, n in enumerate((2, 1, 1), 4)]
    bench.extend((slot("bench", 7, replace(CER, name="千冶·刃")), slot("bench", 8, FILLER)))
    state = replace(state, slots=(*state.slots, *bench))
    hanya = replace(DAHLIA, name="寒鸦", cost=4)
    assert policy.shop_purchase(state, (hanya,)) == hanya
    assert policy.shop_purchase(replace(state, gold=7), (hanya,)) is None
    assert policy.shop_purchase(replace(state, recent_loss=0), (hanya,)) is None
    crowded = replace(state, slots=tuple(s for s in state.slots if s.occupied or s.index == 1))
    assert policy.shop_purchase(crowded, (hanya,)) is None


def test_dahlia_two_star_offer_and_uncertain_copies():
    two = replace(DAHLIA, stars=2, cost=9)
    state = dahlia_team(2, 2, empty=0, gold=9)
    assert policy.has_merge_pair(state) and policy.merge_purchase(state, two)
    assert policy.shop_purchase(state, (two,)) == two
    assert not policy.should_refresh(replace(state, stage="3-7"), 2, 0)
    assert policy.shop_purchase(dahlia_team(2, 2, 1), (two,)) is None
    unknown = dahlia_team(2, None)
    known = dahlia_team(2, 1, gold=80)
    locked = replace(known, slots=tuple(replace(s, blocked=True) if s.zone == "bench" and s.unit else s
                                       for s in known.slots))
    for team in (unknown, locked):
        assert policy.shop_purchase(team, (DAHLIA, two)) is None
        assert not policy.should_refresh(team, 2, 0, experience_price=4)


def test_dahlia_last_copy_from_supply_projector_and_final_shop(world):
    state = dahlia_team(2, 2, 1, 1, stage="3-2", empty=0)
    world.war.last_board = state
    supply = cw.DialogSnapshot(Page.CHOICE, "补给阶段", state.stage, state,
                               (cw.DialogCard(0, "大丽花", point=(1, 1)),), refresh_available=True)
    assert world.war.autonomous_strategy.decide_dialog(supply) == cw.SelectDialogIndicesAction((0,))
    assert policy.firefly_supply_need(state, "大丽花") > policy.firefly_supply_need(state, "流萤")
    assert policy.firefly_tool_target(state, "员工投影仪").unit.name == "大丽花"
    final = replace(state, stage="3-7", gold=5)
    assert policy.should_refresh(final, 2, 0)
    assert not policy.should_refresh(replace(final, gold=4), 2, 0)
    assert policy.shop_purchase(replace(final, gold=3), (DAHLIA,)) == DAHLIA


@pytest.mark.parametrize("stage", ["3-5", "3-7"])
@pytest.mark.parametrize("stars", [(1, 1), (2, 2, 1, 1)])
def test_last_dahlia_roll_is_not_spent_on_a_spare_firefly(stage, stars):
    # 还剩 5 金，刷新一次后正好能买下第三或第九张大丽花。
    state = dahlia_team(*stars, stage=stage, gold=5, level=9)
    fly = replace(DAHLIA, name="流萤", cost=2, column=2)
    assert policy.shop_purchase(state, (fly,)) is None
    assert policy.should_refresh(state, 2, 0)
    assert policy.shop_purchase(replace(state, gold=3), (DAHLIA,)) == DAHLIA
    assert policy.shop_purchase(replace(state, gold=12), (fly,)) == fly
    assert policy.shop_purchase(replace(state, stage="2-7"), (fly,)) == fly


def test_final_roll_only_buys_affordable_star_upgrades_for_deployed_carries():
    state = dahlia_team(2, stage="3-7", gold=11, level=9)
    fly = replace(DAHLIA, name="流萤", cost=2)
    # 已有二星，另买六张至少要 12 金。买到第二个二星也不会让场上的流萤升星。
    assert policy.shop_purchase(state, (fly,)) is None
    assert policy.shop_purchase(replace(state, gold=12), (fly,)) == fly
    reserves = tuple(slot("bench", i, replace(state.slots[0].unit, stars=1)) for i in (3, 4))
    five = replace(state, slots=(*state.slots, *reserves), gold=7)
    assert policy.shop_purchase(five, (fly,)) is None
    assert policy.shop_purchase(replace(five, gold=8), (fly,)) == fly
    snow = replace(fly, name="雪衣", cost=5)
    snow_field = slot("front", 3, replace(state.slots[0].unit, name="雪衣", stars=1))
    snow_team = replace(state, slots=(*state.slots, snow_field), used=7, capacity=7, gold=9)
    assert policy.shop_purchase(snow_team, (snow,)) is None
    assert policy.shop_purchase(replace(snow_team, gold=10), (snow,)) == snow
    assert policy.shop_purchase(state, (snow,)) == snow


@pytest.mark.parametrize("case", [
    "confirmed", "known", "transient", "automated", "wrong_name", "wrong_stars", "no_charge", "two_new", "missed",
])
def test_same_shop_card_requires_exact_debit_and_a_verified_bench_arrival(world, monkeypatch, case):
    war = world.war
    offer = policy.Offer("灵砂", 1, (1280, 194), 3)
    spare = slot("bench", 0)
    b = board(slot("front", 0, FILLER), spare, slot("bench", 1), stage="1-1", gold=11, lineup=LINEUP)
    balance = 11 if case == "no_charge" else 10
    shop, paid = (page(Page.SHOP, stage=b.stage, offers=(offer,), gold=g, active_reward_node=True) for g in (11, balance))
    returned = page(Page.BOARD, stage=b.stage, gold=balance, active_reward_node=True)
    detail = page(Page.DETAIL, stage=b.stage)
    monkeypatch.setattr(shop, "slot_occupied", lambda _: False)
    for frame in (paid, returned):
        monkeypatch.setattr(frame, "slot_occupied", lambda pt: case == "two_new" or pt == spare.point)
    monkeypatch.setattr(detail, "employee_name", lambda **kw: "瓦尔特" if case == "wrong_name" else "灵砂")
    monkeypatch.setattr(detail, "employee_output", lambda **kw: False)
    monkeypatch.setattr(war, "_card_stars", lambda *a: 2 if case == "wrong_stars" else 1)
    paid.shop_settled_after_auto_refresh = case == "automated"
    blank = page(Page.SHOP, stage=b.stage, gold=balance, offers=())
    monkeypatch.setattr(blank, "shop_changed", lambda *args: True)
    monkeypatch.setattr(blank, "shop_slot_empty", lambda column: True)
    monkeypatch.setattr(war, "_settle_shop", lambda f: paid if f is blank else f)
    monkeypatch.setattr(war, "_close_shop", lambda f: returned)
    if case == "known":
        war.unit_outputs[offer.name] = False
        monkeypatch.setattr(war, "_open_detail", Mock(side_effect=AssertionError("本局已核实无需再次开详情")))
    else:
        monkeypatch.setattr(war, "_open_detail", lambda f, s, **kw: detail if s == spare else None)
    monkeypatch.setattr(war, "_close_detail", lambda f: returned)
    def click(state, point):
        if case != "missed" or len(state.clicks) == 2:
            state.frame = blank if case in ("transient", "automated") else paid

    state = drive(monkeypatch, world, shop, on_click=click)
    shop.shop_slot_empty = lambda _: False
    shop.shop_auto_refreshing = False
    shop.shop_price_matches = lambda _: True
    action = war.autonomous_strategy.decide_shop(cw.ShopSnapshot(b, 2, (offer,)))
    assert action.offer == offer and action.merges is False

    notified = Mock(wraps=world.war.autonomous_strategy.record_shop_purchase)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_shop_purchase", notified)
    def buy():
        return war._buy_shop_offer(shop, b, action, (offer,), 0)

    if case == "missed":
        assert buy()[2] is None
        assert war.autonomous_shop_unavailable[b.stage] == {offer.column}
    elif case in ("confirmed", "known", "transient"):
        result, refreshes, receipt = buy()
        assert result is returned and refreshes == 0 and receipt.actual_cost == offer.cost
        assert receipt.same_column_restock and receipt.received_slot.point == spare.point
        assert war.shop_catalog is None
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match=offer.name):
            buy()
        notified.assert_not_called()
    assert state.clicks == [(Page.SHOP, offer.point)]


@pytest.mark.parametrize("confirmed, stars", [(True, 1), (True, 2), (False, 1)])
def test_firefly_shop_failure_during_purchase_waits_for_receipt(world, monkeypatch, confirmed, stars):
    war = world.war
    offer = policy.Offer("灵砂", 1 if stars == 1 else 3, (1280, 194), 3, stars=stars)
    b = board(slot("front", 0, FILLER), slot("bench", 0), stage="1-1", gold=11, lineup=LINEUP)
    shop = page(Page.SHOP, stage=b.stage, offers=(offer,), gold=11, active_reward_node=True)
    paid = page(Page.SHOP, stage=b.stage, offers=(), gold=11 - offer.cost if confirmed else 11,
                shop_read_failures={3: ui.ShopReadFailure("目标栏过渡", blank=True), 1: ui.ShopReadFailure("另一栏未匹配")})
    returned = page(Page.BOARD, stage=b.stage, gold=paid.gold, active_reward_node=True)
    monkeypatch.setattr(shop, "slot_occupied", lambda _: False)
    monkeypatch.setattr(paid, "shop_changed", lambda *_: True)
    monkeypatch.setattr(paid, "shop_slot_empty", lambda _: False)
    monkeypatch.setattr(war, "_open_shop", lambda _: shop)
    monkeypatch.setattr(war, "_settle_shop", lambda f: f)
    monkeypatch.setattr(war, "_close_shop", lambda _: returned)
    lines = []
    monkeypatch.setattr(task.log, "info", lines.append)
    state = drive(monkeypatch, world, shop, on_click=lambda state, _: setattr(state, "frame", paid))
    if confirmed:
        result, _, receipt = war._shop(returned, b, 0)
        assert result is returned and receipt.actual_cost == offer.cost
    else:
        with pytest.raises(task.CurrencyWarsUnavailable):
            war._shop(returned, b, 0)
    assert state.clicks == [(Page.SHOP, offer.point)]
    copies = 1 if stars == 1 else 3
    assert war.confirmed_copies.get("灵砂") == (copies if confirmed else None)
    assert sum("目标栏过渡" in line for line in lines) == int(not confirmed)
    assert sum("另一栏未匹配" in line for line in lines) == 1
    assert any("[识别异常截图]" in line and "第2栏识别失败" in line for line in lines)
    assert any("[识别异常截图]" in line and "第4栏识别失败" in line for line in lines) == (not confirmed)


@pytest.mark.parametrize("case", ["miss", "twice", "debit", "portrait", "bench", "catalog", "rich", "earlier"])
def test_final_hanya_merge_never_repeats_an_uncertain_click(world, monkeypatch, case):
    war = world.war
    offer = policy.Offer("寒鸦", 4, (1280, 194), 3, front=False, back=True)
    hanya = replace(BAILU, name="寒鸦", cost=4)
    b = dahlia_team(2, stage="3-5" if case == "earlier" else "3-7", level=9, gold=8 if case == "rich" else 6,
                    used=7, capacity=7, empty=1)
    b = replace(b, slots=(*b.slots, slot("back", 3, hanya), slot("bench", 1, hanya)))
    shop = page(Page.SHOP, stage=b.stage, offers=(offer,), gold=b.gold, active_reward_node=False)
    paid = page(Page.SHOP, stage=b.stage, offers=(), gold=b.gold - 4)
    returned = page(Page.BOARD, stage=b.stage, gold=paid.gold, active_reward_node=False)
    monkeypatch.setattr(war, "_settle_shop", lambda f: f)
    monkeypatch.setattr(war, "_close_shop", lambda f: returned)
    monkeypatch.setattr(war, "_verify_merge", lambda team, name, **kw: returned)
    monkeypatch.setattr(paid, "shop_changed", lambda *a: True)
    monkeypatch.setattr(shop, "shop_catalog_changed", lambda f: case == "catalog")
    monkeypatch.setattr(shop, "slot_portrait_score", lambda *a: 0.1 if case == "portrait" else 1.0)
    monkeypatch.setattr(shop, "slot_occupied", lambda pt: case == "bench" or pt != b.empty_bench[0].point)
    debited = page(Page.SHOP, stage=b.stage, offers=(offer,), gold=paid.gold)

    def capture(state):
        if case == "debit" and state.clicks:
            # 一度读到扣款，之后金币数字又变回原值，也不应再买。
            state.frame = debited if world.now[0] < 1 else shop

    def click(state, point):
        if case == "miss" and len(state.clicks) == 2:
            state.frame = paid

    state = drive(monkeypatch, world, shop, click, capture)
    shop.shop_slot_empty = lambda _: False
    shop.shop_auto_refreshing = False
    shop.shop_price_matches = lambda _: True
    action = war.autonomous_strategy.decide_shop(cw.ShopSnapshot(b, 2, (offer,)))
    assert action.offer == offer and action.merges is True

    notified = Mock(wraps=world.war.autonomous_strategy.record_shop_purchase)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_shop_purchase", notified)
    def buy():
        return war._buy_shop_offer(shop, b, action, (offer,), 0)

    with pytest.raises(task.CurrencyWarsUnavailable, match=offer.name):
        buy()
    assert state.clicks == [(Page.SHOP, offer.point)]


def test_firefly_missing_main_uses_welt_and_lingsha_on_first_plane():
    healer = slot("back", 0, replace(BAILU, name="灵砂"))
    luocha = slot("front", 0, replace(FILLER, name="罗刹"))
    welt = slot("bench", 0, FILLER)
    s = board(luocha, healer, welt, slot("bench", 1), slot("front", 1),
              used=2, capacity=2, lineup=LINEUP)
    moves = policy.deployment(s)
    assert moves[0][0] == luocha and moves[-1][0] == welt
    assert moves[-1][1].zone == "front"
    assert policy.opening_bonds(["灵砂", "灵砂"]) == ()
    assert policy.opening_bonds(["灵砂", "瓦尔特"]) == ("群攻",)


def test_firefly_first_boss_preserves_interest_after_two_star_main_and_four_break():
    names = ("流萤", "波提欧", "花火", "灵砂", "乱破", "忘归人")
    field = tuple(slot("front" if j < 3 else "back", j % 3,
                       policy.Unit(n, j < 3, j >= 3, 2 if n == "流萤" else 1))
                  for j, n in enumerate(names))
    carry = slot("bench", 0, replace(FILLER, name="云璃"))
    b = board(*field, slot("front", 3), carry, used=6, capacity=6, level=6, stage="1-9",
              hp=88, gold=49, exp=(0, 40), lineup=LINEUP)
    assert not policy.should_buy_exp(b, 4)
    assert policy.should_buy_exp(replace(b, gold=90), 4)
    assert policy.should_buy_exp(replace(b, exp=(32, 40)), 4)
    assert policy.should_buy_exp(replace(b, gold=90, slots=(replace(field[0], unit=replace(field[0].unit, stars=3)), *b.slots[1:])), 4)


@pytest.mark.parametrize(("level", "expected"), ((6, "风堇"), (8, "风堇")))
def test_firefly_chooses_sustain_by_shop_level(world, level, expected):
    lineup = LINEUP
    fly = slot("front", 0, replace(CORE, name="流萤"))
    state = board(fly, slot("back", 0), slot("bench", 0), slot("bench", 1),
                  lineup=lineup, level=level, stage="2-4", gold=15, used=1, capacity=level)
    prices = {"灵砂": 1, "白露": 2, "风堇": 4}
    offers = tuple(policy.Offer(name, cost, (100 + i * 200, 200), i, back=True)
                   for i, (name, cost) in enumerate(prices.items()))
    assert policy.shop_purchase(state, offers).name == expected
    war = world.war
    war.last_board = state
    xs = war.supply_layout = ui.SUPPLY_CENTERS[:3]
    words = [(name, x, 566) for name, x in zip(prices, xs)]
    words += [(item, x, 698) for item, x in zip(("反重力皮靴", "生命之花", "轮滑鞋"), xs)]
    assert ranked_supply(war, firefly_frame(CANVAS, labels(*words)))[0].text == "风堇"
    no_shoes = [(("幸运星" if name == "轮滑鞋" else name), x, y) for name,x,y in words]
    assert ranked_supply(war, firefly_frame(CANVAS, labels(*no_shoes)))[0].text == expected


def test_firefly_hyacine_takes_equipped_sustain_slot_at_eight():
    fly = slot("front", 0, replace(CORE, name="流萤"))
    old = slot("back", 0, replace(BAILU, name="灵砂", stars=2, equipment=3))
    new = slot("bench", 0, replace(BAILU, name="风堇", stars=1, equipment=0))
    spare = slot("bench", 1)
    state = board(fly, old, new, spare, lineup=LINEUP,
                  stage="3-1", level=8, used=2, capacity=2)
    assert [src for src, _ in policy.deployment(state)] == [old, new]
    after = replace(state, slots=(fly, replace(old, unit=new.unit), replace(new, unit=old.unit), spare))
    assert not policy.deployment(after)


def test_firefly_late_team_prefers_bailu_and_keeps_cipher_until_jade():
    names = ("流萤", "波提欧", "花火", "大丽花", "灵砂", "忘归人", "乱破", "赛飞儿")
    field = tuple(slot("front" if j < 4 else "back", j % 4, policy.Unit(
        n, j < 4, j >= 4, 2 if n in {"流萤", "灵砂", "乱破"} else 1, equipment=int(n == "赛飞儿")))
        for j, n in enumerate(names))
    bailu = slot("bench", 0, replace(BAILU, equipment=0))
    b = board(*field, bailu, slot("bench", 1), slot("bench", 2), stage="3-1", used=8, capacity=8,
              level=8, hp=100, gold=57, lineup=LINEUP)
    assert [s.unit.name for s, _ in policy.deployment(b)] == ["灵砂", "白露"]
    inverse = replace(b, slots=(*field[:-1], replace(field[-1], unit=bailu.unit),
                                replace(bailu, unit=field[-1].unit), *b.slots[-2:]))
    moves = policy.deployment(inverse)
    assert [s.unit.name for s, _ in moves] == ["灵砂"]
    jade = replace(bailu, unit=replace(bailu.unit, name="翡翠"))
    moves = policy.deployment(replace(b, slots=(*field, jade, *b.slots[-2:])))
    assert moves[-1][0] == jade and moves[0][0].unit.name == "赛飞儿"
    wounded = replace(b, hp=82, recent_loss=18, stage="3-2", gold=47)
    assert not policy.should_refresh(wounded, 2, 5)
    late = replace(wounded, stage="3-5")
    assert policy.should_refresh(late, 2, 5)
    assert policy.should_refresh(replace(late, gold=22), 2, 5)


@pytest.mark.parametrize("initial, fresh", [
    ((2, None), (2, 1)), ((None, 1), (None, 1)), ((3, 1), (2, 1)),
])
def test_reward_1_8_rechecks_firefly_before_skipping_fifth_copy(world, monkeypatch, initial, fresh):
    war = world.war
    fly = replace(CORE, name="流萤")
    def lineup(stars, stage):
        return board(slot("front", 0, replace(fly, stars=stars[0])), slot("bench", 0, replace(fly, stars=stars[1])),
                     slot("bench", 1), stage=stage, used=7, capacity=7, gold=49, level=6, lineup=LINEUP)
    war.last_board = lineup((2, 1), "1-7")
    before = page(Page.BOARD, stage="1-7")
    war._verify_board_stars(before, war.last_board)
    current = lineup(initial, "1-8")
    obs = page(Page.BOARD, stage="1-8", active_reward_node=True, capacity=(7, 7), slots=lambda: current.slots,
               slot_portrait_matches=lambda *_: True)
    observe = Mock(return_value=obs)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_card_stars", lambda f, s: fresh[s.zone == "bench"])
    offer = policy.Offer("流萤", 2, (960, 440), 2)
    assert policy.shop_purchase(current, (offer,)) is None
    _, checked = war._verify_board_stars(obs, current)
    assert policy.firefly_copy_count(checked, "流萤") == 4
    assert policy.shop_purchase(checked, (offer,)) == offer
    assert 1 <= observe.call_count <= 2
    war._reset_match_state()
    assert not war.confirmed_copies and war.last_board is None


def test_firefly_single_supply_tracks_only_the_successful_pick(world, monkeypatch):
    war = world.war
    layout = ui.SUPPLY_FOUR_CENTERS
    names = ("白露", "流萤", "寒鸦", "风堇")
    supply = page(Page.CHOICE, *((n, x, 566) for x, n in zip(layout, names)),
                  stage="1-5", choice="补给阶段", supply_layout=layout)
    monkeypatch.setattr(war, "_run_supply_refresh", lambda f, *args, **kwargs: f)
    receipt = page(Page.BOARD, stage="1-5")
    def tapped(state, point):
        if point == (1692, 984):
            state.frame = receipt
        else:
            state.frame = page(Page.CHOICE, ("已选择1/1", 1683, 924), stage="1-5",
                               choice="补给阶段", supply_layout=layout)
    clicks = drive(monkeypatch, world, supply, tapped)
    assert war._run_autonomous_dialog(supply) is receipt
    assert len(clicks.clicks) == 2
    chosen = clicks.clicks[0][1][0]
    assert chosen != layout[0]
    assert war._pending_recruits == {names[layout.index(chosen)]: 1}
    assert not war.confirmed_copies


def test_firefly_tracks_book_selection_only_after_receipt(world, monkeypatch):
    war = world.war
    book = page(Page.CHOICE, choice="员工招募书", stage="1-3",
                recruitment_cards=(Label("白露", (600, 385)), Label("流萤", (960, 385))))
    receipt = page(Page.BOARD, stage="1-3")
    clicks = drive(monkeypatch, world, book, lambda state, _: setattr(state, "frame", receipt))
    assert war._run_autonomous_dialog(book) is receipt
    assert len(clicks.clicks) == 1 and sum(war._pending_recruits.values()) == 1
    assert not war.confirmed_copies
    war._reset_match_state()
    assert not war._pending_recruits


def test_firefly_book_only_uses_pending_picks_to_break_ties(world):
    war = world.war
    book = page(Page.CHOICE, choice="员工招募书", stage="1-3",
                recruitment_cards=(Label("桂乃芬", (600, 385)), Label("阿兰", (960, 385))))
    assert selected_card(war, book).text == "桂乃芬"
    war._record_recruits("员工招募书", ("桂乃芬",))
    assert selected_card(war, book).text == "阿兰"
    assert not war.confirmed_copies


def test_firefly_pending_move_uses_local_stars_without_counting_unknown_bench(world, monkeypatch):
    war = world.war
    target = slot("back", 1)
    team = board(slot("bench", 0, BAILU), slot("bench", 1, occupied=True), target, lineup=LINEUP)
    frame = page(Page.BOARD, stage=team.stage, capacity=(2, 3), slots=lambda: team.slots,
                 slot_portrait_matches=lambda *_: True)
    war._board_names = set()
    war._change_copies("白露", 1)
    observe = Mock(return_value=frame)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_card_stars", lambda *_: 1)
    _, current = war._verify_board_stars(frame, team)
    source = current.slots[0]
    assert source.unit.stars is None and source.unit.move_stars == 1
    assert not war.confirmed_copies and observe.call_count == 2
    action = task.next_deployment_move(current, ((source, target),))
    assert (action.source, action.target) == (source, target)


def test_firefly_extra_copy_after_purchase_needs_identity_check(world, monkeypatch):
    war = world.war
    before = board(slot("bench", 0), lineup=LINEUP)
    war._change_copies("白露", 1, before)
    after = board(slot("bench", 0, BAILU), slot("bench", 1, BAILU), lineup=LINEUP)
    frame = page(Page.BOARD, stage=after.stage, capacity=(2, 3), slots=lambda: after.slots,
                 slot_portrait_matches=lambda *_: True)
    observe = Mock(return_value=frame)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_card_stars", lambda *_: 1)
    detail = page(Page.DETAIL, employee_name=lambda **_: "白露", employee_deployment_locked=lambda: False)
    opened = Mock(return_value=detail)
    monkeypatch.setattr(war, "_open_detail", opened)
    monkeypatch.setattr(war, "_close_detail", lambda *_: frame)
    assert war._verify_board_stars(frame, after) == (frame, after)
    assert opened.call_count == observe.call_count == 2
    assert war.confirmed_copies == {"白露": 2}


@pytest.mark.parametrize("previous", [None, 1, 10])
def test_firefly_checks_three_star_surplus_on_takeover_or_change(world, monkeypatch, previous):
    war = world.war
    unit = replace(CORE, name="桂乃芬", stars=1)
    first = slot("front", 0, unit)
    extra = slot("bench", 0, replace(unit, stars=3))
    team = board(first, extra, used=1, capacity=3, lineup=LINEUP)
    frame = page(Page.BOARD, stage=team.stage, capacity=(1, 3), slots=lambda: team.slots,
                 slot_portrait_matches=lambda *_: True, card_star_pattern_matches=lambda s, n: s == extra and n == 3)
    if previous == 1:
        war._verify_board_stars(frame, replace(team, slots=(first,)))
    elif previous:
        war._expect_copies(unit.name, previous)
    observe = Mock(return_value=frame)
    detail = page(Page.DETAIL, employee_name=lambda **kw: unit.name, employee_deployment_locked=lambda: False)
    opened = Mock(return_value=detail)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_card_stars", lambda f, s: s.unit.stars)
    monkeypatch.setattr(war, "_open_detail", opened)
    monkeypatch.setattr(war, "_close_detail", lambda _: frame)
    for _ in range(2):
        assert war._verify_board_stars(frame, team)[1] == team
        assert war.confirmed_copies[unit.name] == 10
        assert observe.call_count == opened.call_count == 2


def test_firefly_supports_recheck_copies_without_guessing_after_merge(world, monkeypatch):
    war = world.war
    supports = (slot("front", 0, replace(CORE, name="花火", stars=2)), slot("back", 0, BAILU),
                slot("bench", 0, replace(CORE, name="花火", stars=1)),
                slot("bench", 1, replace(FILLER, stars=4)))
    initial = board(*supports, used=2, capacity=3, lineup=LINEUP)
    frame = page(Page.BOARD, stage=initial.stage, capacity=(2, 3), slots=lambda: current.slots,
                 slot_portrait_matches=lambda *_: True)
    _, current = war._verify_board_stars(frame, initial)
    assert war.confirmed_copies == {"花火": 4, "白露": 1}
    assert current.slots[3].unit.stars == 4
    changed = tuple(replace(s, unit=replace(s.unit, stars=None)) if s.unit.name != "瓦尔特" else s
                    for s in supports)
    current = replace(initial, slots=changed)
    observe = Mock(return_value=frame)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_card_stars", lambda *_: None)
    _, checked = war._verify_board_stars(frame, current)
    assert [s.unit.stars for s in checked.slots] == [2, 1, 1, 4] and observe.call_count == 2
    war._change_copies("花火", 1)
    war._change_copies("白露", -1)
    _, checked = war._verify_board_stars(frame, current)
    assert [s.unit.stars for s in checked.slots] == [None, None, None, 4]
    assert war.confirmed_copies == {"花火": 5, "白露": 0}
    current = replace(initial, slots=(supports[0], slot("back", 0), *supports[2:],
                                      slot("bench", 2, supports[2].unit)), used=1)
    frame.capacity = (1, 3)
    _, checked = war._verify_board_stars(frame, current)
    assert war.confirmed_copies["花火"] == 5 and "花火" not in war._changed_copies
    assert checked == current


def test_firefly_equal_total_does_not_transfer_stars_between_duplicates(world, monkeypatch):
    war = world.war
    high = slot("front", 0, replace(CORE, name="大丽花", stars=2))
    low = slot("bench", 0, replace(high.unit, stars=1))
    team = board(high, low, lineup=LINEUP)
    frame = page(Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity), slots=lambda: team.slots,
                 slot_portrait_matches=lambda *_: True)
    war._verify_board_stars(frame, team)
    swapped = replace(team, slots=(replace(high, unit=low.unit), replace(low, unit=high.unit)))
    observe = Mock(return_value=frame)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_card_stars", lambda *_: None)
    _, unknown = war._verify_board_stars(frame, swapped)
    assert [s.unit.stars for s in unknown.slots] == [None, None]
    assert observe.call_count == 2


def test_firefly_late_move_checks_actual_landing_and_does_not_drag_again(world, monkeypatch):
    war = world.war
    source, dest = slot("bench", 0, BAILU), slot("back", 0)
    team = board(source, dest, used=2, capacity=3, lineup=LINEUP)
    landed = replace(team, slots=(slot("bench", 0), slot("back", 0, BAILU)), used=3)
    frame = page(Page.BOARD, stage=team.stage)
    monkeypatch.setattr(war, "_stable_preparation", lambda *_: frame)
    monkeypatch.setattr(war, "_read_board", lambda f: (f, landed))
    monkeypatch.setattr(war, "_move", lambda *_: pytest.fail("白露已落位，不能重拖"))
    error = task.CurrencyWarsMoveUnconfirmed("白露回执超时")
    assert war._recover_move(frame, team, (source, dest), error) is frame
    assert war._deployment_layout(team) in war.deployment_history
    assert (team.stage, "部署") not in war.deferred_operations
    assert not war._deployment_retries


def test_firefly_missing_equipped_teammate_stops_after_two_reads(world, monkeypatch):
    war = world.war
    original = slot("front", 1, replace(CORE, name="花火", equipment=2))
    spare = slot("bench", 0)
    team = board(original, spare, used=2, capacity=3, lineup=LINEUP)
    missing = replace(team, slots=(slot("front", 1), spare), used=1)
    war._hold_move(team, (original, spare))
    frame = page(Page.BOARD, stage=team.stage)
    reread = Mock(return_value=(frame, missing))
    monkeypatch.setattr(war, "_observe", lambda: frame)
    monkeypatch.setattr(war, "_read_board", reread)
    with pytest.raises(task.CurrencyWarsUnavailable, match="花火调位后无法核实"):
        war._recover_move(frame, missing)
    assert reread.call_count == 2 and war.held_deployment


def test_uncertain_firefly_cannot_reuse_a_changed_card_or_guess_stars_on_takeover(world, monkeypatch):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤", stars=None))
    b = board(fly, slot("bench", 0), stage="1-8", lineup=LINEUP)
    f = page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity), slots=lambda: b.slots,
             slot_portrait_matches=lambda *_: True)
    monkeypatch.setattr(war, "_observe", Mock(return_value=f))
    monkeypatch.setattr(war, "_card_stars", Mock(return_value=None))
    _, checked = war._verify_board_stars(f, b)
    reasons = {}
    offer = policy.Offer("流萤", 2, (960, 440), 2)
    assert policy.shop_purchase(checked, (offer,), skipped=reasons) is None
    assert "星级未核实" in reasons[offer]
    f.slot_portrait_matches = lambda *_: False
    assert war._verify_board_stars(f, b) == (f, None)
    dance = page(Page.DANCE, stage=b.stage)
    monkeypatch.setattr(war, "_observe", Mock(return_value=dance))
    assert war._verify_board_stars(f, b) == (dance, None)


def test_firefly_reward_buys_missing_breaks_with_one_seat_and_keeps_all_rerolls(world, monkeypatch):
    war = world.war
    war.pointer_parked_stage = "1-8"
    rap = policy.Offer("乱破", 3, (0, 0), 4)
    xue = policy.Offer("雪衣", 5, (0, 0), 1)
    boothill = replace(CORE, name="波提欧")
    b = board(slot("front", 0, boothill), slot("bench", 0), stage="1-8", used=1, capacity=1,
              lineup=LINEUP, gold=8)
    assert policy.shop_purchase(b, (rap, xue)) == xue
    assert policy.shop_purchase(b, (rap,)) == rap
    assert policy.shop_purchase(b, (xue,)) == xue
    assert policy.shop_purchase(replace(b, gold=2), (rap,)) is None
    held = replace(b, slots=(*b.slots, slot("bench", 1, replace(CORE, name="乱破"))))
    assert policy.shop_purchase(held, (rap, xue)) == xue
    f = page(Page.BOARD, stage=b.stage, active_reward_node=True)
    war = world.war
    buy = Mock(return_value=f)
    advance = Mock(return_value=f)
    monkeypatch.setattr(war, "_run_autonomous_shop", buy)
    monkeypatch.setattr(war, "_advance_autonomous_board", advance)
    war._observe_reward_node(f, b.stage)
    first = cw.PrepSnapshot(b, is_reward_node=True, advance_text="开启宝库")
    action = war.autonomous_strategy.decide_prep(first)
    assert action == cw.OpenShopAction() and world.war.autonomous_strategy.shop_purpose == "natural"
    assert war._execute_autonomous_prep(f, b, action) is f
    buy.assert_called_once_with(f, b)
    action = war.autonomous_strategy.decide_prep(replace(first, board=held, cached_shop=cw.ShopCatalog(b.stage, (), 0, 0)))
    assert war._execute_autonomous_prep(f, held, action) is f
    advance.assert_called_once_with(f)


def test_retired_carries_sell_only_after_firefly_transition():
    fly = slot("front", 0, replace(CORE, name="流萤"))
    boothill = slot("front", 1, replace(CORE, name="波提欧"))
    anaxa = slot("bench", 0, replace(CORE, equipment=1))
    herta = slot("bench", 1, replace(CORE, name="大黑塔"))
    halo = slot("bench", 2, replace(CORE, has_halo=True))
    b = board(fly, boothill, anaxa, herta, halo, used=2, capacity=2, stage="1-9",
              lineup=LINEUP)
    assert policy.retired_firefly_carries(b) == (anaxa, herta)
    assert not policy.retired_firefly_carries(replace(b, used=1))
    assert not policy.retired_firefly_carries(replace(b, slots=(boothill, anaxa)))
    assert not policy.retired_firefly_carries(replace(b, lineup=OTHER_LINEUP))


def test_firefly_holds_interest_for_seven_until_2_5_or_low_health():
    fly = slot("front", 0, replace(CORE, name="流萤"))
    boothill = slot("front", 1, replace(CORE, name="波提欧"))
    old = slot("bench", 0, CORE)
    b = board(fly, boothill, slot("front", 2), old, used=6, capacity=6, level=6, stage="2-1",
              hp=52, gold=41, exp=(18, 40), lineup=LINEUP)
    assert not policy.should_buy_exp(b, 4)
    assert policy.should_buy_exp(replace(b, stage="2-5"), 4)
    new = slot("bench", 0, replace(CORE, name="雪衣"))
    assert not policy.should_buy_exp(replace(b, slots=(fly, boothill, slot("front", 2), new)), 4)
    third = slot("back", 0, replace(CORE, name="忘归人"))
    critical = replace(b, hp=32, slots=(fly, boothill, third, slot("front", 2), new))
    assert policy.should_buy_exp(critical, 4)


def test_firefly_finished_storm_outranks_star_boots_in_selection_and_refitting():
    Equipment, EquipmentOption, equipment_order, firefly_refit_improves = policy.Equipment, policy.EquipmentOption, policy.equipment_order, policy.firefly_refit_improves
    fly = slot("front", 0, replace(CORE, name="流萤"))
    b = board(fly, lineup=LINEUP)
    gear = ("反重力皮靴", "光速螺旋桨", "火力风暴潮", "星航履")
    options = tuple(EquipmentOption(fly, Equipment(n), ()) for n in reversed(gear))
    assert tuple(o.action.name for o in equipment_order(b, options)) == gear
    other = ("反重力皮靴", "光速螺旋桨")
    assert firefly_refit_improves((*other, "星航履"), {"火力风暴潮"})
    assert not firefly_refit_improves((*other, "火力风暴潮"), {"星航履"})


@pytest.mark.parametrize("stage", ["1-9", "2-7", "3-7"])
def test_xueyi_cannot_use_skates_or_drill_until_firefly_wears_both(stage):
    Equipment, EquipmentOption, equipment_order = policy.Equipment, policy.EquipmentOption, policy.equipment_order
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    xue = slot("front", 1, replace(CORE, name="雪衣", equipment=0))
    b = board(fly, xue, stage=stage, final_node="3-7", hp=1, lineup=LINEUP)
    def choices(*actions):
        return tuple(EquipmentOption(xue, a, ()) for a in actions)
    blocked = choices(Equipment("星航履", ("光能电池", "轮滑鞋")), Equipment("星航履", (None, None)),
                      Equipment(None, (None, "以太钻头")), Equipment(None, ("折叠小刀", None)),
                      Equipment("轮滑鞋"), Equipment("以太钻头"), Equipment("光速螺旋桨"), Equipment("反重力皮靴"))
    assert equipment_order(b, blocked) == ()
    safe = choices(Equipment("高周波电锯", ("折叠小刀", "幸运星")), Equipment("星航履"))
    assert set(equipment_order(b, safe)) == set(safe)
    assert equipment_order(replace(b, firefly_core_gear_ready=True), blocked[:1]) == blocked[:1]


@pytest.mark.parametrize("identity,worn,ready", [
    ("流萤", ("反重力皮靴", "光速螺旋桨", None), False),
    ("流萤", ("反重力皮靴", "光速螺旋桨", "星航履"), True),
    ("流萤", ("反重力皮靴", "星航履", None), False),
    ("流萤", ("光速螺旋桨", "星航履", "火力风暴潮"), False),
    ("雪衣", ("反重力皮靴", "光速螺旋桨"), False),
])
def test_only_the_deployed_fireflys_own_two_items_unlock_teammate_recipes(world, monkeypatch, identity, worn, ready):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    xue = slot("front", 1, replace(CORE, name="雪衣", equipment=0))
    b = board(fly, xue, stage="2-7", lineup=LINEUP)
    detail = page(Page.DETAIL, stage=b.stage, employee_name=lambda **kw: identity, equipped_names=lambda: worn)
    gear = world.war._autonomous_detail_gear(detail, b.stage, fly.unit.name)
    if identity != fly.unit.name or not all(worn):
        assert gear is None
    target = fly if identity == fly.unit.name else xue
    checked = world.war.autonomous_strategy._view(b, ((target.point, worn),))
    assert checked.firefly_core_gear_ready == ready


def test_firefly_investment_replays_actual_3_2_and_confirms_cheer(world, monkeypatch):
    war = world.war
    field = tuple(slot("back", i, replace(FILLER, name=n)) for i,n in
                  enumerate(("乱破", "大丽花", "千冶·刃", "藿藿", "灵砂")))
    b = board(*field, stage="3-1", hp=51, lineup=LINEUP, final_node="3-7")
    f = page(Page.CHOICE, ("返利+", 460, 490), ("每购买3个5费角色获得3金币。立刻获得6金币。", 460, 553),
             ("片场解散", 960, 490), ("你的主角们主角光环全部失效。", 960, 553),
             ("应援团", 1460, 490), ("进入战斗时，如果后排至少有4个角色，我方小队速度增幅提高15%。", 1460, 553),
             choice="请选择投资策略", stage="3-2")
    war.last_board = b
    assert selected_card(war, f).text == "应援团"
    war.last_board = replace(b, slots=field[:2])
    assert selected_card(war, f).text == "应援团"
    war.last_board = b
    f = page(Page.CHOICE, choice=f.choice, stage=f.stage, labels=f.labels)
    f.image = f.image.copy()
    ImageDraw.Draw(f.image).line((340, 192, 580, 192), fill="white", width=4)
    assert f.investment_selected_column() == 0
    confirm = task.ui.Label("确认", (960, 984))
    monkeypatch.setattr(f, "investment_confirm", lambda **_: confirm)
    def check(frame, option, confirm, advanced, message, **kw):
        assert not kw["ready_confirm"](frame)
        assert option(frame, 0).text == "应援团"
        selected = page(Page.CHOICE, choice=frame.choice, stage=frame.stage)
        selected.labels = frame.labels
        selected.image = frame.image.copy()
        ImageDraw.Draw(selected.image).line((340, 192, 580, 192), fill="black", width=4)
        ImageDraw.Draw(selected.image).line((1340, 192, 1580, 192), fill="white", width=4)
        monkeypatch.setattr(selected, "investment_confirm", lambda **_: task.ui.Label("确认", (960, 984)))
        kw["on_select"](selected, None)
        assert kw["ready_confirm"](selected)
        kw["on_confirm"](selected)
        return page(Page.BOARD, stage="3-2")
    monkeypatch.setattr(war, "_choose_single", check)
    snapshot = war._autonomous_dialog_snapshot(f)
    result = war.autonomous_strategy.decide_dialog(replace(snapshot, refresh_available=False))
    assert war._submit_autonomous_investment(f, snapshot, result).page == Page.BOARD
    assert "应援团" in war.autonomous_strategy.investments


def test_firefly_neutral_investment_beats_harm_and_does_not_pick_an_empty_column(world):
    war = world.war
    f = page(Page.CHOICE, ("片场解散", 460, 490), ("你的主角光环全部失效。", 460, 574),
             ("返利", 1460, 490), ("改变本次开拓的背景音乐。", 1460, 574), choice="请选择投资策略")
    assert selected_card(war, f).text == "返利"


def test_firefly_joint_investments_score_and_confirm_both_effects(world, monkeypatch):
    war = world.war
    f = page(Page.CHOICE, ("选择一个", 515, 248), ("两个都带走", 1220, 248), choice="请选择投资策略")
    x, y, z = [f.investment_card_point(i)[0] for i in range(3)]
    f.labels += labels(("返利", x, 568), ("改变当前背景。", x, 622),
                       ("小复制", y, 568), ("获得员工投影仪", y, 622),
                       ("片场解散", z, 568), ("主角光环全部失效", z, 622))
    assert selected_card(war, f).text == "返利"
    # 标题复核已读取首帧像素，选中后的画面是新的一帧。
    f = firefly_frame(f.image.copy(), f.labels)
    f.__dict__.update(page=Page.CHOICE, choice="请选择投资策略")
    for center in (y, z):
        ImageDraw.Draw(f.image).line((center-118, 190, center+118, 190), fill="white", width=4)
    assert f.investment_selected_column() in (1, 2)
    monkeypatch.setattr(f, "investment_confirm", lambda **_: task.ui.Label("确认", (960, 984)))
    def confirm_group(frame, option, confirm, advanced, message, **kw):
        assert not kw["ready_confirm"](frame)
        assert option(frame, 0).text == "小复制"
        kw["on_select"](frame, None)
        assert kw["ready_confirm"](frame)
        kw["on_confirm"](frame)
        return page(Page.BOARD)
    monkeypatch.setattr(war, "_choose_single", confirm_group)
    war._submit_autonomous_investment(f, war._autonomous_dialog_snapshot(f), cw.SelectDialogIndicesAction((1, 2)))
    assert {"小复制", "片场解散"} <= war.autonomous_strategy.investments


def test_firefly_opening_environment_recheck_tolerates_effect_drift_only(monkeypatch, world):
    war = world.war
    def screen(effect, right="劳务派遣合同"):
        return page(Page.CHOICE, ("尾彩", 440, 394), (effect, 440, 481),
                    ("反击邀请", 960, 394), (right, 1460, 394), ("剩余次数：1", 770, 984),
                    choice="投资环境", stage="1-1")

    original = screen("右侧为棱彩品质")
    snapshot = war._autonomous_dialog_snapshot(original)
    assert war.autonomous_strategy.decide_dialog(snapshot) == cw.RefreshDialogAction()
    after_refresh = replace(snapshot, refresh_available=False)
    action = war.autonomous_strategy.decide_dialog(after_refresh)
    assert action.indices == (0,)

    def verify(frame, option, confirm, advanced, message, **kw):
        current = screen("右侧为棱采品质")
        assert war._autonomous_dialog_snapshot(current).cards != snapshot.cards
        assert option(current, 0).text == "尾彩"
        assert option(screen("右侧为棱彩品质", right="进化算法"), 0) is None
        return current

    monkeypatch.setattr(war, "_choose_single", verify)
    war._submit_autonomous_investment(original, after_refresh, action)
    assert not war.autonomous_strategy.investments


def test_firefly_empty_investment_selects_left_without_crediting_unknown_card(monkeypatch, world):
    war = world.war
    f = enable_investment_confirm(page(Page.CHOICE, choice="投资环境"))
    state = war._autonomous_dialog_snapshot(f)
    assert all(not card.title for card in state.cards)
    action = war.autonomous_strategy.decide_dialog(state)
    assert action.indices == (0,)
    def verify(frame, option, confirm, advanced, message, **kw):
        assert not kw["ready_confirm"](frame)
        assert option(frame, 0).point == f.investment_card_point(0)
        kw["on_select"](frame, None)
        assert kw["ready_confirm"](frame)
        kw["on_confirm"](frame)
        return page(Page.BOARD)
    monkeypatch.setattr(war, "_choose_single", verify)
    assert war._submit_autonomous_investment(f, state, action).page == Page.BOARD
    assert not war.autonomous_strategy.investments


def test_firefly_investment_three_threes_uses_same_score_after_board_changes(world):
    war = world.war
    core = replace(CORE, name="流萤", stars=3, equipment=3, cost=2)
    field = (slot("front", 0, core), slot("back", 0, replace(FILLER, name="乱破", cost=3, stars=2, equipment=0)),
             slot("back", 1, replace(FILLER, name="寒鸦", cost=4, stars=1, equipment=0)))
    war.last_board = board(*field, lineup=LINEUP, stage="3-1", final_node="3-7")
    f = page(Page.CHOICE, ("打人就打脸·金", 460, 490), ("幸运一击后使敌人受到的伤害提高10%。", 460, 574),
             ("四费晋升", 960, 490), ("你购买的下1个4费角色将立刻升到2星。获得12金币。", 960, 574),
             ("三三三", 1460, 490), ("3星/3费/穿戴3件装备的角色，获得10%速度增幅和25%前/后台强度。", 1460, 574),
             choice="请选择投资策略", stage="3-2")
    assert selected_card(war, f).text == "三三三"
    war.last_board = replace(war.last_board, slots=(slot("bench", 0, core),
                             slot("front", 0, replace(core, stars=None, equipment=None)), field[2]))
    assert selected_card(war, f).text == "三三三"


def late_sparkle_board():
    def card(zone, index, name, stars=1):
        both = name in {"大丽花", "忘归人"}
        return slot(zone, index, policy.Unit(name, both or name not in {"寒鸦", "乱破", "风堇", "白露"},
                                            both or name in {"寒鸦", "乱破", "风堇", "白露"}, stars, equipment=0))
    return board(
        card("front", 0, "流萤", 2), card("front", 1, "大丽花", 2),
        card("front", 2, "波提欧"), card("front", 3, "雪衣"),
        card("back", 0, "风堇"), slot("back", 1), card("back", 2, "忘归人"), card("back", 3, "寒鸦"),
        card("back", 4, "乱破"), slot("back", 5), replace(slot("back", 6, occupied=True), blocked=True),
        card("bench", 0, "流萤", 2), card("bench", 1, "波提欧"), card("bench", 2, "花火", 2),
        slot("bench", 3), card("bench", 4, "流萤"), card("bench", 5, "白露", 2),
        card("bench", 6, "流萤"), card("bench", 7, "乱破"), slot("bench", 8),
        stage="3-4", used=9, capacity=9, level=8, exp=(16, 72), hp=79, recent_loss=21, consecutive_losses=2,
        gold=76, lineup=LINEUP, final_node="3-7",
    )


def test_3_4_after_loss_levels_before_replacing_boothill_and_fills_new_seat(world, monkeypatch):
    b = late_sparkle_board()
    war = world.war
    war.pointer_parked_stage = b.stage
    frame = page(Page.BOARD, ("购买经验", 290, 870), stage=b.stage, experience_cost=4,
                 active_reward_node=False, capacity=(9, 9), inventory_craft_buttons=None)
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    monkeypatch.setattr(war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(war, "_read_board", lambda f: (f, b))
    purchases = []
    def buy(f, before, price, action):
        nonlocal b
        assert before.exp == b.exp and before.gold == b.gold and price == 4
        assert action.times == 14 - len(purchases) and action.budget == action.times * price
        assert not policy.should_refresh(b, 3, 0, experience_price=price)
        purchases.append(price)
        b = replace(b, gold=b.gold - price, exp=(b.exp[0] + 4, b.exp[1]))
        if b.exp[0] == 72:
            b = replace(b, level=9, capacity=10, exp=(0, 80))
        return page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity), experience_cost=price,
                    gold=b.gold, level=b.level, experience=b.exp), None
    monkeypatch.setattr(war, "_pay_experience", buy)
    # 一次规划覆盖十四笔核账。升级后必须先用新棋盘，不能继续点经验或按原先满编阵容换人。
    war.autonomous_strategy.combat_losses.append(b.recent_loss)
    action = war.autonomous_strategy.decide_prep(cw.PrepSnapshot(b, experience_cost=4))
    assert isinstance(action, cw.BuyExpAction) and action.times == 14
    frame = war._execute_autonomous_prep(frame, b, action)
    assert b.level == 9 and frame.capacity == (9, 10)
    assert isinstance(war.autonomous_strategy.decide_prep(cw.PrepSnapshot(b, experience_cost=4)),
                      cw.MoveUnitAction)
    assert len(purchases) == 14 and b.gold == 20
    final = settle_deployment(b)
    assert final.used == 10
    assert policy.FIREFLY_BREAK <= {s.unit.name for s in final.field if s.unit}
    assert any(s.zone == "front" and s.unit and s.unit.name == "花火" for s in final.field)


@pytest.mark.parametrize("loss,gold,upgrade", [(1, 56, True), (1, 55, False), (0, 76, False), (0, 106, True)])
def test_sparkle_is_kept_even_when_the_sixth_break_seat_is_unaffordable(loss, gold, upgrade):
    b = replace(late_sparkle_board(), recent_loss=loss, consecutive_losses=0, gold=gold)
    assert policy.should_buy_exp(b, 4) is upgrade
    if not upgrade:
        final = settle_deployment(b)
        names = {s.unit.name for s in final.field if s.unit}
        assert {"流萤", "花火", "雪衣", "大丽花", "忘归人", "寒鸦", "风堇"} <= names
        assert len(names & {"波提欧", "乱破"}) == 1
        sparkle = next(s for s in final.field if s.unit and s.unit.name == "花火")
        assert not policy.can_move(final, sparkle, final.empty_bench[0])
        assert not policy.deployment(replace(final, stage="3-5"))


def test_duplicate_bench_and_extra_sustain_do_not_count_as_a_ninth_teammate():
    b = late_sparkle_board()
    without = replace(b, slots=tuple(s for s in b.slots if not s.unit or s.unit.name != "花火"))
    assert not policy.should_buy_exp(without, 4)
    assert policy.shop_purchase(without, (policy.Offer("花火", 2, (960, 440), 2, True),))
    alternative = replace(b, slots=tuple(replace(s, unit=replace(s.unit, name="翡翠"))
                                           if s.unit and s.unit.name == "寒鸦" else s for s in b.slots))
    assert policy.should_buy_exp(alternative, 4)


def test_firefly_prefers_level_nine_and_skips_retired_six_break_search():
    fly = slot("front", 0, replace(CORE, name="流萤", stars=3, equipment=3))
    other = tuple(slot("back", i, replace(FILLER, name=n)) for i, n in
                  enumerate(("乱破", "大丽花", "波提欧", "忘归人", "灵砂", "白露")))
    spare = (slot("front", 1), slot("bench", 0), slot("bench", 1), slot("bench", 2))
    b = board(fly, *other, *spare, lineup=LINEUP,
              used=9, capacity=9, stage="3-2", level=8, hp=100, gold=71, exp=(4,72), final_node="3-7")
    assert not policy.should_buy_exp(replace(b, gold=130), 4)
    ready = replace(b, slots=(*b.slots, slot("bench", 3, replace(BAILU, name="寒鸦"))))
    assert not policy.should_buy_exp(replace(ready, gold=117), 4)
    assert policy.should_buy_exp(replace(ready, gold=118), 4)
    encounter = replace(b, level=9, stage="3-5", gold=14)
    assert policy.should_refresh(encounter, 2, 0, experience_price=4)
    assert policy.should_refresh(replace(encounter, gold=12), 2, 1, experience_price=4)
    assert policy.should_refresh(replace(encounter, gold=10), 2, 2, experience_price=4)
    xueyi = policy.Offer("雪衣", 5, (460,200), 0, front=True)
    healer = policy.Offer("风堇", 4, (960,200), 1)
    final = replace(encounter, stage="3-7", gold=79)
    assert policy.shop_purchase(final, (healer,), experience_price=4) == healer
    assert policy.shop_purchase(final, (replace(healer, name="藿藿"),), experience_price=4) is None
    assert policy.shop_purchase(final, (healer, xueyi), experience_price=4) == xueyi
    parked = replace(encounter, slots=(*encounter.slots, slot("bench", 3, replace(FILLER, name="雪衣"))))
    assert policy.should_refresh(parked, 2, 0, experience_price=4)


def test_firefly_prices_growing_team_speed_over_backline_blessing_in_first_plane(world):
    war = world.war
    war.mode = "normal"
    war.last_board = board(stage="1-2", hp=84, lineup=LINEUP, final_node="3-7")
    f = page(Page.CHOICE, ("和平手枪祝福", 460, 490), ("获得1个和平手枪。我方小队获得30%后台强度和15初始能量。", 460, 578),
             ("打通上下游·金", 960, 490), ("我方小队速度增幅提高10%。每个节点开始时，速度增幅额外提高1%。", 960, 578),
             ("公司军火更新·金", 1460, 490), ("每次进入新节点时，物品栏里的装备变为同品质的其他装备。", 1460, 578),
             choice="请选择投资策略", stage="1-3")
    assert selected_card(war, f).text == "打通上下游·金"
    scores = policy.FIREFLY_INVESTMENT_SCORES
    assert scores["打通上下游·金"] > scores["和平手枪祝福"] > scores["公司军火更新·金"]
    assert scores["健康充值"] > scores["和平手枪祝福"]


def test_firefly_healthy_plane_two_encounter_buys_and_fields_one_sustain_before_damage():
    fly = replace(CORE, name="流萤", stars=2, equipment=1)
    other = tuple(slot("back", i, replace(FILLER, name=n, stars=1, equipment=0)) for i,n in
                  enumerate(("波提欧", "大丽花", "乱破", "忘归人")))
    field = (slot("front", 0, fly), slot("front", 1, replace(SPARKLE, equipment=0)), *other)
    bench = (slot("bench", 0, fly), slot("bench", 1, replace(fly, stars=1)), slot("bench", 2), slot("bench", 3))
    b = board(*field, slot("back", 4), *bench, lineup=LINEUP,
              stage="2-5", final_node="3-7", capacity=6, used=6, level=6, hp=100, gold=89, exp=(15,40))
    assert policy.firefly_copy_count(b, "流萤") == 7
    assert not policy.should_refresh(b, 2, 4, experience_price=4)
    assert not policy.should_refresh(b, 2, 12, experience_price=4)
    assert policy.should_buy_exp(b, 4)
    offer = policy.Offer("娜塔莎", 2, (460,200), 0)
    assert policy.shop_purchase(b, (offer,), experience_price=4) == offer
    heal = slot("bench", 2, replace(BAILU, name="娜塔莎", equipment=0))
    held = replace(b, slots=(*field, slot("back", 4), *bench[:2], heal, bench[-1]))
    moves = policy.deployment(held)
    assert any(source == heal for source, _ in moves)
    assert all(source.unit.name != "流萤" for source, _ in moves)
    assert not policy.should_refresh(replace(held, gold=32), 2, 4, experience_price=4)


def test_firefly_only_pays_for_third_star_at_1_7_and_levels_in_plane_two():
    fly = replace(CORE, name="流萤", stars=2)
    field = (slot("front", 0, fly), slot("back", 0, BAILU), slot("bench", 0, fly),
             slot("bench", 1, replace(fly, stars=1)), slot("bench", 2), slot("bench", 3))
    b = board(*field, stage="1-7", level=6, gold=44, hp=85, used=2, capacity=2,
              exp=(20, 40), lineup=LINEUP)
    assert policy.should_refresh(b, 2, 2, experience_price=4)
    assert not policy.should_buy_exp(b, 4)
    assert not policy.should_refresh(replace(b, gold=13), 2, 2, experience_price=4)
    assert not policy.should_refresh(replace(b, stage="2-3"), 2, 2, experience_price=4)
    assert not policy.should_buy_exp(replace(b, stage="2-3"), 4)
    one = replace(b, slots=(slot("front", 0, replace(fly, stars=1)), *field[1:2], *field[-2:]))
    assert not policy.should_refresh(replace(one, stage="1-8", gold=4), 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(one, stage="1-8", gold=24), 2, 0, experience_price=4)
    assert not policy.should_buy_exp(replace(one, stage="2-1"), 4)


@pytest.mark.parametrize("hp,reserve,four", [(28, "花火", True), (40, "翡翠", True), (28, "白露", False)])
def test_first_plane_retains_the_only_boothill_even_at_low_health(hp, reserve, four):
    def member(zone, index, name):
        return slot(zone, index, replace(CORE, name=name, equipment=0))
    cowboy = member("bench", 1, "波提欧")
    b = board(member("front", 0, "流萤"), member("front", 1, "大丽花"), member("back", 0, "忘归人"),
              member("back", 1, "乱破" if four else "星期日"), member("back", 2, "风堇"),
              member("bench", 0, reserve), cowboy, member("bench", 2, "流萤"), stage="1-7",
              hp=hp, recent_loss=15, used=5, capacity=5, lineup=LINEUP)
    assert cowboy not in policy.retired_firefly_carries(b)
    assert cowboy not in policy.disposable_bench(b)
    assert cowboy not in policy.overflow_reserves(b)


def test_five_breakers_keep_boothill_when_adding_sustain_or_xueyi():
    fly, bh, dahlia, fugue, rappa = [replace(CORE, name=n, equipment=0) for n in
                                     ("流萤", "波提欧", "大丽花", "忘归人", "乱破")]
    state = board(slot("front",0,fly), slot("front",1,bh), slot("front",2), slot("back",0,dahlia),
                  slot("back",1,fugue), slot("back",2,rappa), slot("back",3), slot("bench",0,BAILU),
                  slot("bench",1), stage="2-3", used=5, capacity=5, lineup=LINEUP)
    moves = policy.deployment(state)
    assert moves[0][0].unit.name not in {"流萤", "波提欧"} and moves[-1][0].unit.name == "白露"
    six = replace(state, used=6, capacity=7,
                  slots=tuple(slot("back",4,BAILU) if s.zone=="bench" and s.unit==BAILU else s for s in state.slots)
                  + (slot("bench",2,replace(fly,name="雪衣")),))
    assert policy.deployment(six)[-1][0].unit.name == "雪衣"


def test_firefly_storm_and_survival_do_not_cost_core_materials():
    Equipment, EquipmentOption, equipment_score = policy.Equipment, policy.EquipmentOption, policy.equipment_score
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=1))
    snow = slot("front", 1, replace(CORE, name="雪衣", equipment=0))
    heal = slot("back", 0, BAILU)
    b = board(fly,snow,heal,lineup=LINEUP,stage="2-1",needs_survival_gear=True)
    def score(who,name,parts=()):
        return equipment_score(b,EquipmentOption(who, Equipment(name,parts), ()))
    assert score(snow,"火力风暴潮") > score(fly,"火力风暴潮") == 0
    assert score(snow,"火力风暴潮",("轮滑鞋","折叠小刀")) == 0
    assert score(heal,"掩体生成枪",("生命之花","和平手枪")) > score(heal,"生命之环")
    assert score(heal,"生命之花") == score(fly,"痛觉阻断芯片") == 0


@pytest.mark.parametrize(("gear","tool","expected"), [
    (("火力风暴潮","反重力皮靴"), True, True),
    (("火力风暴潮","反重力皮靴"), False, False),
    ((None,"反重力皮靴"), True, False),
])
def test_transfer_only_identified_storm_after_xueyi_joins(world, monkeypatch, gear, tool, expected):
    fly = slot("front",0,replace(CORE,name="流萤",equipment=2))
    snow = slot("front",1,replace(CORE,name="雪衣",equipment=0))
    b = board(fly,snow,stage="3-1",lineup=LINEUP)
    strategy = world.war.autonomous_strategy
    state = _p4_bag(b, gear=((fly.point, gear),), charges=int(tool))
    action = strategy.decide_inventory_equip(state)
    assert isinstance(action, cw.DisassembleAction) is expected
    if expected:
        assert action.slot == fly and action.replacement == snow and action.purpose == "transfer"
        assert action.expected_worn == gear and action.inherit_to == "雪衣"
        strategy.record_disassembly(action.inherit_to, gear)
        bare = replace(fly, unit=replace(fly.unit, equipment=0))
        equip = strategy.decide_inventory_equip(_p4_bag(replace(b, slots=(bare, snow)), ("火力风暴潮",)))
        assert equip.slot == snow and equip.item == "火力风暴潮"
        snow = replace(snow, unit=replace(snow.unit, equipment=1))
        b = replace(b, slots=(bare, snow))
        strategy.observe_inventory((), ((snow.point, (equip.item,)),))
    else:
        assert isinstance(action, cw.SkipEquipAction)
    assert strategy._view(b).xueyi_has_storm is expected


@pytest.mark.parametrize("phase",["prepare","advance"])
def test_firefly_first_reward_picks_up_blue_and_silver_before_combat(world, monkeypatch, phase):
    war=world.war
    war.pointer_parked_stage="1-1"
    before=page(Page.BOARD,stage="1-1",active_reward_node=True,shop_open=False)
    popup=page(Page.CHOICE,stage="1-1")
    monkeypatch.setattr(war,"_settle_board",lambda frame:frame)
    monkeypatch.setattr(before,"halo_preview",lambda:False)
    monkeypatch.setattr(before, "reward_orbs", lambda *, include_large: ((1426, 290), (1395, 400)))
    take = Mock(return_value=popup)
    monkeypatch.setattr(war, "_gather", take)
    monkeypatch.setattr(war, "_advance_autonomous_board", Mock(side_effect=AssertionError("出战前还有奖励球")))
    team = board(stage="1-1", used=0)
    before.board_advance = Label("出战", (1800, 971)) if phase != "prepare" else None
    monkeypatch.setattr(war, "_read_board", lambda frame, **kw: (frame, team))
    assert war._run_autonomous_prepare(before) is popup
    take.assert_called_once_with(before)


@pytest.mark.parametrize("reverse_reserves", (False, True))
def test_firefly_opening_four_break_uses_spare_seat_and_stops(reverse_reserves):
    fly = replace(CORE, name="流萤", stars=1)
    reserves = [replace(CER, name="大丽花", front=True), CER, CORE]
    if reverse_reserves:
        reserves.reverse()
    state = board(slot("front",0,fly), slot("front",1,replace(fly,name="波提欧")), slot("front",2),
                  slot("back",0,replace(BAILU,name="真珠")), slot("back",1,replace(CER,name="忘归人")),
                  slot("back",2,replace(BAILU,name="灵砂")),slot("back",3),
                  *(slot("bench",i,u) for i,u in enumerate(reserves)),slot("bench",3),slot("bench",4),
                  lineup=LINEUP,stage="1-6",used=5,capacity=6,level=6,hp=60)
    prior=set()
    while moves := policy.deployment(state):
        layout=task.StrategyRunner._deployment_layout(state)
        assert layout not in prior and len(prior) < 10
        prior.add(layout)
        for move in moves:
            state=apply_deployment(state,move)
    field={s.unit.name for s in state.field if s.unit}
    assert state.used==6 and {"流萤","波提欧","忘归人","大丽花"} <= field
    assert len(field & state.sustain) <= 1
    assert not policy.deployment(state)


@pytest.mark.parametrize("step", ["before", "drag", "confirm", "reforge"])
def test_1_9_dance_interrupts_bag_action_without_claiming_a_receipt(world, monkeypatch, step):
    war = world.war
    b = board(stage="1-9", lineup=LINEUP)
    drill, shoe = ((1844, 248), "以太钻头"), ((1844, 405), "轮滑鞋")
    furnace = ((1769, 157), "冶金炉")
    before = page(Page.BOARD, stage=b.stage, smelting_furnace=furnace[0], reforge_charges=None,
                  visible_inventory_equipment=lambda: (drill, shoe), inventory_craft_buttons=None)
    preview = page(Page.INVENTORY_CRAFT, stage=b.stage, inventory_craft_buttons=((800, 600), (1100, 600)),
                   synthesis_materials=("以太钻头", "轮滑鞋"))
    dance = page(Page.DANCE, stage=b.stage)
    state = drive(monkeypatch, world, before, lambda st, p: setattr(st, "frame", dance))
    if step == "before":
        state.frame = dance
    def drag(*args, **kwargs):
        state.frame = preview if step == "confirm" else dance
        return True
    world.auto.drag_mouse.side_effect = drag
    before.capacity = (b.used, b.capacity)
    inventory_frame(before)
    action = (cw.ReforgeItemAction(shoe[1], source_cell=shoe[0], furnace=furnace[0], allow_icon_only=True)
              if step == "reforge" else cw.CraftEquipmentAction((drill[1], shoe[1]), "光速螺旋桨", source_cells=(drill[0], shoe[0])))
    assert war._board_pair(before, b, action) is dance
    assert world.auto.drag_mouse.call_count == int(step != "before")
    assert len(state.clicks) == int(step == "confirm")
    assert bool(war._pending_equipment) == (step in ("confirm", "reforge"))
    assert world.now[0] < 5
    handler = Mock(return_value=before)
    monkeypatch.setattr(war, "_dance", handler)
    # 首帧只有共舞弹窗，公共复核应当等到下一帧读全两名角色才交给选择流程。
    state.frame = page(Page.DANCE, ("流萤", 751, 355), ("花火", 1050, 355), stage=b.stage)
    assert war._play_step(dance) is before
    handler.assert_called_once()
    assert handler.call_args.args == (state.frame,) and callable(handler.call_args.kwargs["select_card"])


def test_reforge_accepts_a_box_only_in_a_previously_empty_seat(world, monkeypatch):
    notified = Mock(wraps=world.war.autonomous_strategy.record_equipment_progress)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_equipment_progress", notified)
    furnace = (1769, 157)
    drill = ((1844, 248), "以太钻头")
    knife = ((1844, 325), "折叠小刀")
    empty = slot("bench", 0)
    before = page(Page.BOARD, stage="1-3", smelting_furnace=furnace, reforge_charges=None,
                  visible_inventory_equipment=lambda: (drill, knife), bench_slots=lambda: (empty,))
    opened = ("开启", empty.point[0], 950)
    after = page(Page.BOARD, opened, stage="1-3", smelting_furnace=None,
                 visible_inventory_equipment=lambda: (drill,), bench_slots=lambda: (replace(empty, occupied=True),))

    for f in (before, after):
        f.capacity = (2, 3)
        inventory_frame(f)
    action = cw.ReforgeItemAction(knife[1], source_cell=knife[0], furnace=furnace, allow_icon_only=True)
    def drag(frame, locate, received, *args, **kwargs):
        assert locate(frame) == (furnace, knife[0])
        kwargs["before_drag"]()
        assert received(after)
        assert not received(before)
        no_box = page(Page.BOARD, stage="1-3", capacity=(2, 3), bench_slots=lambda: (empty,))
        assert not received(inventory_frame(no_box, bag=(drill,)))
        missing = page(Page.BOARD, opened, stage="1-3", capacity=(2, 3))
        assert not received(inventory_frame(missing, bag=()))
        wrong = page(Page.BOARD, ("开启", empty.point[0]+140, 950), stage="1-3", capacity=(2, 3),
                     bench_slots=lambda: (replace(empty, occupied=True),))
        assert not received(inventory_frame(wrong, bag=(drill,)))
        return after

    monkeypatch.setattr(world.war, "_drag_to", drag)
    assert world.war._board_pair(before, board(), action) is after
    assert notified.call_args.args[0].new_box


def test_survival_recipe_and_reforge_reserve_firefly_materials():
    surplus_for_reforge, survival_recipe = policy.surplus_for_reforge, policy.survival_recipe
    heal=slot("back",0,BAILU)
    state=board(heal,lineup=LINEUP)
    def inv(*names):
        return tuple(((1800,245+65*i),n) for i,n in enumerate(names))
    def plan(*names):
        return survival_recipe(inv(*names),state,[heal])
    assert plan("生命之花","光能电池","量产型装甲")[0]=="绝对热量"
    assert plan("生命之花","量产型装甲")[0]=="痛觉阻断芯片"
    assert plan("量产型装甲","以太钻头","轮滑鞋") is None
    assert plan("量产型装甲","以太钻头","以太钻头")[0]=="闪光手榴弹"
    assert surplus_for_reforge(inv("轮滑鞋","以太钻头","生命之花","光能电池"),needs_survival=True) is None
    assert surplus_for_reforge(inv("轮滑鞋","以太钻头","以太钻头","生命之花"),needs_survival=True)[1]=="以太钻头"
    pair = inv("和平手枪","以太钻头")
    assert surplus_for_reforge(pair, needs_survival=False, seek_second_boot=True)[1] == "以太钻头"
    assert surplus_for_reforge(pair, needs_survival=True, seek_second_boot=True) is None
    assert surplus_for_reforge(pair, needs_survival=False) is None
    assert surplus_for_reforge(inv("轮滑鞋","以太钻头"), needs_survival=False, seek_second_boot=True)[1] == "以太钻头"


def test_shared_visible_inventory_reads_expanded_columns_once(monkeypatch):
    frame = ui.Frame(CANVAS, ())
    usable = {(1844, 248): "轮滑鞋", (1766, 248): "和平手枪", (1688, 248): "光能电池"}
    monkeypatch.setattr(frame, "inventory_items", lambda: ((1844, 248),))
    monkeypatch.setattr(frame, "_inventory_column", lambda x: ((x, 248),) if x != 1610 else ())
    monkeypatch.setattr(frame, "equipment_icon", lambda x, y: usable.get((x, y)))
    monkeypatch.setattr(frame, "inventory_equipment", Mock(side_effect=AssertionError("重复扫描背包列")))
    assert frame.visible_inventory_equipment() == tuple(usable.items())


def test_shared_supply_observes_unknown_characters_without_choosing_cards():
    frame = ui.Frame(CANVAS, labels(("轮滑鞋", 482, 700), ("生命之花", 960, 700)))
    cards = frame.supply_cards((482, 960), detailed=True)
    assert [(label.text, label.point, item) for label, item, _ in cards] == [
        ("", (482, 566), "轮滑鞋"), ("", (960, 566), "生命之花"),
    ]
    observed = policy.FireflyRunner._autonomous_supply_cards(frame, (482, 960))
    assert observed == cards
    state = cw.DialogSnapshot(Page.CHOICE, "补给阶段", "1-1", None, cards=tuple(
        cw.DialogCard(i, label.text, point=label.point, supply_item=item) for i, (label, item, _) in enumerate(observed)))
    action = policy.AUTONOMOUS_STRATEGY().decide_dialog(state)
    assert action.indices == (0,)


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
def test_shop_recovers_actual_quotes_and_clipped_blue_name(frame_type, monkeypatch):
    purple, blue, gold = (367 + 269 * i for i in (1, 3, 4))
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x, color in ((purple, (143, 109, 248)), (blue, (89, 112, 226)), (gold, tuple(map(int, ui.CARD_COST_PALETTE[4])))):
        draw.rectangle((x + 152, 293, x + 169, 316), fill=color)
    frame = frame_type(image, labels(("藿藿", purple + 50, 302), ("光", blue + 45, 302),
                                ("3", blue + 227, 302), ("雪衣", gold + 48, 302)))
    monkeypatch.setattr(frame, "match", lambda *args, **kwargs: None)
    read = Mock(side_effect=lambda area, **_: "4" if area[0] < blue else "爻光" if area[0] < gold else "5")
    monkeypatch.setattr(frame, "read_local", read)
    assert [(o.column, o.name, o.cost) for o in frame.offers] == [(1, "藿藿", 4), (3, "爻光", 3), (4, "雪衣", 5)]
    read.assert_any_call((blue + 3, 289, blue + 159, 318), original_size=True)


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
@pytest.mark.parametrize("column, local, direct, expected", [
    (2, "藿蕾", "藿藿", "藿藿"),
    (0, None, "千冶刃", "千冶·刃"),
    (4, "", "寒鸦", "寒鸦"),
])
def test_shop_direct_name_reuses_the_same_crop_once(frame_type, column, local, direct, expected):
    x = 367 + 269 * column
    frame = frame_type(CANVAS, labels(("4", x + 227, 302)))
    frame.match = lambda *_: False
    frame.shop_slot_empty = lambda index: index != column
    frame.offer_border_cost = lambda left: 4 if left == x else None
    frame.read_local = Mock(side_effect=(local, direct))
    offers = frame.offers
    assert [(o.column, o.name, o.cost) for o in offers] == [(column, expected, 4)]
    assert frame.offers is offers and not frame.shop_read_failures
    area = (x + 3, 289, x + 159, 318)
    assert [(call.args, call.kwargs) for call in frame.read_local.call_args_list] == [
        ((area,), {"original_size": True}), ((area,), {"recognition_only": True}),
    ]


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
@pytest.mark.parametrize("rows, rejection", [
    ([("藿藿", .72)], None),
    ([("藿藿", .719)], "直接识别名称=None"),
    ([("藿藿", .99), ("寒鸦", .99)], "直接识别名称=None"),
    ([], "直接识别名称=None"),
    ([("藿蕾", .99)], "直接识别名称='藿蕾'"),
    ([("花火", .99)], "图鉴费用与底栏费用不符"),
])
def test_shop_direct_name_requires_one_confident_same_cost_match(frame_type, rows, rejection, monkeypatch):
    from module.ocr import ocr

    frame = frame_type(CANVAS, labels(("4", 1132, 302)))
    frame.match = lambda *_: False
    frame.shop_slot_empty = lambda column: column != 2
    frame.offer_border_cost = lambda x: 4 if x == 905 else None
    local = Mock(return_value=("藿蕾", .66))
    direct = Mock(return_value=[(None, row) for row in rows])
    monkeypatch.setattr(ocr, "recognize_single_line", local)
    monkeypatch.setattr(ocr, "recognize_multi_lines", direct)
    offers = frame.offers
    assert direct.call_count == 1
    assert local.call_count == (1 if rejection is None else 2)
    assert direct.call_args.kwargs == {"recognition_only": True}
    if rejection is None:
        assert [(o.column, o.name, o.cost) for o in offers] == [(2, "藿藿", 4)]
        assert not frame.shop_read_failures
    else:
        assert not offers and set(frame.shop_read_failures) == {2}
        failure = frame.shop_read_failures[2]
        assert not failure.blank and "局部名称='藿蕾'" in failure.detail
        assert rejection in failure.detail


@pytest.mark.parametrize("reading", ("干冶·刃", "千冶刃"))
def test_shop_and_character_detail_use_the_same_blade_name(monkeypatch, reading):
    frame = firefly_frame(CANVAS, labels((reading + "4", 420, 302)))
    monkeypatch.setattr(frame, "match", lambda *args, **kwargs: None)
    assert [(o.name, o.cost) for o in frame.offers] == [("千冶·刃", 4)]
    detail = firefly_frame(CANVAS, labels((reading, 1590, ui.DETAIL_NAME[1] + 12)))
    assert detail.employee_name() == "千冶·刃"


def test_fortune_reward_uses_the_supported_popup_layout():
    for frame_type in (ui.Frame, firefly_frame):
        title = labels((ui.FORTUNE_REWARD, 960, 43))
        assert frame_type(CANVAS, title).choice is None
        assert frame_type(CANVAS, title + labels(("查看详情", 960, 380))).choice is None
        for evidence in (("请选择1个", 960, 95), ("请选择一个", 960, 95), ("永动机", 960, 315)):
            assert frame_type(CANVAS, title + labels(evidence)).choice == ui.FORTUNE_REWARD


@pytest.mark.parametrize("buttons, expected", [(None, Page.UNKNOWN), (((1706, 711), (1821, 711)), Page.INVENTORY_CRAFT)])
def test_synthesis_preview_can_cover_board_advance(buttons, expected):
    frame = firefly_frame(CANVAS, labels(("备战阶段", 402, 48), ("2-7", 401, 83),
                                 ("商店", 1620, 977), ("前台区域", 950, 315), ("后台区域", 950, 578)))
    frame.inventory_craft_buttons = buttons
    assert frame.board_advance is None
    assert frame.page == expected


def test_firefly_halo_counts_actual_star_fee_gear_and_one_cost_teammates():
    score = policy.firefly_halo_score
    fly = replace(CORE, name="流萤", stars=2, equipment=1, cost=2)
    assert score("三项冠军", fly) == 0
    assert score("三项冠军", replace(fly, equipment=3)) == 1
    assert score("三项冠军", replace(fly, equipment=3, stars=3)) == 2
    assert score("三项冠军", replace(fly, equipment=3, stars=3, cost=3)) == 3
    ally = _p4_slot("back", 0, "波提欧", stars=3, cost=1)
    team = _p4_board(slot("front", 0, fly))
    assert score("蚁群效应", fly, team) == 0
    assert score("蚁群效应", fly, replace(team, slots=(*team.slots, ally))) == 2


@pytest.mark.parametrize("cost,expected", [(4, 4), (7, 3), (None, 3)])
def test_all_tiers_halo_uses_the_observed_aha_cost(cost, expected):
    fly = _p4_slot("front", 0, "流萤", cost=2)
    team = _p4_board(fly, _p4_slot("back", 0, "忘归人", cost=1), _p4_slot("back", 1, "乱破", cost=3),
                     _p4_slot("back", 2, "雪衣", cost=5), _p4_slot("back", 3, "星神★阿哈", cost=cost))
    assert policy.firefly_halo_score("全阶共鸣", fly.unit, team) == expected


@pytest.mark.parametrize("shift", (0,1,2))
def test_firefly_evolution_beats_off_team_stock_in_each_environment_column(world,shift):
    war = world.war
    cards=(("进化算法","进入新节点时，所有场上角色获得4%前后台强度和2%伤害减免，该效果可叠加。"),
           ("千星商会概念股","开局时获得千星商会角色和初始简易装备。"),
           ("银·金·彩","左中右的选项分别为银金彩品质，并且投资策略刷新次数+2。"))
    ordered=cards[shift:]+cards[:shift]
    words=[(value,x,y) for x,(title,desc) in zip((460,960,1460),ordered)
           for value,y in ((title,400),(desc,485))]
    f=page(Page.CHOICE,*words,choice="投资环境",stage="1-1")
    assert selected_card(war, f).text=="进化算法"
    assert policy.FIREFLY_ENVIRONMENT_SCORES["进化算法"] == 5


@pytest.mark.parametrize(("count","slots","stage","surplus"), ((1,2,"2-7",0),(2,2,"2-7",0),
                         (3,2,"2-7",1),(4,2,"2-7",2),(1,3,"2-7",None),(1,2,"3-7",None)))
def test_last_two_skates_wait_for_fireflys_empty_third_slot(world,monkeypatch,count,slots,stage,surplus):
    Equipment, uses_second_boot_material = policy.Equipment, policy.uses_second_boot_material
    fly=slot("front",0,replace(CORE,name="流萤",equipment=slots))
    state=board(fly,stage=stage,final_node="3-7",lineup=LINEUP,firefly_core_gear_ready=True)
    f=page(Page.BOARD,stage=stage)
    monkeypatch.setattr(f,"card_equipment",lambda target: slots)
    assert f.card_equipment(fly) == slots
    free = policy._FireflyGear(world.war.autonomous_strategy, state, _p4_bag(state, ("轮滑鞋",)*count)).spare_skates
    assert free == surplus
    assert uses_second_boot_material(Equipment("电磁弹射器",("和平手枪","轮滑鞋")),free) == (free==0)
    assert uses_second_boot_material(Equipment("反重力皮靴",(None,None)),free) == (free in (0,1))
    assert not uses_second_boot_material(Equipment("闪光手榴弹",("以太钻头","量产型装甲")),free)
    assert not uses_second_boot_material(Equipment("电磁弹射器"),free)


@pytest.mark.parametrize(("ending_gold", "ending_exp", "accepted"), [
    (63, (30, 72), True), (63, (26, 72), False), (62, (30, 72), False), (63, (32, 72), False),
])
def test_firefly_level_nine_recognizes_an_exact_four_xp_extra_charge(world, monkeypatch,
                                                                     ending_gold, ending_exp, accepted):
    world.war.enemy_affixes = replace(world.war.enemy_affixes, active=("成长的烦恼",))
    field = tuple(slot("front" if i == 0 else "back", i, replace(CORE, name=name))
                  for i, name in enumerate(("流萤", "大丽花", "乱破", "忘归人", "寒鸦", "白露")))
    state = board(*field, stage="3-4", hp=1,
                  used=9, capacity=9, level=8, exp=(26, 72), gold=68, lineup=LINEUP)
    def view(gold, exp):
        return page(Page.BOARD, ("购买经验", 296, 866), stage="3-4", gold=gold, level=8,
                    capacity=(9, 9), experience=exp, experience_cost=4, experience_gain=False)
    before, after = view(68, (26, 72)), view(ending_gold, ending_exp)
    driven = drive(monkeypatch, world, before)
    world.auto.press_key.side_effect = lambda _: setattr(driven, "frame", after) or True
    if accepted:
        assert world.war._buy_exp(before, state, 4, action=replace(exp_action(world.war, state, 4), times=1)) is after
        assert world.war._experience_prices[state.stage, 4, True] == 5
        assert exp_action(world.war, replace(state, gold=58, exp=(34, 72)), 4)
        assert not exp_action(world.war, replace(state, gold=50), 4)
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="经验"):
            world.war._buy_exp(before, state, 4, action=replace(exp_action(world.war, state, 4), times=1))
        assert not world.war._experience_prices
    assert not driven.clicks


@pytest.mark.parametrize("outcome", ["credit", "unchanged", "gold_changed"])
def test_firefly_can_recover_one_missed_level_nine_press(world, monkeypatch, outcome):
    war = world.war
    lineup = LINEUP
    field = tuple(slot("front" if i == 0 else "back", i, replace(CORE, name=name))
                  for i, name in enumerate(("流萤", "大丽花", "乱破", "忘归人", "寒鸦", "白露")))
    state = board(*field, stage="3-2", hp=25,
                  used=9, capacity=9, level=8, exp=(20, 72), gold=57, lineup=lineup)
    def ready(gold, exp):
        return page(Page.BOARD, ("购买经验", 296, 866), stage=state.stage, gold=gold, level=8,
                    capacity=(9, 9), experience=exp, experience_cost=4, experience_gain=False)
    before = ready(57, (20, 72))
    after = ready(53, (24, 72))
    driven = drive(monkeypatch, world, before, lambda run, p: setattr(run, "frame", after)
                   if outcome == "credit" else None)
    if outcome == "gold_changed":
        world.auto.press_key.side_effect = lambda _: setattr(driven, "frame", ready(53, (20, 72))) or True
    if outcome == "credit":
        assert war._buy_exp(before, state, 4, action=replace(exp_action(war, state, 4), times=1)) is after
        assert driven.clicks == [(Page.BOARD, (296, 866))]
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="经验"):
            war._buy_exp(before, state, 4, action=replace(exp_action(war, state, 4), times=1))
        assert len(driven.clicks) == (outcome == "unchanged")
        if outcome == "unchanged":
            with pytest.raises(task.CurrencyWarsUnavailable, match="经验"):
                war._buy_exp(before, state, 4, action=replace(exp_action(war, state, 4), times=1))
            assert len(driven.clicks) == 1


@pytest.mark.parametrize(("charges","worn","has_spare","expect"),[
    (4,("绝对热量",),False,True),(1,("绝对热量",),False,False),
    (4,(None,),False,False),(4,("星航履",),False,False),(4,("绝对热量",),True,False)])
@pytest.mark.parametrize("stage", ["1-7", "3-1"])
def test_healer_change_reuses_verified_defense_preserving_main_wrench(world,monkeypatch,charges,worn,has_spare,expect,stage):
    war=world.war
    gale=slot("back",0,replace(BAILU,name="风堇",equipment=0))
    old=slot("bench",0,replace(BAILU,equipment=1))
    state=board(gale,old,stage=stage,lineup=LINEUP,used=1,capacity=1)
    strategy = war.autonomous_strategy
    bag = ("绝对热量",) if has_spare else ()
    action = strategy.decide_inventory_equip(_p4_bag(state, bag, ((old.point, worn),), charges))
    assert isinstance(action, cw.DisassembleAction) == expect
    if expect:
        assert action.slot == old and action.replacement == gale and action.purpose == "transfer"
        assert action.min_charges == 2
        action = strategy.decide_inventory_equip(_p4_bag(state, ("绝对热量",), charges=charges - 1))
    assert isinstance(action, cw.EquipInventoryItemAction) == (has_spare or expect)
    if has_spare or expect:
        assert action.slot == gale and action.item == "绝对热量"
        gale = replace(gale, unit=replace(gale.unit, equipment=1))
        state = replace(state, slots=(gale, old))
    observed = _p4_bag(state, gear=((gale.point, ("绝对热量",)),) if has_spare or expect else (), charges=charges)
    updated = policy._FireflyGear(strategy, state, observed).board
    assert updated.needs_survival_gear == (not (has_spare or expect) and (stage == "3-1" or charges >= 2))


def test_resume_reads_unidentified_fielded_healer_gear_before_reserving_materials(world, monkeypatch):
    bailu = slot("back", 0, replace(BAILU, equipment=1))
    board_state = board(bailu, stage="2-1", lineup=LINEUP)
    frame = page(Page.BOARD, stage=board_state.stage)
    monkeypatch.setattr(frame, "card_equipment", lambda s: 1)
    monkeypatch.setattr(frame, "field_equipment", lambda s: (None,))
    monkeypatch.setattr(frame, "visible_inventory_equipment", lambda: (((1844, 248), "和平手枪"), ((1844, 325), "以太钻头")))
    runner = world.war
    frame.capacity = (board_state.used, board_state.capacity)
    inventory_frame(frame)
    read = Mock(return_value=("痛觉阻断芯片",))
    detail = page(Page.DETAIL, employee_name=lambda **kw: "白露", equipped_names=read)
    monkeypatch.setattr(runner, "_open_equipment", lambda *args, **kw: detail)
    monkeypatch.setattr(runner, "_close_detail", lambda _: frame)
    assert runner._run_autonomous_inventory_equip(frame, board_state, sync_slot=bailu) is frame
    worn, missing = runner._autonomous_loadouts(board_state, include_confirmed=True)
    assert not missing and worn == ((bailu.point, ("痛觉阻断芯片",)),)
    assert not policy._FireflyGear(runner.autonomous_strategy, board_state, _p4_bag(board_state, gear=worn)).board.needs_survival_gear
    read.assert_called_once_with()


@pytest.mark.parametrize("step", (0, 1))
def test_firefly_rotation_interrupted_by_shop_or_dance(world, monkeypatch, step):
    war = world.war
    outgoing = slot("front", 1, replace(FILLER, name="桂乃芬", stars=2, equipment=1))
    incoming = slot("bench", 0, replace(FILLER, name="花火", stars=1, front=True))
    spare = slot("bench", 2)
    initial = board(outgoing, spare, incoming, stage="1-9", used=1, capacity=1, lineup=LINEUP)
    plan = ((outgoing, spare), (incoming, policy._empty(outgoing)))
    parked = apply_deployment(initial, plan[0])
    before = parked if step else initial
    actual = apply_deployment(before, plan[step])
    if step:
        war._hold_move(initial, plan[0])
    war.deployment_stage = initial.stage
    war.deployment_moves = plan[step:]
    overlay = page(Page.RAIL_SHOP if step else Page.DANCE, stage=initial.stage)
    ready = page(Page.BOARD, stage=initial.stage, capacity=(actual.used, actual.capacity))
    move = Mock(return_value=overlay)
    monkeypatch.setattr(war, "_move", move)
    monkeypatch.setattr(war, "_play_step", lambda f: ready)
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    monkeypatch.setattr(war, "_read_board", lambda f: (f, actual))
    assert war._deploy_move(ready, before, plan[step]) is ready
    move.assert_called_once()
    assert war.deployment_moves == plan[step + 1:]
    assert bool(war.held_deployment) == (step == 0)
    assert not war._deployment_retries


def test_firefly_interrupted_stash_cannot_confirm_fight_between_moves(world, monkeypatch):
    war = world.war
    active, spare = slot("front", 1, CORE), slot("bench", 2)
    team = board(active, spare, stage="3-5", lineup=LINEUP)
    war._hold_move(team, (active, spare))
    monkeypatch.setattr(war, "_click_to", lambda *a, **kw: pytest.fail("不能确认出战"))
    with pytest.raises(task.CurrencyWarsUnavailable, match="调位尚未核实"):
        war._play_step(page(Page.CONFIRM_FIGHT, stage=team.stage))
    assert war.held_deployment and not war._move_dialog_slots


def test_firefly_interrupted_overflow_only_sells_unrelated_reserve(world, monkeypatch):
    war = world.war
    outgoing = slot("front", 0, FILLER)
    parked = slot("bench", 2, FILLER)
    incoming = slot("bench", 1, replace(CER, name="花火"))
    other = slot("bench", 3, replace(CER, name="阿兰", equipment=0))
    actual = board(policy._empty(outgoing), incoming, parked, other, used=0, capacity=1, lineup=LINEUP)
    frame = page(Page.BENCH_FULL, stage=actual.stage, shop_open=False, capacity=(0, 1))
    monkeypatch.setattr(frame, "slots", lambda: actual.slots)
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    monkeypatch.setattr(war, "_read_board", lambda f, **kw: (f, actual))
    frame.experience_cost = None
    monkeypatch.setattr(policy, "disposable_bench", lambda *a, **kw: (incoming, parked, other))
    monkeypatch.setattr(policy, "overflow_reserves", lambda b: (parked,))
    monkeypatch.setattr(war, "_autonomous_sale_blocks", lambda *a, **kw: set())
    monkeypatch.setattr(war, "_sell_for_space", lambda f, s, **kw: s)
    war._hold_move(actual, (outgoing, slot("bench", 0)))
    war.deployment_moves = ((incoming, policy._empty(outgoing)),)
    assert war._free_reward_slot(frame) == other
    assert war.held_deployment and war.deployment_moves


def test_interrupted_firefly_stash_replans_once_only_after_confirming_both_ends(monkeypatch, world):
    active = slot("front", 1, CORE)
    spare = slot("bench", 1)
    team = board(active, spare, stage="3-5", lineup=LINEUP)
    frame = page(Page.BOARD, stage=team.stage)
    monkeypatch.setattr(world.war, "_stable_preparation", lambda *_: frame)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, team))
    err = task.CurrencyWarsActionUnready("计划被打断")
    for deferred in (False, True):
        world.war._hold_move(team, (active, spare))
        assert world.war._recover_move(frame, team, error=err) is frame
        assert ((active.point, spare.point) in world.war._failed_moves(team)) is deferred
        assert (team.stage, "部署") not in world.war.deferred_operations
        assert world.war.held_deployment is None


def test_firefly_assigns_two_cost_halo_to_core_and_five_crowns_to_snow():
    fly = replace(CORE, name="流萤", cost=2, stars=1)
    f = page(Page.HALO, ("双数成阵", 410, 430), ("获得30%伤害增幅", 410, 550),
             ("敌人难度+3", 410, 640), ("五冕之王", 1530, 430), ("获得30%幸运一击率", 1530, 550))
    assert probe_halos(f, fly) == "双数成阵"
    assert probe_halos(f, replace(fly, name="雪衣")) == "五冕之王"


def test_firefly_soul_striker_uses_catalog_score_even_if_body_is_missing():
    fly = replace(CORE, name="流萤", cost=2, stars=2)
    cards = (("普攻精英", 420, 430), ("该角色获得30%伤害增幅和50%普攻伤害增幅", 420, 520),
             ("灵魂打击者", 1500, 430), ("额外造成1次等同于原伤害50%的真实伤害", 1500, 520))
    for frame in (page(Page.HALO, *cards), page(Page.HALO, *cards, ("敌人难度+5", 1500, 640))):
        assert probe_halos(frame, fly) == "灵魂打击者"
        assert probe_halos(frame, replace(fly, name="寒鸦")) == "普攻精英"


def test_firefly_injector_goes_to_an_ally_targeting_support():
    Equipment, EquipmentOption, equipment_score = policy.Equipment, policy.EquipmentOption, policy.equipment_score
    state = board(lineup=LINEUP)
    def score(name):
        holder = slot("front", 0, replace(CORE, name=name))
        return equipment_score(state, EquipmentOption(holder, Equipment("信心注入器"), ()))
    assert score("花火") > score("白露")
    assert score("花火") > score("流萤")
    gear = policy._FireflyGear(policy.AUTONOMOUS_STRATEGY(), state, _p4_bag(state))
    assert not gear._spare(None, "信心注入器")


def test_gear_emblems_are_identifiable_and_do_not_fill_the_firefly_damage_slot():
    icon = ui.equipment_art()["追击星徽"][1]
    assert ui.equipment_name(icon, detailed_art=True) == "追击星徽"
    team = _p4_board(_p4_slot("front", 0, "流萤"))
    gear = policy._FireflyGear(policy.AUTONOMOUS_STRATEGY(), team, _p4_bag(team))
    assert not gear._spare(None, "追击星徽")
    assert gear._spare(None, "杀红眼")


def shoe_craft_preview(monkeypatch, world, before, packed):
    preview = page(Page.INVENTORY_CRAFT, stage=before.stage, inventory_craft_buttons=((800, 630), (1100, 630)),
                   synthesis_materials=("轮滑鞋", "轮滑鞋"), inventory_craft_prompt=None)
    first = None
    def confirm(state, point):
        nonlocal first
        assert point == preview.inventory_craft_buttons[1]
        first = copy(packed)
        state.frame = first
    def capture(state):
        if first and state.frame is first and world.war.frame is first:
            state.frame = packed
    return drive(monkeypatch, world, before, confirm, capture), preview


def test_two_shoes_make_second_boot_then_drag_product_to_main(world, monkeypatch):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=2))
    b = board(fly, stage="2-4", used=1, capacity=1, lineup=LINEUP)
    before, packed, after = (page(Page.BOARD, stage=b.stage, active_reward_node=False) for _ in range(3))
    parts = (((1766, 248), "轮滑鞋"), ((1844, 402), "轮滑鞋"))
    for f, inventory, count in ((before, parts, 2), (packed, ((parts[0][0], "反重力皮靴"),), 2), (after, (), 3)):
        monkeypatch.setattr(f, "visible_inventory_equipment", lambda inventory=inventory: inventory)
        monkeypatch.setattr(f, "card_equipment", lambda _, count=count: count)
        monkeypatch.setattr(f, "slot_occupied", lambda _: True)
        monkeypatch.setattr(f, "slot_portrait_matches", lambda *_: True)
    detail = page(Page.DETAIL)
    monkeypatch.setattr(detail, "employee_name", lambda **_: "流萤")
    monkeypatch.setattr(detail, "equipped_names", lambda: ("反重力皮靴", "光速螺旋桨"))
    monkeypatch.setattr(war, "_open_detail", lambda *args, **kw: detail)
    monkeypatch.setattr(war, "_close_detail", lambda _: before)
    monkeypatch.setattr(war, "_equip_team", Mock(side_effect=AssertionError("不走推荐列表")))
    state, preview = shoe_craft_preview(monkeypatch, world, before, packed)
    actions = []
    def drag(src, dst, **kw):
        actions.append((src, dst))
        state.frame = preview if state.frame is before else after
    world.auto.drag_mouse.side_effect = drag
    for f in (before, packed, after):
        f.capacity = (1, 1)
        inventory_frame(f)
    loadout(war, before, fly, detail.equipped_names())
    assert war._run_autonomous_inventory_equip(before, b) is after
    assert war.preparation_progress == 2
    norm = lambda p: (p[0]/1920, p[1]/1080)
    assert actions == [(norm(parts[0][0]), norm(parts[1][0])), (norm(parts[0][0]), norm(fly.point))]


@pytest.mark.parametrize("stage", ("1-1", "1-2", "1-3", "1-4", "1-5", "1-6"))
def test_firefly_can_enter_opening_without_sustain(world, monkeypatch, stage):
    war = world.war
    state = board(slot("front", 0, replace(CORE, name="椒丘")), slot("bench", 0),
                  stage=stage, lineup=LINEUP)
    ready = page(Page.BOARD, stage=stage, capacity=(state.used, state.capacity), active_reward_node=False,
                 board_advance=Label("出战", (1800, 750)), slots=lambda: state.slots, field_slots=lambda: state.field)
    battle = page(Page.BATTLE, stage=stage)
    monkeypatch.setattr(war, "_read_board", lambda f: (f, state))
    monkeypatch.setattr(war, "_run_autonomous_shop", Mock(side_effect=AssertionError("生存门槛前不为进战强制搜牌")))
    war.last_board = state
    inputs = drive(monkeypatch, world, ready, lambda st, _: setattr(st, "frame", battle))
    assert war._advance_autonomous_board(ready) is battle
    assert inputs.clicks == [(Page.BOARD, (1800, 750))]
    assert stage not in war._fight_returns and (stage, "生存出战复核") not in war.deferred_operations


@pytest.mark.parametrize("zone", ("front", "back", "bench"))
@pytest.mark.parametrize("partner", (None, "景元", "风堇"))
def test_firefly_never_counts_evernight_as_sustain(zone, partner):
    firefly = policy
    team = [slot(zone, 0, EVERNIGHT), slot("bench", 1)]
    if partner:
        team.append(slot("back", 2, replace(BAILU, name=partner)))
    b = board(*team, stage="1-7", lineup=LINEUP)
    assert "长夜月" not in b.healers
    assert "长夜月" not in b.sustain
    best = firefly.best_sustain(b)
    assert (best.unit.name if best else None) == ("风堇" if partner == "风堇" else None)
    assert "符玄" in b.sustain


@pytest.mark.parametrize("moon_on_bench", (False, True))
def test_firefly_rolled_shelf_skips_other_sustains_with_hyacine(moon_on_bench):
    firefly = policy
    names = ("流萤", "忘归人", "乱破", "大丽花", "寒鸦", "风堇")
    team = tuple(slot("front" if i < 2 else "back", i, replace(FILLER, name=n, stars=2))
                 for i, n in enumerate(names))
    b = board(*team, slot("bench", 0, EVERNIGHT if moon_on_bench else None), slot("bench", 1),
              stage="3-5", gold=67, used=6, capacity=6, level=9, lineup=LINEUP)
    fuxuan, moon = (policy.Offer(n, cost, (i, 0), i, front=True, back=True)
                    for i, (n, cost) in enumerate((("符玄", 3), ("长夜月", 1))))
    assert policy.shop_purchase(b, (moon, fuxuan)) is None
    assert policy.shop_purchase(b, (fuxuan, moon)) is None
    assert policy.shop_purchase(b, (moon,)) is None
    held = replace(b, slots=(*b.slots[:-1], slot("bench", 1, replace(FILLER, name="符玄"))))
    assert firefly.best_sustain(held).unit.name == "风堇"
    assert {s.unit.name for s in firefly.surplus_sustain_bench(held)} == {"符玄"}
    if moon_on_bench:
        assert b.slots[-2] in firefly.retired_firefly_carries(b)


@pytest.mark.parametrize("stage", ("1-7", "1-8", "1-9", "2-1", "3-7"))
def test_firefly_revisits_prep_once_then_fights_with_sustain_gap(world, monkeypatch, stage):
    war = world.war
    b = board(slot("front",0,replace(CORE,name="流萤")),slot("bench",0,BAILU),stage=stage,lineup=LINEUP)
    f = page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity), board_advance=Label("出战", (1800, 750)),
             slots=lambda: b.slots, field_slots=lambda: b.field)
    battle = page(Page.BATTLE, stage=b.stage)
    state = drive(monkeypatch, world, f, lambda st, _: setattr(st, "frame", battle))
    war.last_board = b
    monkeypatch.setattr(war, "_read_board", Mock(side_effect=AssertionError("不强制重读整盘")))
    assert war._advance_autonomous_board(f) is f
    assert not state.clicks and not war._pending_health
    assert war._advance_autonomous_board(f) is f
    assert stage in war._fight_returns and not state.clicks
    assert war._advance_autonomous_board(f) is battle
    assert state.clicks == [(Page.BOARD, (1800, 750))]


@pytest.mark.parametrize("stage", ("2-5", "3-1", "3-4", "3-5", "3-6"))
def test_firefly_searches_for_eight_person_core_before_level_nine(stage):
    lineup = LINEUP
    state = board(slot("front", 0, replace(CORE, name="流萤", stars=2)),
                  slot("back", 0, BAILU), slot("bench", 0), stage=stage,
                  lineup=lineup, level=8, gold=33, hp=51, used=8, capacity=9,
                  exp=(16, 72), final_node="3-7")
    assert policy.should_refresh(state, 2, 0, experience_price=4) == (stage == "3-5")
    assert not policy.should_buy_exp(state, 4)
    affordable = replace(state, gold=56)
    assert not policy.should_buy_exp(affordable, 4)
    assert policy.should_refresh(affordable, 2, 0, experience_price=4) == (stage == "3-5")
    assert policy.should_refresh(replace(state, gold=57), 2, 0, experience_price=4) == (stage != "3-6")


@pytest.mark.parametrize(("name", "cost"), (("流萤", 2), ("雪衣", 5)))
@pytest.mark.parametrize("stage", ("1-7", "2-6", "3-5", "3-7"))
def test_visible_firefly_carries_take_last_affordable_seat(stage, name, cost):
    person = replace(CORE, name=name, stars=2)
    state = board(slot("front", 0, person), slot("back", 0, BAILU),
                  slot("bench", 0), stage=stage, level=8, gold=cost,
                  lineup=LINEUP, final_node="3-7")
    offer = policy.Offer(name, cost, (900, 800), 0)
    assert policy.shop_purchase(state, (offer,), experience_price=4) == offer
    capped = replace(state, slots=(slot("front", 0, replace(person, stars=3)), *state.slots[1:]))
    assert policy.shop_purchase(capped, (offer,), experience_price=4) is None


def test_firefly_verified_recipe_rechecks_inventory_before_shop(world, monkeypatch):
    notified = Mock(wraps=world.war.autonomous_strategy.record_equipment_progress)
    monkeypatch.setattr(world.war.autonomous_strategy, "record_equipment_progress", notified)
    war = world.war
    f = page(Page.BOARD, stage="2-4")
    new = page(Page.BOARD, stage="2-4")
    state = board(slot("front", 0, replace(CORE, name="流萤")), stage="2-4", lineup=LINEUP)
    monkeypatch.setattr(f, "visible_inventory_equipment", lambda: (((1700, 400), "轮滑鞋"), ((1700, 490), "轮滑鞋")))
    inventory_frame(f)
    state = replace(state, slots=(_p4_slot("front", 0, "流萤"),), used=1, capacity=1)
    f.capacity = new.capacity = (1, 1)
    inventory_frame(new, bag=(((1700, 400), "反重力皮靴"),))
    # 此处只考察合成回执和下一轮的库存，后续穿戴由独立测试覆盖。
    decide = war.autonomous_strategy.decide_inventory_equip
    snapshots = []
    def plan(snapshot):
        snapshots.append(snapshot)
        return decide(snapshot) if len(snapshots) == 1 else cw.SkipEquipAction()
    monkeypatch.setattr(war.autonomous_strategy, "decide_inventory_equip", plan)
    inputs, preview = shoe_craft_preview(monkeypatch, world, f, new)
    world.auto.drag_mouse.side_effect = lambda *a, **kw: setattr(inputs, "frame", preview)
    monkeypatch.setattr(war, "_run_autonomous_shop", Mock(side_effect=AssertionError("应先重读棋盘")))
    action = war.autonomous_strategy.decide_prep(cw.PrepSnapshot(state, inventory_cells=f.inventory_cells))
    assert war._execute_autonomous_prep(f, state, action) is new
    assert notified.call_args.args[0].gained == ("反重力皮靴",)
    assert len(snapshots) == 2 and snapshots[1].inventory_cells == new.inventory_cells
    assert not war._pending_equipment and war.preparation_progress == 1
    world.auto.drag_mouse.assert_called_once()


def test_firefly_drill_and_battery_follow_the_verified_core_and_sustain():
    RECIPES, Equipment, EquipmentOption, equipment_score = policy.RECIPES, policy.Equipment, policy.EquipmentOption, policy.equipment_score
    lineup = LINEUP
    fly = slot("front",0,replace(CORE,name="流萤"))
    attack = slot("back",0,replace(CORE,name="忘归人"))
    state = board(fly,attack,lineup=lineup,stage="2-1",firefly_core_gear_ready=True)
    pair = ("以太钻头","光能电池")
    assert RECIPES[frozenset(pair)] == "行星钻地弹"
    option = EquipmentOption(attack,Equipment("行星钻地弹",pair),())
    assert equipment_score(state, option) >= 60
    assert equipment_score(replace(state,firefly_core_gear_ready=False),option) == 0
    assert equipment_score(replace(state,needs_survival_gear=True),option) == 0
    assert equipment_score(state,replace(option,slot=fly)) == 0


def test_cached_firefly_gear_rechecks_changed_icons_and_preserves_second_boot(monkeypatch,world):
    war = world.war
    fly = slot("front",0,replace(CORE,name="流萤",equipment=3))
    team = board(fly,slot("back",0,BAILU),lineup=LINEUP,stage="2-2")
    before = page(Page.BOARD)
    detail = page(Page.DETAIL)
    gear = np.random.default_rng(131).integers(0,255,(34,156,3),dtype=np.uint8)
    monkeypatch.setattr(before, "gear_icon_marks", lambda *_: tuple(tile[:12, :16].copy() for tile in np.split(gear, 3, 1)))
    monkeypatch.setattr(before,"card_equipment",lambda _:3)
    before.field_equipment = lambda _: (None,) * 3
    monkeypatch.setattr(before,"disassembly_tool",lambda:(120,120))
    opened = Mock(return_value=detail)
    monkeypatch.setattr(war,"_open_equipment",opened)
    monkeypatch.setattr(war,"_close_detail",lambda f:before)
    monkeypatch.setattr(detail,"employee_name",lambda **kw:"流萤")
    monkeypatch.setattr(detail,"equipped_names",lambda:("光速螺旋桨","反重力皮靴","蓄能帆"))
    def check(board):
        worn = scan_equipped(monkeypatch, war, before, board, fly)
        return war.autonomous_strategy._view(board, worn), worn

    checked, worn = check(team)
    assert policy._FireflyGear(war.autonomous_strategy, checked, _p4_bag(team, ("轮滑鞋",), worn, 1)).spare_skates == 0
    second, _ = check(replace(team, gold=team.gold-4))
    assert second.firefly_core_gear_ready and not second.firefly_full_set
    assert opened.call_count == 1
    gear[:,30:60] = 0
    monkeypatch.setattr(detail,"equipped_names",lambda:("光速螺旋桨","反重力皮靴","反重力皮靴"))
    third, _ = check(team)
    assert third.firefly_full_set and opened.call_count == 2


def test_fifth_breaker_fills_spare_slot_and_boothill_stays_when_support_arrives():
    lineup = LINEUP
    fly = replace(CORE,name="流萤",stars=1)
    bh = replace(CORE,name="波提欧",stars=1)
    rappa = replace(CORE,name="乱破",front=False,back=True,stars=1)
    team = board(slot("front",0,fly),slot("front",1,bh),slot("front",2,replace(CORE,name="花火")),
                 slot("front",3,replace(CORE,name="大丽花")),slot("back",0,BAILU),
                 slot("back",1,replace(CORE,name="忘归人",back=True)),slot("back",2),
                 slot("back",3),slot("bench",0,fly),slot("bench",1,rappa),slot("bench",2),
                 stage="2-4",capacity=7,used=6,lineup=lineup)
    moves = policy.deployment(team)
    assert moves and moves[0][0].unit == rappa and moves[0][1].zone == "back"
    after = _facts.after_moves(team,moves)
    with_support = replace(after, slots=(*after.slots,slot("bench",3,replace(CORE,name="寒鸦",front=False,back=True))))
    settled = settle_deployment(with_support)
    assert any(s.unit.name == "波提欧" for s in settled.field)


def test_precision_wrench_precedes_consumable_and_has_unlimited_uses(monkeypatch):
    frame = page(Page.BOARD)
    monkeypatch.setattr(frame,"match",lambda path,*args:(1730,165) if "precision" in path else (1850,165))
    tool = frame.disassembly_tool()
    assert tool == (1730,165)
    assert frame.wrench_charges(tool) == float("inf")


def test_firefly_halo_catalog_and_current_board_thresholds():
    lineup = LINEUP
    fly = replace(CORE, name="流萤", stars=2, cost=2, equipment=3)
    state = board(slot("front", 0, fly), stage="2-7", lineup=lineup, level=8, gold=28, hp=68)
    score = policy.firefly_halo_score
    assert [score("双数跃迁", replace(fly, stars=n), state) for n in (1, 2, 3)] == [5, 4, 0]
    assert [score("速度专家", fly, replace(state, firefly_core_gear_ready=v)) for v in (False, True)] == [4, 5]
    assert score("蚁群效应", fly, state) == 0
    assert score("双数成阵", fly, state) == 3
    assert score("战场学者·精英", fly, state) == 4
    assert score("未识别", fly, state) is None
    assert [score("与死神赛跑", fly, replace(state, hp=h)) for h in
            (None, 100, 81, 80, 71, 70, 51, 50, 41, 40, 1)] == [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


@pytest.mark.parametrize("snow", (False, True))
def test_plane_two_firefly_or_snow_gets_first_consideration(monkeypatch, world, snow):
    war = world.war
    war.autonomous_strategy.firefly_halo = "五冕之王"
    fly = slot("front", 0, replace(CORE, name="流萤", cost=2, has_halo=True))
    second = slot("back", 0, replace(CORE, name="雪衣" if snow else "乱破"))
    state = board(fly, second, stage="2-7", lineup=LINEUP)
    before = page(Page.BOARD, ("选择主角", 1818, 750), stage=state.stage)
    monkeypatch.setattr(before, "assigned_halo", lambda point: point == fly.point)
    entered = page(Page.HALO)
    monkeypatch.setattr(war, "_inspect_worn_halo", lambda f, *a: (f, "五冕之王"))
    drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", entered))
    assert war._enter_autonomous_halo(before, state) is entered
    choice = war.autonomous_strategy.decide_halo_target(cw.HaloTargetSnapshot(
        state.stage, state, tuple(s for s, _ in war.halo_candidate.cards), target_first=False))
    assert choice.slot == second and not choice.target_first


def test_firefly_investment_ranks_titles_independently_of_stage_and_life(world):
    war = world.war
    war.last_board = board(stage="3-2", hp=46, gold=49, level=8, exp=(18,72), lineup=LINEUP)
    gold = "长期主义+现在及接下来3次进入新节点时，每次获得9金币。"
    lucky = "幸运星祝福获得1个幸运星，我方小队获得15%幸运一击率和5%速度增幅。"
    harm = "创伤小组我方小队伤害增幅提高15%，进入战斗时生命上限降低30%，受到致命攻击时行动值惩罚减少20点。"
    frame = page(Page.CHOICE, ("长期主义+",460,490),(gold,460,555),("幸运星祝福",960,490),(lucky,960,555),
                 ("创伤小组",1460,490),(harm,1460,555),stage="3-2",choice="请选择投资策略")
    assert selected_card(war, frame).text == "长期主义+"
    scores = policy.FIREFLY_INVESTMENT_SCORES
    assert scores["长期主义+"] > scores["幸运星祝福"] > scores["创伤小组"]
    war.last_board = replace(war.last_board, hp=20, gold=12)
    assert selected_card(war, frame).text == "长期主义+"


@pytest.mark.parametrize("name, cost", [("千冶·刃", 4), ("寒鸦", 4), ("翡翠", 5), ("白厄", 5), ("缇宝", 4)])
def test_first_plane_natural_late_support_during_transition(name, cost):
    front = [slot("front", i, replace(FILLER, name=n, stars=2 if n == "流萤" else 1))
             for i, n in enumerate(("桂乃芬", "流萤", "大丽花", "景元"))]
    back = [slot("back", 0, BAILU), slot("back", 1, replace(FILLER, name="云璃"))]
    bench = [slot("bench", i, replace(FILLER, name=n) if n else None)
             for i, n in enumerate(("波提欧", "绯英", "真珠", None, None))]
    state = board(*front, *back, *bench, lineup=LINEUP, stage="1-8", used=7, capacity=7,
                  gold=33, level=6, exp=(3, 40))
    offer = policy.Offer(name, cost, (0, 0), 4, back=True)
    wanted = name in {"千冶·刃", "寒鸦", "翡翠"}
    assert policy.shop_purchase(state, (offer,)) == (offer if wanted else None)
    held = replace(bench[-1], unit=replace(FILLER, name=name), occupied=True)
    state = replace(state, slots=(*front, *back, *bench[:-1], held))
    assert policy.shop_purchase(state, (offer,)) is None
    if wanted:
        assert held not in policy.off_roster_bench(state)


def test_first_boss_banks_tribbie_for_an_affordable_empty_next_seat():
    front = [slot("front", i, replace(CORE, name=name, stars=2 if name == "流萤" else 1))
             for i, name in enumerate(("流萤", "波提欧", "忘归人", "大丽花"))]
    back = [slot("back", 0, BAILU), slot("back", 1, replace(BAILU, name="乱破")), slot("back", 2)]
    bench = [slot("bench", 0, replace(BAILU, name="灵砂")), slot("bench", 1, front[0].unit),
             slot("bench", 2), slot("bench", 3)]
    team = board(*front, *back, *bench, stage="1-9", lineup=LINEUP, level=6, used=6,
                 capacity=6, exp=(4, 40), gold=63, hp=94)
    offer = policy.Offer("缇宝", 4, (0, 0), 3, back=True)
    assert policy.shop_purchase(team, (offer,), experience_price=4) == offer
    assert policy.shop_purchase(replace(team, gold=53), (offer,), experience_price=4) is None
    helper = replace(bench[-1], occupied=True, unit=replace(BAILU, name="寒鸦"))
    filled = replace(team, slots=(*front, *back, *bench[:-1], helper))
    assert policy.shop_purchase(filled, (offer,), experience_price=4) is None


def test_first_high_cost_support_before_eight_to_nine_budget():
    lineup = LINEUP
    fly = replace(CORE, name="流萤", stars=2, cost=2)
    dahlia = replace(CORE, name="大丽花", stars=1, cost=3)
    fields = (slot("front",0,fly),slot("front",1,replace(CORE,name="缇宝")),
              slot("front",2,replace(CORE,name="花火")),slot("front",3,dahlia),
              slot("back",0,replace(BAILU,stars=2)),slot("back",1,replace(CER,name="忘归人")),
              slot("back",2,replace(CER,name="乱破")),slot("back",3,replace(CER,name="藿藿")),
              slot("back",4,replace(CER,name="佩佩")),slot("back",5),slot("bench",0,dahlia),
              slot("bench",1,replace(fly,stars=1)),slot("bench",2),slot("bench",3))
    b = board(*fields,lineup=lineup,stage="3-2",hp=46,gold=58,used=9,capacity=9,level=8,exp=(18,72),
              recent_loss=23,consecutive_losses=1,final_node="3-7")
    cold = policy.Offer("寒鸦",4,(0,0),1)
    assert not policy.should_buy_exp(b,4)
    assert policy.shop_purchase(b,(cold,),experience_price=4) == cold
    assert policy.shop_purchase(replace(b,gold=49),(cold,),experience_price=4) == cold
    assert policy.shop_purchase(replace(b,gold=60),(cold,),experience_price=4) == cold
    for name,price in (("流萤",2),("雪衣",5),("大丽花",3)):
        required = policy.Offer(name,price,(0,0),0)
        assert policy.shop_purchase(b,(cold,required),experience_price=4) == required


def test_supply_armor_buff_prefers_fielded_front_with_free_slot():
    Equipment, EquipmentOption, equipment_score = policy.Equipment, policy.EquipmentOption, policy.equipment_score

    lineup = LINEUP
    front = slot("front", 1, replace(CORE, name="大丽花", output=False))
    back = slot("back", 0, replace(CORE, name="乱破"))
    output = slot("front", 2, replace(CORE, name="雪衣", output=True))
    state = board(front, back, output, stage="3-4", lineup=lineup)
    action = Equipment("幻造巨铠")
    ranks = [equipment_score(state, EquipmentOption(s, action, ())) for s in (back,front,output)]
    assert ranks[0] == 0 < ranks[1] < ranks[2]


def test_endangered_four_break_team_can_field_a_natural_vulnerability_support():
    b = board(slot("front", 0, replace(CORE, name="流萤")), slot("front", 1, SPARKLE), slot("front", 2),
              slot("back", 0, replace(CER, name="大丽花")), slot("back", 1, replace(CER, name="乱破")),
              slot("back", 2, replace(CER, name="忘归人")), slot("back", 3, replace(BAILU, name="风堇")),
              slot("bench", 0, BAILU), slot("bench", 1), slot("bench", 2), stage="2-5",
              used=6, capacity=7, level=7, hp=20, gold=12, recent_loss=14, lineup=LINEUP)
    offer = policy.Offer("椒丘", 3, (0, 0), 0, front=True)
    main = replace(offer, name="流萤", cost=2, column=1)
    assert policy.shop_purchase(b, (offer, main)) == main
    assert policy.shop_purchase(b, (offer,)) == offer
    assert policy.shop_purchase(replace(b, hp=60), (offer,)) is None
    assert policy.shop_purchase(replace(b, used=7), (offer,)) is None
    recruited = replace(b, slots=tuple(slot("bench", 1, replace(CORE, name="椒丘", back=False))
                                       if s.zone == "bench" and s.index == 1 else s for s in b.slots))
    assert policy.deployment(recruited)[0][0].unit.name == "椒丘"
    assert policy.shop_purchase(recruited, (offer,)) is None


def test_seven_out_of_eight_fields_a_front_support_before_saving_for_nine():
    field = (slot("front", 0, replace(CORE, name="流萤")), slot("front", 1, SPARKLE),
             slot("front", 2, replace(CER, name="大丽花", front=True)), slot("front", 3),
             *(slot("back", i, replace(BAILU, name=n)) for i, n in enumerate(("风堇", "乱破", "忘归人", "寒鸦"))))
    seats = (slot("bench", 0), slot("bench", 1), slot("back", 4))
    b = board(*field, *seats, stage="3-1", level=8, used=7, capacity=8, hp=64,
              exp=(4, 72), gold=120, lineup=LINEUP)
    offer = policy.Offer("椒丘", 3, (0, 0), 0, front=True)
    assert not policy.should_buy_exp(b, 4)
    assert policy.should_refresh(b, 2, 0, experience_price=4)
    assert policy.shop_purchase(replace(b, gold=53), (offer,)) == offer
    assert policy.shop_purchase(replace(b, gold=52), (offer,)) is None
    helper = slot("bench", 2, replace(CORE, name="椒丘", output=True))
    with_eight = replace(b, slots=b.slots + (helper,))
    assert policy.shop_purchase(with_eight, (offer,)) is None
    assert policy.should_buy_exp(with_eight, 4)



def test_firefly_encounter_accepts_a_visible_title_and_can_select_the_right_card(world):
    war = world.war
    title = "遭遇节点"
    left, right = ui.Label("遭遇其四", (667, 390)), ui.Label("遭遇其一", (1252, 390))
    for seen, expected in (((), None), (((4, left),), left), (((1, right),), right),
                           (((4, left), (1, right)), right)):
        frame = page(Page.CHOICE, *((c.text, *c.point) for _, c in seen), choice=title)
        assert selected_card(war, frame) == expected


@pytest.mark.parametrize("names,expected", [(("藿藿", "白露"), "白露"), (("白露", "风堇"), "风堇")])
def test_recruitment_prefers_the_best_available_single_sustain(world, names, expected):
    cards = tuple(ui.Label(name, (600 + i * 400, 620)) for i, name in enumerate(names))
    frame = page(Page.CHOICE, choice="员工招募书", recruitment_cards=cards)
    assert selected_card(world.war, frame).text == expected


def test_encounter_refresh_requires_a_receipt_before_selecting(world, monkeypatch):
    frame = page(Page.CHOICE, ("遭遇其二", 667, 390), ("遭遇其三", 1252, 390),
                 choice="遭遇节点", stage="1-7", encounter_refresh_count=1)
    actions = drive(monkeypatch, world, frame)
    with pytest.raises(task.CurrencyWarsReceiptTimeout, match="遭遇刷新未核实扣减一次"):
        refresh_dialog(world.war, frame)
    assert actions.clicks == [(Page.CHOICE, (671, 900))]


def test_encounter_uses_titles_and_prefers_left_when_exhausted(world, monkeypatch):
    def encounter(left, right, count):
        names = tuple((f"遭遇其{'一二三四'[n-1]}", x, 390) for n, x in zip((left, right), ui.ENCOUNTER_CENTERS))
        return page(Page.CHOICE, *names, choice="遭遇节点", stage="1-7", encounter_refresh_count=count)
    war = world.war
    initial = encounter(3, 2, 2)
    refreshed = encounter(3, 1, 1)
    actions = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", refreshed))
    assert refresh_dialog(war, refreshed) is refreshed
    assert not actions.clicks
    assert refresh_dialog(war, initial) is refreshed
    assert actions.clicks == [(Page.CHOICE, (671, 900))]
    assert selected_card(war, refreshed).point[0] == ui.ENCOUNTER_CENTERS[1]
    tied = encounter(2, 2, 0)
    assert refresh_dialog(war, tied) is tied
    assert selected_card(war, tied).point[0] == ui.ENCOUNTER_CENTERS[0]
    exhausted = encounter(3, 2, 0)
    assert selected_card(war, refresh_dialog(war, exhausted)).point[0] == ui.ENCOUNTER_CENTERS[0]
    red_four = encounter(4, 2, 0)
    assert selected_card(war, refresh_dialog(war, red_four)).point[0] == ui.ENCOUNTER_CENTERS[0]
    assert len(actions.clicks) == 1


def test_rush_eight_can_keep_a_recruitable_support_instead_of_an_idle_damage_duplicate():
    def member(zone, index, name):
        return slot(zone, index, policy.Unit(name, front=name not in {"乱破", "白露"},
                                             back=name not in {"流萤", "椒丘"}, stars=1,
                                             output=name in {"流萤", "乱破", "椒丘"}, equipment=0))
    jiaoqiu, extra = member("bench", 0, "椒丘"), member("bench", 1, "乱破")
    b = board(member("front", 0, "流萤"), member("front", 1, "花火"), slot("front", 2),
              member("back", 0, "大丽花"), member("back", 1, "乱破"), member("back", 2, "忘归人"),
              member("back", 3, "风堇"), member("back", 4, "寒鸦"), jiaoqiu, extra, slot("bench", 2),
              stage="2-7", used=7, capacity=7, level=7, hp=21, gold=45, exp=(6, 52), lineup=LINEUP)
    assert policy.off_roster_bench(b, expansion_price=4) == (extra,)
    paid = replace(b, gold=48, slots=tuple(s for s in b.slots if s != extra))
    assert jiaoqiu not in policy.off_roster_bench(paid, expansion_price=4)
    assert policy.should_buy_exp(paid, 4)
    expanded = replace(paid, capacity=8, level=8, consecutive_losses=2)
    for _ in range(4):
        moves = policy.deployment(expanded)
        if not moves:
            break
        expanded = _facts.after_moves(expanded, moves)
    assert any(s.unit and s.unit.name == "椒丘" for s in expanded.field) and expanded.used == 8
    assert extra not in policy.off_roster_bench(replace(b, gold=30), expansion_price=4)


def test_new_population_keeps_full_front_while_waiting_for_a_recruit():
    fly = slot("front", 0, replace(CORE, name="流萤", stars=2))
    sparkle = slot("front", 1, SPARKLE)
    dahlia = slot("front", 2, replace(CORE, name="大丽花", back=True))
    fugue = slot("front", 3, replace(CER, name="忘归人", front=True, back=True))
    b = board(fly, sparkle, dahlia, fugue, slot("back", 0, BAILU), slot("back", 1), slot("back", 2),
              slot("bench", 0), stage="2-2", used=5, capacity=6, lineup=LINEUP)
    assert policy.deployment(b) == ()


def test_dahlia_holds_front_when_a_rear_seat_opens():
    fly = slot("front", 0, replace(CORE, name="流萤", stars=2))
    flower = slot("front", 1, replace(CORE, name="大丽花", back=True))
    sparkle = slot("front", 2, SPARKLE)
    rear = slot("back", 1)
    state = board(fly, flower, sparkle, slot("front", 3), slot("back", 0, BAILU), rear,
                  slot("bench", 0), stage="3-2", used=4, capacity=4,
                  lineup=LINEUP)
    assert policy.deployment(state) == ()
    after = apply_deployment(state, (flower, rear))
    assert policy.deployment(after) == ((after.slots[5], after.slots[1]),)
    packed = replace(state, slots=tuple(s for s in state.slots if s != rear))
    assert policy.deployment(packed) == ()


def test_one_hp_battery_after_shop_needs_complete_core_and_one_known_part(world, monkeypatch):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    hanya = slot("back", 0, replace(CER, name="寒鸦", equipment=0))
    state = board(fly, hanya, stage="3-5", hp=1, lineup=LINEUP)
    def last(worn, *parts):
        return war.autonomous_strategy.decide_inventory_equip(
            _p4_bag(state, parts, ((fly.point, worn),), before_battle=True))
    full = ("光速螺旋桨", "反重力皮靴", "反重力皮靴")
    assert isinstance(last((*full[:2], "蓄能帆"), "光能电池"), cw.SkipEquipAction)
    action = last(full, "光能电池")
    assert (action.slot, action.item, action.acceptance) == (hanya, "光能电池", cw.EquipAcceptance.LAST_BASIC)
    assert isinstance(last(full, "光能电池", "生命之花"), cw.SkipEquipAction)


def test_critical_shop_keeps_the_support_that_can_replace_an_extra_healer():
    names = ("流萤","花火","大丽花","忘归人","乱破","藿藿","白露","寒鸦","翡翠")
    field = [slot("front" if i < 3 else "back", i if i<3 else i-3,
                  replace(CORE,name=name,back=True)) for i,name in enumerate(names)]
    filler = slot("bench",0,replace(CORE,name="缇宝",stars=1,equipment=0,back=True))
    b = board(*field,filler,slot("bench",1),stage="3-5",level=9,hp=1,consecutive_losses=3,
              used=9,capacity=9,gold=0,lineup=LINEUP)
    assert filler not in policy.retired_firefly_carries(b)
    assert not policy.retired_firefly_carries(replace(b,hp=75))
    assert not policy.retired_firefly_carries(replace(b,gold=8))
    after = replace(b,slots=(*field,slot("bench",0),slot("bench",1)),gold=4)
    assert policy.shop_purchase(after,(policy.Offer("缇宝",4,(300,500),0),)) is None


@pytest.mark.parametrize("losses, expected", [([], 0), ([10, 14], 14)])
def test_visual_board_scan_preserves_firefly_combat_history(world, monkeypatch, losses, expected):
    war = world.war
    previous = board(slot("front", 0, CORE), stage="1-1", recent_loss=14)
    war.last_board = previous
    war.autonomous_strategy.combat_losses.extend(losses)
    current = page(Page.BOARD, stage="1-1", capacity=(0, 3), gold=5, squad_health=60,
                   experience=(0, 4), level=3)
    slots = (slot("front", 0),)
    monkeypatch.setattr(war, "_board_layout", lambda frame, **kwargs: (frame, slots))
    monkeypatch.setattr(war, "_settle_identities", lambda frame, slots, **kwargs: (frame, slots))
    monkeypatch.setattr(war, "_purchased_slot", lambda *args: None)
    _, observed = war._read_board(current)
    assert observed is war.last_board
    observed = war.autonomous_strategy._view(observed)
    assert observed.recent_loss == expected
    assert observed.consecutive_losses == len(losses)


def test_takeover_tracks_observed_losses_only_in_memory(world, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MARCH7TH_CONTROL_FILE", str(tmp_path / "control"))
    war = world.war

    def observe():
        assert war.autonomous_strategy.combat_losses == []
        war._pending_health = cw.BattleHealth(1, "3-2", hp_before=100)
        war._observe_battle_progress(page(Page.BOARD, stage="3-3", squad_health=85))
        war._pending_health = cw.BattleHealth(2, "3-3", hp_before=85)
        war._observe_battle_progress(page(Page.BOARD, stage="3-4", squad_health=78))
        assert war.autonomous_strategy.combat_losses == [15, 7]
        assert policy.AUTONOMOUS_STRATEGY().combat_losses == []
        war._pending_health = cw.BattleHealth(3, "3-4", hp_before=78)
        war._observe_battle_progress(page(Page.BOARD, stage="3-5", squad_health=78))
        assert war.autonomous_strategy.combat_losses == []
        war.autonomous_strategy.combat_losses.append(9)
        war._reset_match_state()
        assert war.autonomous_strategy.combat_losses == []
        raise RunStopRequested()

    monkeypatch.setattr(war, "_observe", observe)
    with pytest.raises(RunStopRequested):
        war.start(resume=True)
    assert not list(tmp_path.iterdir())


def test_missing_combat_health_does_not_reuse_the_previous_loss(world, monkeypatch):
    war = world.war
    war.autonomous_strategy.combat_losses.append(6)
    war._pending_health = cw.BattleHealth(1, "2-1", hp_before=80)
    current = page(Page.BOARD, stage="2-2", squad_health=None, active_reward_node=False,
                   board_advance=Label("出战", (1800, 750)))
    current.inventory_craft_buttons = ()
    war.pointer_parked_stage = current.stage
    drive(monkeypatch, world, current)
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    monkeypatch.setattr(war, "_read_board", lambda f: (f, board(stage=f.stage, hp=None)))
    done = page(Page.HOME)
    monkeypatch.setattr(war, "_execute_autonomous_prep", lambda *_: done)
    assert war._run_autonomous_prepare(current) is done
    assert war.autonomous_strategy.combat_losses == [] and war._pending_health is None
    war.autonomous_strategy.combat_losses.append(8)
    war.frame = current
    war._mark_battle_entry()
    war._observe_battle_progress(page(Page.BATTLE, stage="2-2"))
    war._observe_battle_progress(page(Page.BOARD, stage="2-3", squad_health=60))
    war.autonomous_strategy.decide_prep(_p4_prep(board(stage="2-3", hp=60)))
    assert war.autonomous_strategy.combat_losses == [] and war._pending_health is None
    assert not war.autonomous_strategy.settled_battles


@pytest.mark.parametrize("outcome", ["unchanged", "landed", "swapped"])
def test_3_4_drag_interrupted_rechecks_sparkle_and_replans_from_actual_slots(world, monkeypatch, outcome):
    war = world.war
    fly = slot("front", 0, replace(CORE, name="流萤"))
    target = slot("front", 1)
    dancer = slot("bench", 2, replace(SPARKLE, back=True, stars=2))
    fugue = slot("back", 2, replace(CER, name="忘归人", front=True))
    before = board(fly, target, dancer, fugue, slot("back", 1, BAILU), stage="3-4", used=3, capacity=4,
                   lineup=LINEUP, break_formation_established=True)
    old = page(Page.BOARD, stage=before.stage, capacity=(3, 4), front_markers=(), locked_bench_slots=())
    old.slot_occupied = lambda pt: pt != target.point
    old.fixed_partner = lambda pt: False
    fresh = page(Page.BOARD, stage=before.stage)
    actual = before
    if outcome == "landed":
        actual = apply_deployment(before, (dancer, target))
    elif outcome == "swapped":
        actual = replace(before, slots=tuple(
            replace(s, unit=fugue.unit) if s == dancer else replace(s, unit=dancer.unit) if s == fugue else s
            for s in before.slots))
    stable = Mock(return_value=fresh)
    def interrupted(*args, **kwargs):
        war._mark_move_dispatched()
        raise task.CurrencyWarsReceiptTimeout("移动未确认")

    failed_drag = Mock(side_effect=interrupted)
    monkeypatch.setattr(war, "_stable_preparation", stable)
    monkeypatch.setattr(war, "_park_pointer", Mock())
    monkeypatch.setattr(war, "_move", failed_drag)
    war.deployment_moves = ((dancer, target),)
    war.deployment_history.add(war._deployment_layout(before))
    action = cw.MoveUnitAction(dancer, target)
    monkeypatch.setattr(war, "_read_board", Mock(side_effect=[task.CurrencyWarsReadTimeout("读图中断"), (fresh, actual)]))
    with pytest.raises(task.CurrencyWarsMoveUnconfirmed):
        war._execute_autonomous_prep(old, before, action)
    assert war._pending_move_check
    assert war._play_step(fresh) is fresh
    assert war._read_board.call_count == 2
    assert not war._pending_move_check and not war.held_deployment and not war.deployment_moves
    moves = policy.deployment(actual)
    if outcome == "unchanged":
        assert moves[0] == (dancer, target)
    else:
        assert not moves or moves[0][0] != dancer
    final = settle_deployment(actual)
    assert {"流萤", "花火", "忘归人"} <= {s.unit.name for s in final.field}
    assert final.used == final.capacity
    stable.assert_called_once()
    failed_drag.assert_called_once()


@pytest.mark.parametrize("failure,expected", [
    (task.CurrencyWarsActionUnready("落点遮挡"), 3),
    (task.CurrencyWarsReadTimeout("人数暂不可读"), 3),
    (task.CurrencyWarsReceiptTimeout("购买扣费不明"), 1),
    (task.CurrencyWarsUnavailable("连接中断"), 1),
])
def test_firefly_rechecks_bounded_without_repeating_uncertain_spending(world, monkeypatch, failure, expected):
    war = world.war
    frame = page(Page.BOARD, stage="3-4")
    attempt = Mock(side_effect=failure)
    stable = Mock(return_value=frame)
    monkeypatch.setattr(war, "_play_step", attempt)
    monkeypatch.setattr(war, "_stable_preparation", stable)
    monkeypatch.setattr(war, "_park_pointer", Mock())
    with pytest.raises(task.CurrencyWarsUnavailable, match=str(failure)):
        war._play(frame)
    assert attempt.call_count == expected
    assert stable.call_count == expected - 1


def test_firefly_preparation_error_stops_on_first_attempt(world, monkeypatch):
    war = world.war
    frame = page(Page.BOARD, stage="1-1")
    failure = OSError("写入续局记录失败")
    attempt = Mock(side_effect=failure)
    monkeypatch.setattr(war, "_play_step", attempt)
    for method in ("_recover_play_step", "_advance_existing_team", "_restart_match"):
        monkeypatch.setattr(war, method, Mock(side_effect=AssertionError(method)))
    with pytest.raises(task.CurrencyWarsUnavailable, match="1-1.*写入续局记录失败") as error:
        war._play(frame)
    assert error.value.__cause__ is failure
    attempt.assert_called_once_with(frame)


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
def test_reward_node_uses_the_highlighted_route_label(frame_type):
    assert frame_type(CANVAS, labels(("补给", 800, 94))).active_reward_node
    assert not frame_type(CANVAS, labels(("补给", 800, 150))).active_reward_node


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
def test_large_gold_orb_below_route_counts_once(frame_type, monkeypatch):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    draw.ellipse((1482, 215, 1570, 301), fill=(249, 187, 43))
    frame = frame_type(image, ())
    monkeypatch.setattr(frame, "_reward_orbs_in", lambda _, *, verify_glow: ((1517, 261), (1537, 252), (1320, 310)))
    assert all(y >= 230 for _, y in frame.large_gold_orbs)
    assert len(frame.large_gold_orbs) == 1
    assert frame.reward_orbs(include_large=True) == (*frame.large_gold_orbs, (1320, 310))
    assert frame.reward_orbs() == ((1517, 261), (1537, 252), (1320, 310))


def test_natural_black_swan_completes_dance_in_an_empty_back_seat():
    names = ("流萤", "花火", "大丽花", "忘归人", "乱破", "白露")
    field = tuple(slot("front" if i < 2 else "back", i if i < 2 else i-2,
                       replace(CORE, name=name, stars=2, equipment=0)) for i, name in enumerate(names))
    spots = (*field, slot("back", 4), slot("bench", 0), slot("bench", 1))
    state = board(*spots, stage="2-2", used=6, capacity=7, level=7, gold=13, lineup=LINEUP)
    swan = policy.Offer("黑天鹅", 1, (300, 180), 3, False, True)
    assert policy.shop_purchase(state, (swan,)) == swan
    assert policy.shop_purchase(replace(state, capacity=6), (swan,)) is None
    assert policy.shop_purchase(replace(state, stage="1-7"), (swan,)) is None
    assert policy.shop_purchase(replace(state, sold_transition=frozenset({"黑天鹅"})), (swan,)) is None
    absent = replace(field[1], unit=replace(field[1].unit, name="寒鸦"))
    assert policy.shop_purchase(replace(state, slots=(field[0], absent, *spots[2:])), (swan,)) is None
    standby = slot("bench", 1, replace(CORE, name="翡翠", front=False, back=True))
    assert policy.shop_purchase(replace(state, slots=(*spots[:-1], standby)), (swan,)) is None


def test_spare_armor_pair_can_shield_bailu_after_her_first_defensive_item():
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=1))
    bailu = slot("back", 0, replace(BAILU, name="白露", equipment=1))
    b = board(fly, bailu, stage="1-7", hp=52, lineup=LINEUP)
    pair = (((1650, 300), "量产型装甲"), ((1650, 378), "量产型装甲"))
    assert policy.survival_recipe((((1650, 456), "轮滑鞋"), *pair), b, (fly, bailu)) == ("很硬的甲", *pair)
    assert policy.survival_recipe(pair[:1], b, (bailu,)) is None
    assert not policy.survival_recipient(b, fly, "很硬的甲")
    choice = policy.EquipmentOption(bailu, policy.Equipment("很硬的甲"), ("痛觉阻断芯片",))
    assert policy.equipment_score(b, choice) > 48
    assert policy.equipment_score(b, replace(choice, worn=("很硬的甲",))) == 0


def test_final_board_retries_deferred_gold_once_when_bench_has_room(world, monkeypatch):
    war = world.war
    frame = page(Page.BOARD, stage="3-7", large_gold_orbs=((1526, 260),))
    monkeypatch.setattr(frame, "bench_slots", lambda: (slot("bench", 0),))
    war.deferred_operations.add(("3-7", "晶矿"))
    after = page(Page.BOARD, stage="3-7")
    team = board(slot("bench", 0), stage="3-7")
    frame.board_advance = Label("出战", (1800, 750))
    frame.reward_orbs = lambda **_: (*frame.large_gold_orbs, (1450, 400))
    # 只知道上次操作未确认时，即使有空位也不能重新拖。
    assert not war._collect_orbs_first(frame, team)
    war._blocked_orb_space[team.stage] = set()
    war.blocked_orbs[team.stage] = [(1450, 400)]
    assert war._collect_orbs_first(frame, team)
    collect = Mock(return_value=after)
    monkeypatch.setattr(war, "_gather", collect)
    assert war._execute_autonomous_prep(frame, team, cw.CollectRewardsAction("minerals")) is after
    collect.assert_called_once_with(frame)
    assert ("3-7", "晶矿") not in war.deferred_operations


@pytest.mark.parametrize("owner", ("流萤", "花火"))
@pytest.mark.parametrize("reading, expected", [
    ("五冕之王", "五冕之王"), ("五冕之", "五冕之王"), ("终结火", "终结火铳"),
])
def test_read_worn_halo_from_holder_panel_after_mid_match_resume(world, monkeypatch, owner, reading, expected):
    war = world.war
    fly = slot("front",0,replace(CORE,name="流萤",has_halo=True))
    before = page(Page.BOARD,stage="2-7")
    detail = page(Page.DETAIL,("主角光环",1750,590),stage="2-7")
    worn = page(Page.DETAIL,("主角光环",1750,590),(reading,1580,650),stage="2-7")
    worn.read_local = Mock(side_effect=["五冕之", "五冕之王"])
    for panel in (detail,worn):
        monkeypatch.setattr(panel,"employee_name",lambda **kw:owner)
    monkeypatch.setattr(war,"_open_detail",lambda f,s,**kw:detail)
    monkeypatch.setattr(war,"_close_detail",lambda f:before)
    state = drive(monkeypatch,world,detail,lambda runtime,p:setattr(runtime,"frame",worn))
    request = war.autonomous_strategy.halo_review("2-7")
    returned, actual = war._inspect_worn_halo(before, fly, request)
    assert returned is before
    war.autonomous_strategy.record_worn_halo(request.owner, actual)
    assert war.autonomous_strategy.firefly_halo == (expected if owner=="流萤" else None)
    assert worn.read_local.call_count == (2 if owner == "流萤" and reading == "五冕之" else 0)
    assert state.clicks == ([(Page.DETAIL,(1750,590))] if owner=="流萤" else [])


def test_unknown_old_halo_is_read_before_comparing_in_plane_two(world, monkeypatch):
    war = world.war
    fly = slot("front",0,replace(CORE,name="流萤",has_halo=True))
    ally = slot("back",0,replace(CER,name="乱破"))
    state = board(fly,ally,stage="2-7",lineup=LINEUP)
    before = page(Page.BOARD,("选择主角",1818,750),stage="2-7")
    entered = page(Page.HALO)
    monkeypatch.setattr(before,"assigned_halo",lambda point:point==fly.point)
    def read(frame, holder, request):
        assert holder == fly
        assert request.owner == "流萤"
        return frame, "五冕之王"
    read = Mock(side_effect=read)
    monkeypatch.setattr(war,"_inspect_worn_halo",read)
    drive(monkeypatch,world,before,lambda s,p:setattr(s,"frame",entered))
    assert war._enter_autonomous_halo(before,state) is entered
    choice = war.autonomous_strategy.decide_halo_target(cw.HaloTargetSnapshot(
        state.stage, state, tuple(s for s, _ in war.halo_candidate.cards), target_first=False))
    assert choice.slot == ally and read.call_count == 1
    assert war.autonomous_strategy.firefly_halo == "五冕之王"


@pytest.mark.parametrize("stars", [None, 1, 2])
def test_dahlia_fills_front_when_firefly_star_mark_changes(stars):
    fly = replace(CORE, name="流萤", stars=stars)
    dahlia = replace(CER, name="大丽花", front=True)
    slots = (slot("front", 0, fly), slot("front", 1, replace(CORE, name="大黑塔")),
             slot("front", 2), slot("front", 3, CORE), slot("back", 0, BAILU),
             slot("back", 1, replace(CER, name="忘归人")), slot("back", 2, dahlia),
             slot("back", 3, replace(CER, name="乱破", stars=2)), slot("back", 4),
             slot("bench", 0, replace(fly, stars=1)), slot("bench", 1))
    team = board(*slots, stage="2-2", used=7, capacity=7, level=7, hp=1, gold=3,
                 recent_loss=11, lineup=LINEUP)
    assert policy.deployment(team) == ((slots[6], slots[2]),)
    # 大丽花只能换其他角色，不动波提欧。
    incoming = replace(team, slots=tuple(
        slot("front", 2, replace(CORE, name="波提欧")) if (s.zone, s.index) == ("front", 2)
        else slot("back", 2) if (s.zone, s.index) == ("back", 2)
        else slot("bench", 0, dahlia) if (s.zone, s.index) == ("bench", 0) else s for s in team.slots))
    settled = settle_deployment(incoming)
    assert any(s.zone == "front" and s.unit.name == "波提欧" for s in settled.field)


def test_first_boss_has_bounded_extra_search_for_unarmed_two_star_firefly():
    fly = slot("front", 0, replace(CORE, name="流萤", stars=2, equipment=0))
    team = board(fly, slot("front", 1, CORE), slot("front", 2, FILLER),
                 slot("back", 0, BAILU), slot("back", 1, replace(CER, name="忘归人")),
                 slot("back", 2, replace(CER, name="大黑塔")), slot("bench", 0, replace(CORE, name="波提欧")),
                 slot("bench", 1), stage="1-9", gold=35, hp=46, used=6, capacity=6, level=6,
                 exp=(2, 40), lineup=LINEUP)
    assert policy.should_refresh(team, 2, 5)
    assert not policy.should_refresh(team, 2, 6)
    assert not policy.should_refresh(replace(team, hp=70), 2, 3)
    assert not policy.should_refresh(replace(team, gold=12), 2, 3)
    for equipment in (None, 1):
        geared = replace(fly, unit=replace(fly.unit, equipment=equipment))
        assert not policy.should_refresh(replace(team, slots=(geared, *team.slots[1:])), 2, 3)


@pytest.mark.parametrize("stage, losses", [("1-9", 0), ("2-1", 1), ("2-7", 2), ("3-5", 3)])
def test_losses_never_add_a_second_healer(stage, losses):
    slots = (slot("front", 0, replace(CORE, name="流萤")), slot("front", 1, replace(CORE, name="波提欧")),
             slot("front", 2, CORE), slot("front", 3, replace(CORE, name="大黑塔")),
             slot("back", 0, BAILU), slot("back", 1, replace(CER, name="忘归人")),
             slot("back", 2, replace(CER, name="乱破")), slot("back", 3), slot("bench", 0), slot("bench", 1))
    team = board(*slots, stage="2-1", hp=12, recent_loss=34, consecutive_losses=0,
                 used=7, capacity=7, gold=8, level=7, lineup=LINEUP)
    heal = policy.Offer("藿藿", 4, (1100, 300), 4, front=False, back=True)
    team = replace(team, stage=stage, consecutive_losses=losses)
    assert policy.best_sustain(team).unit.name == "白露"
    assert policy.shop_purchase(team, (heal,)) is None
    assert policy.firefly_supply_need(team, "藿藿") == 0
    gale = replace(heal, name="风堇")
    assert policy.shop_purchase(team, (heal, gale)) == gale



@pytest.mark.parametrize("visible", [("闪光手榴弹", "痛觉阻断芯片"), (None, None)])
def test_survival_read_uses_confirmed_field_icon_or_detail_name(world, monkeypatch, visible):
    healer = slot("back", 0, replace(BAILU, equipment=2, cost=2))
    team = board(healer, stage="2-1", lineup=LINEUP)
    frame = page(Page.BOARD, stage="2-1")
    detail = page(Page.DETAIL, stage="2-1")
    monkeypatch.setattr(frame, "card_equipment", lambda s: 2)
    monkeypatch.setattr(frame, "field_equipment", lambda s: visible)
    monkeypatch.setattr(frame, "visible_inventory_equipment", lambda: ())
    monkeypatch.setattr(detail, "employee_name", lambda **kw: "白露")
    monkeypatch.setattr(detail, "equipped_names", lambda: ("闪光手榴弹", "痛觉阻断芯片"))
    read = Mock(return_value=detail)
    monkeypatch.setattr(frame, "gear_icon_marks", lambda *a: (np.zeros((12, 16, 3), np.uint8),) * 2)
    monkeypatch.setattr(world.war, "_open_equipment", read)
    monkeypatch.setattr(world.war, "_close_detail", lambda f: frame)
    for gold in (56, 52, 48):
        gear = scan_equipped(monkeypatch, world.war, frame, replace(team, gold=gold), healer)
        observed = policy._FireflyGear(world.war.autonomous_strategy, team, _p4_bag(team, gear=gear)).board
    assert not observed.needs_survival_gear and dict(gear)[healer.point] == ("闪光手榴弹", "痛觉阻断芯片")
    if visible[0]:
        read.assert_not_called()
    else:
        read.assert_called_once_with(frame, healer, keep_full_detail=True)


def test_first_boss_protects_a_recruit_for_the_sixth_seat_and_keeps_four_breakers():
    fly = slot("front", 0, replace(CORE, name="流萤", stars=2, equipment=1))
    field = (fly, slot("front", 1, replace(CORE, name="波提欧")), slot("front", 2), slot("front", 3),
             slot("back", 0, BAILU), slot("back", 1, replace(CER, name="忘归人")),
             slot("back", 2, replace(CER, name="乱破")), slot("back", 3))
    entrant = policy.Unit("镜流", True, True, 1, True, 0)
    other = slot("bench", 0, replace(entrant, name="遐蝶"))
    jingliu, duplicate = slot("bench", 1, entrant), slot("bench", 2, entrant)
    state = board(*field, other, jingliu, duplicate, slot("bench", 3), stage="1-9",
                  level=5, used=5, capacity=5, exp=(8, 20), gold=59, hp=39,
                  lineup=LINEUP)
    assert policy.should_buy_exp(state, 4)
    assert policy.off_roster_bench(state, expansion_price=4) == (duplicate,)
    assert jingliu in policy.off_roster_bench(replace(state, gold=2), expansion_price=4)
    expanded = settle_deployment(replace(state, slots=tuple(s for s in state.slots if s != duplicate),
                                         capacity=6, level=6, exp=(0, 40), gold=47))
    names = {s.unit.name for s in expanded.field}
    assert len(names) == 6 and names & policy.FIREFLY_BREAK == {"流萤", "波提欧", "忘归人", "乱破"}
    assert "镜流" in names and "白露" in names
    assert other not in policy.off_roster_bench(expanded, expansion_price=4)
    assert other in policy.off_roster_bench(replace(expanded, gold=20), expansion_price=4)


def test_three_cloud_quintet_competes_for_the_actual_opening_board():
    field = (slot("front", 0, replace(CORE, name="忘归人")), slot("front", 1, replace(CORE, name="景元")),
             slot("front", 2, replace(CORE, name="波提欧")), slot("front", 3), slot("back", 0, BAILU),
             slot("back", 1), slot("back", 2), slot("back", 3))
    state = board(*field, slot("bench", 0), slot("bench", 1), slot("bench", 2),
                  stage="1-4", level=4, capacity=4, used=4, gold=25, hp=54,
                  lineup=LINEUP)
    offer = policy.Offer("镜流", 3, (742, 194), 1, front=True, back=True)
    assert policy.shop_purchase(state, (offer,)) == offer
    unit = policy.Unit("镜流", True, True, 1, True, 0)
    recruit = slot("bench", 0, unit)
    for capacity in (4, 5):
        expanded = replace(state, slots=(*field, recruit, slot("bench", 1, replace(unit, name="万敌")),
                                         slot("bench", 2)), capacity=capacity, level=capacity)
        stable = settle_deployment(expanded)
        assert {"白露", "景元", "镜流"} <= {s.unit.name for s in stable.field}
        assert not policy.deployment(stable)
    four = replace(state, slots=(*state.slots, slot("bench", 3, replace(CORE, name="流萤")),
                                 slot("bench", 4, replace(CER, name="乱破"))))
    assert policy.shop_purchase(four, (offer,)) is None


@pytest.mark.parametrize(("worn", "drills", "grenade", "can_craft"), [
    (("光速螺旋桨",), 2, False, True), (("反重力皮靴",), 2, False, False),
    (("反重力皮靴",), 3, False, True), (("光速螺旋桨",), 2, True, False),
    (("光速螺旋桨", "虫洞掘进钻头"), 3, False, False),
])
def test_temporary_double_drill_preserves_core_and_survival_materials(worn, drills, grenade, can_craft):
    firefly = policy

    bag = [((1844, 248), "量产型装甲"), ((1844, 479), "轮滑鞋")]
    bag.extend(((1740, 248 + 77*i), "以太钻头") for i in range(drills))
    pair = firefly.spare_drill_pair(bag, worn, reserve_grenade=grenade)
    assert bool(pair) == can_craft
    if pair:
        assert pair[0][0] != pair[1][0] and all(name == "以太钻头" for _, name in pair)


@pytest.mark.parametrize("charges", [0, 3])
def test_temporary_double_drill_uses_spares_after_propeller(world, monkeypatch, charges):
    war = world.war
    core = slot("front", 0, replace(CORE, name="流萤", equipment=1))
    team = board(core, stage="2-4", hp=29, lineup=LINEUP)
    healer = slot("back", 0, replace(BAILU, equipment=1))
    team = replace(team, slots=(core, healer))
    gear = ((core.point, ("光速螺旋桨",)), (healer.point, ("闪光手榴弹",)))
    product = "虫洞掘进钻头"
    bag = _p4_bag(team, ("量产型装甲", "以太钻头", "以太钻头", "轮滑鞋"), gear, charges)
    action = policy._FireflyGear(war.autonomous_strategy, team, bag)._core()
    if charges:
        assert action.result == product and action.source_cells == tuple(c.point for c in bag.inventory_cells[1:3])
        fresh = _p4_bag(team, ("量产型装甲", product, "轮滑鞋"), gear, charges)
        equip = policy._FireflyGear(war.autonomous_strategy, team, fresh)._core()
        assert (equip.slot, equip.item, equip.expected_worn) == (core, product, ("光速螺旋桨",))
    else:
        assert action is None
    assert policy.firefly_refit_improves(("反重力皮靴", "光速螺旋桨", product), {"反重力皮靴"})


def test_reading_firefly_gear_uses_field_icons_and_checks_identity_on_fallback(world, monkeypatch):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=1, cost=2))
    board_frame = page(Page.BOARD, stage="2-5")
    detail = page(Page.DETAIL, stage="2-5")
    monkeypatch.setattr(board_frame, "card_equipment", lambda _: 1)
    monkeypatch.setattr(board_frame, "field_equipment", lambda _: ("光速螺旋桨",))
    identify = Mock(return_value=detail)
    monkeypatch.setattr(world.war, "_open_equipment", identify)
    monkeypatch.setattr(world.war, "_close_detail", lambda _: board_frame)
    def check():
        gear = scan_equipped(monkeypatch, world.war, board_frame, board(fly, stage="2-5"), fly)
        return dict(gear).get(fly.point)
    assert check() == ("光速螺旋桨",)
    identify.assert_not_called()
    # 换上未识别的新图标才需要打开详情。只改变货架时沿用原先已认出的螺旋桨。
    changed = np.random.default_rng(67).integers(0, 255, (26, 30, 3), dtype=np.uint8)
    monkeypatch.setattr(board_frame, "gear_icon_marks", lambda *_: (changed,))
    monkeypatch.setattr(board_frame, "field_equipment", lambda _: (None,))
    monkeypatch.setattr(detail, "employee_name", lambda **kw: "乱破")
    monkeypatch.setattr(detail, "equipped_names", lambda: ("反重力皮靴",))
    with pytest.raises(task.CurrencyWarsActionUnready, match="详情未核实装备"):
        check()
    assert not world.war.autonomous_worn_gear
    identify.assert_called_once_with(board_frame, fly, keep_full_detail=True)
    monkeypatch.setattr(detail, "employee_name", lambda **kw: "流萤")
    assert check() == ("反重力皮靴",)


def test_opening_environment_rerolls_weak_catalog_once_with_new_titles_and_lower_quota(world, monkeypatch):
    war = world.war
    def catalog(names, count):
        rows = [(title, x, 391) for title, x in zip(names, (445,960,1480))]
        rows.extend((desc, x, 450) for desc, x in zip(
            ("获得一个召唤星徽", "随机费用概率翻倍", "在2-6额外进行一次投资三选一"), (445,960,1480)))
        return page(Page.CHOICE, *rows, (f"剩余次数：{count}", 770,984), choice="投资环境")
    weak = ("召唤邀请", "轮岗", "联席决策")
    frame, exhausted = catalog(weak, 1), catalog(weak, 0)
    unknown = catalog(("召唤邀请", "其他环境", "联席决策"), 1)
    next_frame = catalog(("轮岗", "追击概念股", "召唤邀请"), 0)
    assert frame.environment_refresh_remaining == 1 and exhausted.environment_refresh_remaining == 0
    assert selected_card(war, exhausted).text == "联席决策"
    assert refresh_dialog(war, exhausted) is exhausted
    assert isinstance(war.autonomous_strategy.decide_dialog(war._autonomous_dialog_snapshot(unknown)), cw.RefreshDialogAction)
    def click(current, locate, received, message, **options):
        assert current is frame and locate(frame) == (672, 984) and not locate(exhausted)
        options["before_click"]()
        assert not received(exhausted) and not received(catalog(("轮岗", "追击概念股", "召唤邀请"), 1))
        assert not received(next_frame)
        assert received(next_frame)
        return next_frame
    dispatch = Mock(side_effect=click)
    monkeypatch.setattr(war, "_click_to", dispatch)
    assert refresh_dialog(war, frame) is next_frame
    assert selected_card(war, next_frame).text == "追击概念股"
    assert refresh_dialog(war, frame) is frame
    dispatch.assert_called_once()


def test_opening_uses_owned_planarcadia_trio_until_four_native_breakers_are_ready():
    main = policy.Unit("火花", True, True, 1, True, 1)
    healer = slot("back", 0, replace(BAILU, name="真珠"))
    third = slot("bench", 0, replace(main, name="绯英", equipment=0))
    field = (slot("front", 0, replace(CORE, name="忘归人")), slot("front", 1, main),
             slot("front", 2, replace(CORE, name="大丽花")), slot("front", 3), healer,
             slot("back", 1), slot("back", 2), slot("back", 3))
    state = board(*field, third, slot("bench", 1, replace(CORE, name="景元", equipment=1)),
                  slot("bench", 2), slot("bench", 3), lineup=LINEUP,
                  stage="1-3", hp=84, used=4, capacity=4, level=4, gold=18)
    stable = settle_deployment(state)
    assert {"真珠", "火花", "绯英"} <= {s.unit.name for s in stable.field}
    assert "幻月游戏" in policy.opening_bonds(s.unit.name for s in stable.field)
    assert not policy.deployment(stable)
    assert "幻月游戏" not in policy.opening_bonds(("真珠", "火花", "花火"))
    with_four = replace(state, slots=(*state.slots, slot("bench", 4, replace(CORE, name="流萤")),
                                      slot("bench", 5, replace(CORE, name="波提欧"))))
    offer = policy.Offer("星期日", 2, (742,194), 1, front=True, back=True)
    assert policy.shop_purchase(with_four, (offer,)) is None


def test_1_7_losing_streak_keeps_searching_for_two_star_with_exact_purchase_budget():
    field = (slot("front", 0, replace(CORE, name="波提欧", stars=1, output=True)), slot("front", 1, replace(CORE, name="忘归人", stars=1)),
             slot("front", 2, replace(CORE, name="大丽花", stars=1)), slot("back", 0, BAILU),
             slot("back", 1, replace(CER, name="乱破")), slot("bench", 0), slot("bench", 1))
    state = board(*field, stage="1-7", level=5, used=5, capacity=5, exp=(6, 20),
                  hp=50, recent_loss=11, consecutive_losses=3, gold=21, lineup=LINEUP)
    assert policy.should_refresh(state, 2, 6, experience_price=4)
    assert policy.should_refresh(replace(state, gold=8), 2, 12, experience_price=4)
    assert not policy.should_refresh(replace(state, gold=7), 2, 12, experience_price=4)
    assert policy.should_refresh(replace(state, consecutive_losses=0), 2, 6, experience_price=4)
    upgraded = replace(state, slots=(*field, slot("bench", 2, replace(CORE, name="流萤", stars=2))))
    assert not policy.should_refresh(upgraded, 2, 6, experience_price=4)
    boss = replace(state, stage="1-9", hp=24, recent_loss=0, consecutive_losses=4,
                   level=6, gold=29, exp=(0,40), slots=(*field, slot("bench", 2, replace(CORE, name="流萤", stars=1))))
    assert policy.should_refresh(boss, 2, 3, experience_price=4)
    assert not policy.should_refresh(replace(boss, gold=5), 2, 3, experience_price=4)


@pytest.mark.parametrize("returned,wrench,core_count,front_ally,rejected,expected", [
    (True, True, 1, True, False, "流萤"),
    (True, True, 1, True, True, "流萤"),
    (True, False, 1, True, False, "花火"),
    (True, True, 3, True, False, "花火"),
    (True, True, 3, False, False, None),
    (False, True, 1, True, False, "流萤"),
])
def test_recovered_or_crafted_saw_uses_frontline_and_rechecks_firefly(
        monkeypatch, world, returned, wrench, core_count, front_ally, rejected, expected):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=core_count))
    support = slot("back", 0, replace(BAILU, name="忘归人", equipment=1))
    side = slot("front", 1, replace(CORE, name="花火", equipment=0))
    field = (fly, support, side) if front_ally else (fly, support)
    b = board(*field, stage="2-1", lineup=LINEUP, capacity=len(field), used=len(field))
    gear = ((fly.point, ("反重力皮靴",) * core_count), (support.point, ("蓄能帆",)))
    def plan(items, unavailable=()):
        snapshot = _p4_bag(b, items, gear, int(wrench), unavailable_actions=frozenset(unavailable))
        return policy._FireflyGear(world.war.autonomous_strategy, b, snapshot)._allies()
    if not returned:
        craft = plan(("折叠小刀", "幸运星"))
        assert craft.result == "高周波电锯" and craft.ingredients == ("折叠小刀", "幸运星")
    action = plan(("高周波电锯",))
    if expected:
        assert action.slot.unit.name == expected and action.item == "高周波电锯"
        assert (action.slot == fly) == (expected == "流萤")
        if rejected:
            assert plan(("高周波电锯",), (action.key,)) is None
    else:
        assert action is None


@pytest.mark.parametrize("drills,ready,receiver", [(1, False, False), (2, False, True), (1, True, True)])
def test_spare_drill_and_knife_make_frontline_sword_after_reserving_propeller(monkeypatch, world, drills, ready, receiver):
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=2))
    b = board(fly, stage="1-7", lineup=LINEUP, used=1, capacity=1,
              firefly_core_gear_ready=ready)
    worn = ("反重力皮靴", "光速螺旋桨" if ready else "蓄能帆")
    def plan(items):
        bag = _p4_bag(b, items, ((fly.point, worn),), 1)
        return policy._FireflyGear(world.war.autonomous_strategy, b, bag)._allies()
    craft = plan(("折叠小刀",) + ("以太钻头",) * drills)
    if receiver:
        assert craft.result == "动能激发剑" and craft.source_cells == ((1750, 220), (1750, 220 + drills*70))
        equip = plan(("动能激发剑",))
        assert (equip.slot, equip.item) == (fly, "动能激发剑")
    else:
        assert craft is None


def test_firefly_chooses_lethal_insurance_over_real_2_2_gear_and_tokens(world):
    war = world.war
    war.mode = "normal"
    field = (slot("front", 0, replace(CORE, name="流萤", equipment=1)),
             slot("back", 0, replace(FILLER, name="忘归人", equipment=2)),
             slot("back", 1, replace(BAILU, equipment=0)))
    war.last_board = board(*field, stage="2-1", level=7, hp=13, lineup=LINEUP)
    labels = (("好运令牌·彩", 460, 490), ("获得1个好运令牌。每累计进入4个节点后，获得1个好运令牌。", 460, 574),
              ("入职礼包", 960, 490), ("携带了2件装备的至多4个角色会获得一件推荐列表中的随机进阶装备。", 960, 574),
              ("藏一手", 1460, 490), ("我方小队生命值将降低至0时，免疫这次伤害并将生命值变为40点，并获得30点经验和80金币。", 1460, 574))
    f = page(Page.CHOICE, *labels, choice="请选择投资策略", stage="2-2")
    assert selected_card(war, f).text == "藏一手"
    costly = page(Page.CHOICE, *labels, ("同时出售一名角色。", 1460, 620), choice="请选择投资策略", stage="2-2")
    assert selected_card(war, costly).text == "藏一手"
    war.last_board = replace(war.last_board, hp=100, slots=tuple(
        replace(s, unit=replace(s.unit, equipment=2)) for s in field))
    assert selected_card(war, f).text == "藏一手"


def test_firefly_compares_opening_four_cost_rainbow_and_lone_counter_emblem(world):
    firefly = policy
    war = world.war
    actual = (("彩虹时代", 460, 391), ("这局的投资策略均为棱彩品质。", 460, 450),
              ("反击邀请", 960, 391), ("获得一个反击星徽。", 960, 450),
              ("人才引进", 1460, 391), ("开局拥有1个随机4费角色。", 1460, 450))
    f = page(Page.CHOICE, *actual, choice="投资环境")
    assert selected_card(war, f).text == "人才引进"
    scores = firefly.FIREFLY_ENVIRONMENT_SCORES
    assert scores["击破邀请"] > scores["战力飙升"] > scores["人才引进"] > scores["彩虹时代"] > scores["反击邀请"]
    assert not isinstance(war.autonomous_strategy.decide_dialog(
        replace(war._autonomous_dialog_snapshot(f), refresh_available=True)), cw.RefreshDialogAction)


@pytest.mark.parametrize("zone,slots,receipt", [
    ("front", 0, True), ("back", 3, True), ("front", 1, False), ("bench", 0, False),
])
def test_hacker_chip_targets_deployed_silver_wolf_and_verifies_inventory(
        monkeypatch, world, zone, slots, receipt):
    firefly = policy
    wolf = slot(zone, 1, replace(CORE, name="银狼LV.999", equipment=slots))
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=0))
    b = board(wolf, fly, stage="1-6", lineup=LINEUP, capacity=5, used=2)
    chip, shoe = ((1844, 479), firefly.HACKER_CHIP), ((1844, 248), "轮滑鞋")
    before, accepted, unread = [page(Page.BOARD, stage=b.stage, capacity=(2, 5)) for _ in range(3)]
    for fr, bag in ((before, (shoe, chip)), (accepted, (shoe,)), (unread, ())):
        monkeypatch.setattr(fr, "visible_inventory_equipment", lambda bag=bag: bag)
        monkeypatch.setattr(fr, "card_equipment", lambda s: s.unit.equipment)
        monkeypatch.setattr(fr, "slot_occupied", lambda p: p == wolf.point)
        monkeypatch.setattr(fr, "slot_portrait_matches", lambda p, *_: p == wolf.point)
        inventory_frame(fr)
    def action(frame, locate, changed, message, **options):
        assert locate(before) == (chip[0], wolf.point) and locate(accepted) is None
        options["before_drag"]()
        assert not changed(before) and not changed(unread) and changed(accepted)
        if not receipt:
            raise task.CurrencyWarsReceiptTimeout(message)
        return accepted
    dispatch = Mock(side_effect=action)
    monkeypatch.setattr(world.war, "_drag_to", dispatch)
    world.war.frame = before
    state = cw.InventoryEquipSnapshot(b, (shoe[1], chip[1]), inventory_cells=before.inventory_cells)
    gear = policy._FireflyGear(world.war.autonomous_strategy, b, state)
    if zone == "bench":
        assert gear._allies() is None
    elif not receipt:
        with pytest.raises(task.CurrencyWarsUnavailable, match="结果未知") as exc:
            world.war._equip_directed(before, b, gear._allies(), ())
        assert isinstance(exc.value.__cause__, task.CurrencyWarsReceiptTimeout)
    else:
        assert world.war._equip_directed(before, b, gear._allies(), ()) is accepted
    assert dispatch.call_count == (0 if zone == "bench" else 1)
    assert not gear._spare(chip[0], chip[1])


@pytest.mark.parametrize("price", [0, 2])
def test_open_reward_shop_checks_chest_at_actual_refresh_button(world, monkeypatch, price):
    war = world.war
    under = page(Page.SHOP, ("出战", 1819, 747), stage="1-8", gold=28, shop_refresh_price=price)
    visible = page(Page.SHOP, ("出战", 1819, 747), stage="1-8", gold=28, shop_refresh_price=price)
    visible.image = visible.image.copy()
    visible.image.paste(Image.fromarray(ui.template("screen/currency_wars/s2_reward_advance.png")), (1673, 727))
    assert not under.active_reward_node and visible.active_reward_node
    forbidden = Mock(side_effect=AssertionError("首次确认奖励节点后未交还策略就刷新"))
    monkeypatch.setattr(war, "_tap", forbidden)
    team = board(stage="1-8", gold=28)
    monkeypatch.setattr(war, "_observe", lambda **kwargs: visible)
    assert war._refresh_shop(under, price, 2, team.stage) == (visible, False)
    assert team.stage not in war.stage_refreshes
    assert war._observe_reward_node(visible, team.stage)
    assert war.autonomous_strategy.decide_shop(cw.ShopSnapshot(team, price, ())) == cw.CloseShopAction()
    forbidden.assert_not_called()


def test_2_7_saw_waits_for_the_last_ally_and_dahlia_to_settle():
    firefly = policy

    front = tuple(slot("front", i, replace(FILLER, name=name, equipment=count)) for i, (name, count) in
                  enumerate((("流萤", 3), ("大丽花", 0), ("花火", 0), ("忘归人", 3))))
    back = tuple(slot("back", i, replace(BAILU, name=name) if name else None) for i, name in
                 enumerate(("真珠", None, "乱破", None, "千冶·刃", None)))
    b = board(*front, *back, slot("bench", 0, replace(BAILU, name="寒鸦")), slot("bench", 1),
              stage="2-7", level=8, used=7, capacity=8, hp=68, lineup=LINEUP)
    def saw_score(state, name):
        s = next(s for s in state.field if s.unit and s.unit.name == name)
        return policy.equipment_score(state, task.EquipmentOption(s, policy.Equipment("高周波电锯"), ()))
    assert saw_score(b, "大丽花") == saw_score(b, "花火") == 0
    moves = policy.deployment(b)
    assert [(src.unit.name, dst.zone) for src, dst in moves] == [("寒鸦", "back")]
    b = _facts.after_moves(b, moves)
    assert not policy.deployment(b)
    assert saw_score(b, "大丽花") > 0 and saw_score(b, "花火") > 0


@pytest.mark.parametrize("name, fee", [("寒鸦", 4), ("翡翠", 5), ("雪衣", 5), ("白厄", 5)])
def test_3_1_high_cost_before_exp_and_healthy_single_sustain(name, fee):
    firefly = policy
    front = tuple(slot("front", i, replace(FILLER, name=n, equipment=3 if n == "流萤" else 0) if n else None)
                  for i, n in enumerate(("流萤", None, "花火", "忘归人")))
    back = tuple(slot("back", i, replace(BAILU, name=n, equipment=3 if n == "真珠" else 0) if n else None)
                 for i, n in enumerate(("真珠", "风堇", "乱破", "大丽花", "千冶·刃", None)))
    reserve = tuple(slot("bench", i) for i in range(6))
    b = board(*front, *back, *reserve, lineup=LINEUP, stage="3-1", level=8, exp=(42, 72),
              used=8, capacity=8, hp=70, gold=32)
    offer = policy.Offer(name, fee, (0, 0), 0, front=name == "雪衣", back=name != "雪衣")
    assert not policy.should_buy_exp(b, 4)
    assert policy.shop_purchase(b, (offer,), experience_price=4) == (None if name == "白厄" else offer)
    if name != "寒鸦":
        return
    b = replace(b, slots=(*front, *back, replace(reserve[0], occupied=True, unit=replace(BAILU, name=name)), *reserve[1:]))
    for _ in range(6):
        moves = policy.deployment(b)
        if not moves:
            break
        for move in moves:
            b = apply_deployment(b, move)
    else:
        pytest.fail("换下多余生存后仍在调位")
    names = {s.unit.name for s in b.field if s.unit}
    assert names & b.sustain == {"风堇"} and "寒鸦" in names
    pearl = next(s for s in b.slots if s.zone == "bench" and s.unit and s.unit.name == "真珠")
    assert pearl in firefly.retired_firefly_carries(b)
    reserve = next(s for s in b.empty_bench)
    with_bailu = replace(b, slots=tuple(replace(s, unit=BAILU, occupied=True) if s == reserve else s for s in b.slots))
    assert firefly.best_sustain(with_bailu).unit.name == "风堇"
    assert {s.unit.name for s in firefly.surplus_sustain_bench(with_bailu)} == {"真珠", "白露"}
    losing = replace(b, consecutive_losses=2)
    assert not any(src == pearl and dest.zone != "bench" for src, dest in policy.deployment(losing))



def test_priority_gear_details_are_rechecked_after_same_count_icon_changes(world, monkeypatch):
    from PIL import ImageDraw
    unit = slot("back", 0, replace(BAILU, name="真珠", equipment=3))
    first, changed = (page(Page.BOARD, stage="3-1") for _ in range(2))
    changed.image = changed.image.copy()
    x, y = unit.point
    cx = round(x + (x - 960) * 0.04)
    ImageDraw.Draw(changed.image).rectangle((cx-16, y+65, cx+16, y+95), fill=(225, 40, 40))
    for f in (first, changed):
        monkeypatch.setattr(f, "card_equipment", lambda s: 3)
    detail = page(Page.DETAIL, stage="3-1")
    monkeypatch.setattr(detail, "employee_name", lambda **kw: "真珠")
    names = Mock(side_effect=[("痛觉阻断芯片", "生命之环", "蓄能帆"), ("痛觉阻断芯片", "闪光手榴弹", "蓄能帆")])
    monkeypatch.setattr(detail, "equipped_names", names)
    opened = Mock(return_value=detail)
    monkeypatch.setattr(world.war, "_open_equipment", opened)
    def check(frame):
        monkeypatch.setattr(world.war, "_close_detail", lambda f: frame)
        return dict(scan_equipped(monkeypatch, world.war, frame, board(unit, stage="3-1"), unit))[unit.point]
    before = check(first)
    assert check(first) == before
    assert check(changed)[1] == "闪光手榴弹"
    assert opened.call_count == 2


@pytest.mark.parametrize("charges, recovered", [(2, True), (1, False)])
def test_replaced_healer_can_return_mixed_gear(world, monkeypatch, charges, recovered):
    hyacine = slot("back", 0, replace(BAILU, name="风堇", equipment=1))
    pearl = slot("bench", 0, replace(BAILU, name="真珠", equipment=2))
    team = board(hyacine, pearl, stage="3-2", lineup=LINEUP)
    gear = ((pearl.point, ("痛觉阻断芯片", "蓄能帆")), (hyacine.point, ("蓄能帆",)))
    action = world.war.autonomous_strategy.decide_inventory_equip(_p4_bag(team, gear=gear, charges=charges))
    if recovered:
        assert (action.slot, action.replacement, action.min_charges) == (pearl, hyacine, 2)
    else:
        assert isinstance(action, cw.SkipEquipAction)


@pytest.mark.parametrize("losses", [0, 2])
def test_superseded_bailu_returns_equipment_on_sale_without_keeping_a_second_sustain(losses):
    active = slot("back", 0, replace(BAILU, name="风堇"))
    bailu = slot("bench", 0, replace(BAILU, equipment=2))
    state = board(active, bailu, stage="3-4", hp=12, consecutive_losses=losses, lineup=LINEUP)
    assert policy.retired_firefly_carries(state) == (bailu,)


def test_3_5_spend_down_while_healthy_keeps_five_gold_for_next_shelf():
    fly = slot("front", 0, replace(CORE, name="流萤", stars=2))
    b = board(fly, slot("back", 0, BAILU), slot("bench", 0), slot("bench", 1), stage="3-5",
              level=9, gold=70, hp=76, used=9, capacity=9, final_node="3-7", lineup=LINEUP)
    balance = b.gold
    rolls = 0
    while policy.should_refresh(replace(b, gold=balance), 2, rolls, experience_price=4):
        balance -= 2
        rolls += 1
        assert rolls <= 35
    assert (balance, rolls) == (6, 32)
    assert policy.should_refresh(replace(b, gold=7), 2, 33, experience_price=4)
    assert not policy.should_refresh(replace(b, gold=6), 2, 33, experience_price=4)
    assert not policy.should_refresh(replace(b, stage="3-4", gold=25), 2, 6, experience_price=4)


def test_no_extra_sustain_from_the_shop_with_a_full_team():
    names = ("流萤", "雪衣", "忘归人", "乱破", "大丽花", "寒鸦", "翡翠", "风堇", "千冶·刃")
    slots = tuple(slot("front" if i<3 else "back", i if i<3 else i-3,
                       replace(FILLER, name=n, stars=3 if n in {"流萤", "雪衣"} else 2))
                  for i,n in enumerate(names))
    b = board(*slots, slot("bench", 0), slot("bench", 1), stage="3-5", hp=76, gold=70,
              level=9, used=9, capacity=9, final_node="3-7", lineup=LINEUP)
    bailu, pearl = (policy.Offer(n, fee, (i,0),i,back=True) for i,(n,fee) in enumerate((("白露",2),("真珠",1))))
    assert policy.shop_purchase(b, (pearl, bailu)) is None
    assert policy.shop_purchase(b, (pearl,)) is None
    assert not policy.should_refresh(b, 2, 0, experience_price=4)
    reserve = replace(b, slots=(*slots, slot("bench",0,BAILU), slot("bench",1)))
    assert policy.shop_purchase(reserve, (pearl,)) is None
    assert not policy.should_refresh(reserve, 2, 0, experience_price=4)
    duplicate = replace(b, slots=(*slots, slot("bench",0,replace(BAILU,name="风堇")),slot("bench",1)))
    assert policy.shop_purchase(duplicate, (pearl,)) is None


def test_firefly_shop_only_changes_leave_equipment_alone_but_recheck_tools_and_assets(world, monkeypatch):
    war = world.war
    core = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    state = board(core, slot("back", 0, BAILU), slot("bench", 0),
                  stage="3-5", level=9, gold=70, hp=76, lineup=LINEUP)
    bag = [((1700, 400), "轮滑鞋")]
    tile = np.random.default_rng(671).integers(24, 206, (26, 30, 3), dtype=np.uint8)
    observed_tools = Mock(return_value=())
    equip = Mock()
    strategy = war.autonomous_strategy

    def inspect(team):
        frame = page(Page.BOARD, stage=team.stage, smelting_furnace=None, disassembly_tool=lambda: None)
        mark = tile.copy()
        frame.inventory_item_mark = lambda _: mark
        inventory_frame(frame, bag=bag)
        items = tuple(n for _, n in bag)
        war._observe_autonomous_inventory(team.stage, items, (), frame=frame)
        snapshot = _p4_prep(team, inventory_items=items, consumables=observed_tools(),
                            equip_done=team.stage in war.autonomous_equip_done, **war._equipment_facts(frame))
        action = strategy._assets(snapshot, strategy._view(team), False)
        if isinstance(action, cw.RunEquipAction):
            equip()
            war.autonomous_equip_done.add(team.stage)
        return action

    for roll in range(25):
        inspect(replace(state, gold=70 - roll * 2, exp=(roll, 84)))
    assert equip.call_count == 1 and observed_tools.call_count == 25
    tile[:] += 1
    inspect(state)
    assert equip.call_count == 1
    tile[:, :15] = 0
    inspect(state)
    assert equip.call_count == 2
    bag.append(((1700, 490), "轮滑鞋"))
    inspect(state)
    assert equip.call_count == 3
    upgraded = replace(core, unit=replace(core.unit, stars=3))
    inspect(replace(state, slots=(upgraded, *state.slots[1:])))
    assert equip.call_count == 4
    observed_tools.return_value = (cw.Consumable("员工投影仪", (1766, 163), 1),)
    action = inspect(state)
    assert isinstance(action, cw.UseConsumableAction) and equip.call_count == 4
    strategy.record_consumable(action)
    observed_tools.return_value = ()
    inspect(state)
    assert equip.call_count == 5


@pytest.mark.parametrize("donor", ("乱破", "波提欧", "千冶·刃"))
@pytest.mark.parametrize("stage", ("1-6", "1-9", "3-7"))
def test_snow_takes_only_an_allowed_break_damage_slot(donor, stage):
    fly = policy
    names = ("流萤", "忘归人", "大丽花", "风堇", donor)
    group = [slot("front" if i < 2 else "back", i if i < 2 else i-2,
                  policy.Unit(n, True, True, 2, n in {"流萤", "乱破", "波提欧"}, 0)) for i,n in enumerate(names)]
    snow = slot("bench", 0, policy.Unit("雪衣", True, False, 1, True, 0))
    b = board(*group, slot("front", 2), slot("back", 4), snow, slot("bench", 1),
              stage=stage, used=5, capacity=5, level=8, lineup=LINEUP)
    for _ in range(10):
        plan = policy.deployment(b)
        if not plan:
            break
        if any(src.unit and src.unit.name == "雪衣" and src.zone == "bench" for src, _ in plan):
            assert plan[0][0].unit.name in fly.XUEYI_REPLACEMENTS
        for move in plan:
            b = apply_deployment(b,move)
    else:
        pytest.fail("雪衣与原阵容反复换位")
    field = {s.unit.name for s in b.field if s.unit}
    assert {"大丽花", "忘归人"} <= field
    assert ("雪衣" in field) == (donor in fly.XUEYI_REPLACEMENTS)


@pytest.mark.parametrize("full,charges,expected_moves", ((False,2,2),(True,3,3),(False,0,0)))
def test_snow_inherits_two_storms_and_saw_from_actual_holders(world, monkeypatch, full, charges, expected_moves):
    war = world.war
    gear={"流萤":["反重力皮靴","反重力皮靴","光速螺旋桨"], "大丽花":["高周波电锯"],
          "乱破":["火力风暴潮","火力风暴潮"], "雪衣":(["杀红眼"]*3 if full else []), "忘归人":[]}
    bag=[]
    moves=[]
    def team():
        slots=tuple(slot("front" if i<2 else "back",i,policy.Unit(n,True,True,2,True,len(gear[n])))
                    for i,n in enumerate(("流萤","雪衣","大丽花","忘归人","乱破")))
        return board(*slots,slot("bench",0),lineup=LINEUP,stage="3-7",used=5,capacity=5,firefly_full_set=True)
    strategy = war.autonomous_strategy
    for _ in range(9):
        b = team()
        worn = tuple((s.point, tuple(gear[s.unit.name])) for s in b.field)
        state = _p4_bag(b, bag, worn, charges - len(moves))
        action = policy._FireflyGear(strategy, strategy._view(b, worn), state)._snow()
        if action is None:
            break
        if isinstance(action, cw.DisassembleAction):
            name = action.slot.unit.name
            assert action.replacement.unit.name == "雪衣" and name != "流萤"
            moves.append(name)
            bag.extend(gear[name])
            receipt = cw.EquipmentReceipt(b.stage, action, gained=tuple(gear[name]))
            gear[name].clear()
        else:
            assert action.slot.unit.name == "雪衣"
            bag.remove(action.item)
            gear["雪衣"].append(action.item)
            receipt = cw.EquipmentReceipt(b.stage, action, consumed=(action.item,))
        strategy.record_equipment_progress(receipt)
    assert len(moves) == expected_moves
    if charges:
        assert sorted(gear["雪衣"]) == sorted(("火力风暴潮", "火力风暴潮", "高周波电锯"))


@pytest.mark.parametrize("late_receipt",(False, True, "暂存弹窗", "回场弹窗"))
@pytest.mark.parametrize("detached", (None, "火力风暴潮", "永动机", "不匹配"))
def test_blade_red_frame_only_reseats_equipped_firefly_once(world,monkeypatch,late_receipt,detached):
    war=world.war
    f=page(Page.BOARD,stage="3-7",shop_open=False,capacity=(3,3))
    fly=slot("front",0,replace(CORE,name="流萤",equipment=3,has_halo=True))
    wind=slot("back",0,replace(BAILU,name="风堇",equipment=3))
    blade=slot("back",1,replace(BAILU,name="千冶·刃",equipment=0))
    spare=slot("bench",0)
    b=board(fly,wind,blade,spare,stage=f.stage,lineup=LINEUP,used=3,capacity=3)
    active=[fly.point]
    monkeypatch.setattr(f,"blade_empowered",lambda s:s.point==active[0])
    last = detached or "火力风暴潮"
    worn = ("光速螺旋桨", "反重力皮靴", last)
    bag = []
    monkeypatch.setattr(f, "visible_inventory_equipment", lambda: tuple(bag))
    monkeypatch.setattr(f,"card_equipment",lambda s:2 if s == fly and bag else s.unit.equipment)
    def read_gear(frame, slot):
        if bag and detached == "不匹配":
            return frame, ("反重力皮靴", "反重力皮靴")
        return frame, worn[:2] if bag else worn
    monkeypatch.setattr(war, "_read_blade_gear", read_gear)
    def refit(frame, board, action, worn):
        assert action.slot.point == fly.point and worn == ("光速螺旋桨", "反重力皮靴")
        assert action.source_cell == (1844, 248) and action.item == last
        bag.clear()
        return frame
    equip = Mock(side_effect=refit)
    monkeypatch.setattr(war, "_equip_directed", equip)
    monkeypatch.setattr(f,"slot_occupied",lambda pt:pt!=spare.point)
    monkeypatch.setattr(war,"_wait",lambda fn,secs:f if fn(f) else None)
    monkeypatch.setattr(f,"slot_portrait_score",lambda *args:0.91)
    monkeypatch.setattr(f,"assigned_halo",lambda pt:pt==fly.point)
    monkeypatch.setattr(war,"_card_stars",lambda frame,s:fly.unit.stars)
    parked=replace(spare,occupied=True,unit=replace(fly.unit, equipment=2 if detached else 3))
    empty=replace(fly,occupied=False,unit=None)
    moved=replace(b,used=2,slots=(empty,wind,blade,parked))
    monkeypatch.setattr(war,"_read_board",lambda frame:(frame,moved))
    bench = page(Page.BOARD, stage=f.stage, capacity=(2, 3))
    monkeypatch.setattr(bench, "visible_inventory_equipment", lambda: tuple(bag))
    monkeypatch.setattr(war, "_settle_board", lambda frame: frame)
    monkeypatch.setattr(war, "_play_step", lambda frame: bench if frame.page == Page.DANCE else f)
    calls=[]
    def move(frame,board,src,dst,**opts):
        calls.append((src.point,dst.point,opts))
        if detached and dst.point == spare.point:
            bag.append(((1844, 248), worn[2]))
        if dst.point==fly.point:
            active[0]=fly.point
            if late_receipt == "回场弹窗":
                war._mark_move_dispatched()
                return page(Page.RAIL_SHOP, stage=f.stage)
            if late_receipt is True:
                raise task.CurrencyWarsActionUnready("延迟回场回执")
        elif late_receipt == "暂存弹窗":
            return page(Page.DANCE, stage=f.stage)
        return f
    monkeypatch.setattr(war,"_move",move)
    authorization = war.autonomous_strategy.decide_battle(b).blade
    assert authorization.restore_returned
    assert war._check_blade_empowerment(f, b, authorization=authorization) is None
    active[0]=wind.point
    if detached == "不匹配":
        with pytest.raises(task.CurrencyWarsUnavailable, match="装备与退回背包的成装不匹配"):
            war._check_blade_empowerment(f, b, authorization=authorization)
        equip.assert_not_called()
        return
    assert war._check_blade_empowerment(f, b, authorization=authorization) is f
    assert not war.held_deployment and len(calls) == 2
    assert equip.call_count == int(bool(detached))
    assert calls[0]==(fly.point,spare.point,{"refresh_blade":True})
    assert calls[1][:2]==(spare.point,fly.point) and calls[1][2]["restore"]
    np.testing.assert_array_equal(calls[1][2]["original_face"],f.slot_mark(fly.point))
    active[0]=wind.point
    assert war._check_blade_empowerment(f, b, authorization=authorization) is None


@pytest.mark.parametrize("stage", ("3-4", "3-7"))
@pytest.mark.parametrize("broken", (False, True))
def test_final_nine_keeps_break_core_after_snow_replaces_two_star_rappa(broken, stage):
    ff = policy
    units = {n: policy.Unit(n, n not in {"风堇","寒鸦","千冶·刃","翡翠"}, n != "流萤" and n != "雪衣",
                            3 if n=="流萤" else 2 if n in {"大丽花","乱破","千冶·刃","寒鸦"} else 1,
                            n in {"流萤","雪衣","乱破"}, 3 if n in {"雪衣","流萤","忘归人"} else 0)
             for n in ("流萤","雪衣","忘归人","花火","大丽花","乱破","千冶·刃","寒鸦","翡翠","风堇","白露")}
    front=["流萤","雪衣","花火",None if broken else "忘归人"]
    rear=["寒鸦","风堇","乱破" if broken else None,"翡翠","千冶·刃","大丽花"]
    bench=["白露","忘归人" if broken else "乱破",None,None]
    group=[slot(z,i,units.get(n)) for z,names in (("front",front),("back",rear),("bench",bench))
           for i,n in enumerate(names)]
    b=board(*group,stage=stage,final_node="3-7",level=9,hp=80,gold=46,used=9,capacity=9,lineup=LINEUP)
    if broken:
        assert not any(s.unit.name=="忘归人" for s in ff.retired_gear_holders(b))
    for _ in range(12):
        plan=policy.deployment(b)
        if not plan:
            break
        assert not any(src.unit.name in {"雪衣","大丽花","忘归人"} and dst.zone=="bench" for src,dst in plan)
        for move in plan:b=apply_deployment(b,move)
    else:
        pytest.fail("九人口反复换副输出")
    field={s.unit.name for s in b.field if s.unit}
    assert {"流萤","雪衣","大丽花","忘归人","风堇","花火","千冶·刃","翡翠","寒鸦"}==field


def test_snow_four_breakers_restore_equipped_hanya_before_mid_plane_combat():
    front = [slot("front", i, replace(CORE, name=name)) for i, name in enumerate(("流萤", "花火", "忘归人", "雪衣"))]
    back = [slot("back", i, replace(BAILU, name=name, equipment=0, stars=2 if name == "乱破" else 1))
            for i, name in enumerate(("风堇", "乱破", "千冶·刃", "翡翠", "大丽花"))]
    hanya = slot("bench", 0, replace(BAILU, name="寒鸦", equipment=1))
    state = board(*front, *back, hanya, slot("bench", 1), slot("bench", 2), stage="3-4",
                  final_node="3-7", level=9, hp=33, used=10, capacity=10, lineup=LINEUP)
    moves = policy.deployment(state)
    assert moves[0][0].unit.name == "乱破" and moves[0][1].zone == "bench"
    assert moves[-1][0] == hanya and moves[-1][1].zone == "back"
    for move in moves:
        state = apply_deployment(state, move)
    assert {s.unit.name for s in policy.retired_firefly_carries(state)} == {"乱破"}
    assert policy.shop_purchase(state, (policy.Offer("乱破", 3, (1, 1), 0),)) is None


def test_confirmed_shop_refresh_tolerates_blade_flame_but_checks_changed_gear(world, monkeypatch):
    f=page(Page.BOARD,stage="3-7",smelting_furnace=None)
    snow=slot("front",1,replace(CORE,name="雪衣",equipment=3))
    b=board(snow,slot("bench",0),stage=f.stage,lineup=LINEUP)
    w=world.war
    tile=np.random.default_rng(731).integers(40,170,(12,16,3),dtype=np.int16)
    marks=[tile.copy() for _ in range(3)]
    monkeypatch.setattr(f, "gear_icon_marks", lambda *args: tuple(a.copy() for a in marks))
    monkeypatch.setattr(f, "blade_empowered", lambda s: s == snow)
    f.card_equipment = lambda _: 3
    f.visible_inventory_equipment = lambda: (((1700, 400), "轮滑鞋"),)
    detail = page(Page.DETAIL, stage=f.stage, employee_name=lambda **kw: "雪衣",
                  equipped_names=lambda: ("火力风暴潮", "火力风暴潮", "高周波电锯"))
    equip = Mock(return_value=detail)
    monkeypatch.setattr(w, "_open_equipment", equip)
    monkeypatch.setattr(w, "_close_detail", lambda _: f)
    scan_equipped(monkeypatch, w, f, b, snow)
    marks[1][:3] += 60
    scan_equipped(monkeypatch, w, f, replace(b, gold=15), snow)
    assert equip.call_count == 1
    marks[1] = 255-tile
    scan_equipped(monkeypatch, w, f, b, snow)
    assert equip.call_count == 2


def test_blade_and_dance_beam_preserve_three_worn_icons(monkeypatch):
    strip = Image.open(Path(__file__).parent / "fixtures" / "firefly_blade_gear.png")
    fly = replace(slot("front", 0, replace(CORE, name="流萤", equipment=3)), point=(745, 405))
    frames = []
    for row in range(3):
        canvas = CANVAS.copy()
        canvas.paste(strip.crop((0, 64 * row, 160, 64 * (row + 1))), (655, 451))
        frame = firefly_frame(canvas, ())
        monkeypatch.setattr(frame, "blade_empowered", lambda _: True)
        assert frame.card_equipment(fly) == 3
        frames.append(frame)
    first, beam = [f.gear_icon_marks(fly, 3) for f in frames[:2]]
    same = ui.same_gear_marks
    assert same(first, beam, occluded=True)
    assert not same(first, [beam[0], beam[2], beam[1]], occluded=True)

    # 真实图标移到一件、两件的居中位置，火焰不能补出缺少的装备。
    for count in (0, 1, 2):
        canvas = CANVAS.copy()
        for i in range(count):
            cx = 736 + 42 * i
            tile = frames[0].image.crop((cx - 21, 464, cx + 21, 507))
            canvas.paste(tile, (round(736 + (i - (count - 1) / 2) * 42) - 21, 464))
        frame = firefly_frame(canvas, ())
        monkeypatch.setattr(frame, "blade_empowered", lambda _: True)
        assert frame.card_equipment(fly) == count


def test_fight_checks_each_rear_to_front_move_and_stops_on_missing_receipt(world, monkeypatch):
    war = world.war
    dahlia = slot("back", 0, replace(CER, name="大丽花", front=True))
    rear_only = slot("back", 1, BAILU)
    roster = board(slot("front", 0, replace(CORE, name="流萤")), slot("front", 1), dahlia,
                   rear_only, replace(slot("front", 2), blocked=True), stage="2-2", lineup=LINEUP)
    ready = page(Page.BOARD, stage="2-2", capacity=(roster.used, roster.capacity), large_gold_orbs=(),
                 board_advance=Label("出战", (1800, 750)))
    state = drive(monkeypatch, world, ready)
    war.last_board = roster
    monkeypatch.setattr(war, "_stable_preparation", lambda *_: ready)
    monkeypatch.setattr(war, "_read_board", lambda f: (f, roster))
    assert war._advance_autonomous_board(ready) is ready
    action = war.autonomous_strategy.decide_prep(_p4_prep(roster))
    assert (action.source, action.target) == (dahlia, roster.slots[1])
    move = Mock(side_effect=task.CurrencyWarsReadTimeout("补前台未确认"))
    monkeypatch.setattr(war, "_move", move)
    assert war._execute_autonomous_prep(ready, roster, action) is ready
    move.assert_called_once_with(ready, roster, dahlia, roster.slots[1], action=action)
    assert war._advance_autonomous_board(ready) is ready
    assert roster.stage in war._fight_returns and not state.clicks
    settled = apply_deployment(roster, (dahlia, roster.slots[1]))
    assert not policy.deployment(settled)


def test_opening_stays_established_after_field_read_changes():
    state = board(slot("front", 0, replace(CORE, name="流萤")), stage="1-4", lineup=LINEUP)
    assert policy._transition(state)
    assert not policy._transition(replace(state, break_formation_established=True))
    assert not policy._transition(replace(state, stage=state.first_boss))
    assert "开拓银轨" in policy.opening_bonds({"瓦尔特", "星期日"})


@pytest.mark.parametrize(("stage", "healer"), (("1-6", None), ("1-7", BAILU)))
def test_firefly_enters_and_confirms_battle_automatically(world, monkeypatch, stage, healer):
    monkeypatch.setenv("M7A_FIREFLY_REVIEW", "1")
    war = world.war
    war.deadline = 90
    roster = board(slot("front", 0, CORE), slot("back", 0, healer), stage=stage, lineup=LINEUP)
    fight = Label("出战", (1800, 750))
    ready = page(Page.BOARD, stage=stage, board_advance=fight, active_reward_node=False, squad_health=75)
    ready.capacity = (roster.used, roster.capacity)
    ready.slots = lambda: roster.slots
    ready.field_slots = lambda: roster.field
    confirm = page(Page.CONFIRM_FIGHT, ("确认", 1000, 760), stage=None)
    battle = page(Page.BATTLE, stage=stage)
    war.last_board = roster
    def clicked(state, point):
        state.frame = confirm if state.frame is ready else battle
    monkeypatch.setattr(war, "_read_board", Mock(side_effect=AssertionError("不额外读盘")))
    state = drive(monkeypatch, world, ready, clicked)
    assert war._advance_autonomous_board(ready) is confirm
    assert war._play_step(confirm) is battle
    assert [screen for screen, _ in state.clicks] == [Page.BOARD, Page.CONFIRM_FIGHT]
    assert war._pending_health == cw.BattleHealth(1, stage, hp_before=75)


def test_takeover_confirmation_enters_battle_without_saved_plan(world, monkeypatch):
    war = world.war
    war._battle_entry_stage = "1-7"
    war.last_board = board(slot("front", 0, CORE), slot("bench", 0, BAILU), stage="1-7", lineup=LINEUP)
    confirm = page(Page.CONFIRM_FIGHT, ("确认", 1000, 760), stage="1-7")
    battle = page(Page.BATTLE, stage="1-7")
    state = drive(monkeypatch, world, confirm, lambda s, p: setattr(s, "frame", battle))
    assert war._play_step(confirm) is battle
    assert state.clicks == [(Page.CONFIRM_FIGHT, (1000, 760))] and not state.keys


@pytest.mark.parametrize("below", (False, True))
def test_sparkle_beam_invalidates_cached_firefly_gear_without_blade_flame(world, monkeypatch, below):
    war = world.war
    fly = replace(slot("front", 0, replace(CORE, name="流萤", stars=3, equipment=3)), point=(745, 405))
    war.last_board = board(fly, slot("front", 2, replace(CER, name="花火")), stage="3-7", lineup=LINEUP)
    strip = Image.open(Path(__file__).parent / "fixtures" / "firefly_sparkle_gear.png")
    frames = []
    for i in range(2):
        canvas = CANVAS.copy()
        canvas.paste(strip.crop((0, i*105, 240, (i+1)*105)), (600, 460))
        if below:
            # 3-5 前台第二格和后台第三格共舞，光束穿过图标下方，左侧没有紫光。
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((605, 460, 669, 564), fill=(35, 30, 74))
            draw.rectangle((660, 512, 829, 564), fill=(35, 30, 74))
            draw.line((766, 512, 739, 564), fill=(165, 70, 233), width=4)
        frame = firefly_frame(canvas, ())
        frame.__dict__["stage"] = "3-7"
        assert not frame.blade_empowered(fly)
        frames.append(frame)
    old, now = [frame.gear_icon_marks(fly, 3) for frame in frames]
    worn = ("反重力皮靴", "光速螺旋桨", "反重力皮靴")
    loadout(war, frames[0], fly, worn)
    assert not ui.same_gear_marks(now, old)
    assert not war._worn_matches(frames[1], fly, worn)
    monkeypatch.setattr(frames[1], "field_equipment", lambda _: (None, "杀红眼", None))
    assert not war._worn_matches(frames[1], fly, worn)
    monkeypatch.setattr(frames[1], "field_equipment", lambda _: (None, "光速螺旋桨", None))
    monkeypatch.setattr(frames[1], "gear_icon_marks", lambda *_: (now[0], now[1], now[1]))
    assert not war._worn_matches(frames[1], fly, worn)


def test_retired_rappa_at_final_never_gets_bought_back():
    ff = policy
    group=tuple(slot("front",i,replace(CORE,name=n)) for i,n in enumerate(("流萤","雪衣","大丽花","忘归人")))
    reserve=slot("bench",0,replace(CORE,name="乱破",equipment=3))
    b=board(*group,reserve,slot("bench",1),stage="3-7",final_node="3-7",used=4,capacity=4,lineup=LINEUP)
    assert reserve in ff.retired_firefly_carries(b)
    cleared=replace(b,slots=(*group,slot("bench",0),slot("bench",1)))
    assert policy.shop_purchase(cleared,(policy.Offer("乱破",3,(0,0),0),)) is None


def test_empty_furnace_never_reopens_equipped_snow(world, monkeypatch):
    f = page(Page.BOARD, stage="3-7", smelting_furnace=(1846,157))
    snow = slot("front", 1, replace(CORE, name="雪衣", equipment=3))
    b = board(snow, slot("bench",0), stage=f.stage, lineup=LINEUP)
    monkeypatch.setattr(f, "visible_inventory_equipment", lambda: ())
    monkeypatch.setattr(f, "disassembly_tool", lambda: None)
    equip = Mock(side_effect=AssertionError("空炉不应打开雪衣面板"))
    monkeypatch.setattr(world.war, "_open_equipment", equip)
    for gold in (48, 46, 44):
        state = _p4_prep(replace(b, gold=gold), **world.war._equipment_facts(f))
        assert world.war.autonomous_strategy._assets(state, state.board, False) is None
    equip.assert_not_called()


def test_firefly_equipped_equal_star_jade_replaces_bare_copy_once():
    bare = replace(BAILU, name="翡翠", equipment=0)
    geared = replace(bare, equipment=1)
    jade = slot("back", 2, bare)
    reserve = slot("bench", 6, geared)
    b = board(jade, reserve, slot("bench", 0), stage="3-7", lineup=LINEUP)
    assert policy.stronger_bench_copy(b, jade) == reserve
    assert policy.stronger_bench_copy(b, replace(jade, unit=replace(bare, has_halo=True))) is None
    swapped = replace(b, slots=(replace(jade, unit=geared),replace(reserve, unit=bare)))
    assert policy.stronger_bench_copy(swapped, swapped.slots[0]) is None
    choices = board(slot("bench",2,bare),reserve,lineup=LINEUP)
    assert policy._bench_candidates(choices) == (reserve,)
    assert policy.stronger_bench_copy(replace(b, lineup=OTHER_LINEUP), jade) is None


def test_final_fugue_keeps_the_fourth_front_slot_occupied():
    front = [slot("front",i,replace(CORE,name=name,back=name=="忘归人",equipment=3 if name in {"雪衣","流萤"} else 0))
             for i,name in enumerate(("流萤","忘归人","花火","雪衣"))]
    rear = [slot("back",i,replace(BAILU,name=name,equipment=1) if name else None)
            for i,name in enumerate(("寒鸦","风堇",None,"翡翠","千冶·刃","大丽花"))]
    b = board(*front,*rear,slot("bench",0,replace(BAILU,name="缇宝",stars=2)),
              slot("bench",1),stage="3-7",final_node="3-7",used=9,capacity=9,lineup=LINEUP)
    assert not policy.deployment(b)


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
def test_three_mixed_frames_keep_a_rear_dice_holder_full_under_perspective(frame_type):
    shot = CANVAS.copy()
    draw = ImageDraw.Draw(shot)
    for cx, color in zip((550, 592, 634), ((180, 120, 230), (208, 209, 215), (98, 215, 162))):
        draw.polygon(((cx-17, 728), (cx+19, 728), (cx+16, 764), (cx-20, 764)),
                     outline=color, fill=(42, 51, 64))
    f = frame_type(shot, ())
    fugue = policy.Slot("back", 0, (605, 667), True, replace(FILLER, name="忘归人"))
    assert f.card_equipment(fugue) == 3
    assert f.card_equipment(replace(fugue, index=1, point=(747, 667))) == 0


def test_gray_equipment_on_right_bench_card_uses_bench_perspective():
    f=page(Page.BOARD)
    f.image=f.image.copy()
    reserve=slot("bench", 0)
    reserve=replace(reserve,point=(1190,912))
    draw=ImageDraw.Draw(f.image)
    draw.rectangle((1171,973,1204,1005),outline=(175,175,175),width=2,fill=(30,25,24))
    assert f.card_equipment(reserve)==1
    assert f.card_equipment(replace(reserve,point=(1065,912)))==0


@pytest.mark.parametrize("stage,gold,rolls", (("1-7",23,6),("1-9",48,3)))
def test_one_missing_firefly_checks_affordable_roll_after_old_cutoff(stage,gold,rolls):
    fly=replace(CORE,name="流萤",stars=1,equipment=1)
    on_field=slot("front",0,fly)
    reserve=slot("bench",0,replace(fly,equipment=0))
    allies=(slot("back",0,BAILU), *(slot("back",i,replace(BAILU,name=name))
            for i,name in enumerate(("忘归人","大丽花","波提欧"),1)))
    state=board(on_field,*allies,reserve,slot("bench",1),stage=stage,
                gold=gold,hp=68,level=6,used=5,capacity=5,lineup=LINEUP)
    assert policy.should_refresh(state,2,rolls,experience_price=4)
    assert policy.should_refresh(replace(state,gold=4),2,rolls,experience_price=4)
    assert not policy.should_refresh(replace(state,gold=3),2,rolls,experience_price=4)
    ready=replace(state,slots=(replace(on_field,unit=replace(fly,stars=2)),*allies,slot("bench",0),slot("bench",1)))
    assert not policy.should_refresh(ready,2,rolls,experience_price=4)


@pytest.mark.parametrize("centers", ((734,752),(725,742,760)))
def test_flame_dimmed_star_cores_remain_readable(monkeypatch,centers):
    f=page(Page.BOARD)
    f.image=f.image.copy()
    fly=replace(slot("front",0),point=(745,405))
    draw=ImageDraw.Draw(f.image)
    for cx in centers:
        draw.polygon(((cx,437),(cx+2,442),(cx+6,443),(cx+2,445),(cx,449),
                      (cx-2,445),(cx-6,443),(cx-2,442)),fill=(190,201,212))
    monkeypatch.setattr(f,"blade_empowered",lambda s:s==fly)
    assert f.card_stars(fly,separate_glow=True)==len(centers)


@pytest.mark.parametrize("losses", (0, 3))
def test_completed_snow_team_releases_fifth_breaker_for_support_even_after_losses(losses):
    front=[slot("front",i,replace(CORE,name=n,equipment=3 if n in {"流萤","雪衣"} else 1))
           for i,n in enumerate(("流萤","雪衣","花火"))]
    rear=[slot("back",i,replace(BAILU,name=n,stars=2))
          for i,n in enumerate(("乱破","大丽花","风堇","忘归人","千冶·刃","翡翠"))]
    bench=[slot("bench",i,replace(BAILU,name=n)) for i,n in enumerate(("寒鸦","白露"))]
    b=board(*front,*rear,*bench,slot("bench",2),stage="3-7",final_node="3-7",used=9,capacity=9,
            hp=13,level=9,lineup=LINEUP,consecutive_losses=losses)
    plan=policy.deployment(b)
    assert [s.unit.name for s,_ in plan]==["乱破","寒鸦"]
    for move in plan:b=apply_deployment(b,move)
    assert b.used==9 and policy.deployment(b)==()


def test_final_aha_reward_is_sellable_only_as_an_unequipped_reserve():
    aha = slot("bench", 0, replace(CORE, name="星神★阿哈", stars=None, equipment=0))
    fly = slot("front", 0, replace(CORE, name="流萤", equipment=3))
    b = board(fly, aha, used=1, capacity=1, stage="3-7", final_node="3-7", lineup=LINEUP)
    assert aha in policy.retired_firefly_carries(b)
    assert not policy.retired_firefly_carries(replace(b, stage="3-6"))
    assert not policy.retired_firefly_carries(replace(b, used=0))
    for protected in (replace(aha, zone="front"), replace(aha, blocked=True),
                      replace(aha, unit=replace(aha.unit, name="佩佩")),
                      replace(aha, unit=replace(aha.unit, equipment=1)),
                      replace(aha, unit=replace(aha.unit, has_halo=True))):
        assert not policy.retired_firefly_carries(replace(b, slots=(fly, protected)))


@pytest.mark.parametrize(("name", "price", "allowed"), [
    ("星神★阿哈", 4, True), ("星神★阿哈", 1, False), ("星神★阿哈", None, False), ("佩佩", 4, False),
])
def test_reserve_aha_sale_checks_price_and_identity_on_detail(world, monkeypatch, name, price, allowed):
    aha = slot("bench", 0, replace(CORE, name="星神★阿哈", stars=None, equipment=0))
    before = page(Page.BOARD, stage="3-7", gold=1)
    detail = page(Page.DETAIL, ("出售", 1790, 918), stage="3-7", sell_price=price)
    war = world.war
    war.last_board = board(aha, gold=1, used=9, capacity=9, stage="3-7", final_node="3-7", lineup=LINEUP)
    before.__dict__.update(capacity=(9, 9), shop_open=False, card_stars=lambda *_a, **kw: None,
                           slot_occupied=lambda p: p == aha.point, card_equipment=lambda s: 0,
                           assigned_halo=lambda p: False, locked_bench_slots=set())
    detail.__dict__.update(employee_name=lambda **k: name, employee_deployment_locked=lambda: False,
                           equipped_slots=lambda: (), preparation_banner=False, shop_open=False)
    after = page(Page.BOARD, stage="3-7", gold=5, shop_open=False, slot_occupied=lambda _: False)
    clicks = drive(monkeypatch, world, before, lambda st, p: setattr(st, "frame", detail if p == aha.point else after))
    action = war.autonomous_strategy.decide_prep(_p4_prep(war.last_board))
    assert action.special_name_once == aha.unit.name and action.exact_price == 4
    if allowed:
        assert war._execute_autonomous_prep(before, war.last_board, action) is after
    else:
        with pytest.raises(task.CurrencyWarsUnavailable):
            war._execute_autonomous_prep(before, war.last_board, action)
    assert len(clicks.clicks) == 1 + int(allowed)


def test_level_nine_keeps_hanya_pair_but_completes_rappa_first():
    names = ("流萤", "花火", "忘归人", "风堇", "乱破", "寒鸦", "千冶·刃", "大丽花", "白露")
    field = [slot("front" if i < 3 else "back", i if i < 3 else i - 3,
                  replace(CORE, name=n, stars=2 if n == "流萤" else 1)) for i, n in enumerate(names)]
    bench = [slot("bench", 0, replace(CORE, name="乱破", stars=1)), slot("bench", 1), slot("bench", 2)]
    state = board(*field, *bench, stage="3-2", level=9, used=10, capacity=10, hp=31,
                  recent_loss=18, gold=6, lineup=LINEUP)
    hanya = policy.Offer("寒鸦", 4, (1, 1), 0)
    rappa = policy.Offer("乱破", 3, (2, 1), 1)
    assert policy.shop_purchase(state, (hanya, rappa)) == rappa
    assert policy.shop_purchase(state, (hanya,)) == hanya
    field[5] = replace(field[5], unit=replace(field[5].unit, stars=2))
    assert policy.shop_purchase(replace(state, slots=tuple(field + bench)), (hanya,)) is None


def test_plane_two_searches_fourth_breaker_after_large_loss_only_when_level_unaffordable():
    front=[slot("front",i,replace(CORE,name=n,stars=2 if n=="流萤" else 1)) for i,n in enumerate(("流萤","花火","椒丘"))]
    rear=[slot("back",i,replace(BAILU,name=n)) for i,n in enumerate(("波提欧","白露","忘归人","桂乃芬"))]
    spare=slot("bench",1)
    b=board(*front,*rear,slot("bench",0),spare,stage="2-2",hp=32,recent_loss=15,
            consecutive_losses=1,gold=36,used=7,capacity=7,exp=(8,52),level=7,lineup=LINEUP)
    assert policy.should_refresh(b,2,0,experience_price=4)
    assert policy.should_refresh(replace(b,gold=25),2,2,experience_price=4)
    boss = replace(b, stage="2-7", final_node="3-7", level=8, exp=(5, 72),
                   hp=70, recent_loss=0, consecutive_losses=0, gold=53)
    assert not policy.should_refresh(boss, 2, 0, experience_price=4)
    assert policy.should_refresh(replace(boss, gold=57), 2, 0, experience_price=4)
    assert not policy.should_refresh(replace(boss, gold=72, stage="2-6"), 2, 0, experience_price=4)
    for changes in ({"gold":24},{"gold":44},{"recent_loss":8},{"hp":45},
                    {"slots":(*b.slots[:-1],replace(spare,occupied=True,unit=replace(BAILU,name="大丽花")))}):
        assert not policy.should_refresh(replace(b,**changes),2,0,experience_price=4)
    assert not policy.should_refresh(b,2,3,experience_price=4)
    assert not policy.should_refresh(b,2,0,experience_price=None)


@pytest.mark.parametrize("worn,packed,free", [
    ((), (), (1, 2)),
    (("反重力皮靴",), (), (3, 2)),
    (("反重力皮靴", "光速螺旋桨"), (), (4, 3)),
    (("反重力皮靴", "光速螺旋桨"), ("反重力皮靴",), (6, 3)),
    (("反重力皮靴", "反重力皮靴", "光速螺旋桨"), (), (6, 3)),
])
def test_firefly_reserves_only_missing_parts_from_all_columns(worn, packed, free):
    ally_inventory = policy.ally_inventory
    team = replace(board(stage="2-5"), firefly_worn_goals=worn)
    items = ("轮滑鞋",) * 6 + ("以太钻头",) * 3 + ("幸运星",) * 5 + packed
    bag = tuple(((1844 - i // 6 * 78, 248 + i % 6 * 77), name) for i, name in enumerate(items))
    surplus = [name for _, name in ally_inventory(bag, team)]
    assert (surplus.count("轮滑鞋"), surplus.count("以太钻头")) == free
    assert surplus.count("幸运星") == 5
    assert "反重力皮靴" not in surplus


@pytest.mark.parametrize("rest,held", [
    ((1844, 325), (1844, 325)), ((1766, 402), (1723, 402)), ((1688, 479), (1602, 479)),
    ((1610, 556), (1481, 556)), ((1532, 633), (1360, 633)),
])
def test_synthesis_drops_on_actual_expanded_material_column(rest, held):
    assert task.synthesis_drop_point(rest) == held


@pytest.mark.parametrize(("extra", "count", "advanced", "give"), [
    ((None, None), 1, True, True), ((None,), 2, True, True), ((), 3, False, False),
    ((None,), 1, False, False), (("生命之花",), 1, False, False), ((None,), None, True, False),
])
def test_late_armor_reaches_an_equipped_ally(world, monkeypatch, extra, count, advanced, give):
    healer = slot("back", 0, replace(BAILU, equipment=count))
    snow = slot("front", 1, replace(FILLER, name="雪衣", equipment=0))
    state = board(healer, snow, stage="3-4", hp=1, lineup=LINEUP, firefly_full_set=True)
    gear = ((healer.point, ("蓄能帆",) * (count or 0)),)
    bag = _p4_bag(state, ("量产型装甲", *extra), gear, before_battle=True)
    # 只有已确认是成装的未知格才不影响末件散件核对。
    if advanced:
        bag = replace(bag, inventory_cells=tuple(c if c.item else replace(c, advanced=True) for c in bag.inventory_cells))
    action = policy._FireflyGear(world.war.autonomous_strategy, state, bag).choose()
    if give:
        assert (action.slot, action.item, action.acceptance) == (healer, "量产型装甲", cw.EquipAcceptance.LAST_BASIC)
    else:
        assert isinstance(action, cw.SkipEquipAction)


@pytest.mark.parametrize(("gold", "roll_price", "buy_roll"), [(5, 3, False), (6, 3, True), (5, 0, True)])
def test_lethal_roll_preserves_price_of_immediate_field_merge(gold, roll_price, buy_roll):
    front = ("流萤", "花火")
    rear = ("白露", "乱破", "忘归人", "灵砂", "千冶·刃", "大丽花")
    bench = ("流萤", "大丽花", "寒鸦")
    slots = [slot(zone, i, replace(FILLER, name=name, stars=2 if zone != "bench" and name in
             {"流萤", "乱破", "忘归人"} else 1))
             for zone, names in (("front", front), ("back", rear), ("bench", bench)) for i, name in enumerate(names)]
    slots.extend(slot("bench", i) for i in range(len(bench), 9))
    state = board(*slots, stage="3-2", final_node="3-7", lineup=LINEUP, recent_loss=20,
                  consecutive_losses=2, hp=5, gold=gold, level=8, used=8, capacity=8, exp=(14, 72))
    assert policy.should_refresh(state, roll_price, 1, experience_price=4) is buy_roll


@pytest.mark.parametrize("items,halo,sellable", [(1, False, True), (2, False, False), (1, True, False)])
def test_off_roster_cipher_can_sell_just_her_bound_coin(items, halo, sellable):
    cipher = slot("bench", 0, replace(CORE, name="赛飞儿", equipment=items, has_halo=halo))
    front = [slot("front", i, replace(CORE, name=name, equipment=0))
             for i, name in enumerate(("流萤", "大丽花"))]
    back = [slot("back", i, replace(CORE, name=name, equipment=0))
            for i, name in enumerate(("忘归人", "乱破", "风堇"))]
    b = board(*front, *back, cipher, stage="1-9", used=5, capacity=5, lineup=LINEUP)
    assert (cipher in policy.off_roster_bench(b)) is sellable


def test_privileged_perpetual_motion_reaches_a_deployed_ultimate_user():
    tile = Path(__file__).with_name("fixtures") / "firefly_privileged_motion.png"
    image = CANVAS.copy()
    with Image.open(tile) as crop:
        image.paste(crop, (1844 - 35, 402 - 35))
    assert firefly_frame(image, ()).equipment_icon(1844, 402) == "永动机"
    dahlia = slot("back", 0, replace(CORE, name="大丽花"))
    sparkle = slot("front", 1, replace(CORE, name="花火"))
    fugue = slot("back", 1, replace(CORE, name="忘归人"))
    b = board(dahlia, sparkle, fugue, lineup=LINEUP)
    scores = [policy.equipment_score(b, task.EquipmentOption(s, policy.Equipment("永动机"), ()))
              for s in (dahlia, sparkle, fugue)]
    assert scores[0] > scores[1] > scores[2] == 0
    assert policy.RECIPES[frozenset(("折叠小刀", "生命之花"))] == "杀红眼"


@pytest.mark.parametrize("frame_type", (ui.Frame, firefly_frame))
def test_firefly_two_stars_survive_the_moving_purple_beam(frame_type):
    with Image.open(Path(__file__).with_name("fixtures") / "firefly_stars_beam.png") as strip:
        for y in range(0, strip.height, 33):
            image = CANVAS.copy()
            image.paste(strip.crop((0, y, 78, y+33)), (706, 423))
            fly = policy.Slot("front", 0, (745, 405), True)
            frame = frame_type(image, ())
            assert frame.card_stars(fly, separate_glow=True) == 2


def test_worn_sword_on_resumed_firefly_allows_budgeting_for_the_second_boot():
    with Image.open(Path(__file__).with_name("fixtures") / "firefly_worn_kinetic_sword.png") as panel:
        image = CANVAS.copy()
        image.paste(panel, (1600, 770))
    assert firefly_frame(image, ()).equipped_names() == ("反重力皮靴", "光速螺旋桨", "动能激发剑")


def test_live_kinetic_sword_is_recognized_in_advanced_inventory():
    tile = Path(__file__).with_name("fixtures") / "firefly_kinetic_sword.png"
    image = CANVAS.copy()
    with Image.open(tile) as crop:
        image.paste(crop, (1844 - 35, 248 - 35))
    frame = firefly_frame(image, ())
    assert frame.equipment_icon(1844, 248) == "动能激发剑"
    assert frame.equipment_icon(1844, 325) is None


def test_supply_beheading_operation_fits_snow_before_the_next_elite():
    image = CANVAS.copy()
    with Image.open(Path(__file__).with_name("fixtures") / "firefly_bag_beheading_operation.png") as icon:
        image.paste(icon, (1844 - 35, 325 - 35))
    frame = firefly_frame(image, ())
    assert frame.equipment_icon(1844, 325) == "斩首行动"
    snow = slot("front", 1, replace(CORE, name="雪衣", stars=1, equipment=1))
    team = board(snow, stage="3-4", used=1, capacity=1, lineup=LINEUP, firefly_full_set=True)
    assert policy.xueyi_handoff_items(team, snow, ("杀红眼",), ("斩首行动", "火力风暴潮")) == ("火力风暴潮", "斩首行动")
    assert policy.RECIPES[frozenset(("以太钻头", "和平手枪"))] == "斩首行动"


def test_magenta_bag_item_is_a_finished_rifle_only_with_its_icon():
    image = CANVAS.copy()
    with Image.open(Path(__file__).with_name("fixtures") / "firefly_bag_rifle.png") as tile:
        image.paste(tile, (1809, 213))
    frame = firefly_frame(image, ())
    assert frame.advanced_item_tile((1844, 248))
    assert ((1844, 248), "反卫星狙击枪") in frame.visible_inventory_equipment()
    ImageDraw.Draw(image).rectangle((1820, 224, 1868, 272), fill=(74, 40, 64))
    other = firefly_frame(image, ())
    assert not other.advanced_item_tile((1844, 248))
    assert other.equipment_icon(1844, 248) is None


def test_live_second_row_pistol_is_a_named_basic_material():
    from pathlib import Path

    tile = Path(__file__).with_name("fixtures") / "currency_wars_firefly_pistol.png"
    image = CANVAS.copy()
    with Image.open(tile) as crop:
        image.paste(crop, (1844 - 35, 325 - 35))
    frame = firefly_frame(image, ())
    assert frame.equipment_icon(1844, 325) == "和平手枪"
    assert frame.equipment_icon(1844, 402) is None


# 79d5a7d8 流萤迁移对照。§8.2 标为 E14–15 的银轨在 §3.2 表二为 E38–39，
# 遭遇为 E37，投资为 E40，E32–35 中的星徽四态归 E35。
def test_firefly_baseline_prepare_limit(world, monkeypatch):
    """即使每轮都有进展，累计 128 步后也应走安全推进核验。"""
    war = world.war
    war.pointer_parked_stage = "1-7"
    ready = page(Page.BOARD, stage="1-7", active_reward_node=False, inventory_craft_buttons=(),
                 board_advance=Label("出战", (1800, 750)))
    team = board(stage="1-7", lineup=LINEUP)
    state = drive(monkeypatch, world, ready)
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    read = Mock(return_value=(ready, team))
    def progress(f, board, action):
        war.preparation_progress += 1
        return f
    assets = Mock(side_effect=progress)
    monkeypatch.setattr(war.autonomous_strategy, "decide_prep", lambda state: cw.RunEquipAction())
    monkeypatch.setattr(war, "_read_board", read)
    monkeypatch.setattr(war, "_execute_autonomous_prep", assets)
    advance = Mock(return_value=ready)
    monkeypatch.setattr(war, "_advance_autonomous_board", advance)
    assert war._run_autonomous_prepare(ready) is ready
    assert read.call_count == assets.call_count == 128
    advance.assert_called_once_with(ready)
    assert war.frame is ready and not state.clicks and not state.keys


def test_firefly_baseline_rail_entry_once_per_node(world, monkeypatch):
    """E38 从目录返回后入口仍亮，同节点继续读盘，换节点才可再进。"""
    war = world.war
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    monkeypatch.setattr(war, "_collect_preparation_rewards", lambda f: (f, True))
    read = Mock(side_effect=lambda f: (f, board(stage=f.stage)))
    monkeypatch.setattr(war, "_read_board", read)

    for stage in ("1-7", "1-8"):
        war.pointer_parked_stage = stage
        ready = page(Page.BOARD, ("打开商店", 550, 282), ("×20", 558, 312),
                     stage=stage, active_reward_node=False, inventory_craft_buttons=())
        shop = page(Page.RAIL_SHOP, stage=stage, rail_catalog_ready=lambda: True)
        state = drive(monkeypatch, world, ready,
                      lambda s, p: setattr(s, "frame", shop if s.frame is ready else ready))
        team = board(stage=stage)
        action = war.autonomous_strategy.decide_prep(cw.PrepSnapshot(team, rail_entry=ready.rail_entry().point))
        assert war._execute_autonomous_prep(ready, team, action) is shop
        assert (stage, "开拓商店查看") in war.deferred_operations
        assert war._rail_shop(shop) is ready
        _, team = war._read_board(ready)
        again = war.autonomous_strategy.decide_prep(cw.PrepSnapshot(team, rail_entry=ready.rail_entry().point))
        assert not isinstance(again, cw.OpenRailShopAction)
        assert state.clicks == [(Page.BOARD, (550, 282)), (Page.RAIL_SHOP, (12, 12))]
    assert read.call_count == 2


@pytest.mark.parametrize("power", [40, 41, 39, 60])
def test_firefly_baseline_rail_delayed_debit(world, monkeypatch, power):
    """E39 售罄或余额变化均不足以继续兑，须核实开拓力恰好减 20。"""
    war = world.war
    details = tuple(("详情", x, 442) for x in ui.RAIL_COLUMNS)

    def catalog(balance, left, right):
        return page(Page.RAIL_SHOP, *details, ("累计消耗解锁", 1552, 333), (str(balance), 637, 109),
                    (left, 498, 382), ("20", 634, 382), (right, 760, 382), ("20", 890, 382), stage="1-7")

    war.last_board = board(stage="1-7")
    before = catalog(60, "轮滑鞋", "员工投影仪")
    late = catalog(power, "已售罄", "员工投影仪")
    sold = catalog(20, "已售罄", "已售罄")
    ready = page(Page.BOARD, stage="1-7")
    click_frames = []

    def observe(s):
        if len(s.clicks) == 1 and world.now[0] >= 6:
            s.frame = late

    def clicked(s, point):
        click_frames.append(s.frame)
        if point == (760, 382):
            s.frame = sold
        elif point == (12, 12):
            s.frame = ready

    state = drive(monkeypatch, world, before, clicked, observe)
    assert war._rail_shop(before) is ready
    assert click_frames[0] is before and click_frames[1] is late
    expected = [(498, 382)] + ([(760, 382)] if power == 40 else []) + [(12, 12)]
    assert state.clicks == [(Page.RAIL_SHOP, p) for p in expected]
    # 同一节点再弹出旧目录，不得按旧余额重兑第一件。
    state.frame = before
    assert war._rail_shop(before) is ready
    assert state.clicks[len(expected):] == [(Page.RAIL_SHOP, (12, 12))]


def _level_eight_board():
    names = ("流萤", "大丽花", "乱破", "忘归人", "寒鸦", "白露", "波提欧", "花火")
    field = tuple(slot("front" if i < 4 else "back", i % 4, replace(CORE, name=name))
                  for i, name in enumerate(names))
    return board(*field, stage="3-4", hp=1, used=8, capacity=8, level=8, exp=(70, 72), gold=57,
                 lineup=LINEUP)


def _experience_frame(team, price=4, **changes):
    current = replace(team, **changes)
    return page(Page.BOARD, ("购买经验", 296, 866), stage=current.stage, gold=current.gold, level=current.level,
                capacity=(current.used, current.capacity), experience=current.exp,
                experience_cost=price, experience_gain=False, shop_open=False)


@pytest.mark.parametrize("change", [dict(gold=56), dict(level=9, capacity=9, exp=(2, 96)), dict(price=3)],
                         ids=["balance", "level", "price"])
def test_firefly_baseline_exp_recheck_before_key(world, monkeypatch, change):
    """E16 上一帧预算可用，派发前账面已变，不能按旧计划发 F。"""
    war = world.war
    team = _level_eight_board()
    assert exp_action(war, team, 4)
    before = _experience_frame(team)
    state = drive(monkeypatch, world, _experience_frame(team, **change))
    with pytest.raises(task.CurrencyWarsActionUnready, match="购买经验后未确认"):
        war._buy_exp(before, team, 4, action=exp_action(war, team, 4))
    assert not state.keys and not state.clicks
    assert not war._experience_prices and not war.experience_top_ups[team.stage]


@pytest.mark.parametrize("ending_exp,price,accepted", [((2, 96), 4, True), ((1, 96), 4, False),
                                                      ((2, 72), 4, False), ((2, 96), 3, False)])
def test_firefly_baseline_exp_late_rollover(world, monkeypatch, ending_exp, price, accepted):
    """E16–17 八升九多扣一金，迟到的结转须与四点经验和原报价都吻合。"""
    war = world.war
    world.war.enemy_affixes = replace(world.war.enemy_affixes, active=("成长的烦恼",))
    team = _level_eight_board()
    before = _experience_frame(team)
    after = _experience_frame(team, price, gold=52, level=9, capacity=9, exp=ending_exp)

    def observe(s):
        if s.keys and world.now[0] >= 11:  # 首轮 10 秒已过，仍在迟到回执窗口。
            s.frame = after

    state = drive(monkeypatch, world, before, after_capture=observe)
    if accepted:
        assert war._buy_exp(before, team, 4, action=exp_action(war, team, 4)) is after
        assert war._experience_prices[team.stage, 4, True] == 5
        assert not exp_action(war, replace(team, level=9, capacity=9, gold=52, exp=ending_exp), 4)
        # 原节点原报价按实扣预留，换节点不能沿用五金单价。
        short = replace(team, exp=(64, 72), gold=8)
        assert exp_action(war, short, 4) is None
        with pytest.raises(task.CurrencyWarsActionUnready, match="预算"):
            war._buy_exp(_experience_frame(short), short, 4, action=cw.BuyExpAction(quoted_price=4, budget=8))
        war.enemy_affixes = replace(war.enemy_affixes, active=())
        assert exp_action(war, replace(short, stage="3-5"), 4)
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="经验"):
            war._buy_exp(before, team, 4, action=exp_action(war, team, 4))
        assert not war._experience_prices and not war.preparation_progress
    assert state.frame is after and state.keys == [(Page.BOARD, "f")]
    assert not state.clicks and not war.experience_top_ups[team.stage]


@pytest.mark.parametrize("change", [dict(gold=52, exp=(36, 72)), dict(price=3), dict(level=9), {}],
                         ids=["late-debit", "price", "level", "unchanged"])
def test_firefly_baseline_exp_last_check_before_top_up(world, monkeypatch, change):
    """E17 在补点前最后的等待期内才发生变化，也要撤销补点。"""
    war = world.war
    world.war.enemy_affixes = replace(world.war.enemy_affixes, active=("成长的烦恼",))
    team = replace(_level_eight_board(), exp=(32, 72))
    assert exp_action(war, team, 4)
    before = _experience_frame(team)
    late = _experience_frame(team, **change)
    paid = _experience_frame(team, gold=53, exp=(36, 72))
    clicked_at = []

    def observe(s):
        if s.clicks:
            s.frame = paid
        elif s.keys and world.now[0] >= 14.7:  # 10 秒操作期和 4 秒回执期之后。
            s.frame = late

    state = drive(monkeypatch, world, before, lambda s, p: clicked_at.append(world.now[0]), observe)
    if change.get("gold") == 52:
        assert war._buy_exp(before, team, 4, action=replace(exp_action(war, team, 4), times=1)) is late
        assert not state.clicks and not war.experience_top_ups[team.stage]
        assert war._experience_prices[team.stage, 4, True] == 5
    elif change:
        with pytest.raises(task.CurrencyWarsUnavailable, match="经验"):
            war._buy_exp(before, team, 4, action=replace(exp_action(war, team, 4), times=1))
        assert state.frame is late and not state.clicks and not war.experience_top_ups[team.stage]
        assert not war.preparation_progress and not war._experience_prices
    else:
        assert war._buy_exp(before, team, 4, action=replace(exp_action(war, team, 4), times=1)) is paid
        assert state.clicks == [(Page.BOARD, (296, 866))]
        assert clicked_at[0] >= 15.5  # 10 秒操作、4 秒回执、1.5 秒防迟到。
        assert war.experience_top_ups[team.stage]
    assert state.keys == [(Page.BOARD, "f")]


@pytest.mark.parametrize("receipt", ["APPLIED", "REFUSED", "UNCHANGED"])
def test_firefly_baseline_emblem_stale_refusal(world, monkeypatch, receipt):
    """E35 寒鸦被拒后，白露只能凭自己的新回执登记结果。换节点实际重试。"""
    war = world.war
    first = slot("back", 0, replace(CER, name="寒鸦", equipment=0))
    second = slot("back", 1, replace(BAILU, equipment=0))
    team = board(first, second, lineup=LINEUP)
    item = "击破星徽"
    origin = (1844, 479)
    before = emblem_board(team, item)
    refusal = emblem_board(team, item, refusal=True)
    cleared = emblem_board(team, item)
    applied = emblem_board(team, item, equipped=second, consumed=True, breaks=2)
    later = replace(team, stage="1-4")
    accepted = emblem_board(later, item, equipped=second, consumed=True, breaks=2)
    targets = []
    second_reads = []
    unchanged = emblem_board(team, item)
    responses = iter((refusal, cleared, {"APPLIED": applied, "REFUSED": refusal, "UNCHANGED": unchanged}[receipt]))

    def drag(src, dst, **kwargs):
        targets.append((round(dst[0] * 1920), round(dst[1] * 1080)))

    def observe(s):
        if s.frame.stage == later.stage:
            if len(targets) == 4:
                s.frame = accepted
        elif len(targets) == 1:
            s.frame = refusal
        elif len(targets) in (2, 3):
            # 第二人刚接到拖动时，第一人的拒绝提示仍在。
            s.frame = next(responses, unchanged if s.frame is cleared else cleared)
            second_reads.append(s.frame)

    state = drive(monkeypatch, world, before, after_capture=observe)
    world.auto.drag_mouse.side_effect = drag
    assert before.inventory_cells[0].point == origin
    assert war._run_autonomous_inventory_equip(before, team) is refusal
    result = war._run_autonomous_inventory_equip(refusal, team)
    before_later = 3 if receipt == "UNCHANGED" else 2
    assert targets == [first.point] + [second.point] * (before_later - 1)
    assert second_reads[:2] == [refusal, cleared]
    plan = war.autonomous_strategy.emblems
    conflicts = {("寒鸦", item)}
    if receipt == "REFUSED":
        conflicts.add(("白露", item))
        assert result is refusal
    elif receipt == "APPLIED":
        assert result is applied
    else:
        assert result in (cleared, unchanged) and set(second_reads[-2:]) == {cleared, unchanged}
        assert world.now[0] >= 8
    assert plan.conflicts == conflicts
    assert plan.failed == ({(team.stage, "白露", item)} if receipt == "UNCHANGED" else set())

    if receipt != "APPLIED":
        assert war._run_autonomous_inventory_equip(result, team) is result
        assert len(targets) == before_later
        war.autonomous_equip_failed.clear()  # 模拟切换节点时清理公共层的本节点记录
        state.frame = emblem_board(later, item)
        observed = war._run_autonomous_inventory_equip(state.frame, later)
        if receipt == "UNCHANGED":
            assert observed is accepted and targets[before_later:] == [second.point]
        else:
            assert len(targets) == before_later and observed.stage == later.stage


@pytest.mark.parametrize("interrupted", [False, True])
def test_firefly_baseline_emblem_unknown_receipt(world, monkeypatch, interrupted):
    """E35 早期两帧未变，倒数第二帧物品消失，尾帧恢复或读取异常都不能改投。"""
    war = world.war
    first = slot("back", 0, replace(CER, name="寒鸦", equipment=0))
    second = slot("back", 1, replace(BAILU, equipment=0))
    team = board(first, second, lineup=LINEUP)
    item = "击破星徽"
    before = emblem_board(team, item)
    missing = emblem_board(team, item, consumed=True)
    last = emblem_board(team, item)
    frames = iter((before, before, missing, last))

    def observe(s):
        if world.auto.drag_mouse.called:
            s.frame = next(frames)
            if s.frame is last:
                if interrupted:
                    raise task.CurrencyWarsUnavailable("读取战场中断")
                world.now[0] += 30

    drive(monkeypatch, world, before, after_capture=observe)
    with pytest.raises(task.CurrencyWarsUnavailable, match="结果未知") as exc:
        war._run_autonomous_inventory_equip(before, team)
    if interrupted:
        assert isinstance(exc.value.__cause__, task.CurrencyWarsUnavailable)
        assert "读取战场中断" in str(exc.value.__cause__)
    else:
        assert isinstance(exc.value.__cause__, task.CurrencyWarsReceiptTimeout)
    assert war.frame is (missing if interrupted else last)
    assert world.auto.drag_mouse.call_count == 1
    assert not war.autonomous_strategy.emblems.failed and not war.autonomous_strategy.emblems.conflicts


@pytest.mark.parametrize("remaining", [2, 3, 1, None])
def test_firefly_baseline_encounter_refresh_then_tie(world, monkeypatch, remaining):
    """只有余次恰减一才重评新标题。"""
    war = world.war
    before = page(Page.CHOICE, ("遭遇其二", 667, 390), ("遭遇其三", 1252, 390), choice="遭遇节点",
                  stage="1-7", encounter_refresh_count=3)
    tied = page(Page.CHOICE, ("遭遇其一", 667, 390), ("遭遇其一", 1252, 390), choice="遭遇节点",
                stage="1-7", encounter_refresh_count=remaining)
    ready = page(Page.BOARD, stage="1-7")

    def clicked(s, point):
        if point == (671, 900):
            s.frame = tied
        elif point == (1083, 900):
            s.frame = ready

    state = drive(monkeypatch, world, before, clicked)
    if remaining != 2:
        with pytest.raises(task.CurrencyWarsReceiptTimeout, match="遭遇刷新未核实扣减一次"):
            war._submit_autonomous_dialog(before)
        assert state.clicks == [(Page.CHOICE, (671, 900))]
        assert ("1-7", 3) in war._encounter_refreshes
    else:
        assert war._submit_autonomous_dialog(before) is tied
        assert state.clicks == [(Page.CHOICE, (671, 900))]
        assert ("1-7", 3) in war._encounter_refreshes
        assert war._submit_autonomous_dialog(tied) is ready
        assert state.clicks[1:] == [(Page.CHOICE, (667, 390)), (Page.CHOICE, (1083, 900))]


def test_firefly_baseline_investment_replaces_lower_scored_preselection(world, monkeypatch):
    """已高亮的低分投资须先重选，离页后只登记实际获得项。"""
    war = world.war
    war.last_board = board(stage="2-1", hp=13, lineup=LINEUP)
    confirm = Label("确认", (960, 984))

    def catalog(selected):
        return page(Page.CHOICE, ("好运令牌·彩", 460, 490), ("获得1个好运令牌。", 460, 574),
                    ("片场解散", 960, 490), ("你的主角们主角光环全部失效。", 960, 574),
                    ("藏一手", 1460, 490), ("我方小队生命值将降低至0时，免疫这次伤害并将生命值变为40点。", 1460, 574),
                    ("同时出售一名角色。", 1460, 620), choice="请选择投资策略", stage="2-2",
                    investment_confirm=lambda **kw: confirm, investment_selected_column=lambda: selected)

    before, selected = catalog(0), catalog(2)
    ready = page(Page.BOARD, stage="2-2")
    records = []

    def clicked(s, point):
        records.append(war.autonomous_strategy.investments.copy())
        s.frame = ready if point == confirm.point else selected

    state = drive(monkeypatch, world, before, clicked)
    assert war._submit_autonomous_dialog(before) is ready
    assert state.clicks == [(Page.CHOICE, (1460, 490)), (Page.CHOICE, confirm.point)]
    assert records == [set(), set()] and war.autonomous_strategy.investments == {"藏一手"}


@pytest.mark.parametrize("name,detail_name", [("雪衣", "白露"), ("流萤", None)])
def test_firefly_baseline_halo_unverified_target(world, monkeypatch, name, detail_name):
    """E42–43 中央肖像虽与上帧相同，低于阈值且详情未核准时不能选词条。"""
    war = world.war
    war.autonomous_strategy.firefly_halo = "从师"
    holder = slot("front", 0, replace(CORE, name=name, has_halo=name == "流萤"))
    halo = page(Page.HALO, ("角色详情", 150, 950), ("速度专家", 420, 430), ("确认", 969, 954),
                stage="2-7", halo_target_present=lambda: True,
                halo_portrait_scores=lambda *_: (ui.HALO_PORTRAIT_MIN_SCORE - 0.01,))
    entries = ((detail_name, 960, 200),) if detail_name else ()
    detail = page(Page.HALO_DETAIL, *entries, stage="2-7", read_local=lambda _: None)
    monkeypatch.setattr(war, "_choose_catalog_halo", Mock(side_effect=AssertionError("未核准角色就点击词条")))
    war.halo_candidate = task.HaloSelection("2-7", ((holder, halo.slot_mark(holder.point)),),
                                             board=board(holder, stage="2-7"))
    state = drive(monkeypatch, world, halo, lambda s, p: setattr(s, "frame", detail if s.frame is halo else halo))
    with pytest.raises(task.CurrencyWarsPageBlocked, match="已暂停授予光环"):
        war._run_autonomous_halo(halo)
    assert state.clicks == [(Page.HALO, (150, 950)), (Page.HALO_DETAIL, (1863, 65))]
    assert war.frame is halo and not war.halo_excluded
    assert war.autonomous_strategy.last_halo_holder is None


@pytest.mark.parametrize("cost", (0, 1))
def test_firefly_baseline_halo_refresh_then_grant_to_ally(world, monkeypatch, cost):
    """二位面保留流萤的旧环，刷新后直接给寒鸦授予适合的光环。"""
    war = world.war
    war.autonomous_strategy.firefly_halo = "速度专家"
    fly = slot("front", 0, replace(CORE, name="流萤", has_halo=True))
    ally = slot("back", 0, replace(CER, name="寒鸦"))
    team = board(fly, ally, stage="2-7", level=8, gold=38, exp=(26, 72), capacity=8, lineup=LINEUP)
    war.last_board = team
    preview = page(Page.BOARD, ("返回主角选择", 1750, 65), stage=team.stage,
                   assigned_halo=lambda p: p == fly.point)
    ready = page(Page.BOARD, stage=team.stage, halo_preview=lambda: False)

    def options(right, gold, count):
        quote = f"{cost or '免费'}刷新还剩{count}次"
        return page(Page.HALO, ("从师", 420, 430), (right, 1500, 430), ("刷新", 1460, 770),
                    ("刷新", 468, 770), (quote, 958, 134), ("返回备战界面", 1750, 65),
                    ("确认", 969, 954), stage=team.stage, halo_gold=gold, halo_portrait_scores=lambda *_: (1.0,),
                    halo_effect_selected=lambda i: i == 1)

    before = options("闭关", 38, 6)
    refreshed = options("强化激素", 38 - cost, 5)

    def clicked(s, point):
        if s.frame is preview:
            s.frame = before
        elif point == (969, 954):
            s.frame = ready
        else:
            s.frame = refreshed

    state = drive(monkeypatch, world, preview, clicked)
    assert war._enter_autonomous_halo(preview, team) is before
    assert war._run_autonomous_halo(before) is refreshed
    assert war.autonomous_halo_refreshes[team.stage] == 1
    assert war.halo_candidate.target is None
    assert war._run_autonomous_halo(refreshed) is ready
    assert war.autonomous_strategy.last_halo_holder == "寒鸦"
    assert war.autonomous_strategy.firefly_halo == "速度专家"
    assert team.stage not in war.autonomous_halo_refreshes
    assert state.clicks == [(Page.BOARD, (1750, 65)), (Page.HALO, (1460, 770)), (Page.HALO, (969, 954))]


@pytest.mark.parametrize("learner,expected", [("寒鸦", "瓦尔特"), ("灵砂", "星期日"), ("雪衣", "星期日")])
def test_firefly_baseline_mentor_uses_last_holder(world, monkeypatch, learner, expected):
    """E45 排除学习者已有的羁绊。雪衣学星期日、瓦尔特均得两项，同分取前者。"""
    war = world.war
    names = ("白露", "那刻夏", "瓦尔特", "星期日", "灵砂", "寒鸦", "雪衣")
    field = tuple(slot("front" if i < 4 else "back", i % 4, replace(CORE, name=name))
                  for i, name in enumerate(names))
    war.last_board = board(*field, stage="2-7", used=7, capacity=7, lineup=LINEUP)
    holder = field[names.index(learner)]
    halo = page(Page.HALO, ("从师", 420, 430), ("确认", 969, 954), stage="2-7", halo_gold=35,
                halo_effect_selected=lambda i: i == 0)
    war.halo_candidate = task.HaloSelection("2-7", ((holder, None),), halo.crop(ui.HALO_TARGET_FACE),
                                             board=war.last_board, target=holder, strict_identity=True)
    monkeypatch.setattr(war, "_select_halo_target", lambda f: f)
    cards = labels(("白露", 350, 350), ("星期日", 650, 350), ("瓦尔特", 950, 350))
    confirm = Label("确认选择", (1500, 530))
    mentor = page(Page.HALO_MENTOR, stage="2-7", mentor_candidates=cards, mentor_confirm=lambda: None)
    selected = page(Page.HALO_MENTOR, stage="2-7", mentor_candidates=cards, mentor_confirm=lambda: confirm)
    ready = page(Page.BOARD, stage="2-7", halo_preview=lambda: False)
    initial = drive(monkeypatch, world, halo, lambda s, p: setattr(s, "frame", mentor))
    assert war._run_autonomous_halo(halo) is mentor
    assert initial.clicks == [(Page.HALO, (969, 954))]
    state = drive(monkeypatch, world, mentor,
                  lambda s, p: setattr(s, "frame", ready if p == confirm.point else selected))
    assert war._last_learner == war.autonomous_strategy.last_halo_holder == learner and war.halo_candidate is None
    assert war._play_step(mentor) is ready
    target = next(c.point for c in cards if c.text == expected)
    assert state.clicks == [(Page.HALO_MENTOR, target), (Page.HALO_MENTOR, confirm.point)]


@pytest.mark.parametrize("disappeared", [True, False])
def test_firefly_baseline_tea_no_substitution(world, monkeypatch, disappeared):
    """E46 首项消失只能等待转场，仍在则至多按新坐标再点一次。"""
    war = world.war
    other = ("摇一摇", 1534, 837)
    menu = page(Page.TEA, ("聊一聊", 360, 837), other)
    changed = page(Page.TEA, other) if disappeared else page(Page.TEA, ("聊一聊", 411, 837), other)
    state = drive(monkeypatch, world, menu, lambda s, p: setattr(s, "frame", changed))
    with pytest.raises(task.CurrencyWarsUnavailable, match="幕后茶歇「聊一聊」未确认转场"):
        war._play_step(menu)
    expected = [(360, 837)] if disappeared else [(360, 837), (411, 837)]
    assert state.clicks == [(Page.TEA, point) for point in expected]
    assert war.frame is changed and not state.keys


def test_firefly_baseline_repeated_confirm_settles_once_on_board(world, monkeypatch):
    """E47–49 同场重复确认只记一笔。弹窗先到的提前通知属于阶段 3–4 新时序。"""
    war = world.war
    war.in_match = True
    team = board(slot("front", 0, replace(CORE, name="流萤")), slot("back", 0, BAILU),
                 stage="1-7", hp=75, lineup=LINEUP)
    fight = Label("出战", (1800, 750))
    ready = page(Page.BOARD, stage=team.stage, board_advance=fight, active_reward_node=False, squad_health=75)
    ready.capacity = (team.used, team.capacity)
    ready.slots = lambda: team.slots
    ready.field_slots = lambda: team.field
    confirm = page(Page.CONFIRM_FIGHT, ("确认", 1000, 760), stage=None)
    combat = page(Page.BATTLE, stage=team.stage)
    same = page(Page.BOARD, stage=team.stage, squad_health=68)
    after = page(Page.BOARD, stage="1-8", squad_health=60)
    end = home()
    clicks = []
    history = []

    def clicked(point, **kwargs):
        clicks.append((war.frame.page, point, war._battle_entry_stage, war._pending_health))

    def prepare(f):
        if f is ready:
            war.last_board = team
            return war._advance_autonomous_board(f)
        observed = war.autonomous_strategy._view(war.last_board)
        history.append((f.stage, war._pending_health, tuple(war.autonomous_strategy.combat_losses), observed.hp,
                        observed.recent_loss, observed.consecutive_losses))
        if f is same:
            return after
        return after if len(history) == 2 else end

    # 确认框第一次点击后仍在，第二次才进战斗。保留真实 _observe 对战斗来源的处理。
    world.auto.click_element_with_pos.side_effect = clicked
    monkeypatch.setattr(war, "_capture", lambda: (ready, confirm, confirm, combat)[len(clicks)])
    monkeypatch.setattr(war, "_read_board", lambda f: (f, team))
    monkeypatch.setattr(war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(war, "_watch_battle", lambda f: same)
    assert war._play(ready) is end
    assert clicks == [(Page.BOARD, fight.point, "1-7", cw.BattleHealth(1, "1-7", hp_before=75)),
                      (Page.CONFIRM_FIGHT, (1000, 760), "1-7", cw.BattleHealth(1, "1-7", hp_before=75)),
                      (Page.CONFIRM_FIGHT, (1000, 760), "1-7", cw.BattleHealth(1, "1-7", hp_before=75))]
    assert history == [("1-7", cw.BattleHealth(1, "1-7", hp_before=75), (), 75, 0, 0),
                       ("1-8", None, (15,), 60, 15, 1),
                       ("1-8", None, (15,), 60, 15, 1)]


def test_firefly_baseline_cancel_fight_registration(world, monkeypatch):
    """E47–49 1-7 生存只在候补，退回同节点时检查出战和战损预登记。"""
    war = world.war
    war.in_match = True
    war.last_board = board(slot("front", 0, replace(CORE, name="流萤")), slot("bench", 0, BAILU),
                           stage="1-7", used=1, hp=75, lineup=LINEUP)
    war.autonomous_strategy.combat_losses.append(9)
    ready = page(Page.BOARD, stage="1-7", squad_health=75, active_reward_node=False,
                 board_advance=Label("出战", (1800, 750)))
    confirm = page(Page.CONFIRM_FIGHT, ("确认", 1000, 760), stage="1-7")
    war.frame = ready
    war._mark_battle_entry()
    assert (war._battle_entry_stage, war._pending_health) == ("1-7", cw.BattleHealth(1, "1-7", hp_before=75))

    war._observe_battle_progress(confirm)
    assert war._pending_health is not None
    war._observe_battle_progress(ready)
    assert war.autonomous_strategy.combat_losses == [9]
    assert war._battle_entry_stage is war._pending_health is None
    assert not war.autonomous_strategy.settled_battles


@pytest.fixture
def phase4(world):
    runner = world.war
    runner.mode_confirmed = True
    return runner, runner.autonomous_strategy


def _p4_board(*slots, **options):
    used = sum(s.occupied and s.zone != "bench" for s in slots)
    defaults = dict(stage="2-3", used=used, capacity=used, level=6, final_node="3-7", lineup=LINEUP)
    return board(*slots, **(defaults | options))


def _p4_prep(b, **options):
    return cw.PrepSnapshot(b, **(dict(advance_text="出战", deferred_ops=frozenset({"商店", "经验"})) | options))


def _p4_bag(b, names=(), gear=(), charges=0, **options):
    cells = tuple(cw.InventoryCell((1750, 220 + 70*i), True, n, comparable=True) for i, n in enumerate(names))
    return cw.InventoryEquipSnapshot(b, tuple(n for n in names if n), tuple(gear), inventory_cells=cells,
                                     disassembly_tool_ready=bool(charges), wrench_charges=charges,
                                     wrench_point=(1844, 163) if charges else None, **options)


def _p4_slot(zone, i, name, **options):
    return slot(zone, i, replace(CORE, name=name, **(dict(back=True, equipment=0) | options)))


def test_phase4_contract_and_entry(phase4):
    import ast
    import inspect

    runner, strategy = phase4
    assert policy.RUNNER is policy.FireflyRunner
    assert policy.AUTONOMOUS_STRATEGY is policy.FireflyAutonomousStrategy
    assert not vars(policy).keys() & {"Frame", "LINEUP", "BOARD_TYPE", "EQUIPMENT_FOCUS", "cv2", "np", "numpy"}
    assert not any(key.endswith("Executor") for key in vars(policy))
    tree = ast.parse(inspect.getsource(policy.FireflyRunner)).body[0]
    assert all(isinstance(n, (ast.Assign, ast.AnnAssign)) for n in tree.body)
    assert isinstance(runner, policy.AutonomousRunner)
    for name, member in vars(cw.AutonomousStrategy).items():
        if not name.startswith("_"):
            assert hasattr(strategy, name)
    for cls in (type(strategy), policy._FireflyGear, policy.firefly_halo_score, policy.decide_halo, policy._move_plan):
        tree = ast.parse(inspect.getsource(cls))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not names & {"Frame", "cv2", "np", "ui", "screen", "time", "log"}
        assert not any(isinstance(n, (ast.ImportFrom, ast.Import)) for n in ast.walk(tree))
        assert not any(isinstance(n, ast.Attribute) and n.attr in ("_capture_frame", "sleep", "_observe", "_tap")
                       for n in ast.walk(tree))
    assert not any(isinstance(v, ui.Frame) for v in vars(strategy).values())
    assert strategy.strategy_id == registry.HIGH_FIREFLY and strategy.cores == ("流萤",)
    assert strategy.allow_dual_output and policy.FIREFLY_INVESTMENT_SCORES["藏一手"] == 5
    assert runner.same_star_equipped_names == set(LINEUP.preferences) - {"流萤", "雪衣"}
    assert runner.frame_options == cw.FrameOptions(strict_card_cost=True)
    assert runner.independent_three_star == "流萤" and runner.three_star_spare_only == {"流萤"}
    assert runner.regular_sale_exclusions == cw.NON_CHARACTERS
    assert runner.supply_equipment_icons == ("折叠小刀", "幸运星", "光能电池", "轮滑鞋", "生命之花", "红钻", "蓝钻")
    assert runner.tracked_employees == ("大黑塔", "流萤")
    assert runner.craft_confirmation_attempts == 1 and runner.allow_partial_shop
    assert all(getattr(runner, k) for k in (
        "review_names", "catalog_halos", "track_enemy_affixes", "verify_opening_cards",
        "include_large_reward_orbs", "expanded_inventory", "track_reward_nodes", "enable_rail_shop",
        "verify_gear_icons", "read_inventory_cells", "track_supply", "decide_mentor", "track_battle_health"))
    assert not hasattr(runner, "investment_evidence") and not runner.halo_target_first


def test_phase4_reward_natural_shop_persists_after_pickup(phase4):
    runner, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), slot("bench", 0), stage="1-1", level=1)
    strategy.mark_reward_node(b.stage)
    state = cw.PrepSnapshot(b, is_reward_node=True, has_uncollected_rewards=True, advance_text="出战")
    assert isinstance(strategy.decide_prep(state), cw.CollectRewardsAction)
    state = replace(state, is_reward_node=False, has_uncollected_rewards=False)
    assert strategy.decide_prep(state) == cw.OpenShopAction()
    assert strategy.shop_purpose == "natural"
    shop = cw.ShopSnapshot(b, 0, ())
    assert strategy.decide_shop(shop) == cw.CloseShopAction()
    offer = cw.Offer("灵砂", 1, (1280, 194), 3)
    action = strategy.decide_shop(replace(shop, offers=(offer,)))
    assert action.offer == policy.shop_purchase(b, (offer,)) == offer
    assert action == cw.BuyShopOfferAction(offer)
    done = replace(state, cached_shop=cw.ShopCatalog(b.stage, (), 0, 0))
    assert isinstance(strategy.decide_prep(done), cw.AdvanceBoardAction)
    assert runner.track_reward_nodes and not strategy.combat_losses


@pytest.mark.parametrize("stage,name,zone,allowed", [
    ("1-6", "长夜月", "back", True), ("1-7", "长夜月", "back", False),
    ("1-7", "白露", "bench", False), ("1-7", "白露", "back", True)])
def test_phase4_battle_sustain_and_blade(phase4, stage, name, zone, allowed):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), _p4_slot(zone, 0, name), stage=stage)
    plan = strategy.decide_battle(replace(b, lineup=None), frozenset(), can_retry=True)
    assert (not plan.retry_deployment and not plan.return_to_prep_once and not plan.blocked) is allowed
    assert plan.lineup == LINEUP
    if allowed:
        assert plan.blade == cw.BladeAuthorization(True, True)
    else:
        assert plan.retry_deployment or plan.return_to_prep_once
        assert strategy.decide_battle(b, frozenset(), can_retry=False).return_to_prep_once
        after = strategy.decide_battle(b, frozenset(), can_retry=False, returned_to_prep=True)
        assert after.warning and not after.blocked and not after.return_to_prep_once


def test_phase4_cancel_fight_registration_without_xfail(phase4, world, monkeypatch):
    runner, strategy = phase4
    runner.last_board = _p4_board(_p4_slot("front", 0, "流萤"), slot("bench", 0, BAILU), stage="1-7")
    strategy.combat_losses.append(9)
    ready = page(Page.BOARD, stage="1-7", board_advance=Label("出战", (1800, 750)),
                 active_reward_node=False, squad_health=75)
    confirm = page(Page.CONFIRM_FIGHT, ("确认", 1000, 760), stage="1-7")
    runner.frame = ready
    runner._mark_battle_entry()
    assert runner._pending_health == cw.BattleHealth(1, "1-7", hp_before=75)
    runner._observe_battle_progress(confirm)
    runner._observe_battle_progress(page(Page.EMPTY_FRONT))
    assert runner._battle_entry_stage is runner._pending_health is None
    assert strategy.combat_losses == [9] and not strategy.settled_battles


@pytest.mark.parametrize("title", ["补给阶段", "投资策略", "遭遇节点"])
def test_phase4_health_precedes_popup_and_is_settled_once(phase4, monkeypatch, title):
    runner, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), stage="1-7")
    runner.last_board = b
    runner.frame = page(Page.BOARD, stage=b.stage, board_advance=Label("出战", (1800, 750)),
                        active_reward_node=False, squad_health=75)
    runner._mark_battle_entry()
    runner._mark_battle_entry()
    runner._observe_battle_progress(page(Page.BATTLE, stage=b.stage))
    assert not strategy.combat_losses
    seen = []
    def dialog(f):
        seen.append((strategy._view(runner.last_board).hp, tuple(strategy.combat_losses)))
        return f
    monkeypatch.setattr(runner, "_run_autonomous_dialog", dialog)
    popup = page(Page.CHOICE, stage="1-8", choice=title, squad_health=60)
    runner._play_step(popup)
    assert seen == [(60, (15,))]
    runner._observe_battle_progress(page(Page.BOARD, stage="1-8", squad_health=55))
    strategy.record_battle_health(cw.BattleHealth(1, "1-7", "1-8", 75, 60))
    assert strategy.combat_losses == [15]
    strategy.mark_reward_node("1-8")
    strategy.record_battle_health(cw.BattleHealth(2, "1-8", "1-9", 60, 45))
    assert strategy.combat_losses == [15]
    strategy.record_battle_health(cw.BattleHealth(3, "1-9", "2-1", 60, 50))
    assert strategy._view(b).consecutive_losses == 2
    strategy.record_battle_health(cw.BattleHealth(4, "2-1", "2-2", 50, 60))
    assert not strategy.combat_losses


@pytest.mark.parametrize("halo", [False, True])
def test_phase4_deployment_matches_executor(phase4, world, halo):
    runner, strategy = phase4
    if halo:
        front = tuple(_p4_slot("front", i, n) for i, n in enumerate(("流萤", "波提欧", "雪衣")))
        rear = tuple(_p4_slot("back", i, n, has_halo=n == "乱破") for i, n in
                     enumerate(("乱破", "大丽花", "忘归人", "白露")))
        b = _p4_board(*front, *rear, _p4_slot("bench", 0, "翡翠"), slot("bench", 1), stage="3-7")
    else:
        b = _p4_board(_p4_slot("front", 0, "流萤"), _p4_slot("back", 0, "翡翠"),
                      _p4_slot("bench", 0, "翡翠", equipment=1), slot("bench", 1), stage="3-7")
    expected = policy.deployment(b)
    action = strategy.decide_prep(_p4_prep(b))
    assert isinstance(action, cw.MoveUnitAction)
    assert (action.source, action.target) == expected[0]
    assert action.remaining == expected[1:] and action.hold_step
    assert action.allow_same_star_equipped is not halo
    assert runner._authorized_handoff(b, action)
    if halo:
        assert action.halo_withdrawal == cw.HaloWithdrawal(b.stage, b.slots, action.remaining[-1][0])
    assert not runner._authorized_handoff(b, replace(action, remaining=()))
    next_board = apply_deployment(b, (action.source, action.target), replacing_same_name=True)
    next_action = task.next_deployment_move(next_board, action.remaining)
    assert (next_action.source, next_action.target) == action.remaining[0]


@pytest.mark.parametrize("stage,capacity,price", [
    ("3-7", 1, 4), ("3-7", 1, 3), ("3-7", 1, 5), ("3-6", 1, 4), ("3-7", 2, 4)])
def test_phase4_special_sale_exact_authorization(phase4, world, monkeypatch, stage, capacity, price):
    runner, strategy = phase4
    aha = _p4_slot("bench", 0, "星神★阿哈", stars=1)
    b = _p4_board(_p4_slot("front", 0, "流萤"), aha, stage=stage, capacity=capacity)
    action = strategy.decide_prep(_p4_prep(b))
    assert isinstance(action, cw.SellUnitAction) == policy.final_reserve_aha(b, aha)
    assert not isinstance(strategy.decide_overflow(cw.OverflowSnapshot(stage, b)), cw.OverflowSellAction)
    if not isinstance(action, cw.SellUnitAction):
        return
    assert action.special_name_once == "星神★阿哈" and action.exact_price == 4
    before = page(Page.BOARD, stage=stage, gold=b.gold, capacity=(1, 1), shop_open=False,
                  card_stars=lambda *_a, **_kw: 1, slot_occupied=lambda p: p == aha.point,
                  card_equipment=lambda s: 0, assigned_halo=lambda p: False, locked_bench_slots=set())
    detail = page(Page.DETAIL, ("出售", 1780, 915), stage=stage, preparation_banner=False, shop_open=False,
                  employee_name=lambda **kw: "星神★阿哈", sell_price=price, employee_deployment_locked=lambda: False)
    after = page(Page.BOARD, stage=stage, shop_open=False, gold=b.gold + price, slot_occupied=lambda p: False)
    inputs = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", detail if p == aha.point else after))
    if price != 4:
        with pytest.raises(task.CurrencyWarsUnavailable):
            runner._execute_autonomous_prep(before, b, action)
        assert len(inputs.clicks) == 1
        assert not strategy.sold_transition
    else:
        assert runner._execute_autonomous_prep(before, b, action) is after
        assert strategy.sold_transition == {"星神★阿哈"}


@pytest.mark.parametrize("diff,gold,space,allowed", [(7, 3, True, True), (8, 3, True, False),
                                                    (1, 2, True, False), (1, 5, False, False)])
def test_phase4_sustain_shop_budget(phase4, diff, gold, space, allowed):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), slot("bench", 0, occupied=not space), gold=gold)
    assert strategy._shop_visit(_p4_prep(b, refreshes_used=4, deferred_ops=frozenset()), b, "sustain") == cw.OpenShopAction()
    state = cw.ShopSnapshot(b, 2, (), refreshes_used=4+diff)
    assert isinstance(strategy.decide_shop(state), cw.RefreshShopAction) is allowed
    assert strategy.decide_shop(replace(state, refreshes_used=12)) == cw.CloseShopAction()


@pytest.mark.parametrize("gold,stage", [(6, "3-7"), (8, "3-7"), (6, "3-5")])
def test_phase4_final_merge_single_request(phase4, gold, stage):
    _, strategy = phase4
    offer = policy.Offer("寒鸦", 4, (1280, 194), 3, back=True)
    hanya = replace(BAILU, name="寒鸦", cost=4)
    b = dahlia_team(2, stage=stage, level=9, gold=gold, used=7, capacity=7, empty=1)
    b = replace(b, slots=(*b.slots, slot("back", 3, hanya), slot("bench", 1, hanya)))
    assert policy.shop_purchase(b, (offer,)) == offer
    action = strategy.decide_shop(cw.ShopSnapshot(b, 2, (offer,)))
    assert action == cw.BuyShopOfferAction(offer, merges=True)


@pytest.mark.parametrize("retry", [False, True])
def test_phase4_experience_rollover_and_retry(phase4, world, monkeypatch, retry):
    runner, strategy = phase4
    runner.enemy_affixes = replace(runner.enemy_affixes, active=("成长的烦恼",))
    team = _level_eight_board()
    assert policy.should_buy_exp(team, 4)
    action = strategy.decide_prep(_p4_prep(runner._experience_board(team, 4), experience_cost=4, deferred_ops=frozenset({"商店", "部署"})))
    assert action.times == 1 and action.allow_single_extra_gold and action.allow_retry_once
    first = _experience_frame(team)
    result = _experience_frame(team, level=9, exp=(2, 96), capacity=9, gold=52)
    def capture(s):
        if s.keys and (s.clicks or not retry):
            s.frame = result
    inputs = drive(monkeypatch, world, first, after_capture=capture)
    assert runner._buy_exp(first, team, 4, action=action) is result
    assert runner._experience_prices[team.stage, 4, True] == 5
    assert bool(runner.experience_top_ups[team.stage]) is retry
    assert len(inputs.keys) == 1 and len(inputs.clicks) == int(retry)
    if retry:
        assert runner.experience_top_ups[team.stage] == 1


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 5, 6, 7, None])
def test_phase4_break_emblem_active_count(phase4, count):
    _, strategy = phase4
    fly, hanya = _p4_slot("front", 0, "流萤"), _p4_slot("back", 0, "寒鸦")
    state = _p4_bag(_p4_board(fly, hanya), ("击破星徽",), active_bonds=(("击破", count),))
    action = strategy.decide_inventory_equip(state)
    if count in (1, 3, 5, 7):
        assert action.emblem and action.slot == hanya and action.allow_retry_once
    else:
        assert action == cw.SkipEquipAction()


@pytest.mark.parametrize("result", tuple(cw.EmblemResult))
def test_phase4_emblem_scope(phase4, result):
    _, strategy = phase4
    hanya = _p4_slot("back", 0, "寒鸦")
    b = _p4_board(_p4_slot("back", 1, "白露"), hanya)
    state = _p4_bag(b, ("治疗星徽",))
    first = strategy.decide_inventory_equip(state)
    assert first.slot == hanya and first.emblem and first.allow_retry_once
    strategy.record_emblem_receipt(cw.EmblemReceipt(result, hanya, first.item, b.stage))
    if result in (cw.EmblemResult.UNKNOWN, cw.EmblemResult.APPLIED):
        assert not strategy.equipment_restrictions()
        if result == cw.EmblemResult.APPLIED:
            strategy.record_equipment_progress(cw.EquipmentReceipt(b.stage, first, (first.item,)))
            assert not strategy.inventory
        return
    assert strategy.decide_inventory_equip(state) == cw.SkipEquipAction()
    other = replace(state, board=replace(b, stage="2-4"))
    assert (strategy.decide_inventory_equip(other) == first) == (result == cw.EmblemResult.UNCHANGED)
    strategy.reset_match()
    assert strategy.decide_inventory_equip(state) == first


@pytest.mark.parametrize("item,name,count,mode", [
    ("破解芯片", "银狼LV.999", 3, cw.EquipAcceptance.CHIP),
    ("随便骰子", "寒鸦", 0, cw.EquipAcceptance.DICE),
    ("随便骰子", "寒鸦", 1, None)])
def test_phase4_special_equipment(phase4, item, name, count, mode):
    runner, strategy = phase4
    holder = _p4_slot("back", 0, name, equipment=count)
    gear = ((holder.point, ("行星钻地弹",) * count),)
    state = _p4_bag(_p4_board(holder), (item,), gear)
    action = strategy.decide_inventory_equip(state)
    if not mode:
        assert action == cw.SkipEquipAction()
    else:
        assert action.acceptance == mode and action.slot == holder
        assert action.source_cell == state.inventory_cells[0].point


@pytest.mark.parametrize("hp,stage,count,allowed", [(10, "3-4", 1, True), (11, "3-4", 1, False),
                                                    (5, "2-4", 1, False), (5, "3-4", 2, False)])
def test_phase4_last_basic(phase4, hp, stage, count, allowed):
    _, strategy = phase4
    fly, ally = _p4_slot("front", 0, "流萤", equipment=3), _p4_slot("back", 0, "寒鸦", equipment=1)
    b = _p4_board(fly, ally, stage=stage, hp=hp)
    gear = ((fly.point, ("反重力皮靴", "反重力皮靴", "光速螺旋桨")), (ally.point, ("胜利之旗",)))
    state = _p4_bag(b, ("光能电池",) * count, gear, before_battle=True)
    action = strategy.decide_inventory_equip(state)
    if allowed:
        assert action.slot == ally and action.acceptance == cw.EquipAcceptance.LAST_BASIC
        assert action.expected_worn == ("胜利之旗",) and action.source_cell == state.inventory_cells[0].point
    else:
        assert action == cw.SkipEquipAction()


@pytest.mark.parametrize("result,returned", [("反重力皮靴", True), ("垃圾袋", True), ("垃圾袋", False)])
def test_phase4_core_craft_actual_receipt(phase4, result, returned):
    from collections import Counter
    runner, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"))
    state = _p4_bag(b, ("轮滑鞋", "以太钻头", "轮滑鞋"))
    runner._observe_autonomous_inventory(b.stage, state.inventory, state.worn_gear)
    action = strategy.decide_inventory_equip(state)
    assert action.result == "反重力皮靴" and action.allow_reverse_once
    assert action.source_cells == (state.inventory_cells[0].point, state.inventory_cells[2].point)
    after = Counter(("以太钻头", result) + ("轮滑鞋",) * returned)
    assert runner._craft_receipt(b.stage, action, Counter(state.inventory), after, False) is None
    receipt = runner._craft_receipt(b.stage, action, Counter(state.inventory), after, True)
    assert receipt.gained == (result,) and len(receipt.consumed) == 2 - returned
    strategy.record_equipment_progress(receipt)
    assert Counter(strategy.inventory) == after


@pytest.mark.parametrize("charges,full,expected", [(1, False, False), (2, False, True), (1, True, True)])
def test_phase4_snow_refit_reserves_core_wrench(phase4, charges, full, expected):
    _, strategy = phase4
    fly, snow = _p4_slot("front", 0, "流萤", equipment=3), _p4_slot("front", 1, "雪衣", equipment=3)
    items = ("反重力皮靴", "光速螺旋桨", "反重力皮靴" if full else "星航履")
    gear = ((fly.point, items), (snow.point, ("杀红眼",) * 3))
    state = _p4_bag(_p4_board(fly, snow), ("火力风暴潮",), gear, charges)
    action = strategy.decide_inventory_equip(state)
    if expected:
        assert action.same_owner_refit and action.slot == action.replacement == snow
        assert action.min_charges == 1 + int(not full)
        assert action.expected_worn == gear[1][1]
    else:
        assert action == cw.SkipEquipAction()


@pytest.mark.parametrize("zone", ["front", "back"])
def test_phase4_snow_transfer_two_storms_and_front_saw(phase4, zone):
    _, strategy = phase4
    snow, donor = _p4_slot(zone, 1, "雪衣"), _p4_slot("back", 2, "乱破", equipment=3)
    items = ("火力风暴潮", "火力风暴潮", "高周波电锯")
    b = _p4_board(snow, donor)
    transfer = strategy.decide_inventory_equip(_p4_bag(b, (), ((donor.point, items),), 1))
    assert transfer.purpose == "transfer" and transfer.slot == donor and transfer.replacement == snow
    strategy.record_disassembly(transfer.inherit_to, items)
    strategy.record_equipment_progress(cw.EquipmentReceipt(b.stage, transfer, gained=items))
    assert strategy.is_inherited_equipment("雪衣", "火力风暴潮")
    for i, item in enumerate(items):
        target = replace(snow, unit=replace(snow.unit, equipment=i))
        b = _p4_board(target)
        state = _p4_bag(b, items[i:], ((snow.point, items[:i]),))
        action = strategy.decide_inventory_equip(state)
        if zone == "back" and i == 2:
            assert action == cw.SkipEquipAction()
            break
        assert action.slot == target and action.item == item
        strategy.record_equipped("雪衣", item)
        assert strategy.is_inherited_equipment("雪衣", item) == (i == 0)


def test_phase4_reforge_spare_drill_budget(phase4):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"))
    state = _p4_bag(b, ("轮滑鞋", "折叠小刀"), furnace=(1800, 90))
    action = strategy.decide_inventory_equip(state)
    assert action == cw.ReforgeItemAction("折叠小刀", 1, state.inventory_cells[1].point, state.furnace, True)
    assert strategy.decide_inventory_equip(replace(state, unavailable_actions=frozenset({action.key}))) == cw.SkipEquipAction()


@pytest.mark.parametrize("remaining", [1, 2, 0])
def test_phase4_encounter_refresh_and_tie(phase4, world, monkeypatch, remaining):
    runner, strategy = phase4
    def encounter(numbers, count):
        names = tuple((f"遭遇其{'一二三四'[n-1]}", x, 390) for n, x in zip(numbers, ui.ENCOUNTER_CENTERS))
        return page(Page.CHOICE, *names, stage="1-7", choice="遭遇节点", squad_health=None, gold=4,
                    encounter_refresh_count=count, same_control=lambda *_: True)
    first, after = encounter((2, 3), 2), encounter((3, 3), remaining)
    snap = runner._autonomous_dialog_snapshot(first)
    action = strategy.decide_dialog(snap)
    assert action == cw.RefreshEncounterAction(snap.stage, snap.cards, 2)
    inputs = drive(monkeypatch, world, first, lambda s, _: setattr(s, "frame", after))
    if remaining != 1:
        with pytest.raises((task.CurrencyWarsUnavailable, task.CurrencyWarsReceiptTimeout)):
            runner._refresh_encounter(first, snap, action)
    else:
        assert runner._refresh_encounter(first, snap, action) is after
        new = runner._autonomous_dialog_snapshot(after)
        assert new.refresh_available and isinstance(strategy.decide_dialog(new), cw.RefreshEncounterAction)
        chosen = strategy.decide_dialog(replace(new, cards=new.cards[::-1], refresh_remaining=0))
        assert chosen.indices == (new.cards[0].index,)
        one = runner._autonomous_dialog_snapshot(encounter((2, 1), 1))
        assert strategy.decide_dialog(one).indices == (one.cards[1].index,)
    assert len(inputs.clicks) == 1


def test_phase4_rail_entry_and_currency(phase4):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), gold=0)
    state = _p4_prep(b, rail_entry=(1300, 440))
    assert strategy.decide_prep(state) == cw.OpenRailShopAction(b.stage, state.rail_entry)
    assert not isinstance(strategy.decide_prep(state), cw.OpenRailShopAction)
    names = ("反重力皮靴", "光速螺旋桨", "轮滑鞋", "特权武装箱", "进阶武装箱", "简易武装箱", "员工投影仪", "好运令牌")
    for i, name in enumerate(names):
        best = cw.RailOffer(2, name, 2, (620, 360))
        offers = (replace(best, column=1, price=3), replace(best, column=3), best,
                  *(cw.RailOffer(j, n, 1, (j*100, 360)) for j, n in enumerate(names[i+1:])))
        snap = cw.ShopSnapshot(b, None, (), rail_catalog=cw.RailCatalog("开拓力", 3, offers))
        assert strategy.decide_shop(snap) == cw.ExchangeRailOfferAction(b.stage, best, "开拓力", 3)


def test_phase4_restock_actual_slot_and_single_debit(phase4, world, monkeypatch):
    runner, strategy = phase4
    notified = Mock(wraps=strategy.record_shop_purchase)
    monkeypatch.setattr(strategy, "record_shop_purchase", notified)
    empty = slot("bench", 0)
    team = _p4_board(_p4_slot("front", 0, "流萤"), empty, slot("bench", 1),
                     gold=11, stage="1-1", level=1)
    offer = cw.Offer("灵砂", 1, (470, 192), 0)
    def shop(gold, occupied):
        return page(Page.SHOP, ("收起", 1624, 983), stage=team.stage, gold=gold, offers=(offer,),
                    shop_refresh_price=2, active_reward_node=True, shop_auto_refreshing=False,
                    shop_changed=lambda *_: False, shop_slot_empty=lambda _: False,
                    slot_occupied=lambda point: occupied and point == empty.point,
                    slot_portrait_score=lambda *_: 1.0, shop_price_matches=lambda _: True)
    before, paid = shop(11, False), shop(10, True)
    after = page(Page.BOARD, stage=team.stage, gold=10, slot_occupied=lambda p: p == empty.point,
                 card_stars=lambda *_args, **kw: 1)
    detail = page(Page.DETAIL, stage=team.stage, employee_name=lambda **kw: "灵砂")
    def click(s, point):
        s.frame = {offer.point: paid, (1624, 983): after, empty.point: detail, (12, 12): after}[point]
    inputs = drive(monkeypatch, world, before, click)
    strategy.mark_reward_node(team.stage)
    action = strategy.decide_shop(cw.ShopSnapshot(team, 2, (offer,)))
    assert action.offer == policy.shop_purchase(team, (offer,))
    result, _, receipt = runner._buy_shop_offer(before, team, action, (offer,), 0)
    assert result is after and receipt.same_column_restock and receipt.actual_cost == 1
    notified.assert_called_once_with(receipt)
    assert receipt.received_slot.point == empty.point
    assert inputs.clicks.count((Page.SHOP, offer.point)) == 1


@pytest.mark.parametrize("learner,expected", [("寒鸦", 2), ("灵砂", 1), ("雪衣", 1)])
def test_phase4_last_learner(phase4, learner, expected):
    _, strategy = phase4
    names = ("白露", "那刻夏", "瓦尔特", "星期日", "灵砂", "寒鸦", "雪衣")
    b = _p4_board(*(_p4_slot("front" if i < 4 else "back", i % 4, n) for i, n in enumerate(names)))
    cards = tuple(cw.DialogCard(i, n) for i, n in enumerate(("白露", "星期日", "瓦尔特")))
    strategy.record_halo_selection(b.stage, b.slots[names.index(learner)], "从师")
    state = cw.DialogSnapshot(Page.HALO_MENTOR, "从师", b.stage, b, mentor_candidates=cards)
    assert strategy.decide_dialog(state) == cw.SelectDialogIndicesAction((expected,), learner)


def _p4_halo(b, target, titles, **options):
    cards = tuple(cw.HaloOptionCard(i, title) for i, title in enumerate(titles))
    defaults = dict(candidates=b.field, options=cards)
    return cw.HaloSnapshot(b.stage, b, b.gold, target, **(defaults | options))


@pytest.mark.parametrize("snow", [True, False])
def test_phase4_halo_second_plane_prioritizes_listed_allies(phase4, snow):
    _, strategy = phase4
    fly = _p4_slot("front", 0, "流萤", cost=2, has_halo=True)
    second = _p4_slot("back", 0, "雪衣" if snow else "乱破")
    b = _p4_board(fly, second, stage="2-7")
    strategy.record_worn_halo("流萤", "从师")
    state = _p4_halo(b, None, ("五冕之王", "伤痕击破者"))
    action = strategy.decide_halo_option(state)
    assert action == cw.SelectHaloOptionAction(0 if snow else 1, second)
    assert not action.replaces and not strategy.allow_halo_replacement(b.stage, second)
    assert strategy.allow_halo_replacement(b.stage, fly, "从师")
    assert not strategy.allow_halo_replacement(b.stage, fly, "速度专家")


@pytest.mark.parametrize("stage,gold,cost,remaining,attempt,allowed", [
    ("2-7", 1, 1, 1, 9, True), ("2-7", 0, 1, 1, 0, False), ("2-7", 8, 2, 0, 0, False),
    ("2-7", 8, 0, 1, 10, False), ("2-7", 8, None, 1, 0, False), ("2-6", 8, 1, 1, 0, False),
    ("2-6", 0, 0, 1, 0, True), ("1-8", 8, 1, 1, 0, False), ("3-6", 8, 1, 1, 0, False)])
def test_phase4_halo_refresh_quote_and_round_limit(phase4, stage, gold, cost, remaining, attempt, allowed):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤", has_halo=True), stage=stage, gold=gold)
    state = _p4_halo(b, None, ("闭关", "风眼骑士"), refresh_price=cost, refresh_remaining=remaining,
                     attempt_round=attempt)
    assert strategy.decide_halo_option(replace(state, probe_only=True)) == cw.SkipHaloAction()
    assert isinstance(strategy.decide_halo_option(state), cw.RefreshHaloAction) == allowed


@pytest.mark.parametrize("hp,expected", [(81, 1), (80, 2), (70, 3), (50, 4), (40, 5)])
def test_phase4_halo_uses_latest_battle_health(phase4, hp, expected):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤", cost=2), stage="1-8", hp=100)
    strategy.record_battle_health(cw.BattleHealth(1, "1-8", "1-9", 100, hp))
    state = _p4_halo(b, None, ("与死神赛跑", "前台专家"))
    action = strategy.decide_halo_option(state)
    assert action == cw.SelectHaloOptionAction(0 if expected >= 3 else 1, b.field[0])
    assert any(f"策略评分={expected}" in line and "与死神赛跑" in line for line in strategy._last_trace.debug)


def test_phase4_investment_group_by_title_and_cheer(phase4):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), hp=10)
    save = cw.DialogCard(0, "藏一手", "免疫这次伤害并将生命值变为40点。")
    safe = cw.DialogCard(1, "应援团", "我方后台强度提高")
    other = cw.DialogCard(2, "好运令牌·彩", "获得1个好运令牌")
    state = cw.DialogSnapshot(Page.CHOICE, "投资策略", b.stage, b, (save,), groups=((0,),))
    assert strategy.decide_dialog(state).indices == (0,)
    for risky in (replace(save, effect_text="同时出售一名角色。", selected=True),
                  replace(save, effect_text="免疫致命伤害，出售1名角色")):
        group = replace(state, cards=(risky, safe, other), groups=((0, 1), (2,)))
        assert strategy.decide_dialog(group).indices == (0, 1)
        forbidden = replace(group, cards=(replace(risky, title="回收计划"), safe, other))
        assert strategy.decide_dialog(forbidden).indices == (2,)
    assert not strategy.investments
    strategy.record_investment(replace(state, cards=(save, safe)), (0, 1))
    assert strategy._view(b).cheer_active
    weak = tuple(cw.DialogCard(i, n) for i, n in enumerate(("召唤邀请", "反击邀请", "轮岗")))
    env = replace(state, title="投资环境", stage="1-1", cards=weak, refresh_available=True)
    assert strategy.decide_dialog(env) == cw.RefreshDialogAction()


def test_firefly_pending_box_updates_demand_without_credit(phase4):
    _, strategy = phase4
    cards = (cw.DialogCard(0, "轮滑鞋"), cw.DialogCard(1, "以太钻头"))
    state = cw.DialogSnapshot(Page.CHOICE, "简易武装箱", "1-3", cards=cards)
    first, = strategy.decide_dialog(state).indices
    pending = replace(state, pending_reward_items=(cards[first].title,))
    assert strategy.decide_dialog(pending).indices == (1 - first,)
    assert strategy.decide_dialog(state).indices == (first,)
    assert not strategy.inventory and not pending.inventory_items


def test_phase4_supply_unknown_skates_finisher_and_sale(phase4):
    _, strategy = phase4
    fly = _p4_slot("front", 0, "流萤", equipment=2)
    b = _p4_board(fly, _p4_slot("back", 0, "白露"), stage="2-7")
    state = _p4_prep(b, worn_gear=((fly.point, ("反重力皮靴", "反重力皮靴")),), inventory_items=("轮滑鞋",))
    strategy.observe_inventory(state.inventory_items, state.worn_gear)
    strategy.decide_prep(state)
    cards = (cw.DialogCard(0, "角色未辨认", supply_item="轮滑鞋"), cw.DialogCard(1, "白露"),
             cw.DialogCard(2, "雪衣"), cw.DialogCard(3, "翡翠"), cw.DialogCard(4, "黑天鹅", supply_item="以太钻头"))
    dlg = cw.DialogSnapshot(Page.CHOICE, "补给阶段", b.stage, b, cards[:2], refresh_available=True)
    assert strategy.decide_dialog(dlg).indices[0] == 0
    full = replace(dlg, cards=cards)
    assert strategy.decide_dialog(full).indices == (4,)
    for name in ("", "白厄", "丹恒·饮月"):
        with_drill = (*cards[:4], replace(cards[4], title=name))
        assert strategy.decide_dialog(replace(full, cards=with_drill)).indices == (4,)
    assert strategy.decide_dialog(full).indices == (4,)
    trace = strategy.consume_decision_trace()
    assert "选择 4:黑天鹅，理由" in trace.info[-1] and "2:雪衣" not in trace.info[-1]
    assert any("2:雪衣" in line and "排序键" in line for line in trace.debug)
    assert not strategy.supply_for_sale
    delivered = replace(b, slots=(*b.slots, _p4_slot("bench", 0, "黑天鹅", stars=1)))
    strategy.record_supply_board(full, cards[4], delivered)
    assert strategy.supply_for_sale == {"黑天鹅"}
    strategy.record_supply_board(full, cards[4], b)
    assert not strategy.supply_for_sale


@pytest.mark.parametrize("page_type,expected", [(Page.DANCE, 1), (Page.RANGER, 1),
                                                (Page.SVAROG_MODIFICATION, 2), (Page.TEA, 0),
                                                (Page.GARDEN, 2), (Page.HACK, 2)])
def test_phase4_dialog_authorization(phase4, page_type, expected):
    runner, strategy = phase4
    cards = (cw.DialogCard(0, "瓦尔特", "失去3金币", (100, 200), price=5),
             cw.DialogCard(1, "流萤", "敌人获得攻击力", (300, 200)),
             cw.DialogCard(2, "白露", "初始能量提升", (500, 200), price=0))
    state = cw.DialogSnapshot(page_type, page_type.value, "1-1", cards=cards)
    action = strategy.decide_dialog(state)
    if page_type == Page.TEA:
        assert not runner.allow_tea_menu_change and action.allow_menu_change is False
        assert action.point == cards[expected].point
    else:
        assert action.indices == (expected,)


def test_phase4_reset_all_state(phase4):
    _, strategy = phase4
    fly = _p4_slot("front", 0, "流萤")
    b = _p4_board(fly)
    strategy.mark_reward_node(b.stage)
    strategy.decide_prep(_p4_prep(b, is_reward_node=True))
    strategy.record_battle_health(cw.BattleHealth(1, "1-7", "1-8", 75, 60))
    strategy.record_halo_selection(b.stage, fly, "速度专家")
    strategy.decide_halo_option(_p4_halo(b, None, ("从师", "闭关")))
    strategy.record_investment(cw.DialogSnapshot(Page.CHOICE, "投资策略", b.stage, b, (cw.DialogCard(0, "应援团"),)), (0,))
    strategy.record_sale("乱破", "雪衣", ("火力风暴潮",))
    strategy.record_emblem_conflict("白露", "欢愉星徽")
    strategy.record_experience(cw.ExperienceReceipt(b.stage, 4, 5, 1, retried=True))
    strategy.record_shop_purchase(cw.ShopPurchaseReceipt(b.stage, cw.Offer("寒鸦", 4, (0, 0), 0), 4))
    strategy.reset_match()
    fresh = policy.FireflyAutonomousStrategy()
    assert vars(strategy.emblems) == vars(fresh.emblems)
    assert vars(strategy) | {"emblems": None} == vars(fresh) | {"emblems": None}


@pytest.mark.parametrize("exp", [(24, 72), (16, 72), (24, 96), None])
def test_phase4_full_board_level_and_cost_evidence(phase4, monkeypatch, exp):
    runner, strategy = phase4
    fly = _p4_slot("front", 0, "流萤")
    runner.last_board = _p4_board(fly, level=8, exp=(20, 72))
    frame = page(Page.BOARD, stage="2-3", gold=76, capacity=(1, 1), experience=exp, level=None, squad_health=93,
                 card_role=lambda _: (True, False), card_stars=lambda *a, **kw: 2, card_equipment=lambda _: 0,
                 card_cost=lambda _: 2, assigned_halo=lambda _: False)
    monkeypatch.setattr(runner, "_board_layout", lambda f, **kw: (f, (slot("front", 0, occupied=True),)))
    monkeypatch.setattr(runner, "_settle_identities", lambda f, slots, **kw: (f, slots))
    monkeypatch.setattr(runner, "_purchased_slot", lambda *a: None)
    monkeypatch.setattr(runner, "_cached_identity", lambda *a: (None, "流萤", True))
    monkeypatch.setattr(runner, "_verify_board_stars", lambda f, b, **kw: (f, b))
    _, current = runner._read_board(frame)
    assert current.level is None and frame.level is None
    assert current.field[0].unit.cost == 2
    assert current.lineup is runner.lineup is None
    assert strategy.decide_battle(current).lineup == LINEUP


@pytest.mark.parametrize("name,allowed", [("真珠", True), ("丹恒·腾荒", True), ("长夜月", False)])
def test_phase4_sustain_shop_without_external_lineup(phase4, monkeypatch, name, allowed):
    runner, strategy = phase4
    before = _p4_board(_p4_slot("front", 0, "流萤"), slot("bench", 0), stage="1-7", gold=60, lineup=None)
    b = cw.Board(**{key: getattr(before, key) for key in cw.Board.__dataclass_fields__})
    offer = cw.Offer(name, 1, (1234, 188), 1)
    strategy._shop_visit(_p4_prep(b, deferred_ops=frozenset()), b, "sustain")
    strategy.mark_reward_node(b.stage)
    first = page(Page.BOARD, stage=b.stage, active_reward_node=False, experience_cost=None)
    opened = page(Page.SHOP, stage=b.stage, gold=b.gold, shop_refresh_price=2, active_reward_node=False)
    monkeypatch.setattr(runner, "_open_shop", lambda *a, **kw: opened)
    monkeypatch.setattr(runner, "_settle_shop", lambda f, **kw: f)
    monkeypatch.setattr(runner, "_read_shop_batch", lambda *a: ((offer,), frozenset(), (), frozenset()))
    monkeypatch.setattr(runner, "_autonomous_step", lambda *a: None)
    monkeypatch.setattr(runner, "_close_shop", lambda f: first)
    buy = Mock(return_value=(first, 0, True))
    monkeypatch.setattr(runner, "_buy_shop_offer", buy)
    assert runner._run_autonomous_shop(first, b) is first
    assert buy.called is allowed
    assert strategy.shop_purpose == "sustain"


def test_phase4_after_loss_levels_before_replacing_boothill(phase4):
    _, strategy = phase4
    team = late_sparkle_board()
    strategy.record_battle_health(cw.BattleHealth(2, "3-3", "3-4", 100, 79))
    action = strategy.decide_prep(cw.PrepSnapshot(replace(team, lineup=None), experience_cost=4,
                                                 inventory_items=("轮滑鞋",), advance_text="出战"))
    assert policy._level_nine_after_loss(team)
    assert isinstance(action, cw.BuyExpAction) and action.quoted_price == 4
    assert not isinstance(strategy.decide_halo_option(_p4_halo(team, team.field[0], ("从师", "闭关"),
                                                              refresh_price=1, refresh_remaining=4)),
                          cw.RefreshHaloAction)


@pytest.mark.parametrize("gold", [0, 1, 5, 19, 39, 50, 54, 64])
@pytest.mark.parametrize("price", [0, 2])
def test_phase4_shop_matches_purchase_and_refresh(phase4, gold, price):
    _, strategy = phase4
    team = _p4_board(_p4_slot("front", 0, "流萤"), _p4_slot("back", 0, "白露"),
                     slot("bench", 0), gold=gold, level=5)
    offers = (cw.Offer("花火", 3, (400, 193), 0), cw.Offer("寒鸦", 4, (700, 193), 1))
    for batch in (offers, ()):
        ref = policy.shop_purchase(team, batch, experience_price=4)
        result = strategy.decide_shop(cw.ShopSnapshot(replace(team, lineup=None), price, batch, 1, 4))
        if ref:
            assert result.offer == ref
        else:
            assert isinstance(result, cw.RefreshShopAction) == policy.should_refresh(team, price, 1, experience_price=4)


@pytest.mark.parametrize("halo,blocked,authorized", [(True, False, False), (False, True, False), (False, False, True)])
def test_phase4_bench_donor_without_wrench(phase4, halo, blocked, authorized):
    _, strategy = phase4
    field = tuple(_p4_slot("front", i, n) for i, n in enumerate(("流萤", "雪衣", "大丽花", "忘归人")))
    donor = _p4_slot("bench", 0, "乱破", equipment=1, has_halo=halo)
    team = _p4_board(*field, donor, capacity=5)
    state = _p4_prep(team, worn_gear=((donor.point, ("火力风暴潮",)),),
                     blocked_sales=frozenset({donor.point}) if blocked else frozenset())
    strategy.observe_inventory(state.inventory_items, state.worn_gear)
    assert strategy.decide_prep(state) == cw.RunEquipAction()
    action = strategy.decide_prep(replace(state, equip_done=True))
    assert isinstance(action, cw.SellUnitAction) == authorized
    if authorized:
        assert action.slot == donor and action.inherit_to == "雪衣" and action.allow_equipped


def test_phase4_equipment_reward_nets_once_and_chip_ignores_normal_slots(phase4):
    _, strategy = phase4
    holder = _p4_slot("back", 0, "银狼LV.999", equipment=3)
    b = _p4_board(holder)
    action = cw.UseConsumableAction("员工投影仪", holder)
    strategy.record_equipment_progress(cw.EquipmentReceipt(b.stage, action, gained=("破解芯片",)))
    strategy.record_equipment_reward(("破解芯片",))
    assert strategy.inventory == ("破解芯片",)
    assert strategy.decide_inventory_equip(_p4_bag(b, strategy.inventory)).acceptance == cw.EquipAcceptance.CHIP


@pytest.mark.parametrize("result", tuple(cw.EmblemResult))
def test_phase4_active_break_receipt_from_runner(phase4, world, monkeypatch, result):
    runner, strategy = phase4
    holder = _p4_slot("back", 0, "寒鸦")
    team = _p4_board(holder, _p4_slot("front", 0, "流萤"))
    origin = (1766, 248)
    cells = (cw.InventoryCell(origin, True, "击破星徽", comparable=True),)
    initial = page(Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity), inventory_cells=cells,
                   card_equipment=lambda _: 0, card_stars=lambda s, **_: s.unit.stars, active_bond_count=lambda _: 1,
                   slot_portrait_matches=lambda *_: True, slot_occupied=lambda _: True, locked_bench_slots=set(),
                   black_hole_slots=set(), equipment_refused=lambda: False, same_control=lambda *_: True,
                   disassembly_tool=lambda: None, smelting_furnace=None)
    inputs = drive(monkeypatch, world, initial)
    dragged = []
    def drag(f, start, end, *, before_drag, mark_sent, **kwargs):
        dragged.append((start, end))
        mark_sent()
        before_drag()
        return True

    def observe(**kwargs):
        if dragged:
            consumed = result in (cw.EmblemResult.APPLIED, cw.EmblemResult.UNKNOWN)
            inputs.frame = page(Page.BOARD, **{k: v for k, v in initial.__dict__.items()
                                               if k not in ("page", "inventory_cells", "equipment_refused", "active_bond_count", "card_equipment")},
                                card_equipment=lambda _: int(result == cw.EmblemResult.APPLIED),
                                inventory_cells=() if consumed else cells,
                                equipment_refused=lambda: result == cw.EmblemResult.REFUSED,
                                active_bond_count=lambda _: 2 if result == cw.EmblemResult.APPLIED else 1)
        runner.frame = inputs.frame
        return inputs.frame

    monkeypatch.setattr(runner, "_drag", drag)
    monkeypatch.setattr(runner, "_observe", observe)
    record = Mock(wraps=strategy.record_emblem_receipt)
    monkeypatch.setattr(strategy, "record_emblem_receipt", record)
    if result == cw.EmblemResult.UNKNOWN:
        with pytest.raises(task.CurrencyWarsUnavailable, match="未知"):
            runner._run_autonomous_inventory_equip(initial, team)
    else:
        runner._run_autonomous_inventory_equip(initial, team)
    assert dragged == [(origin, holder.point)] * (2 if result == cw.EmblemResult.UNCHANGED else 1)
    assert record.call_count == 1 and record.call_args.args[0].result == result
    assert bool(strategy.equipment_restrictions()) == (result in (cw.EmblemResult.REFUSED, cw.EmblemResult.UNCHANGED))
    assert runner.preparation_progress == int(result == cw.EmblemResult.APPLIED)


def test_phase4_overflow_move_experience_and_refusal(phase4):
    _, strategy = phase4
    source = _p4_slot("bench", 0, "流萤")
    dest = slot("front", 0)
    b = _p4_board(dest, source, stage="1-2", capacity=1)
    state = cw.OverflowSnapshot(b.stage, b)
    assert strategy.decide_overflow(state) == cw.OverflowMoveAction(source, dest)
    failed = replace(state, failed_moves=frozenset({(source.point, dest.point)}))
    assert isinstance(strategy.decide_overflow(failed), cw.OverflowAbortAction)
    b = _level_eight_board()
    state = cw.OverflowSnapshot(b.stage, b, experience_cost=4)
    assert isinstance(strategy.decide_overflow(state), cw.OverflowBuyExpAction)
    assert isinstance(strategy.decide_overflow(replace(state, optional=True)), cw.OverflowAbortAction)


def test_phase4_overflow_never_sells_held_cards_or_specials(phase4):
    runner, strategy = phase4
    held = _p4_slot("bench", 0, "瓦尔特", stars=1)
    successor = _p4_slot("bench", 1, "花火", stars=1)
    aha = _p4_slot("bench", 2, "星神★阿哈", stars=1)
    spare = _p4_slot("bench", 3, "阿兰", stars=1)
    b = _p4_board(_p4_slot("front", 0, "流萤"), held, successor, aha, spare, stage="3-7")
    protected = frozenset({held.point, successor.point})
    state = cw.OverflowSnapshot(b.stage, runner._overflow_board(b, protected), blocked_points=protected)
    assert strategy.decide_overflow(state) == cw.OverflowSellAction(spare)
    assert isinstance(strategy.decide_overflow(replace(state, blocked_points=protected | {spare.point})),
                      cw.OverflowAbortAction)


def test_phase4_advance_leaves_crystals_to_shared_runner(phase4):
    _, strategy = phase4
    b = _p4_board(_p4_slot("front", 0, "流萤"), _p4_slot("back", 0, "白露"), slot("bench", 0))
    state = _p4_prep(b, deferred_ops=frozenset({"部署", "商店", "经验", "晶矿"}))
    assert strategy.decide_prep(state) == cw.AdvanceBoardAction()
    for text in (None, "未读清"):
        assert isinstance(strategy.decide_prep(replace(state, advance_text=text)), cw.BlockPrepAction)
    assert strategy.decide_prep(replace(state, advance_text="选择主角")) == cw.EnterHaloAction()
    assert strategy.decide_prep(replace(state, halo_preview=True)) == cw.EnterHaloAction()
    unresolved = ((slot("bench", 2), slot("front", 2)),)
    assert isinstance(task.next_deployment_move(b, unresolved), cw.BlockPrepAction)


@pytest.mark.parametrize("previous,stars,allow", [
    ("双数跃迁", 1, False), ("双数跃迁", 2, True), ("双数跃迁", 3, True),
    ("五冕之王", 2, False), ("未识别", 2, False), (None, 2, False)])
def test_phase4_halo_upgrade_only_for_strictly_higher_current_grade(phase4, previous, stars, allow):
    _, strategy = phase4
    core = _p4_slot("front", 0, "流萤", has_halo=True, stars=stars, cost=2)
    b = _p4_board(core, _p4_slot("back", 0, "寒鸦"), stage="2-7")
    strategy.record_worn_halo("流萤", previous)
    state = _p4_halo(b, None, ("伤痕击破者", "闭关"))
    result = strategy.decide_halo_option(state)
    assert result.target == (core if allow else b.field[1])
    assert result.replaces == (previous if allow else "")


def test_firefly_scoring_catalog_is_complete_and_independent():
    from tasks.weekly.currency_wars_s2_card_catalog import S2_ENVIRONMENTS, S2_INVESTMENTS, S2_HALOS
    for scores, catalog in ((policy.FIREFLY_ENVIRONMENT_SCORES, S2_ENVIRONMENTS),
                            (policy.FIREFLY_INVESTMENT_SCORES, S2_INVESTMENTS),
                            (policy.FIREFLY_HALO_SCORES, S2_HALOS)):
        assert scores.keys() == catalog.keys()
        assert all(type(score) is int and -1 <= score <= 5 for score in scores.values())
    assert {title for title, score in policy.FIREFLY_HALO_SCORES.items() if score > 0} == policy.FIREFLY_HALO_ROLES.keys()
    assert all(roles and len(set(roles)) == len(roles) for roles in policy.FIREFLY_HALO_ROLES.values())


def test_firefly_halo_gear_changes_choice_and_ties_are_leftmost(phase4):
    _, strategy = phase4
    core = _p4_slot("front", 0, "流萤", equipment=2)
    b = _p4_board(core, stage="1-9")
    state = _p4_halo(b, None, ("速度专家", "伤痕击破者"))
    assert strategy.decide_halo_option(state) == cw.SelectHaloOptionAction(1, core)
    strategy.worn[core.point] = ("反重力皮靴", "光速螺旋桨")
    assert strategy.decide_halo_option(state) == cw.SelectHaloOptionAction(0, core)
    reversed_cards = _p4_halo(b, None, ("伤痕击破者", "速度专家"))
    assert strategy.decide_halo_option(reversed_cards) == cw.SelectHaloOptionAction(0, core)


def test_firefly_halo_zero_for_first_holder_considers_next_role(phase4):
    _, strategy = phase4
    snow = _p4_slot("front", 0, "雪衣", stars=3)
    ally = _p4_slot("back", 0, "大丽花", stars=1)
    b = _p4_board(snow, ally, stage="2-7", capacity=8)
    state = _p4_halo(b, None, ("自我拷贝", "闭关"), refresh_price=0, refresh_remaining=1)
    assert strategy.decide_halo_option(state) == cw.SelectHaloOptionAction(0, ally)
    assert isinstance(strategy.decide_halo_option(replace(state, excluded=frozenset({ally.point}))),
                      cw.RefreshHaloAction)


def test_firefly_nonpositive_halo_grade_cannot_be_raised_by_low_health(phase4, monkeypatch):
    _, strategy = phase4
    core = _p4_slot("front", 0, "流萤")
    b = _p4_board(core, stage="1-9", hp=1)
    state = _p4_halo(b, None, ("与死神赛跑", "前台专家"))
    for grade in (0, -1):
        monkeypatch.setitem(policy.FIREFLY_HALO_SCORES, "与死神赛跑", grade)
        assert policy.firefly_halo_score("与死神赛跑", core.unit, b) == grade
        assert strategy.decide_halo_option(state) == cw.SelectHaloOptionAction(1, core)
