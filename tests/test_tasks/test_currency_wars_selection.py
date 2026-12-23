"""连击大黑塔、流萤共用的选择弹窗复核与派发保护。"""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_catalog import load_strategy
from tasks.weekly.currency_wars_strategies import _selection as selection
from tasks.weekly.currency_wars_strategies import _workflow as workflow
from tasks.weekly.currency_wars_ui import Label, Page


IMAGE = Image.new("RGB", (1920, 1080))


def screen(page, *labels, options=None, **fields):
    frame = ui.Frame(IMAGE, tuple(Label(name, (x, y)) for name, x, y in labels), options=options)
    frame.__dict__.update(page=page, stage="1-3", choice=None)
    frame.__dict__.update(fields)
    return frame


def effect_page(page=Page.GARDEN, *, empty=False, preferred=1):
    columns = ui.GARDEN_COLUMNS if page == Page.GARDEN else ui.HACK_COLUMNS
    texts = []
    if not empty:
        for i, (left, _) in enumerate(columns):
            texts.append((("金币", "燕麦粥", "努努斯")[i], left + 50, 403))
            texts.append(("降低敌人属性" if i == preferred else "敌人获得额外伤害", left + 100, 350))
    return screen(page, ("确认选择", 1492, 599), *texts)


@pytest.fixture(params=("s2_herta_high", "s2_firefly_hanya"))
def runner(request, monkeypatch):
    module = load_strategy(request.param)
    task = module.RUNNER()
    task.configured_strategy = request.param
    task.mode = "normal"
    task._set_strategy_for_mode(task.mode)
    clock = SimpleNamespace(now=100)
    timer = SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None)
    monkeypatch.setattr(workflow, "time", timer)
    monkeypatch.setattr(workflow.io, "time", timer)
    state = SimpleNamespace(task=task, frames=[], reads=[], clicks=[], clock=clock, advance=True,
                            board=screen(Page.BOARD, options=task.frame_options), options=task.frame_options)

    def observe(*, until=None):
        clock.now += 1
        state.reads.append(until)
        if state.frames:
            task.frame = state.frames.pop(0)
        return task.frame

    def tap(frame, point, *, before_click=None, mark_sent=None, **kwargs):
        assert frame is task.frame
        mark_sent()
        if before_click:
            before_click()
        state.clicks.append(point)
        if state.advance and point == (1492, 599):
            task.frame = state.board
        return True

    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_settle_board", lambda frame: frame)
    return state


def detail_screen(runner, name="光", **fields):
    return screen(Page.DETAIL, ("后台", 1546, 271), (name, 1522, 231), options=runner.options,
                  read_local=Mock(return_value=None), **fields)


@pytest.mark.parametrize("catalog_halos", [False, True])
def test_detail_review_keeps_panel_open_until_name_is_confirmed(runner, monkeypatch, catalog_halos):
    runner.task.catalog_halos = catalog_halos
    first = detail_screen(runner)
    second = detail_screen(runner, "交光")
    final = detail_screen(runner, "爻光")
    runner.frames.extend([second, final])
    open_card = Mock(return_value=first)
    monkeypatch.setattr(runner.task, "_click_to", open_card)
    slot = ui.Slot("bench", 3, (815, 912), True)
    result = runner.task._open_detail(runner.board, slot)
    assert result is final and result.employee_name(local=True) == "爻光"
    assert first.read_local.call_count == second.read_local.call_count == 3
    final.read_local.assert_not_called()
    open_card.assert_called_once()
    assert runner.reads == [160, 160] and not runner.clicks


def test_investment_title_review_keeps_raw_risk_independently_of_halos(runner):
    task = runner.task
    task.catalog_halos = False
    frame = screen(Page.CHOICE, ("立即损失10点生命值", 960, 490), ("获得金币", 960, 560),
                   options=runner.options, choice="请选择投资策略", read_local=Mock(return_value="孪生素数"))
    text = task._investment_card_effect(frame, 1)
    assert "孪生素数" in text and "立即损失10点生命值" in text
    assert frame.read_local.call_count == 1
    task.catalog_halos = True
    disabled = screen(Page.CHOICE, ("立即损失10点生命值", 960, 490), ("获得金币", 960, 560),
                      options=runner.options, choice="请选择投资策略", review_names=False, read_local=Mock())
    assert "立即损失10点生命值" in task._investment_card_effect(disabled, 1)
    disabled.read_local.assert_not_called()


def test_detail_review_stops_at_five_rereads_and_leaves_unconfirmed_name_unknown(runner):
    slot = ui.Slot("bench", 4, (940, 912), True)
    frames = [detail_screen(runner, "交光") for _ in range(6)]
    runner.frames.extend(frames[1:] + [detail_screen(runner, "爻光")])
    result = runner.task._review_employee_detail(frames[0], slot, "1-3")
    assert result is frames[-1] and result.employee_name(local=True) is None
    assert all(f.read_local.call_count == 3 for f in frames)
    assert runner.reads == [160] * 5 and not runner.clicks


@pytest.mark.parametrize("deadline", [None, 105])
def test_detail_review_obeys_both_dialog_and_task_deadlines(runner, monkeypatch, deadline):
    task = runner.task
    task.deadline = deadline
    first = detail_screen(runner, "交光")
    slot = ui.Slot("bench", 3, (815, 912), True)

    def timeout(*, until):
        assert until == (deadline or 160)
        runner.clock.now = until
        raise workflow.CurrencyWarsReadTimeout("超时")

    monkeypatch.setattr(task, "_observe", timeout)
    if deadline:
        with pytest.raises(workflow.CurrencyWarsBudgetExceeded):
            task._review_employee_detail(first, slot, "1-3")
    else:
        assert task._review_employee_detail(first, slot, "1-3") is first
        assert first.employee_name(local=True) is None
    assert not runner.clicks


def test_detail_review_skips_complete_locked_and_partner_and_stops_on_page_change(runner):
    slot = ui.Slot("bench", 3, (815, 912), True)
    for f in (detail_screen(runner, "爻光"), detail_screen(runner, employee_deployment_locked=lambda: True),
              screen(Page.PARTNER_DETAIL), detail_screen(runner, review_names=False), detail_screen(runner, a820=True)):
        assert runner.task._review_employee_detail(f, slot, "1-3") is f
    assert not runner.reads
    runner.frames.append(runner.board)
    assert runner.task._review_employee_detail(detail_screen(runner), slot, "1-3") is runner.board
    assert runner.reads == [160] and not runner.clicks


@pytest.mark.parametrize("change", ["头像变化", "节点变化"])
def test_detail_review_does_not_assign_a_new_employee_to_the_previous_slot(runner, change):
    slot = ui.Slot("back", 1, (745, 660), True)
    new = detail_screen(runner, "花火")
    if change == "头像变化":
        new.image = Image.new("RGB", IMAGE.size, "white")
    else:
        new.stage = "1-4"
    runner.frames.append(new)
    with pytest.raises(workflow.CurrencyWarsActionUnready, match=change):
        runner.task._review_employee_detail(detail_screen(runner), slot, "1-3")
    assert runner.reads == [160] and not runner.clicks


@pytest.mark.parametrize("page", [Page.GARDEN, Page.HACK])
@pytest.mark.parametrize("interrupted", [True, False])
def test_selection_review_reads_real_effects_before_choosing(runner, page, interrupted):
    task = runner.task
    task.frame = effect_page(page, empty=True)
    runner.frames.append(effect_page(page))
    if interrupted:
        updated = task._resolve_move_dialogs(task.frame, "1-3", ("原位", "目标位"))
    else:
        updated = task._play_step(task.frame)
    assert updated is runner.board
    assert not task._move_dialog_slots and task._selection_check is None
    assert runner.reads[:2] == [160, None]
    assert runner.clicks == [((ui.GARDEN_COLUMNS if page == Page.GARDEN else ui.HACK_COLUMNS)[1][0] + 50, 403),
                             (1492, 599)]


def test_selection_review_replans_from_changed_effect_before_first_dispatch(runner):
    task = runner.task
    task.frame = effect_page(preferred=0)
    runner.frames.append(effect_page(preferred=1))
    assert task._play_step(task.frame) is runner.board
    assert runner.clicks == [(902, 403), (1492, 599)]
    assert not any(runner.reads)


def test_selection_review_limits_replans_even_if_cards_keep_changing(runner):
    task = runner.task
    task.frame = effect_page(preferred=0)
    runner.frames.extend([effect_page(preferred=1), effect_page(preferred=2)])
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="仍无法安全点选"):
        task._resolve_move_dialogs(task.frame, "1-3", ("原位",))
    assert not runner.clicks and len(runner.reads) == 2
    assert not task._move_dialog_slots and task._selection_check is None


def test_selection_review_never_reselects_after_dispatch(runner):
    task = runner.task
    runner.advance = False
    task.frame = effect_page()
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="不重复提交"):
        task._play_step(task.frame)
    assert runner.clicks == [(902, 403), (1492, 599)]


def test_selection_review_no_safe_candidate_after_five_reads(runner):
    task = runner.task
    task.frame = effect_page(empty=True)
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="没有可安全选择"):
        task._play_step(task.frame)
    assert runner.reads == [160] * 5 and not runner.clicks


def test_selection_review_shares_budget_and_uses_latest_partial_frame(runner):
    task = runner.task
    task.frame = effect_page(empty=True)
    partial = screen(Page.GARDEN, ("降低敌人属性", 1360, 350), ("确认选择", 1492, 599))
    runner.frames.extend([task.frame] * 4 + [partial, effect_page(preferred=0)])
    assert task._play_step(task.frame) is runner.board
    assert runner.reads.count(160) == 5
    assert runner.clicks == [(494, 403), (1492, 599)]


def test_selection_review_replan_can_only_use_the_last_remaining_read(runner):
    task = runner.task
    task.frame = empty = effect_page(empty=True)
    partial = screen(Page.GARDEN, ("降低敌人属性", 1360, 350), ("确认选择", 1492, 599))
    runner.frames.extend([empty] * 3 + [effect_page(), partial])
    assert task._play_step(empty) is runner.board
    assert [end for end in runner.reads if end] == [160] * 5
    assert runner.clicks == [(1454, 399), (1492, 599)]


def test_selection_review_retries_once_after_unready_without_dispatch(runner, monkeypatch):
    task = runner.task
    task.frame = effect_page()
    decisions = []

    def submit(frame, *args, **kwargs):
        decisions.append(frame)
        if len(decisions) == 1:
            task.frame = effect_page(preferred=0)
            raise workflow.CurrencyWarsActionUnready("目标未稳定")
        return runner.board

    monkeypatch.setattr(task, "_choose_single", submit)
    assert task._resolve_move_dialogs(task.frame, "1-3", ("原位",)) is runner.board
    assert len(decisions) == 2 and decisions[0] is not decisions[1]
    assert not runner.clicks


def test_selection_review_deadline_cannot_outlive_task(runner, monkeypatch):
    task = runner.task
    task.deadline = 105
    task.frame = screen(Page.CHOICE, choice="5费聘用书", recruitment_cards=(Label("白露", (555, 380)),))
    deadlines = []

    def timeout(*, until):
        deadlines.append(until)
        runner.clock.now = until
        raise workflow.CurrencyWarsReadTimeout("超时")

    monkeypatch.setattr(task, "_observe", timeout)
    with pytest.raises(workflow.CurrencyWarsBudgetExceeded):
        task._reviewed_selection(task.frame, lambda f: pytest.fail("任务已超时"))
    assert deadlines == [105]


def test_selection_review_timeout_preserves_last_usable_frame(runner, monkeypatch):
    task = runner.task
    task.frame = screen(Page.CHOICE, choice="5费聘用书", recruitment_cards=(Label("白露", (555, 380)),))

    def timeout(*, until):
        assert until == 160
        runner.clock.now = until
        raise workflow.CurrencyWarsReadTimeout("超时")

    monkeypatch.setattr(task, "_observe", timeout)
    assert task._reviewed_selection(task.frame, lambda f: f) is task.frame
    assert runner.clock.now == 160


@pytest.mark.parametrize("stars, count, missing, usable", (
    ((4, 2), 2, "", True),
    ((2, 2), 0, "", True),
    ((2, 3), None, "刷新次数不明", True),
    ((0, 1), None, "难度星标不全", True),
    ((0, 2), None, "难度星标不全", True),
    ((0, 0), None, "难度星标不全", True),
))
def test_phase2_encounter_icon_reading_preserves_columns_and_refresh(stars, count, missing, usable):
    image = IMAGE.copy()
    for x, n in zip(ui.ENCOUNTER_CENTERS, stars):
        for i in range(n):
            left = x - (n * 48 - 8) // 2 + i * 48
            image.paste((235, 38, 81) if n == 4 else (84, 93, 210), (left, 476, left + 40, 495))
    labels = (Label("遭遇其一", (667, 390)), Label("遭遇其二", (1252, 390)))
    if count is not None:
        labels += (Label(f"剩余次数：{count}", (766, 899)),)
    default = ui.Frame(image, labels)
    icons = ui.Frame(image, labels, options=ui.FrameOptions(encounter_icons_only=True))
    for frame in (default, icons):
        frame.__dict__.update(page=Page.CHOICE, choice="遭遇节点", read_local=Mock(return_value=None))
    assert selection.read(default).cards == ("遭遇其一", "遭遇其二")
    assert "pixels" not in vars(default)
    default.read_local.assert_not_called()
    reading = selection.read(icons)
    assert (reading.missing, reading.usable, reading.refresh_remaining) == (missing, usable, count)
    use_titles = 0 in stars and 1 not in stars
    assert [(c.index, c.encounter_stars, c.point) for c in reading.encounter_cards] == [
        (i, n or None, (ui.ENCOUNTER_CENTERS[i], 390)) for i, n in enumerate(stars) if n or use_titles]
    if use_titles:
        assert reading.cards == ("遭遇其一", "遭遇其二")
        icons.__dict__["labels"] = ()
        assert not selection.encounter_icons(icons).usable
    assert icons.read_local.call_count == int(missing == "刷新次数不明")


def test_selection_review_encounter_uses_each_strategy_difficulty_source(runner):
    if runner.board.encounter_icons_only:
        left = (4, Label("4星", (667, 390)))
        right = (1, Label("1星", (1252, 390)))
        first = screen(Page.CHOICE, choice="遭遇节点", options=runner.options, encounter_levels=(left,))
        second = screen(Page.CHOICE, choice="遭遇节点", options=runner.options, encounter_levels=(left, right))
    else:
        first = screen(Page.CHOICE, ("遭遇其四", 667, 390), choice="遭遇节点")
        second = screen(Page.CHOICE, ("遭遇其四", 667, 390), ("遭遇其一", 1252, 390), choice="遭遇节点")
    runner.task.frame = first
    runner.frames.extend([second, second, runner.board])
    assert runner.task._play_step(first) is runner.board
    assert runner.reads[0] == 160 and runner.clicks == [(1252, 390)]


def test_selection_review_encounter_without_options_never_guesses_left(runner):
    task = runner.task
    task.frame = screen(Page.CHOICE, choice="遭遇节点", options=runner.options)
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="没有可安全选择"):
        task._play_step(task.frame)
    assert runner.reads == [160] * 5 and not runner.clicks


def test_selection_review_rechecks_the_existing_exit_after_missing_encounters(runner):
    task = runner.task
    task.frame = prompt = screen(Page.CHOICE, ("离开", 1270, 899), choice="遭遇节点", options=runner.options)
    runner.frames.extend([prompt] * 6 + [runner.board])
    assert task._play_step(prompt) is runner.board
    assert runner.reads[:5] == [160] * 5
    assert runner.clicks == [(1270, 899)]


def test_selection_review_two_same_title_boxes_need_two_new_frames(runner):
    def box(last):
        return screen(Page.CHOICE, ("量产型装甲", 590, 317), ("轮滑鞋", 880, 317),
                      ("和平手枪", 1170, 317), (last, 1460, 317), choice="简易武装箱")

    task = runner.task
    task.frame = first = box("光能电池")
    second = box("以太钻头")
    runner.frames.extend([first, second, second])
    assert task._play_step(first) is second
    assert len(runner.clicks) == 1 and not runner.frames
    runner.frames.extend([second, runner.board])
    assert task._play_step(second) is runner.board
    assert len(runner.clicks) == 2


def test_selection_review_no_confirmation_if_backend_never_dispatched(runner, monkeypatch):
    def not_sent(frame, point, **kwargs):
        runner.clicks.append(point)
        return False

    monkeypatch.setattr(runner.task, "_tap", not_sent)
    runner.task.frame = effect_page()
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="未输入"):
        runner.task._play_step(runner.task.frame)
    assert runner.clicks and set(runner.clicks) == {(902, 403)}


def test_selection_review_dynamic_reward_count_requires_matching_detail_columns():
    details = [("查看详情", x, 385) for x in (738, 1028, 1319)]
    labels = [("轮滑鞋", 738, 317), ("光能电池", 1028, 317), ("和平手枪", 1319, 317)]
    assert not selection.read(screen(Page.CHOICE, *details, *labels, choice="武装箱")).missing
    assert selection.read(screen(Page.CHOICE, *details, labels[0], labels[2], choice="武装箱")).missing


@pytest.mark.parametrize("next_frame", [
    screen(Page.BOARD), screen(Page.CHOICE, choice="星徽秘典"), screen(Page.GARDEN, stage="1-4"),
])
def test_selection_review_leaves_changed_page_or_stage_without_input(runner, next_frame):
    runner.task.frame = effect_page(empty=True)
    runner.frames.append(next_frame)
    assert runner.task._play_step(runner.task.frame) is next_frame
    assert not runner.clicks and len(runner.reads) == 1


@pytest.mark.parametrize("title", ["5费聘用书", "特权武装箱", "星徽秘典", "好运令牌", "特权赋予卡"])
def test_selection_review_waits_for_missing_middle_card(runner, title):
    names = ("白露", "流萤", "翡翠", "寒鸦") if "聘用书" in title else (
        ("击破星徽", "连击星徽", "持续伤害星徽", "开拓银轨星徽") if title == "星徽秘典" else
        ("和平手枪", "生命之花", "轮滑鞋", "量产型装甲"))
    y = 382 if "聘用书" in title else 317
    labels = [(name, 590 + 285 * i, y) for i, name in enumerate(names)]
    first = screen(Page.CHOICE, labels[0], *labels[2:], choice=title)
    second = screen(Page.CHOICE, *labels, choice=title)
    runner.task.frame = first
    runner.frames.append(second)
    seen = []
    assert runner.task._reviewed_selection(first, lambda f: seen.append(f) or f) is second
    assert seen == [second] and runner.reads == [160]


def test_selection_review_unknown_price_cannot_be_submitted(runner):
    task = runner.task
    task.frame = screen(Page.SVAROG_MODIFICATION, svarog_offers=tuple(
        (Label("改装", (600 + 250 * i, 285)), price) for i, price in enumerate((5, 2, None))))
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="没有可安全选择"):
        task._play_step(task.frame)
    assert runner.reads == [160] * 5 and not runner.clicks


def test_selection_review_rechecks_free_price_before_confirmation(runner):
    def offers(price):
        return screen(Page.SVAROG_MODIFICATION, svarog_offers=tuple(
            (Label("免费候选", (600 + 250 * i, 285)), value) for i, value in enumerate((5, 2, price))))

    runner.task.frame = initial = offers(0)
    runner.frames.extend([initial, offers(None)])
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="不重复提交"):
        runner.task._play_step(initial)
    assert runner.clicks == [(1100, 285)]


@pytest.mark.parametrize("title", (*selection.PROTAGONISTS, *selection.STORIES, *ui.RECRUIT_CHOICES,
                                   *ui.ITEM_CHOICES, *ui.S2_REWARD_TOOLS, *(f"{i}费聘用书" for i in range(1, 6))))
def test_selection_review_recognizes_unreadable_choice_titles(title):
    frame = screen(Page.CHOICE, choice=title)
    assert selection.applies(frame)
    assert selection.read(frame).missing


@pytest.mark.parametrize("page", [Page.DANCE, Page.RANGER, Page.DRAGON_BOND])
def test_selection_review_uses_real_candidates_for_employee_and_bond_events(page):
    initial = screen(page)
    assert selection.applies(initial) and selection.read(initial).missing
    if page == Page.DRAGON_BOND:
        ready = screen(page, dragon_bond_heading=(True, True))
        ready.dragon_bond_card = lambda name: Label(name, (500, 300))
    else:
        ready = screen(page, employee_event_candidates=(Label("白露", (880, 355)), Label("花火", (1180, 355))))
    assert not selection.read(ready).missing


@pytest.mark.parametrize("title", ["补给阶段", "请选择投资策略", "投资环境"])
def test_selection_review_does_not_double_review_other_choices(runner, title):
    initial = screen(Page.CHOICE, choice=title)
    assert runner.task._reviewed_selection(initial, lambda f: f) is initial
    assert not runner.reads and not runner.clicks
