import sys
from pathlib import Path

from module.localization import tr

import pytest
from PySide6.QtCore import Qt

from tasks.weekly.currency_wars_catalog import HIGH_HERTA
from tasks.weekly.currency_wars_catalog import (
    A820_ANAXA, DEFAULT_STRATEGY, HIGH_ANAXA, HIGH_FIREFLY, HIGH_SERVAL, PROMOTION_CAP_DIFFICULTY,
)


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="原生设置界面仅在 Windows 验证")


@pytest.fixture
def open_currency(qtbot, page_config, content_window):
    from app.task_interface import TaskInterface

    def open_page(yaml):
        config = page_config(yaml)
        interface = TaskInterface(content_window)
        qtbot.addWidget(interface)
        content_window.resize(1050, 800)
        interface.resize(content_window.size())
        content_window.show()
        interface.show()
        assert interface.showTask("currencywars")
        return config, interface.pages["currencywars"]

    return open_page


@pytest.mark.parametrize(("saved_limit", "expected"), [(None, 240), ("bad", 240), (120, 120)])
def test_currency_wars_time_limit_is_at_the_bottom_and_saves_minutes(open_currency, saved_limit, expected):
    contents = "currencywars_strategy: s2_anaxa_high\n"
    if saved_limit is not None:
        contents += f"currencywars_time_limit: {saved_limit}\n"
    config, page = open_currency(contents)
    widget = page.host

    card = widget.currencywarsTimeLimitCard
    section = page.views["advanced"]
    assert section.isAncestorOf(card)
    assert section.bodyLayout.itemAt(section.bodyLayout.count() - 1).widget() is card
    assert card.spinBox.value() == expected
    assert (card.spinBox.minimum(), card.spinBox.maximum()) == (0, 1440)
    card.spinBox.setValue(360)
    assert config.yaml.load(Path(config.config_path).read_text(encoding="utf-8"))["currencywars_time_limit"] == 360
    card.spinBox.setValue(0)
    assert config.yaml.load(Path(config.config_path).read_text(encoding="utf-8"))["currencywars_time_limit"] == 0


def test_dangerous_affixes_native_editor_opens_empty_for_every_strategy(open_currency, monkeypatch, qtbot):
    from qfluentwidgets import BodyLabel, PushButton
    from app.content.tasks.currencywars import AffixSelectionDialog
    from tasks.weekly.currency_wars_catalog import catalog
    from tasks.weekly.currency_wars_s2_card_catalog import S2_AFFIXES

    config, page = open_currency("currencywars_strategy: s2_herta_high\n")
    card = page.host.currencywarsAvoidAffixesCard
    page.views["advanced"].setExpanded(True)
    qtbot.waitUntil(card.isVisible)
    assert [button.text() for button in card.findChildren(PushButton)] == [tr("选择词条")]
    assert not card.switchButton.isChecked()
    assert "未选择" in card.contentLabel.text()
    opened = []

    def inspect(dialog):
        opened.append(dialog.strategyBox.currentData())
        assert dialog.yesButton.text() == tr("保存")
        assert tuple(dialog.boxes) == tuple(S2_AFFIXES)
        assert len(dialog.boxes) == 53
        for name, box in dialog.boxes.items():
            assert box.text() == name
            assert box.parentWidget().findChild(BodyLabel).text() == S2_AFFIXES[name].effect
        assert dialog.strategyBox.count() == len(catalog())
        for index, key in enumerate(catalog()):
            dialog.strategyBox.setCurrentIndex(index)
            assert dialog.strategyBox.currentData() == key
            assert not any(box.isChecked() for box in dialog.boxes.values())
        dialog.boxes["首领强化"].click()
        dialog.cancelButton.click()
        return 0

    monkeypatch.setattr(AffixSelectionDialog, "exec", inspect)
    card.actionButton.click()
    assert opened == [HIGH_HERTA]
    assert config.get_value("currencywars_strategy") == HIGH_HERTA
    assert config.get_value("currencywars_dangerous_affixes") == {}


def test_dangerous_affixes_only_renames_this_cards_default_action(open_currency, qtbot):
    config, page = open_currency("currencywars_strategy: s2_herta_high\n")
    card = page.host.currencywarsAvoidAffixesCard
    badge = page.decorations.badges["currencywars_avoid_dangerous_affixes"]
    config.set_values({"currencywars_avoid_dangerous_affixes": True,
                       "currencywars_dangerous_affixes": {HIGH_HERTA: ["首领强化"], DEFAULT_STRATEGY: ["正当防卫"]}})
    qtbot.waitUntil(lambda: "首领强化" in card.contentLabel.text())
    badge.restyle()
    assert badge.resetButton.text() == tr("清空")
    assert "所有策略" in badge.resetButton.toolTip()
    assert page.decorations.badges["currencywars_time_limit"].resetButton.text() == tr("恢复默认")
    badge.resetButton.click()
    assert config.get_value("currencywars_dangerous_affixes") == {}
    assert config.get_value("currencywars_avoid_dangerous_affixes") is False
    assert config.get_value("currencywars_strategy") == HIGH_HERTA
    qtbot.waitUntil(lambda: "未选择" in card.contentLabel.text())


def test_dangerous_affixes_save_and_reload_separate_lists_for_all_strategies(open_currency, qtbot):
    from app.content.tasks.currencywars import AffixSelectionDialog
    from tasks.weekly.currency_wars_affixes import selected_affixes
    from tasks.weekly.currency_wars_catalog import catalog
    from tasks.weekly.currency_wars_s2_card_catalog import S2_AFFIXES

    config, page = open_currency("currencywars_strategy: default\n")
    card = page.host.currencywarsAvoidAffixesCard
    expected = {}
    for index, key in enumerate(catalog()):
        dialog = AffixSelectionDialog(card.window())
        qtbot.addWidget(dialog)
        dialog.strategyBox.setCurrentIndex(index)
        assert not any(box.isChecked() for box in dialog.boxes.values())
        name = tuple(S2_AFFIXES)[index]
        dialog.boxes[name].click()
        dialog.yesButton.click()
        expected[key] = [name]
        assert config.get_value("currencywars_dangerous_affixes") == expected
        assert config.get_value("currencywars_strategy") == DEFAULT_STRATEGY
        assert not card.switchButton.isChecked()

    card.switchButton.setChecked(True)
    saved = config.yaml.load(Path(config.config_path).read_text(encoding="utf-8"))
    assert saved["currencywars_avoid_dangerous_affixes"] is True
    assert saved["currencywars_dangerous_affixes"] == expected
    config.config["currencywars_dangerous_affixes"] = {}
    config._load_config(save=False)
    dialog = AffixSelectionDialog(card.window())
    qtbot.addWidget(dialog)
    for index, (key, names) in enumerate(expected.items()):
        dialog.strategyBox.setCurrentIndex(index)
        assert [n for n, box in dialog.boxes.items() if box.isChecked()] == names
        assert selected_affixes(config, key) == tuple(names)
        config.set_value("currencywars_strategy", key)
        qtbot.waitUntil(lambda: names[0] in card.contentLabel.text())
        assert tr(catalog()[key].title) in card.contentLabel.text()
    dialog.boxes[expected[key][0]].click()
    dialog.yesButton.click()
    expected[key] = []
    assert config.get_value("currencywars_dangerous_affixes") == expected
    assert "未选择" in card.contentLabel.text()


def test_dangerous_affixes_filters_unsaved_switch_and_write_failure(open_currency, qtbot, monkeypatch):
    from app.card import currency_wars_affixes as editor

    config, page = open_currency("currencywars_strategy: default\n")
    dialog = editor.AffixSelectionDialog(page.window())
    qtbot.addWidget(dialog)
    dialog.show()
    boss, minion = dialog.boxes["首领强化"], dialog.boxes["随从强化"]
    boss.click()
    dialog.search.setText("普通敌人和精英敌人")
    assert boss.parentWidget().isHidden() and not minion.parentWidget().isHidden()
    dialog.onlySelected.click()
    assert not dialog.emptyLabel.isHidden()
    dialog.search.clear()
    assert not boss.parentWidget().isHidden() and minion.parentWidget().isHidden()
    monkeypatch.setattr(editor.MessageBox, "exec", lambda self: 0)
    dialog.strategyBox.setCurrentIndex(dialog.strategyBox.findData(HIGH_FIREFLY))
    assert dialog.strategyBox.currentData() == DEFAULT_STRATEGY and boss.isChecked()
    monkeypatch.setattr(editor.MessageBox, "exec", lambda self: 1)
    dialog.strategyBox.setCurrentIndex(dialog.strategyBox.findData(HIGH_FIREFLY))
    assert dialog.strategyBox.currentData() == HIGH_FIREFLY and not boss.isChecked()
    assert not dialog.onlySelected.isChecked()
    errors = []
    monkeypatch.setattr(editor.InfoBar, "error", lambda title, *a, **kw: errors.append(title))
    monkeypatch.setattr(config, "set_value", lambda *args: None)
    minion.click()
    dialog.yesButton.click()
    assert errors and dialog.isVisible() and minion.isChecked()
    assert config.get_value("currencywars_dangerous_affixes") == {}


def test_dangerous_affixes_description_fits_long_list_and_shrinks(open_currency, qtbot):
    from tasks.weekly.currency_wars_s2_card_catalog import S2_AFFIXES

    config, page = open_currency("currencywars_strategy: s2_herta_high\n")
    card = page.host.currencywarsAvoidAffixesCard
    page.views["advanced"].setExpanded(True)
    qtbot.waitUntil(card.isVisible)
    config.set_value("currencywars_dangerous_affixes", {HIGH_HERTA: list(S2_AFFIXES)})
    qtbot.waitUntil(lambda: "供不应求" in card.contentLabel.text())
    qtbot.waitUntil(lambda: card.contentLabel.height() >= card.contentLabel.heightForWidth(card.contentLabel.width()))
    full_height = card.height()
    config.set_value("currencywars_dangerous_affixes", {HIGH_HERTA: []})
    qtbot.waitUntil(lambda: card.height() < full_height)


@pytest.mark.parametrize("legacy", ("aglaea", "seele", "s2_anaxa"))
def test_currency_wars_old_config_requires_explicit_migration(open_currency, legacy):
    config, page = open_currency(f"currencywars_strategy: {legacy}\n")
    widget = page.host
    assert config.get_value("currencywars_strategy") == legacy
    assert not page.notice.isHidden()
    page.notice.actionButton.click()
    config._load_config()
    assert config.get_value("currencywars_strategy") == HIGH_ANAXA
    assert widget.currencywarsStrategySelectCard.comboBox.currentData() == HIGH_ANAXA
    assert page.notice.isHidden()


@pytest.mark.parametrize(("configured", "displayed"), [
    (None, DEFAULT_STRATEGY),
    (DEFAULT_STRATEGY, DEFAULT_STRATEGY),
    (HIGH_ANAXA, HIGH_ANAXA),
    (A820_ANAXA, A820_ANAXA),
    (HIGH_HERTA, HIGH_HERTA),
    (HIGH_FIREFLY, HIGH_FIREFLY),
    (HIGH_SERVAL, None),
])
def test_currency_wars_settings_lists_visible_strategies(open_currency, configured, displayed):
    config, page = open_currency(f"currencywars_strategy: {configured}\n" if configured else "{}\n")
    widget = page.host

    assert page.notice.isHidden()
    combo = widget.currencywarsStrategySelectCard.comboBox
    assert [combo.itemData(index) for index in range(combo.count())] == [DEFAULT_STRATEGY, HIGH_ANAXA, A820_ANAXA, HIGH_FIREFLY, HIGH_HERTA]
    assert combo.currentData() == displayed
    config._load_config()
    assert config.get_value("currencywars_strategy") == (configured or DEFAULT_STRATEGY)
    if displayed is None:
        assert combo.text() == tr("实验性")
        combo.setCurrentIndex(0)
        config._load_config()
        assert config.get_value("currencywars_strategy") == DEFAULT_STRATEGY


def test_currency_wars_unfinished_match_defaults_to_restart_and_saves_resume(open_currency):
    config, page = open_currency("currencywars_strategy: s2_anaxa_high\n")
    widget = page.host

    card = widget.currencywarsUnfinishedMatchCard
    assert card.parent() is widget.currencywarsStrategySelectCard.view
    combo = card.comboBox
    assert combo.currentData() == "restart"
    combo.setCurrentIndex(combo.findData("resume"))
    config._load_config(save=False)
    assert config.get_value("currencywars_unfinished_match") == "resume"


def test_currency_wars_investment_priority_defaults_to_strategy_and_saves_catalog(open_currency, qtbot):
    config, page = open_currency("currencywars_strategy: default\n")
    widget = page.host

    card = widget.currencywarsInvestmentPriorityCard
    strategy = widget.currencywarsStrategySelectCard
    assert card.parent() is strategy.view
    assert not strategy.isExpand
    collapsed_height = strategy.height()
    with qtbot.waitSignal(strategy.expandAni.finished):
        qtbot.mouseClick(strategy.card.expandButton, Qt.MouseButton.LeftButton)
    assert strategy.isExpand and strategy.height() > collapsed_height
    for child in (card, widget.currencywarsUnfinishedMatchCard):
        assert not child.visibleRegion().isEmpty()
    combo = card.comboBox
    assert combo.currentData() == "strategy"
    combo.setCurrentIndex(combo.findData("catalog"))
    config._load_config(save=False)
    assert config.get_value("currencywars_investment_priority") == "catalog"


def test_currency_wars_quick_presets(open_currency):
    config, page = open_currency(
        "currencywars_strategy: aglaea\ncurrencywars_enable: false\ncurrencywars_timestamp: 123\n"
        "currencywars_investment_priority: catalog\ncurrencywars_unfinished_match: resume\n",
    )
    widget = page.host
    preset = page.header.presetButton
    assert page.header.isAncestorOf(preset)
    assert widget.currencywarsStrategySelectCard.isHidden()
    actions = preset.menu().actions()
    expected_values = (("overclock", "lowest", DEFAULT_STRATEGY, True),
                       ("overclock", PROMOTION_CAP_DIFFICULTY, HIGH_ANAXA, False),
                       ("normal", "highest", HIGH_ANAXA, False))
    assert len(actions) == len(expected_values)
    for action, expected in zip(actions, expected_values):
        action.trigger()
        config._load_config(save=False)
        assert (
            config.get_value("currencywars_type"),
            config.get_value("currencywars_rank_difficulty"),
            config.get_value("currencywars_strategy"),
            config.get_value("currencywars_fast_mode"),
        ) == expected
        assert (
            widget.currencywarsTypeCard.comboBox.currentData(),
            widget.currencywarsRankDifficultyCard.comboBox.currentData(),
            widget.currencywarsStrategySelectCard.comboBox.currentData(),
            widget.currencywarsFastModeCard.switchButton.isChecked(),
        ) == expected
        assert page.notice.isHidden()
        assert not widget.currencywarsStrategySelectCard.isHidden()
        assert config.get_value("currencywars_enable") is False
        assert config.get_value("currencywars_timestamp") == 123
        assert config.get_value("currencywars_investment_priority") == "catalog"
        assert config.get_value("currencywars_unfinished_match") == "resume"


@pytest.mark.parametrize("removed", (HIGH_ANAXA, A820_ANAXA, HIGH_FIREFLY))
def test_missing_strategy_disappears_from_settings(open_currency, tmp_path, monkeypatch, removed):
    import shutil
    from tasks.weekly import currency_wars_catalog as registry

    installed = registry.catalog()
    for key, info in installed.items():
        if key != removed:
            shutil.copyfile(info.path, tmp_path / info.path.name)
    monkeypatch.setattr(registry, "strategy_directory", lambda: tmp_path)
    registry.catalog.cache_clear()
    try:
        expected = [key for key, info in installed.items() if info.visible and key != removed]
        _, page = open_currency(f"currencywars_strategy: {expected[-1]}\n")
        combo = page.host.currencywarsStrategySelectCard.comboBox
        assert [combo.itemData(i) for i in range(combo.count())] == expected
        assert combo.currentData() == expected[-1]
    finally:
        registry.catalog.cache_clear()
