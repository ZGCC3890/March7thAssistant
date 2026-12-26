"""An installed strategy must work even when all other strategy files are absent."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
from unittest.mock import patch

from tasks.weekly import currency_wars_catalog as registry


def _probe(directory):
    # Point the fresh interpreter at an actual subset of the shipped files before importing the app.
    registry.strategy_directory = lambda: Path(directory)
    from module.search.setting_text import CHOICES
    from tasks.weekly import currency_wars as engine
    from tasks.weekly import currency_wars_driver as model
    from tasks.weekly.currency_wars_strategies import _formation as formation
    from tasks.weekly.currency_wars_strategies import _shop as shop_rules
    from tasks.weekly.currency_wars_strategies import _equipment as gear

    installed = registry.catalog()
    assert set(CHOICES["currencywars_strategy"]) == set(installed)
    assert all(f"tasks.weekly.currency_wars_strategies.{key}" not in sys.modules for key in installed)
    result = {}
    get_value = engine.cfg.get_value
    for key in installed:
        with patch.object(engine.cfg, "get_value", side_effect=lambda name, *args: (
                key if name == "currencywars_strategy" else get_value(name, *args))):
            runner = engine.selected_runner()()
        module = registry.load_strategy(key)
        assert type(runner) is module.RUNNER
        runner.configured_strategy = key
        decisions = []
        for mode in ("overclock", "normal"):
            runner.mode = mode
            runner._set_strategy_for_mode(mode)
            if key == registry.HIGH_FIREFLY:
                assert not hasattr(registry, "LEGACY_OPENING_CHECKS")
                assert "AUTONOMOUS_STRATEGY" in installed[key].attributes
                assert module.RUNNER is module.FireflyRunner
                assert module.AUTONOMOUS_STRATEGY is module.FireflyAutonomousStrategy
                assert runner.lineup is runner.equipment_focus is None
                assert runner.verify_opening_cards
                runner._reset_match_state()
                strategy = runner.autonomous_strategy
                assert type(strategy) is module.FireflyAutonomousStrategy and strategy.strategy_id == key
                board = model.Board("1-1", 0, 100, 0, 1, 1, None, ())
                action = strategy.decide_prep(model.PrepSnapshot(board, mode, has_uncollected_rewards=True))
                assert action == model.CollectRewardsAction()
                assert strategy.mode == mode and strategy.combat_losses == []
                decisions.append([mode, strategy.cores[0], type(action).__name__])
                strategy.combat_losses.append(9)
                continue
            factory = getattr(module, "AUTONOMOUS_STRATEGY", None)
            if factory is not None:
                assert runner.autonomous_strategy.strategy_id == key
            else:
                assert runner.autonomous_strategy is None
            if key == registry.DEFAULT_STRATEGY:
                assert runner.anonymous_slots and runner.frame_options.anonymous_slots and not runner.review_names
                slots = (model.Slot("front", 0, (740, 400), False), model.Slot("bench", 0, (740, 910), False))
                board = model.Board("1-1", 1, 100, 0, 1, 1, None, slots)
                decision = runner.autonomous_strategy.decide_prep(model.PrepSnapshot(board, mode, advance_text="出战"))
                assert decision == model.OpenShopAction()
                decisions.append([mode, "default", type(decision).__name__])
                continue
            lineup = runner.lineup
            core = lineup.core if lineup else "那刻夏"
            slots = (model.Slot("front", 0, (740, 400), True, model.Unit(core, True, False, 2, True, 0)),
                     model.Slot("back", 0, (740, 670), False), model.Slot("bench", 0, (740, 910), False))
            board = model.Board("2-5", 56, 78, 1, 2, 6, (4, 28), slots, lineup, "3-9")
            if key == registry.A820_ANAXA:
                runner._set_strategy_for_mode(mode, confirmed=True)
                policy = runner.autonomous_strategy
                assert runner.verify_saved_mode and policy.lineup is lineup
                assert isinstance(policy, module.AnaxaA820Strategy if mode == "normal" else module.AnaxaServalPolicy)
                prep = model.PrepSnapshot(board, mode, has_uncollected_rewards=True)
                assert policy.decide_prep(prep) == model.CollectRewardsAction("box")
                assert policy.decide_shop(model.ShopSnapshot(board, None, ())) == model.CloseShopAction()
                assert not any(callable(value) for value in vars(module.RUNNER).values())
                for name in ("_use_autonomous_consumable", "_submit_autonomous_dialog", "_run_autonomous_inventory_equip",
                             "_drag_pair", "_refresh_halo", "_play_step"):
                    assert getattr(runner, name).__module__.rsplit(".", 1)[-1] in ("_workflow", "_actions", "_autonomous")
                if mode == "normal":
                    parts = ("红钻", "生命之花")
                    cells = tuple(model.InventoryCell((1844, 248 + 77 * i), True, n) for i, n in enumerate(parts))
                    action = policy.decide_inventory_equip(model.InventoryEquipSnapshot(board, parts, inventory_cells=cells))
                    assert action.result == model.DREAM_EMBLEM and action.require_exact_product
                    reward = model.DialogSnapshot(model.Page.CHOICE, model.FORTUNE_TOKEN, "3-7", resuming=True,
                                                  cards=(model.DialogCard(0, "胜利之旗"),))
                    assert policy.decide_dialog(reward) == model.SelectDialogIndicesAction((0,), verify_inventory_gain=True)
                for other in (registry.HIGH_ANAXA, registry.HIGH_SERVAL):
                    if other not in installed:
                        assert f"tasks.weekly.currency_wars_strategies.{other}" not in sys.modules
            if key in (registry.HIGH_ANAXA, registry.HIGH_SERVAL):
                runner._reset_match_state()
                assert registry.resolve_strategy(key) == key
                assert not installed[key].visible
                policy = runner.autonomous_strategy
                assert policy.lineup is module.LINEUP and policy.cores == (core,)
                prep = model.PrepSnapshot(board, mode, has_uncollected_rewards=True)
                assert policy.decide_prep(prep) == model.CollectRewardsAction("box")
                if key == registry.HIGH_SERVAL and registry.HIGH_ANAXA not in installed:
                    assert "tasks.weekly.currency_wars_strategies.s2_anaxa_high" not in sys.modules
            offers = (model.Offer(core, 2, (400, 400), 0, True),
                      model.Offer("白露", 2, (620, 400), 1, False, True))
            purchase = shop_rules.shop_purchase(board, offers, experience_price=4)
            equipment = model.EquipmentOption(slots[0], model.Equipment("反重力皮靴"), ())
            decisions.append([mode, core, tuple(lineup.front) if lineup else (),
                              sorted(runner.equipment_focus or ()), purchase.name if purchase else None,
                              shop_rules.should_buy_exp(board, 4), shop_rules.should_refresh(board, 2, 0, experience_price=4),
                              [(s.zone, s.index, d.zone, d.index) for s, d in formation.deployment(board)],
                              len(gear.equipment_order(board, (equipment,)))])
        result[key] = decisions
    print(json.dumps(result, ensure_ascii=True))


def _run_probe(directory):
    code = "import runpy,sys;runpy.run_path(sys.argv[1])['_probe'](sys.argv[2])"
    completed = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(Path(__file__)), str(directory)],
                               cwd=Path(__file__).resolve().parents[2], capture_output=True,
                               encoding="utf-8", timeout=55)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.splitlines()[-1])


def test_removing_any_strategy_only_removes_its_choice(tmp_path):
    source = registry.strategy_directory()
    reference = _run_probe(source)
    for missing in reference:
        remaining = reference.keys() - {missing}
        directory = tmp_path / f"without_{missing}"
        directory.mkdir()
        for key in remaining:
            shutil.copyfile(source / f"{key}.py", directory / f"{key}.py")
        assert _run_probe(directory) == {key: reference[key] for key in remaining}


@pytest.mark.parametrize("key", [registry.DEFAULT_STRATEGY, registry.HIGH_HERTA, registry.HIGH_ANAXA])
def test_single_builtin_loads_both_modes_without_other_strategy_files(tmp_path, key):
    shutil.copyfile(registry.strategy_directory() / f"{key}.py", tmp_path / f"{key}.py")
    result = _run_probe(tmp_path)
    assert set(result) == {key}
    assert [row[0] for row in result[key]] == ["overclock", "normal"]


def test_firefly_alone_loads_autonomous_strategy_in_both_modes(tmp_path):
    key = registry.HIGH_FIREFLY
    shutil.copyfile(registry.strategy_directory() / f"{key}.py", tmp_path / f"{key}.py")
    assert _run_probe(tmp_path) == {key: [[mode, "流萤", "CollectRewardsAction"]
                                         for mode in ("overclock", "normal")]}


def test_a820_alone_binds_both_policies_in_a_fresh_interpreter(tmp_path):
    key = registry.A820_ANAXA
    shutil.copyfile(registry.strategy_directory() / f"{key}.py", tmp_path / f"{key}.py")
    result = _run_probe(tmp_path)
    assert set(result) == {key}
    assert [row[:2] for row in result[key]] == [[mode, "那刻夏"] for mode in ("overclock", "normal")]


def test_serval_alone_loads_hidden_strategy_in_both_modes(tmp_path):
    key = registry.HIGH_SERVAL
    shutil.copyfile(registry.strategy_directory() / f"{key}.py", tmp_path / f"{key}.py")
    result = _run_probe(tmp_path)
    assert set(result) == {key}
    assert [row[:2] for row in result[key]] == [[mode, "希露瓦"] for mode in ("overclock", "normal")]


@pytest.mark.parametrize("spec", ["March7th Assistant.spec", "March7th Launcher.spec"])
def test_shared_lineup_policy_is_packaged_with_the_application(spec):
    source = (Path(__file__).resolve().parents[2] / spec).read_text(encoding="utf-8-sig")
    hidden = next(node.value for node in ast.walk(ast.parse(source))
                  if isinstance(node, ast.keyword) and node.arg == "hiddenimports")
    modules = ast.literal_eval(hidden)
    assert "dynamic_guide" in modules
    for name in ("_anaxa_serval_policy", "_default_policy", "_guide_policy", "_guide_strategy",
                 "_s2_policy", "_scored_choices", "_autonomous", "_workflow"):
        assert f"tasks.weekly.currency_wars_strategies.{name}" in modules


def test_packaging_stages_only_public_strategies(tmp_path):
    from tools.package_currency_wars import stage_strategies

    project = Path(__file__).resolve().parents[2]
    stage_strategies(project, tmp_path)
    relative = Path("tasks/weekly/currency_wars_strategies")
    staged = tmp_path / relative
    expected = {registry.DEFAULT_STRATEGY, registry.HIGH_ANAXA, registry.HIGH_SERVAL,
                registry.A820_ANAXA, registry.HIGH_HERTA, registry.HIGH_FIREFLY}
    assert {f.name for f in staged.iterdir()} == {f"{key}.py" for key in expected}
    assert set(registry.discover(staged)) == expected
    for file in staged.iterdir():
        assert file.read_bytes() == (project / relative / file.name).read_bytes()


def test_one_new_strategy_supplies_its_own_decisions(tmp_path):
    plugin = tmp_path / "standalone.py"
    plugin.write_text(
        'from tasks.weekly.currency_wars_driver import Board, Lineup\n'
        'from tasks.weekly.currency_wars_strategies._workflow import StrategyRunner\n'
        'RUNNER = StrategyRunner\n'
        'DISPLAY_NAME = "单独安装"\n'
        'LINEUP = Lineup(("流萤",), ("流萤",), (), (), frozenset())\n'
        'MODE_PROFILES = {"overclock": ("插件", Lineup(("流萤",), (), (), (), frozenset(), strategy_id="standalone"), None)}\n'
        'class CustomBoard(Board):\n    preferred = 1\n'
        'BOARD_TYPE = CustomBoard\n'
        'def shop_purchase(board, offers, **kwargs):\n    return offers[board.preferred]\n'
        'def deployment(board, *, overflow=False):\n    return ()\n'
        'def equipment_order(board, options, *, inventory=None):\n    return ()\n'
        'def should_refresh(board, price, refreshes, **kwargs):\n    return True\n',
        encoding="utf-8",
    )
    result = _run_probe(tmp_path)
    assert set(result) == {"standalone"}
    assert all(mode[4] == "白露" and mode[6] and mode[7:] == [[], 0] for mode in result["standalone"])


@pytest.mark.parametrize("key", ("default", "s2_serval_hanya", "s2_anaxa_high", "s2_anaxa_a820",
                                 "s2_herta_high", "s2_firefly_hanya"))
def test_task_entry_uses_selected_module_for_start_resume_weekly_and_loop(monkeypatch, key):
    from tasks.weekly import currency_wars as entry

    selected = registry.load_strategy(key)
    get_value = entry.cfg.get_value
    monkeypatch.setattr(entry.cfg, "get_value", lambda name, *args: key if name == "currencywars_strategy" else get_value(name, *args))
    calls = []
    monkeypatch.setattr(selected.RUNNER, "start", lambda self, **kwargs: calls.append((self, kwargs)) or True)
    task = entry.CurrencyWars()
    for options in ({}, {"resume": True}, {"weekly": True}, {"loop": True}, {"loop": True}):
        assert task.start(**options)
        runner, received = calls[-1]
        assert type(runner) is selected.RUNNER
        assert runner is calls[0][0]
        assert received == {"resume": False, "weekly": False, "loop": False} | options


def test_hidden_anaxa_is_still_loadable_but_not_advertised_in_settings_search():
    from module.search import _entries
    from module.localization import tr

    assert registry.resolve_strategy(registry.HIGH_ANAXA) == registry.HIGH_ANAXA
    entry = next(e for e in _entries(()) if e.setting and e.setting.id == "currencywars_strategy")
    assert tr(registry.STRATEGY_NAMES[registry.HIGH_ANAXA]) not in entry.result.description
    assert tr(registry.STRATEGY_NAMES[registry.A820_ANAXA]) in entry.result.description


def test_original_lineup_runners_use_common_executor():
    from tasks.weekly.currency_wars_strategies import _autonomous, _anaxa_serval_policy as shared

    for key in (registry.HIGH_ANAXA, registry.HIGH_SERVAL):
        module = registry.load_strategy(key)
        runner = module.RUNNER()
        assert isinstance(runner, _autonomous.AutonomousRunner)
        assert not any(callable(v) for v in vars(module.RUNNER).values())
        assert runner._play_step.__module__ == _autonomous.__name__
        runner.configured_strategy = key
        runner._set_strategy_for_mode("normal")
        policy = runner.autonomous_strategy
        assert isinstance(policy, shared.AnaxaServalPolicy)
        assert policy.lineup is module.LINEUP
        assert policy.strategy_id == key
        assert policy.equipment_focus == module.EQUIPMENT_FOCUS
        for decision in ("decide_prep", "decide_shop", "decide_recommendation", "decide_halo_target", "decide_dialog"):
            assert getattr(policy, decision).__module__ == shared.__name__


@pytest.mark.parametrize("key", (registry.DEFAULT_STRATEGY, registry.HIGH_ANAXA, registry.HIGH_SERVAL,
                                 registry.A820_ANAXA, registry.HIGH_HERTA, registry.HIGH_FIREFLY))
def test_builtin_pages_always_use_the_autonomous_executor(monkeypatch, key):
    from tasks.weekly.currency_wars_driver import Page

    runner = registry.load_strategy(key).RUNNER()
    runner.configured_strategy = key
    monkeypatch.setattr(runner, "_observe_battle_progress", lambda frame: None)
    routes = {Page.BOARD: "_run_autonomous_prepare", Page.BENCH_FULL: "_run_autonomous_overflow",
              Page.HALO: "_run_autonomous_halo", Page.CHOICE: "_run_autonomous_dialog"}
    for page, handler in routes.items():
        monkeypatch.setattr(runner, handler, lambda frame, expected=page, **kwargs: expected)
    for mode in ("normal", "overclock"):
        runner.mode = mode
        runner._set_strategy_for_mode(mode, confirmed=True)
        assert runner.autonomous_strategy.strategy_id == key
        for page in routes:
            assert runner._play_step(SimpleNamespace(page=page, stage="1-1", choice="投资环境")) == page
