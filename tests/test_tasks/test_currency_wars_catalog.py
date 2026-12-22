"""An installed strategy must work even when all other strategy files are absent."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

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
                assert key not in registry.LEGACY_OPENING_CHECKS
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
                assert action == model.CollectRewardsAction(verify_glow=True)
                assert strategy.mode == mode and strategy.combat_losses == []
                decisions.append([mode, strategy.cores[0], type(action).__name__])
                strategy.combat_losses.append(9)
                continue
            factory = getattr(module, "AUTONOMOUS_STRATEGY", None)
            if factory is not None:
                assert runner.autonomous_strategy.strategy_id == key
            else:
                assert runner.autonomous_strategy is None
            lineup = runner.lineup
            core = lineup.core if lineup else "那刻夏"
            slots = (model.Slot("front", 0, (740, 400), True, model.Unit(core, True, False, 2, True, 0)),
                     model.Slot("back", 0, (740, 670), False), model.Slot("bench", 0, (740, 910), False))
            board = model.Board("2-5", 56, 78, 1, 2, 6, (4, 28), slots, lineup, "3-9")
            offers = (model.Offer(core, 2, (400, 400), 0, True),
                      model.Offer("白露", 2, (620, 400), 1, False, True))
            purchase = shop_rules.shop_purchase(board, offers, experience_price=4)
            equipment = gear.EquipmentOption(slots[0], gear.Equipment("反重力皮靴"), ())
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


def test_firefly_alone_loads_autonomous_strategy_in_both_modes(tmp_path):
    key = registry.HIGH_FIREFLY
    shutil.copyfile(registry.strategy_directory() / f"{key}.py", tmp_path / f"{key}.py")
    assert _run_probe(tmp_path) == {key: [[mode, "流萤", "CollectRewardsAction"]
                                         for mode in ("overclock", "normal")]}


def test_one_new_strategy_supplies_its_own_decisions(tmp_path):
    plugin = tmp_path / "standalone.py"
    plugin.write_text(
        'from tasks.weekly.currency_wars_driver import Lineup\n'
        'from tasks.weekly.currency_wars_strategies._workflow import StrategyRunner\n'
        'RUNNER = StrategyRunner\n'
        'DISPLAY_NAME = "单独安装"\n'
        'LINEUP = Lineup(("流萤",), ("流萤",), (), (), frozenset())\n'
        'def shop_purchase(board, offers, **kwargs):\n    return offers[1]\n'
        'def should_refresh(board, price, refreshes, **kwargs):\n    return True\n',
        encoding="utf-8",
    )
    result = _run_probe(tmp_path)
    assert set(result) == {"standalone"}
    assert all(mode[4] == "白露" and mode[6] for mode in result["standalone"])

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


def test_original_lineup_runners_own_their_plans_and_board_rules():
    for key in ("s2_anaxa_high", "s2_serval_hanya"):
        module = registry.load_strategy(key)
        runner = module.RUNNER()
        assert runner.shop_rules is runner.formation is module
        assert runner._equipment_order is module.equipment_order
        for operation in ("_prepare", "_finish_preparation", "_play_step", "_shop", "_equip_team", "_choice_option", "_halo"):
            assert getattr(runner, operation).__module__ == module.__name__
        for decision in ("shop_purchase", "should_refresh", "should_buy_exp", "deployment", "equipment_order"):
            assert getattr(module, decision).__module__ == module.__name__
