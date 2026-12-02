"""An installed strategy must work even when all other strategy files are absent."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

from tasks.weekly import currency_wars_catalog as registry


def _probe(directory):
    # Point the fresh interpreter at an actual subset of the shipped files before importing the app.
    registry.strategy_directory = lambda: Path(directory)
    from module.search.setting_text import CHOICES
    from tasks.weekly import currency_wars as engine
    from tasks.weekly import currency_wars_strategy as rules
    from tasks.weekly import currency_wars_equipment as gear

    installed = registry.catalog()
    assert set(CHOICES["currencywars_strategy"]) == set(installed)
    assert not any(name.startswith("march7th_currency_strategy_") for name in sys.modules)
    result = {}
    for key in installed:
        with patch.object(engine.cfg, "get_value", return_value=key):
            runner = engine.CurrencyWars()
        module = registry.load_strategy(key)
        assert type(runner) is getattr(module, "RUNNER", engine.CurrencyWars)
        runner.configured_strategy = key
        decisions = []
        for mode in ("overclock", "normal"):
            runner._set_strategy_for_mode(mode)
            factory = getattr(module, "AUTONOMOUS_STRATEGY", None)
            if factory is not None:
                assert runner.autonomous_strategy.strategy_id == key
            else:
                assert runner.autonomous_strategy is None
            lineup = runner.lineup
            core = lineup.core if lineup else "那刻夏"
            slots = (rules.Slot("front", 0, (740, 400), True, rules.Unit(core, True, False, 2, True, 0)),
                     rules.Slot("back", 0, (740, 670), False), rules.Slot("bench", 0, (740, 910), False))
            board = rules.Board("2-5", 56, 78, 1, 2, 6, (4, 28), slots, lineup, "3-9")
            offers = (rules.Offer(core, 2, (400, 400), 0, True),
                      rules.Offer("白露", 2, (620, 400), 1, False, True))
            purchase = rules.shop_purchase(board, offers, experience_price=4)
            equipment = gear.EquipmentOption(slots[0], gear.Equipment("反重力皮靴"), ())
            decisions.append([mode, core, tuple(lineup.front) if lineup else (),
                              sorted(runner.equipment_focus or ()), purchase.name if purchase else None,
                              rules.should_buy_exp(board, 4), rules.should_refresh(board, 2, 0, experience_price=4),
                              [(s.zone, s.index, d.zone, d.index) for s, d in rules.deployment(board)],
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


def test_one_new_strategy_supplies_its_own_decisions(tmp_path):
    plugin = tmp_path / "standalone.py"
    plugin.write_text(
        'from tasks.weekly.currency_wars_strategy import Lineup\n'
        'DISPLAY_NAME = "单独安装"\n'
        'LINEUP = Lineup(("流萤",), ("流萤",), (), (), frozenset())\n'
        'def shop_purchase(board, offers, **kwargs):\n    return offers[1]\n'
        'def should_refresh(board, price, refreshes, **kwargs):\n    return True\n',
        encoding="utf-8",
    )
    result = _run_probe(tmp_path)
    assert set(result) == {"standalone"}
    assert all(mode[4] == "白露" and mode[6] for mode in result["standalone"])
