"""随桌面发行版提供可单独安装、移除的货币战争策略源文件。"""
from pathlib import Path
from shutil import copy2


def stage_strategies(project, distribution):
    relative = Path("tasks/weekly/currency_wars_strategies")
    destination = Path(distribution) / relative
    destination.mkdir(parents=True, exist_ok=True)
    for source in (Path(project) / relative).glob("[!_]*.py"):
        copy2(source, destination / source.name)
