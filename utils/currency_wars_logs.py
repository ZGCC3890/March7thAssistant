"""按实际货币战争开局保留近五盘，包括跨进程续局的日志。"""

from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile

from utils.runs import effective_status, is_valid_run_id


STAMP = re.compile(rb"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d{3} \| ")
RANK = re.compile("已确认[^|\\r\\n]{1,16}博弈，敌人难度 \\d+".encode())
ENTERED = "货币战争新局已进入".encode()
START = re.compile("货币战争第 \\d+ 局".encode())
DAILY = re.compile(r"\d{4}-\d\d-\d\d\.log")
MATCH_TASKS = {"currencywars", "currencywarsloop", "currencywarstemp"}


def _trim(path, original, remaining):
    if remaining == original:
        return False
    if not remaining:
        path.unlink()
        return True
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        temp.write(remaining)
    try:
        if path.read_bytes() != original:
            return False
        try:
            os.replace(name, path)
        except PermissionError:
            # Windows 的追加写句柄仍打开时保留文件身份；日志处理器下一次写入会追加到新的末尾。
            with path.open("r+b") as stream:
                if stream.read() != original:
                    return False
                stream.seek(0)
                stream.write(remaining)
                stream.truncate()
        return True
    finally:
        name.unlink(missing_ok=True)


def prune_match_logs(root=Path("logs")):
    root = Path(root)
    if not root.is_dir():
        return None
    run_dir = root / "runs"
    files = {}
    daily = [p for p in root.iterdir() if DAILY.fullmatch(p.name)]
    runs = {}
    for meta in run_dir.glob("*.json"):
        if not is_valid_run_id(meta.stem):
            continue
        try:
            record = json.loads(meta.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if record.get("task") in MATCH_TASKS:
            runs[meta.with_suffix(".log")] = record
    starts = {}
    for path in [*daily, *runs]:
        if not path.is_file():
            continue
        data = path.read_bytes()
        files[path] = data
        pending = None
        rank_stamp = None
        for line in data.splitlines():
            m = STAMP.match(line)
            if not m:
                continue
            stamp = m[1]
            if START.search(line):
                pending = stamp
                rank_stamp = None
            if RANK.search(line):
                rank_stamp = stamp
                starts[stamp] = min(starts.get(stamp, stamp), pending or stamp)
                pending = None
            elif ENTERED in line:
                if rank_stamp is None:
                    starts[stamp] = min(starts.get(stamp, stamp), pending or stamp)
                rank_stamp = pending = None
    if len(starts) < 5:
        return None
    cutoff = starts[sorted(starts)[-5]]
    removed = 0
    old_messages = set()
    for path, data in files.items():
        if path not in runs:
            continue
        keep = []
        recent = False
        for line in data.splitlines(keepends=True):
            m = STAMP.match(line)
            if m:
                recent = m[1] >= cutoff
                if not recent:
                    old_messages.add((m[1], line[m.end():].rstrip()))
            if recent:
                keep.append(line)
        if not any(STAMP.match(line) and STAMP.match(line)[1] < cutoff for line in data.splitlines()):
            continue
        if not keep and effective_status(runs[path]) == "running":
            continue
        if _trim(path, data, b"".join(keep)):
            removed += 1
            if not keep:
                for suffix in (".json", ".control", ".control.state"):
                    path.with_suffix(suffix).unlink(missing_ok=True)
    for path in daily:
        data = files[path]
        keep = []
        drop = False
        in_match = False
        for line in data.splitlines(keepends=True):
            if "开始运行".encode() in line:
                in_match = False
            m = STAMP.match(line)
            if m:
                if START.search(line) or RANK.search(line) or ENTERED in line or "接管当前货币战争对局".encode() in line:
                    in_match = True
                drop = m[1] < cutoff and (in_match or (m[1], line[m.end():].rstrip()) in old_messages)
                if "已离开货币战争对局，整局结果".encode() in line:
                    in_match = False
            if not drop:
                keep.append(line)
        # 仅剩启动横幅时清除整份旧日志。
        if len(keep) < len(data.splitlines()) and not any(STAMP.match(line) for line in keep):
            keep.clear()
        removed += int(_trim(path, data, b"".join(keep)))
    boundary = datetime.strptime(cutoff.decode(), "%Y-%m-%d %H:%M:%S").strftime("%Y%m%d-%H%M%S")
    for path in (root / "currencywars-results").glob("*.png"):
        if re.fullmatch(r"\d{8}-\d{6}-\d{6}(?:-rank)?\.png", path.name) and path.name[:15] < boundary:
            path.unlink()
            removed += 1
    error_dir = root / "screenshots"
    for _, message in old_messages:
        saved = re.search(rb"logs[\\\\/]screenshots[\\\\/](error_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d\.png)$", message)
        if saved:
            image = error_dir / saved[1].decode("ascii")
            if image.is_file() and not image.is_symlink():
                image.unlink()
                removed += 1
    return cutoff.decode(), removed
