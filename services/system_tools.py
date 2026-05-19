"""macOS system tools for the voice agent.

Tools:
  - list_directory: List folder contents with sizes, types, dates
  - read_file: Read text file contents
  - organize_folder: Sort files into subfolders by type
  - get_browser_tabs: Get all open tabs across browsers (title, URL, app)
  - get_running_processes: List running processes with CPU/memory usage
  - system_info: Battery, CPU, memory, disk usage
"""

import asyncio
import os
import subprocess
import time
from pathlib import Path

from loguru import logger


# ── File System ──────────────────────────────────────────────────────────────

def _human_size(size_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size_bytes) < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def _file_type_category(suffix: str) -> str:
    categories = {
        "documents": {".pdf", ".doc", ".docx", ".txt", ".rtf", ".odt", ".pages", ".md", ".csv", ".xlsx", ".xls", ".pptx", ".ppt"},
        "images": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".svg", ".webp", ".heic", ".tiff", ".ico", ".raw"},
        "videos": {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".webm", ".m4v"},
        "audio": {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".wma", ".aiff"},
        "archives": {".zip", ".tar", ".gz", ".rar", ".7z", ".bz2", ".xz", ".dmg", ".iso"},
        "code": {".py", ".js", ".ts", ".html", ".css", ".json", ".xml", ".yaml", ".yml", ".sh", ".rb", ".go", ".rs", ".c", ".cpp", ".h", ".java", ".swift"},
        "apps": {".app", ".pkg", ".deb", ".rpm"},
    }
    s = suffix.lower()
    for cat, exts in categories.items():
        if s in exts:
            return cat
    return "other"


async def list_directory(path: str, show_hidden: bool = False) -> dict:
    """List contents of a directory with file details."""
    logger.info(f"Listing directory: {path}")
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return {"status": "error", "error": f"Path does not exist: {path}"}
        if not p.is_dir():
            return {"status": "error", "error": f"Not a directory: {path}"}

        items = []
        total_size = 0
        type_counts: dict[str, int] = {}

        for entry in sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name.lower())):
            if not show_hidden and entry.name.startswith("."):
                continue

            try:
                stat = entry.stat()
                is_dir = entry.is_dir()
                size = stat.st_size if not is_dir else 0
                modified = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))

                if is_dir:
                    child_count = sum(1 for _ in entry.iterdir()) if entry.is_dir() else 0
                    items.append({
                        "name": entry.name,
                        "type": "folder",
                        "children": child_count,
                        "modified": modified,
                    })
                    type_counts["folders"] = type_counts.get("folders", 0) + 1
                else:
                    category = _file_type_category(entry.suffix)
                    total_size += size
                    items.append({
                        "name": entry.name,
                        "type": category,
                        "size": _human_size(size),
                        "modified": modified,
                    })
                    type_counts[category] = type_counts.get(category, 0) + 1
            except PermissionError:
                items.append({"name": entry.name, "type": "permission_denied"})

        return {
            "status": "ok",
            "path": str(p),
            "total_items": len(items),
            "total_size": _human_size(total_size),
            "type_summary": type_counts,
            "items": items[:100],
        }
    except Exception as e:
        logger.error(f"list_directory failed: {e}")
        return {"status": "error", "error": str(e)}


async def read_file(path: str) -> dict:
    """Read text contents of a file."""
    logger.info(f"Reading file: {path}")
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return {"status": "error", "error": f"File does not exist: {path}"}
        if not p.is_file():
            return {"status": "error", "error": f"Not a file: {path}"}

        size = p.stat().st_size
        if size > 100_000:
            return {
                "status": "too_large",
                "path": str(p),
                "size": _human_size(size),
                "hint": "File is too large to read fully. It's a large file.",
            }

        try:
            content = p.read_text(errors="replace")
        except UnicodeDecodeError:
            return {
                "status": "binary",
                "path": str(p),
                "size": _human_size(size),
                "hint": "This is a binary file and cannot be read as text.",
            }

        return {
            "status": "ok",
            "path": str(p),
            "size": _human_size(size),
            "content": content[:5000],
            "truncated": len(content) > 5000,
        }
    except Exception as e:
        logger.error(f"read_file failed: {e}")
        return {"status": "error", "error": str(e)}


async def organize_folder(path: str, dry_run: bool = True) -> dict:
    """Sort files in a folder into subfolders by type category.

    Returns a plan when dry_run=True, executes when dry_run=False.
    """
    logger.info(f"Organize folder: {path} (dry_run={dry_run})")
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_dir():
            return {"status": "error", "error": f"Not a valid directory: {path}"}

        plan: dict[str, list[str]] = {}

        for entry in p.iterdir():
            if entry.name.startswith(".") or entry.is_dir():
                continue

            category = _file_type_category(entry.suffix)
            if category == "other" and not entry.suffix:
                continue

            plan.setdefault(category, []).append(entry.name)

        if not plan:
            return {"status": "ok", "message": "No files to organize.", "plan": {}}

        if dry_run:
            return {
                "status": "plan",
                "path": str(p),
                "plan": plan,
                "total_files": sum(len(files) for files in plan.values()),
                "message": "This is a preview. Call with dry_run=false to execute.",
            }

        moved = {}
        for category, files in plan.items():
            dest = p / category.capitalize()
            dest.mkdir(exist_ok=True)
            moved_files = []
            for fname in files:
                src = p / fname
                dst = dest / fname
                if dst.exists():
                    base = dst.stem
                    ext = dst.suffix
                    dst = dest / f"{base}_{int(time.time())}{ext}"
                src.rename(dst)
                moved_files.append(fname)
            moved[category] = moved_files

        return {
            "status": "ok",
            "path": str(p),
            "organized": moved,
            "total_moved": sum(len(files) for files in moved.values()),
        }
    except Exception as e:
        logger.error(f"organize_folder failed: {e}")
        return {"status": "error", "error": str(e)}


# ── Browser Tabs ─────────────────────────────────────────────────────────────

def _run_osascript(script: str) -> str | None:
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, Exception):
        pass
    return None


async def get_browser_tabs() -> dict:
    """Get all open tabs across Safari, Chrome, Arc, and Firefox."""
    logger.info("Getting browser tabs")

    browsers = []

    # Safari
    safari_script = '''
    tell application "System Events"
        if exists process "Safari" then
            tell application "Safari"
                set tabList to {}
                repeat with w in windows
                    repeat with t in tabs of w
                        set end of tabList to (name of t) & "|||" & (URL of t)
                    end repeat
                end repeat
                return tabList
            end tell
        end if
    end tell
    return {}
    '''
    safari_result = await asyncio.to_thread(_run_osascript, safari_script)
    if safari_result and safari_result != "{}":
        tabs = []
        for entry in safari_result.split(", "):
            parts = entry.strip().split("|||")
            if len(parts) == 2:
                tabs.append({"title": parts[0].strip(), "url": parts[1].strip()})
        if tabs:
            browsers.append({"app": "Safari", "tab_count": len(tabs), "tabs": tabs})

    # Google Chrome
    chrome_script = '''
    tell application "System Events"
        if exists process "Google Chrome" then
            tell application "Google Chrome"
                set tabList to {}
                repeat with w in windows
                    repeat with t in tabs of w
                        set end of tabList to (title of t) & "|||" & (URL of t)
                    end repeat
                end repeat
                return tabList
            end tell
        end if
    end tell
    return {}
    '''
    chrome_result = await asyncio.to_thread(_run_osascript, chrome_script)
    if chrome_result and chrome_result != "{}":
        tabs = []
        for entry in chrome_result.split(", "):
            parts = entry.strip().split("|||")
            if len(parts) == 2:
                tabs.append({"title": parts[0].strip(), "url": parts[1].strip()})
        if tabs:
            browsers.append({"app": "Google Chrome", "tab_count": len(tabs), "tabs": tabs})

    # Arc
    arc_script = '''
    tell application "System Events"
        if exists process "Arc" then
            tell application "Arc"
                set tabList to {}
                repeat with w in windows
                    repeat with t in tabs of w
                        set end of tabList to (title of t) & "|||" & (URL of t)
                    end repeat
                end repeat
                return tabList
            end tell
        end if
    end tell
    return {}
    '''
    arc_result = await asyncio.to_thread(_run_osascript, arc_script)
    if arc_result and arc_result != "{}":
        tabs = []
        for entry in arc_result.split(", "):
            parts = entry.strip().split("|||")
            if len(parts) == 2:
                tabs.append({"title": parts[0].strip(), "url": parts[1].strip()})
        if tabs:
            browsers.append({"app": "Arc", "tab_count": len(tabs), "tabs": tabs})

    total_tabs = sum(b["tab_count"] for b in browsers)

    if not browsers:
        return {"status": "ok", "total_tabs": 0, "message": "No browser tabs found or no supported browser is running."}

    return {
        "status": "ok",
        "total_tabs": total_tabs,
        "browsers": browsers,
    }


# ── Processes ────────────────────────────────────────────────────────────────

async def get_running_processes(top_n: int = 20) -> dict:
    """Get top running processes sorted by CPU usage."""
    logger.info("Getting running processes")
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ["ps", "-eo", "pid,pcpu,pmem,rss,comm", "-r"],
            capture_output=True, text=True, timeout=5,
        )

        lines = result.stdout.strip().splitlines()
        if len(lines) < 2:
            return {"status": "error", "error": "No process data"}

        processes = []
        for line in lines[1:top_n + 1]:
            parts = line.split(None, 4)
            if len(parts) >= 5:
                rss_kb = int(parts[3])
                processes.append({
                    "pid": parts[0],
                    "cpu": f"{parts[1]}%",
                    "memory": f"{parts[2]}%",
                    "memory_mb": f"{rss_kb / 1024:.0f} MB",
                    "name": parts[4].split("/")[-1],
                })

        return {
            "status": "ok",
            "total_shown": len(processes),
            "processes": processes,
        }
    except Exception as e:
        logger.error(f"get_running_processes failed: {e}")
        return {"status": "error", "error": str(e)}


# ── System Info ──────────────────────────────────────────────────────────────

async def get_system_info() -> dict:
    """Get battery, CPU, memory, and disk usage."""
    logger.info("Getting system info")
    info = {}

    try:
        batt = await asyncio.to_thread(
            subprocess.run, ["pmset", "-g", "batt"],
            capture_output=True, text=True, timeout=5,
        )
        for line in batt.stdout.splitlines():
            if "%" in line:
                import re
                match = re.search(r"(\d+)%;\s*(\w+)", line)
                if match:
                    info["battery_percent"] = int(match.group(1))
                    info["battery_state"] = match.group(2)
    except Exception:
        pass

    try:
        vm = await asyncio.to_thread(
            subprocess.run, ["vm_stat"],
            capture_output=True, text=True, timeout=5,
        )
        pages = {}
        for line in vm.stdout.splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                val = val.strip().rstrip(".")
                if val.isdigit():
                    pages[key.strip()] = int(val)

        page_size = 16384
        free = pages.get("Pages free", 0) * page_size
        active = pages.get("Pages active", 0) * page_size
        inactive = pages.get("Pages inactive", 0) * page_size
        wired = pages.get("Pages wired down", 0) * page_size
        used = active + wired
        total = free + active + inactive + wired

        info["memory_used"] = _human_size(used)
        info["memory_total"] = _human_size(total)
    except Exception:
        pass

    try:
        df = await asyncio.to_thread(
            subprocess.run, ["df", "-h", "/"],
            capture_output=True, text=True, timeout=5,
        )
        lines = df.stdout.strip().splitlines()
        if len(lines) >= 2:
            parts = lines[1].split()
            if len(parts) >= 5:
                info["disk_total"] = parts[1]
                info["disk_used"] = parts[2]
                info["disk_available"] = parts[3]
                info["disk_usage"] = parts[4]
    except Exception:
        pass

    try:
        uptime = await asyncio.to_thread(
            subprocess.run, ["uptime"],
            capture_output=True, text=True, timeout=5,
        )
        info["uptime"] = uptime.stdout.strip()
    except Exception:
        pass

    return {"status": "ok", **info}
