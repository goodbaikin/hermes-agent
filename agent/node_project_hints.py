"""Project facts and instruction files for repositories on a Windows node.

The startup prompt and ``subdirectory_hints`` read this host's disk, so a repository on a node had
neither its AGENTS.md nor its branch in context. On the first tool call that touches one, a single
node command finds the repository, its branch and its instruction files; their text then rides on
the tool result like a local subdirectory hint.
"""
from __future__ import annotations

import json
import logging
import ntpath
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.workspace_router import _WORKSPACE_TOOLS, _get_workspace_workdir, should_route_to_node

logger = logging.getLogger(__name__)

_WINDOWS_PATH = re.compile(r"(?<![\w/])[A-Za-z]:[\\/][^\s'\"|;<>*?,)]*")
_PATCH_FILE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: *(.+?)\s*$", re.MULTILINE)
_LOOKUP = r"""
$p = '%s'; while ($p -and -not (Test-Path -LiteralPath $p -PathType Container)) { $p = Split-Path $p }
function Git { & git.exe -c safe.directory='*' -c core.quotepath=false -C $p @args 2>$null }
$root = if ($p) { Git rev-parse --show-toplevel }
if ($root) {
  $docs = @('AGENTS.md', 'CLAUDE.md' | Where-Object { Test-Path -LiteralPath "$root/$_" })
  $p = $root; $docs += @(Git ls-files -co --exclude-standard -- '**/AGENTS.md' '**/CLAUDE.md')
  $branch = Git branch --show-current; if (-not $branch) { $branch = 'detached HEAD at ' + (Git rev-parse --short HEAD) }
  ConvertTo-Json -Compress @{ root = $root; branch = $branch; changed = @(Git status --short).Count; docs = @($docs | Select-Object -Unique) }
} else { '{}' }
"""


@dataclass
class _Project:
    node: str
    root: str
    unread: list[str] = field(default_factory=list)  # instruction files, relative to root

    def holds(self, node: str, path: str) -> bool:
        return node == self.node and f"{path}/".lower().startswith(f"{self.root}/".lower())


def _paths(args: dict[str, Any], workdir: str) -> Iterator[str]:
    """Absolute node paths a call names; the workspace directory when it names none."""
    named = [args.get("path"), args.get("workdir"), args.get("cwd"), *_PATCH_FILE.findall(str(args.get("patch") or "")),
             *_WINDOWS_PATH.findall(str(args.get("command") or args.get("cmd") or ""))]
    for path in [p for p in named if isinstance(p, str) and p] or [workdir]:
        full = ntpath.normpath(ntpath.join(workdir, path))
        if ntpath.splitdrive(full)[0]:
            yield full.replace("\\", "/")


class NodeProjectHints:
    """One conversation's view: each repository is looked up once, each file is offered once."""

    def __init__(self) -> None:
        self._projects: list[_Project] = []
        self._outside: set[tuple[str, str]] = set()  # directories in no repository

    def check(self, tool_name: str, args: dict[str, Any], render: Callable[[str, str, str], Optional[str]]) -> list[str]:
        """Hint texts for this call. ``render(label, filename, content)`` scans and formats one file."""
        node = args.get("node_id") or (should_route_to_node(tool_name) if tool_name in _WORKSPACE_TOOLS else None)
        if not node or node == "local":
            return []
        hints: list[str] = []
        for path in dict.fromkeys(_paths(args, _get_workspace_workdir() or "")):
            project = next((p for p in self._projects if p.holds(node, path)), None)
            if project is None:
                project, summary = self._look_up(node, path)
                if project is None:
                    continue
                hints.append(summary)
            hints += self._read_docs(project, path, render)
        return hints

    def _look_up(self, node: str, path: str) -> tuple[Optional[_Project], str]:
        from tools import node_lib  # health: allow PLC0415 -- tools import the agent package

        folder = ntpath.dirname(path) if ntpath.splitext(path)[1] else path
        if (node, folder.lower()) in self._outside:
            return None, ""
        self._outside.add((node, folder.lower()))  # also after a failure: never a second wait for the same folder
        try:
            reply = node_lib.node_exec(node, _LOOKUP % path.replace("'", "''"), timeout=10)["payload"]["output"]
            found = json.loads(reply)
        except (RuntimeError, ValueError, KeyError) as exc:
            logger.info("could not look up the project of %s on %s: %s", path, node, exc)
            return None, ""
        if not found:
            return None, ""
        docs = [d for d in found["docs"] if not (d.endswith("CLAUDE.md") and f"{d[:-9]}AGENTS.md" in found["docs"])]
        project = _Project(node, found["root"], docs)
        self._projects.append(project)
        return project, (f"[Project on {node}: {project.root}, {found['branch']}, "
                         f"{found['changed']} uncommitted change(s) when first opened]")

    @staticmethod
    def _read_docs(project: _Project, path: str, render: Callable[[str, str, str], Optional[str]]) -> list[str]:
        from tools import node_lib  # health: allow PLC0415 -- tools import the agent package

        hints = []
        for doc in list(project.unread):
            folder = ntpath.dirname(doc)
            if not f"{path}/".lower().startswith(f"{project.root}/{folder}".rstrip("/").lower() + "/"):
                continue
            project.unread.remove(doc)
            try:
                content = node_lib.node_read(project.node, f"{project.root}/{doc}").strip()
            except (RuntimeError, ValueError) as exc:
                logger.info("could not read %s on %s: %s", doc, project.node, exc)
                continue
            if content and (hint := render(f"{project.root}/{doc}", ntpath.basename(doc), content)):
                hints.append(hint)
        return hints
