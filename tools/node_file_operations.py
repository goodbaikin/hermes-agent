"""FileOperations implementation backed by Hermes node-client RPC."""

from __future__ import annotations

import difflib
import ntpath
import os
import posixpath
import re
from typing import Any, Optional

from tools import node_lib
from tools.builtin.files.operations import FileOperations
from tools.builtin.files.models import (
    PatchResult, ReadResult, SearchMatch, SearchResult, WriteResult,
    _normalize_line_endings, _strip_bom, settle_tail, tail_offset,
)
from tools.builtin.files.lint import LINTERS_INPROC, _FAIL_CLOSED_INPROC_EXTS
from tools.node_invoke import node_invoke


class NodeFileOperations(FileOperations):
    """Perform native file operations on one registered node."""

    def __init__(self, node_id: str, cwd: str) -> None:
        self.node_id = node_id
        self.cwd = cwd

    def _invoke(self, command: str, params: dict[str, Any], timeout_ms: int = 30000) -> dict[str, Any]:
        result = node_lib._parse_result(node_invoke(self.node_id, command, params, timeout_ms=timeout_ms))
        payload = result.get("payload", {})
        return payload if isinstance(payload, dict) else {}

    def _resolve(self, path: str) -> str:
        if ntpath.isabs(self.cwd):
            candidate = path if ntpath.isabs(path) else ntpath.join(self.cwd, path)
            return ntpath.normpath(candidate)
        candidate = path if posixpath.isabs(path) else posixpath.join(self.cwd, path)
        return posixpath.normpath(candidate)

    def _read_payload(
        self, path: str, offset: int = 1, limit: Optional[int] = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "path": self._resolve(path),
            "encoding": "utf-8",
            "offset": offset,
        }
        if limit is not None:
            params["limit"] = limit
        return self._invoke("file.read", params)

    @staticmethod
    def _number_lines(content: str, start_line: int) -> str:
        from tools.results import get_max_line_length

        max_length = get_max_line_length()
        numbered = []
        for line_number, line in enumerate(content.split("\n"), start=start_line):
            if len(line) > max_length:
                line = line[:max_length] + "... [truncated]"
            numbered.append(f"{line_number}|{line}")
        return "\n".join(numbered)

    def _add_line_numbers(self, content: str, start_line: int = 1) -> str:
        return self._number_lines(content, start_line)

    def read_file(self, path: str, offset: int = 1, limit: int = 500) -> ReadResult:
        try:
            payload = self._read_payload(path, offset, limit)
        except Exception as exc:
            return ReadResult(error=str(exc))
        if payload.get("error"):
            return ReadResult(error=str(payload["error"]))
        content, _ = _strip_bom(str(payload.get("content", "")))
        total_lines = int(payload.get("total_lines", 0) or 0)
        return ReadResult(
            content=self._number_lines(content, offset),
            total_lines=total_lines,
            file_size=int(payload.get("fileSize", 0) or 0),
            truncated=(offset - 1 + len(content.split("\n"))) < total_lines,
        )

    def read_file_raw(self, path: str) -> ReadResult:
        try:
            payload = self._read_payload(path)
        except Exception as exc:
            return ReadResult(error=str(exc))
        if payload.get("error"):
            return ReadResult(error=str(payload["error"]))
        content, _ = _strip_bom(str(payload.get("content", "")))
        return ReadResult(
            content=content,
            total_lines=int(payload.get("total_lines", 0) or 0),
            file_size=int(payload.get("fileSize", 0) or 0),
        )

    def read_tail(self, path: str, lines: int, limit: int) -> tuple[int, ReadResult]:
        offset = tail_offset(self, path, lines, 1)
        return settle_tail(self, path, lines, offset, limit, self.read_file(path, offset, limit))

    def read_file_bytes(self, path: str, max_bytes: Optional[int] = None) -> ReadResult:
        try:
            payload = self._invoke("file.read", {"path": self._resolve(path)})
        except (RuntimeError, ValueError) as exc:
            return ReadResult(error=str(exc))
        if payload.get("error"):
            return ReadResult(error=str(payload["error"]))
        content = str(payload.get("content", ""))
        size = len(content) * 3 // 4 - content.count("=")
        if max_bytes is not None and size > max_bytes:
            return ReadResult(file_size=size, error=f"File is too large ({size:,} bytes, limit is {max_bytes:,})")
        return ReadResult(file_size=size, is_binary=True, base64_content=content)

    def write_file(self, path: str, content: str, pre_content: Optional[str] = None) -> WriteResult:
        path = self._resolve(path)
        ext = os.path.splitext(path)[1].lower()
        inproc = LINTERS_INPROC.get(ext) if ext in _FAIL_CLOSED_INPROC_EXTS else None
        if inproc is not None:
            ok, error = inproc(content)
            if not ok and error != "__SKIP__":
                return WriteResult(
                    error=(
                        f"Refusing to write '{path}': candidate content fails "
                        f"{ext} syntax validation ({error}). The file was NOT "
                        "created or modified."
                    )
                )

        try:
            previous = self._read_payload(path)
        except Exception:
            previous = {}
        if previous.get("lineEnding") == "crlf":
            content = _normalize_line_endings(content, "\r\n")
        previous_content = str(previous.get("content", ""))
        if previous_content.startswith("\ufeff") and not content.startswith("\ufeff"):
            content = "\ufeff" + content

        try:
            result = node_lib.node_write(self.node_id, path, content, str(previous.get("encoding") or "utf-8"))
            payload = result.get("payload", {})
        except Exception as exc:
            return WriteResult(error=str(exc))
        if payload.get("error"):
            return WriteResult(error=str(payload["error"]))

        return WriteResult(
            bytes_written=int(payload.get("bytesWritten", 0) or 0),
            dirs_created=bool(payload.get("dirsCreated", False)),
            lsp_diagnostics=node_lib.node_lsp_lint(
                self.node_id, path, content, previous_content if "content" in previous else None
            ),
        )

    def patch_replace(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> PatchResult:
        path = self._resolve(path)
        current = self.read_file_raw(path)
        if current.error:
            return PatchResult(error=f"Failed to read file: {current.error}")

        from tools.builtin.files.fuzzy import fuzzy_find_and_replace, format_no_match_hint

        new_content, match_count, _strategy, error = fuzzy_find_and_replace(
            current.content, old_string, new_string, replace_all
        )
        if error or match_count == 0:
            message = error or f"Could not find match for old_string in {path}"
            try:
                message += format_no_match_hint(
                    message, match_count, old_string, current.content
                )
            except Exception:
                pass
            return PatchResult(error=message)

        write_result = self.write_file(path, new_content)
        if write_result.error:
            return PatchResult(error=f"Failed to write changes: {write_result.error}")
        verified = self.read_file_raw(path)
        if verified.error or verified.content.replace("\r\n", "\n") != new_content.replace("\r\n", "\n"):
            return PatchResult(error=f"Post-write verification failed for {path}")

        diff = "\n".join(
            difflib.unified_diff(
                current.content.splitlines(),
                new_content.splitlines(),
                fromfile=path,
                tofile=path,
                lineterm="",
            )
        )
        return PatchResult(
            success=True,
            diff=diff,
            files_modified=[path],
            lsp_diagnostics=write_result.lsp_diagnostics,
        )

    def patch_v4a(self, patch_content: str) -> PatchResult:
        before = {path: self.read_file_raw(path).content
                  for path in re.findall(r"^\*\*\* Update File: *(.+?)\s*$", patch_content, re.MULTILINE)}
        try:
            result = node_lib.node_patch_v4a(
                self.node_id, patch_content, base_dir=self.cwd
            )
            payload = result.get("payload", {})
        except Exception as exc:
            return PatchResult(error=str(exc))
        if payload.get("error"):
            return PatchResult(error=str(payload["error"]))
        edited = [path for path in (*payload.get("files_modified", []), *payload.get("files_created", []))
                  if " -> " not in path]  # a move changes no content
        notes = [node_lib.node_lsp_lint(self.node_id, self._resolve(path), self.read_file_raw(path).content,
                                        before.get(path)) for path in edited]
        return PatchResult(
            success=bool(payload.get("success", True)),
            diff=str(payload.get("diff", "")),
            files_modified=list(payload.get("files_modified", [])),
            files_created=list(payload.get("files_created", [])),
            files_deleted=list(payload.get("files_deleted", [])),
            lsp_diagnostics="\n\n".join(filter(None, notes)) or None,
        )

    def entry_write_denied(self, path: str, verb: str) -> Optional[str]:
        """Node paths name the remote filesystem; host write guards do not apply and the node enforces its own."""
        return None

    def delete_file(self, path: str) -> WriteResult:
        path = self._resolve(path)
        try:
            payload = self._invoke("file.delete", {"path": path})
        except Exception as exc:
            return WriteResult(error=str(exc))
        return WriteResult(error=payload.get("error"))

    def move_file(self, src: str, dst: str) -> WriteResult:
        return WriteResult(error="Move is not supported by the node file backend")

    def search(
        self,
        pattern: str,
        path: str = ".",
        target: str = "content",
        file_glob: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        output_mode: str = "content",
        context: int = 0,
        order: str = "discovery",
    ) -> SearchResult:
        params: dict[str, Any] = {
            "pattern": pattern,
            "path": self._resolve(path),
            "limit": limit + offset + 1,  # one more row tells whether there is a next page
        }
        if target == "files":
            params["order"] = order
        else:
            params.update(file_glob=file_glob, context=context if output_mode == "content" else 0)
        try:
            payload = self._invoke("search.files" if target == "files" else "search.content", params, timeout_ms=60000)
        except Exception as exc:
            return SearchResult(error=str(exc))
        if payload.get("error"):
            return SearchResult(error=str(payload["error"]))

        # The node stops early only when it runs out of time.
        incomplete = bool(payload.get("truncated"))
        limit_reason = "the node ran out of time; narrow the path" if incomplete else None
        total = int(payload.get("total", 0) or 0)
        page = slice(offset, offset + limit)
        rows = payload.get("matches", [])
        if target == "files":
            return SearchResult(files=[str(item["path"]) for item in rows[page]], total_count=total,
                                truncated=incomplete or total > page.stop, limit_reason=limit_reason)
        counts = payload.get("counts", {})
        if output_mode == "files_only":
            return SearchResult(files=list(counts)[page], total_count=len(counts),
                                truncated=incomplete or len(counts) > page.stop, limit_reason=limit_reason)
        if output_mode == "count":
            return SearchResult(counts=dict(list(counts.items())[page]), total_count=total,
                                truncated=incomplete or len(counts) > page.stop, limit_reason=limit_reason)
        return SearchResult(
            matches=[SearchMatch(str(item["path"]), int(item["line"]), str(item["content"])) for item in rows[page]],
            total_count=total,
            truncated=incomplete or len(rows) > page.stop,
            limit_reason=limit_reason,
        )

    def hidden_match_counts(self, pattern: str, path: str, file_glob: Optional[str] = None) -> Optional[dict[str, int]]:
        """None: ignored files on the node are not checked, and the tool result says so."""
        return None
