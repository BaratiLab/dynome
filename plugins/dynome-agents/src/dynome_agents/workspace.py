"""The directory an agent is allowed to work in, and the limits on what it may start."""
from __future__ import annotations

import os

import numpy as np

import dynome as dn


class ToolError(Exception):
    """A tool call that cannot be carried out. The message is written for the caller to act on."""


class Workspace:
    """All tool file access is confined to ``root``; simulations are capped at ``max_steps``.

    Paths given to tools are relative to the root (absolute paths inside it are accepted).
    Symbolic links are resolved before the check, so a link cannot lead outside.
    """

    def __init__(self, root=".", max_steps: int = 5_000_000):
        self.root = os.path.realpath(os.fspath(root))
        if not os.path.isdir(self.root):
            raise ToolError(f"workspace root {self.root!r} is not a directory")
        if max_steps < 1:
            raise ToolError("max_steps must be at least 1")
        self.max_steps = int(max_steps)

    def resolve(self, path, must_exist: bool = False) -> str:
        if not isinstance(path, str) or not path.strip() or "\x00" in path:
            raise ToolError("a path must be a non-empty string")
        full = os.path.realpath(os.path.join(self.root, os.path.expanduser(path)))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise ToolError(f"{path!r} is outside the workspace; tools only read and write "
                            f"inside {self.root}")
        if must_exist and not os.path.exists(full):
            raise ToolError(f"{path!r} does not exist in the workspace (use list_files to look)")
        return full

    def relative(self, full: str) -> str:
        return os.path.relpath(full, self.root)

    def output(self, path, overwrite: bool = False) -> str:
        """Resolve a path to be written. Existing files are kept unless ``overwrite``."""
        full = self.resolve(path)
        if os.path.exists(full) and not overwrite:
            raise ToolError(f"{path!r} already exists; choose another name or pass "
                            "overwrite=true to replace it")
        os.makedirs(os.path.dirname(full) or self.root, exist_ok=True)
        return full

    def result_path(self, stem: str, suffix: str = ".npy") -> str:
        """A new file under results/ that does not clash with an existing one."""
        folder = os.path.join(self.root, "results")
        os.makedirs(folder, exist_ok=True)
        n = 1
        while os.path.exists(os.path.join(folder, f"{stem}-{n:03d}{suffix}")):
            n += 1
        return os.path.join(folder, f"{stem}-{n:03d}{suffix}")

    def open(self, path, top=None):
        """An ensemble from a workspace path: stores open lazily, files load into memory."""
        full = self.resolve(path, must_exist=True)
        if os.path.isdir(full):
            if not dn.store.is_store(full):
                raise ToolError(f"{path!r} is a directory but not a dynome store")
            return dn.open_store(full)
        top_full = None if top is None else self.resolve(top, must_exist=True)
        try:
            return dn.load(full, top=top_full)
        except ImportError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            hint = "" if top is not None else (" If this is a coordinate-only format (XTC, DCD, "
                                               "...), pass 'top' with a structure file.")
            raise ToolError(f"could not read {path!r}: {exc}.{hint}") from exc

    def save_array(self, stem: str, array) -> dict:
        """Save an array under results/ and describe it; large arrays never travel in replies."""
        array = np.asarray(array)
        full = self.result_path(stem)
        np.save(full, array)
        info = {"saved_to": self.relative(full), "shape": list(array.shape),
                "dtype": str(array.dtype)}
        if array.size and np.issubdtype(array.dtype, np.number):
            flat = array.astype(np.float64)
            info.update(min=float(flat.min()), max=float(flat.max()), mean=float(flat.mean()),
                        std=float(flat.std()))
            info["first_values"] = [round(float(v), 5) for v in flat.reshape(-1)[:8]]
        return info
