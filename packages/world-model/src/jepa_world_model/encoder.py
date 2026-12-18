"""StateEncoder: compresses a code repository into a compact RepoWorldState (z_t)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from .models import RepoWorldState, SymbolInfo, utc_now_iso

IGNORED_DIRS = frozenset({
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "vendor",
    ".jepa",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    "target",
})

_TS_EXPORT_RE = re.compile(
    r"^\s*export\s+(?:async\s+)?(function|class|const|let|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
)
_TS_IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"](\.[^'"]+)['"]""",
)
_TS_DYNAMIC_IMPORT_RE = re.compile(r"""import\(\s*['"](\.[^'"]+)['"]\s*\)""")


def normalize_repo_path(path: str, repo_root: Path | None = None) -> str:
    """Normalize a file path to a clean POSIX relative path when inside repo_root."""
    raw = path.strip().replace("\\", "/")
    if not raw:
        return ""
    if repo_root is not None:
        try:
            candidate = Path(path)
            if candidate.is_absolute():
                rel = candidate.resolve().relative_to(repo_root.resolve())
                return rel.as_posix()
        except Exception:
            pass
    while raw.startswith("./"):
        raw = raw[2:]
    return raw


class StateEncoder:
    """Encodes Python and TypeScript/JavaScript repositories into RepoWorldState."""

    def __init__(self, max_files: int = 500) -> None:
        self.max_files = max_files

    def encode(
        self,
        repo_root: str | Path,
        goal: str = "",
        invariants: list[str] | None = None,
        verification_matrix: dict[str, str] | None = None,
        inspected_files: list[str] | None = None,
    ) -> RepoWorldState:
        root = Path(repo_root).resolve()
        repo_map: dict[str, list[SymbolInfo]] = {}
        raw_imports: dict[str, list[str]] = {}

        source_files = self._collect_source_files(root)
        indexed_set = set(source_files)

        for rel_path in source_files:
            full_path = root / rel_path
            try:
                text = full_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            if rel_path.endswith(".py"):
                symbols, resolved = self._parse_python(rel_path, text, indexed_set)
            else:
                symbols, resolved = self._parse_ts_js(rel_path, text, indexed_set)

            repo_map[rel_path] = symbols
            raw_imports[rel_path] = sorted(set(resolved))

        dependency_graph: dict[str, list[str]] = {f: raw_imports.get(f, []) for f in source_files}
        dependents_graph: dict[str, list[str]] = {f: [] for f in source_files}
        for src_file, targets in dependency_graph.items():
            for tgt in targets:
                if tgt in dependents_graph and src_file not in dependents_graph[tgt]:
                    dependents_graph[tgt].append(src_file)
        for tgt in dependents_graph:
            dependents_graph[tgt].sort()

        git_summary = self._git_status(root)
        norm_inspected = sorted(
            {normalize_repo_path(p, root) for p in (inspected_files or []) if normalize_repo_path(p, root)}
        )

        state = RepoWorldState(
            repo_root=root.as_posix(),
            goal=goal,
            state_hash="",
            repo_map=repo_map,
            dependency_graph=dependency_graph,
            dependents_graph=dependents_graph,
            git_summary=git_summary,
            verification_matrix=dict(verification_matrix or {}),
            invariants=list(invariants or []),
            inspected_files=norm_inspected,
            timestamp=utc_now_iso(),
        )
        state.state_hash = self._compute_hash(state)
        return state

    def _collect_source_files(self, root: Path) -> list[str]:
        if not root.is_dir():
            return []
        collected: list[str] = []
        supported_ext = {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".")
            )
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() not in supported_ext:
                    continue
                rel = (Path(dirpath) / fname).relative_to(root).as_posix()
                collected.append(rel)
                if len(collected) >= self.max_files:
                    return sorted(collected)
        return sorted(collected)

    def _parse_python(
        self,
        rel_path: str,
        text: str,
        indexed_files: set[str],
    ) -> tuple[list[SymbolInfo], list[str]]:
        symbols: list[SymbolInfo] = []
        imports: list[str] = []
        try:
            tree = ast.parse(text, filename=rel_path)
        except SyntaxError:
            return symbols, imports

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
                if node.args.vararg:
                    args.append(f"*{node.args.vararg.arg}")
                for kw in node.args.kwonlyargs:
                    args.append(kw.arg)
                if node.args.kwarg:
                    args.append(f"**{node.args.kwarg.arg}")
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                symbols.append(
                    SymbolInfo(
                        name=node.name,
                        kind="function",
                        signature=f"{prefix} {node.name}({', '.join(args)})",
                        line=node.lineno,
                    )
                )
            elif isinstance(node, ast.ClassDef):
                methods = [
                    m.name
                    for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                sig = f"class {node.name} [{', '.join(methods[:6])}]" if methods else f"class {node.name}"
                symbols.append(
                    SymbolInfo(
                        name=node.name,
                        kind="class",
                        signature=sig,
                        line=node.lineno,
                    )
                )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolved = self._resolve_python_module(rel_path, alias.name, 0, indexed_files)
                    if resolved:
                        imports.append(resolved)
            elif isinstance(node, ast.ImportFrom):
                resolved = self._resolve_python_module(
                    rel_path, node.module or "", node.level or 0, indexed_files
                )
                if resolved:
                    imports.append(resolved)
                elif node.level and node.names:
                    for alias in node.names:
                        sub = self._resolve_python_module(
                            rel_path, alias.name, node.level, indexed_files
                        )
                        if sub:
                            imports.append(sub)
        return symbols, imports

    def _resolve_python_module(
        self,
        current_rel: str,
        module: str,
        level: int,
        indexed_files: set[str],
    ) -> str | None:
        current_parts = Path(current_rel).parent.parts
        if level > 0:
            up = level - 1
            if up > len(current_parts):
                return None
            base_parts = current_parts[: len(current_parts) - up]
            mod_parts = tuple(p for p in module.split(".") if p)
            rel_candidates = self._py_candidates(base_parts + mod_parts)
            for cand in rel_candidates:
                if cand in indexed_files and cand != current_rel:
                    return cand
            return None

        mod_parts = tuple(p for p in module.split(".") if p)
        if not mod_parts:
            return None
        # Try direct root-relative match, src-layout match, or matching trailing module path.
        for prefix in ((), ("src",), current_parts):
            for cand in self._py_candidates(prefix + mod_parts):
                if cand in indexed_files and cand != current_rel:
                    return cand
        suffix_py = "/".join(mod_parts) + ".py"
        suffix_init = "/".join(mod_parts) + "/__init__.py"
        for idx in indexed_files:
            if idx != current_rel and (idx.endswith("/" + suffix_py) or idx.endswith("/" + suffix_init)):
                return idx
        return None

    @staticmethod
    def _py_candidates(parts: tuple[str, ...]) -> list[str]:
        if not parts:
            return []
        joined = "/".join(parts)
        return [f"{joined}.py", f"{joined}/__init__.py"]

    def _parse_ts_js(
        self,
        rel_path: str,
        text: str,
        indexed_files: set[str],
    ) -> tuple[list[SymbolInfo], list[str]]:
        symbols: list[SymbolInfo] = []
        imports: list[str] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            match = _TS_EXPORT_RE.match(line)
            if match:
                kind, name = match.group(1), match.group(2)
                symbols.append(
                    SymbolInfo(
                        name=name,
                        kind=kind,
                        signature=line.strip()[:120],
                        line=idx,
                    )
                )

        current_dir = Path(rel_path).parent
        specs = _TS_IMPORT_RE.findall(text) + _TS_DYNAMIC_IMPORT_RE.findall(text)
        for spec in specs:
            resolved = self._resolve_ts_spec(current_dir, spec, indexed_files, rel_path)
            if resolved:
                imports.append(resolved)
        return symbols, imports

    @staticmethod
    def _resolve_ts_spec(
        current_dir: Path,
        spec: str,
        indexed_files: set[str],
        current_rel: str,
    ) -> str | None:
        raw_target = Path(os.path.normpath((current_dir / spec).as_posix())).as_posix()
        candidates = [raw_target]
        stem = raw_target
        for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
            if raw_target.endswith(ext):
                stem = raw_target[: -len(ext)]
                break
        for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
            candidates.append(f"{stem}{ext}")
            candidates.append(f"{raw_target}/index{ext}")
        for cand in candidates:
            norm = cand.replace("\\", "/")
            if norm in indexed_files and norm != current_rel:
                return norm
        return None

    @staticmethod
    def _git_status(root: Path) -> list[str]:
        if not (root / ".git").exists():
            return []
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode != 0:
                return []
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            return lines[:100]
        except Exception:
            return []

    @staticmethod
    def _compute_hash(state: RepoWorldState) -> str:
        payload = {
            "goal": state.goal,
            "repo_map": {k: [s.signature for s in v] for k, v in state.repo_map.items()},
            "dependency_graph": state.dependency_graph,
            "git_summary": state.git_summary,
            "verification_matrix": state.verification_matrix,
            "invariants": state.invariants,
            "inspected_files": state.inspected_files,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def build_focused_brief(
        self,
        repo_root: str | Path,
        world_state: RepoWorldState,
        goal: str = "",
        test_output: str = "",
        max_files: int = 6,
        max_chars: int = 4500,
    ) -> tuple[str, list[str]]:
        """Compress failing tests, goal-relevant core modules, and direct callers into a compact Step-0 brief."""
        root = Path(repo_root).resolve()
        goal_text = (goal or world_state.goal or "").lower()
        inv_text = " ".join(world_state.invariants).lower()
        goal_blob = f"{goal_text} {inv_text}"
        test_blob = (test_output or "").lower()

        scores: dict[str, float] = {}
        failing_test_files: list[str] = []

        # 1. Identify failing test files and explicit test_output mentions
        for rel in world_state.repo_map:
            rel_l = rel.lower()
            stem_l = Path(rel).stem.lower()
            mod_l = rel_l[:-3].replace("/", ".") if rel_l.endswith(".py") else rel_l.replace("/", ".")
            is_test = rel.startswith("test_") or "/test_" in rel or rel.endswith(("_test.py", ".test.ts", ".spec.ts"))

            sc = 0.0
            if test_blob and (rel_l in test_blob or mod_l in test_blob or (len(stem_l) >= 4 and stem_l in test_blob)):
                sc += 1.0
                if is_test and ("fail" in test_blob or "error" in test_blob):
                    failing_test_files.append(rel)
            elif is_test and world_state.verification_matrix:
                # Match failing test names inside verification_matrix against file text
                try:
                    ftext = (root / rel).read_text(encoding="utf-8", errors="replace").lower()
                    for tname, status in world_state.verification_matrix.items():
                        if status == "fail" and tname.lower() in ftext:
                            sc += 1.0
                            failing_test_files.append(rel)
                            break
                except OSError:
                    pass

            if rel_l in goal_blob or mod_l in goal_blob or (len(stem_l) >= 4 and stem_l in goal_blob):
                sc += 0.7
            else:
                # Check symbol-name mentions in goal/invariants
                for sym in world_state.repo_map.get(rel, []):
                    if len(sym.name) >= 4 and sym.name.lower() in goal_blob:
                        sc += 0.7
                        break

            if sc > 0:
                scores[rel] = sc

        # 2. Boost modules imported by failing test files (+0.8)
        for tf in failing_test_files:
            for dep in world_state.dependency_graph.get(tf, []):
                scores[dep] = scores.get(dep, 0.0) + 0.8

        # 3. Boost direct callers of high-scoring core modules (score >= 0.7)
        core_targets = [f for f, sc in scores.items() if sc >= 0.7 and not (f.startswith("test_") or "/test_" in f)]
        for cf in core_targets:
            for caller in world_state.dependents_graph.get(cf, []):
                if caller not in scores:
                    scores[caller] = 0.4

        # Fallback if no tokens matched (e.g., generic prompt): pick highest fan-in modules + tests
        if not scores:
            hubs = sorted(
                ((f, len(deps)) for f, deps in world_state.dependents_graph.items() if deps),
                key=lambda item: (-item[1], item[0]),
            )[:max_files]
            for f, _ in hubs:
                scores[f] = 0.5

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:max_files]
        surfaced = [rel for rel, _ in ranked]

        sections: list[str] = [world_state.to_compact_summary()]
        if test_output and ("fail" in test_blob or "error" in test_blob):
            sections.append(f"[Initial Failing Test Output]\n{test_output.strip()[-800:]}")

        used_chars = sum(len(s) for s in sections)
        excerpt_lines: list[str] = []
        for rel in surfaced:
            fpath = root / rel
            if not fpath.is_file():
                continue
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            remaining = max_chars - used_chars
            if remaining < 180:
                break
            snippet = content[: min(900, remaining - 60)]
            if len(content) > len(snippet):
                snippet += "\n... (truncated)"
            block = f"--- {rel} (relevance={scores[rel]:.1f}) ---\n{snippet}"
            excerpt_lines.append(block)
            used_chars += len(block)

        if excerpt_lines:
            sections.append("[Focused Subgraph Code Excerpts]\n" + "\n".join(excerpt_lines))

        return "\n\n".join(sections), surfaced
