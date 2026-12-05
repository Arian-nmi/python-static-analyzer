from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from typing import TypeAlias


# ============================================================================
# 1. Input Protocol Models & Parser
# ============================================================================


@dataclass
class SourceFile:
    path: str
    source: str


@dataclass
class ImpactQuery:
    qualified_name: str


@dataclass
class EditOperation:
    path: str
    source: str


Operation: TypeAlias = ImpactQuery | EditOperation


@dataclass
class ParsedInput:
    files: list[SourceFile]
    operations: list[Operation]


class InputParser:
    """Parses the line-oriented stdin protocol strictly according to specification."""

    def __init__(self, raw_data: str) -> None:
        raw_lines = raw_data.split("\n")
        cleaned: list[str] = []
        for raw_line in raw_lines:
            if raw_line.endswith("\r"):
                cleaned.append(raw_line[:-1])
            else:
                cleaned.append(raw_line)
        self._lines = cleaned
        self._pos = 0

    def _next_line(self) -> str:
        if self._pos >= len(self._lines):
            raise ValueError("Unexpected end of input stream")
        line = self._lines[self._pos]
        self._pos += 1
        return line

    def _read_non_negative_int(self, raw_token: str, label: str) -> int:
        try:
            value = int(raw_token)
        except ValueError as exc:
            raise ValueError(f"Invalid {label}: {raw_token!r}") from exc
        if value < 0:
            raise ValueError(f"{label} must be non-negative: {value}")
        return value

    def _read_count_line(self) -> int:
        line = self._next_line()
        return self._read_non_negative_int(line.strip(), "count")

    def _read_source_block(self, line_count: int) -> str:
        end_pos = self._pos + line_count
        if end_pos > len(self._lines):
            raise ValueError("Input ended before source block completed")
        block = "\n".join(self._lines[self._pos : end_pos])
        self._pos = end_pos
        return block

    def _parse_file_entry(self) -> SourceFile:
        tokens = self._next_line().split()
        if len(tokens) != 3 or tokens[0] != "FILE":
            raise ValueError(f"Malformed FILE header: {tokens!r}")
        path = tokens[1]
        line_count = self._read_non_negative_int(tokens[2], "FILE line count")
        source = self._read_source_block(line_count)
        return SourceFile(path=path, source=source)

    def _parse_operation(self) -> Operation:
        tokens = self._next_line().split()
        if not tokens:
            raise ValueError("Empty operation header")

        op_kind = tokens[0]
        if op_kind == "IMPACT":
            if len(tokens) != 2:
                raise ValueError(f"Malformed IMPACT operation: {tokens!r}")
            return ImpactQuery(qualified_name=tokens[1])

        if op_kind == "EDIT":
            if len(tokens) != 3:
                raise ValueError(f"Malformed EDIT operation: {tokens!r}")
            path = tokens[1]
            line_count = self._read_non_negative_int(tokens[2], "EDIT line count")
            source = self._read_source_block(line_count)
            return EditOperation(path=path, source=source)

        raise ValueError(f"Unsupported operation keyword: {op_kind!r}")

    def parse(self) -> ParsedInput:
        file_count = self._read_count_line()
        files = [self._parse_file_entry() for _ in range(file_count)]
        operation_count = self._read_count_line()
        operations = [self._parse_operation() for _ in range(operation_count)]
        return ParsedInput(files=files, operations=operations)


# ============================================================================
# 2. Symbolic Expressions, Module Symbol Table & AST Module Analyzer
# ============================================================================


def path_to_module_and_package(path: str) -> tuple[str, str]:
    """
    Derives (module_name, package_name) from a relative '.py' file path.

    Examples:
      'main.py'               -> ('main', '')
      'pkg/helpers.py'        -> ('pkg.helpers', 'pkg')
      'pkg/services/api.py'   -> ('pkg.services.api', 'pkg.services')
      'pkg/__init__.py'       -> ('pkg', 'pkg')
      'pkg/sub/__init__.py'   -> ('pkg.sub', 'pkg.sub')
    """
    normalized = path.replace("\\", "/")
    if normalized.endswith(".py"):
        normalized = normalized[:-3]

    is_package_init = False
    if normalized.endswith("/__init__"):
        normalized = normalized[: -len("/__init__")]
        is_package_init = True
    elif normalized == "__init__":
        normalized = ""
        is_package_init = True

    module_name = normalized.replace("/", ".")
    if is_package_init:
        package_name = module_name
    elif "." in module_name:
        package_name = module_name.rsplit(".", 1)[0]
    else:
        package_name = ""

    return module_name, package_name


def resolve_relative_module(package_name: str, level: int, module: str | None) -> str | None:
    """
    Resolves an ImportFrom target module given the importing file's package.
    Returns None if a relative import climbs past the project package root.
    """
    if level == 0:
        return module

    if not package_name:
        return None

    pkg_parts = package_name.split(".")
    ascend = level - 1
    if ascend >= len(pkg_parts):
        return None

    base_parts = pkg_parts[: len(pkg_parts) - ascend]
    if module:
        return ".".join(base_parts) + "." + module
    return ".".join(base_parts)


@dataclass(frozen=True)
class ModCallable:
    qualified_name: str


@dataclass(frozen=True)
class ModClass:
    qualified_name: str


@dataclass(frozen=True)
class ModImport:
    module_name: str
    dotted_submodules: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ModImportFrom:
    module_name: str | None
    imported_name: str


@dataclass(frozen=True)
class ModAlias:
    expr: SymExpr


@dataclass(frozen=True)
class ModOpaque:
    pass


ModuleSymbol: TypeAlias = (ModCallable | ModClass | ModImport | ModImportFrom | ModAlias | ModOpaque)


@dataclass(frozen=True)
class SymName:
    """Late-bound lookup of a module-level name in the enclosing module."""

    name: str


@dataclass(frozen=True)
class SymBound:
    """Snapshot of a module-level symbol captured at module load time."""

    symbol: ModuleSymbol


@dataclass(frozen=True)
class SymAttr:
    base: SymExpr
    attr: str


@dataclass(frozen=True)
class SymCallResult:
    callee: SymExpr


@dataclass(frozen=True)
class SymSelf:
    class_name: str


@dataclass(frozen=True)
class SymCls:
    class_name: str


@dataclass(frozen=True)
class SymLocalImport:
    module_name: str
    imported_name: str | None = None
    dotted_submodules: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SymUnknown:
    pass


SymExpr: TypeAlias = (
    SymName
    | SymBound
    | SymAttr
    | SymCallResult
    | SymSelf
    | SymCls
    | SymLocalImport
    | SymUnknown
)

UNKNOWN_SYM = SymUnknown()
OPAQUE_MOD_SYM = ModOpaque()

_TRY_STAR_TYPE = getattr(ast, "TryStar", None)
_TYPE_ALIAS_TYPE = getattr(ast, "TypeAlias", None)


@dataclass(frozen=True)
class CallableInfo:
    qualified_name: str
    kind: str
    is_async: bool = False


@dataclass(frozen=True)
class CallSite:
    caller: str
    callee: SymExpr


@dataclass
class ModuleAnalysis:
    path: str
    module_name: str
    package_name: str
    callables: dict[str, CallableInfo] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)
    module_symbols: dict[str, ModuleSymbol] = field(default_factory=dict)
    call_sites: list[CallSite] = field(default_factory=list)
    dotted_imports: set[str] = field(default_factory=set)
    referenced_modules: set[str] = field(default_factory=set)

    def public_surface(self) -> tuple[frozenset[str], frozenset[str], dict[str, ModuleSymbol], frozenset[str]]:
        """
        Everything in this module that can influence call resolution in other modules.
        If unchanged across an EDIT, no other module's resolved edges can change.
        """
        return (
            frozenset(self.callables.keys()),
            frozenset(self.classes),
            self.module_symbols,
            frozenset(self.dotted_imports),
        )


def _extract_target_names(target: ast.AST, out: set[str]) -> None:
    """Collects all variable names bound by an assignment/loop/with target."""
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _extract_pattern_names(pattern: ast.pattern, out: set[str]) -> None:
    """Collects all variable names bound by a structural pattern (Python 3.10+)."""
    if isinstance(pattern, ast.MatchAs):
        if pattern.name is not None:
            out.add(pattern.name)
        if pattern.pattern is not None:
            _extract_pattern_names(pattern.pattern, out)
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name is not None:
            out.add(pattern.name)
    elif isinstance(pattern, ast.MatchMapping):
        for sub_pat in pattern.patterns:
            _extract_pattern_names(sub_pat, out)
        if pattern.rest is not None:
            out.add(pattern.rest)
    elif isinstance(pattern, ast.MatchSequence):
        for sub_pat in pattern.patterns:
            _extract_pattern_names(sub_pat, out)
    elif isinstance(pattern, ast.MatchClass):
        for sub_pat in pattern.patterns:
            _extract_pattern_names(sub_pat, out)
        for sub_pat in pattern.kwd_patterns:
            _extract_pattern_names(sub_pat, out)
    elif isinstance(pattern, ast.MatchOr):
        for sub_pat in pattern.patterns:
            _extract_pattern_names(sub_pat, out)


class _FunctionLocalScanner(ast.NodeVisitor):
    """
    Determines the exact set of local variable names bound in a function's lexical
    scope (following Python's compile-time symtable rules).
    """

    def __init__(self) -> None:
        self.bound: set[str] = set()
        self.globals: set[str] = set()

    def scan(self, func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[frozenset[str], frozenset[str]]:
        args = func_node.args
        for arg in args.posonlyargs + args.args + args.kwonlyargs:
            self.bound.add(arg.arg)
        if args.vararg is not None:
            self.bound.add(args.vararg.arg)
        if args.kwarg is not None:
            self.bound.add(args.kwarg.arg)

        for stmt in func_node.body:
            self.visit(stmt)

        locals_only = frozenset(self.bound - self.globals)
        return locals_only, frozenset(self.globals)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bound.add(node.id)

    def visit_Global(self, node: ast.Global) -> None:
        self.globals.update(node.names)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.bound.add(node.name)
        # Nested function body has its own lexical scope; only outer expressions run here.
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.bound.add(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.bound.add(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound_name = alias.asname or alias.name.split(".", 1)[0]
            self.bound.add(bound_name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                continue
            bound_name = alias.asname or alias.name
            self.bound.add(bound_name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self.bound.add(node.name)
        if node.type is not None:
            self.visit(node.type)
        for stmt in node.body:
            self.visit(stmt)

    def visit_MatchCase(self, node: ast.match_case) -> None:
        _extract_pattern_names(node.pattern, self.bound)
        if node.guard is not None:
            self.visit(node.guard)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        # In Python, `x: T` inside a function marks `x` local without evaluating `T`.
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, [node.key, node.value])

    def _visit_comprehension(self, generators: list[ast.comprehension], elements: list[ast.expr]) -> None:
        # Generator targets belong to the comprehension's own scope, whereas
        # walrus expressions (:=) inside iterators/filters/elements bind in the
        # enclosing function's scope (PEP 572).
        for gen in generators:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for elt in elements:
            self.visit(elt)


def _collect_mutated_names(nodes: list[ast.AST]) -> set[str]:
    """
    Collects variable names potentially rebound within a block of statements
    (used for sound loop environment invalidation).
    """
    mutated: set[str] = set()
    stack = list(nodes)
    while stack:
        curr = stack.pop()
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            mutated.add(curr.name)
            continue
        if isinstance(curr, ast.Lambda):
            continue
        if isinstance(curr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            # Only walrus (:=) inside a comprehension mutates the enclosing scope.
            for sub in ast.walk(curr):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    mutated.add(sub.target.id)
            continue
        if isinstance(curr, ast.Name) and isinstance(curr.ctx, (ast.Store, ast.Del)):
            mutated.add(curr.id)
        elif isinstance(curr, ast.Import):
            for alias in curr.names:
                mutated.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(curr, ast.ImportFrom):
            for alias in curr.names:
                if alias.name != "*":
                    mutated.add(alias.asname or alias.name)
        elif isinstance(curr, ast.ExceptHandler) and curr.name is not None:
            mutated.add(curr.name)
        elif isinstance(curr, ast.match_case):
            _extract_pattern_names(curr.pattern, mutated)

        stack.extend(ast.iter_child_nodes(curr))
    return mutated


def _join_envs(env_a: dict[str, SymExpr], env_b: dict[str, SymExpr]) -> dict[str, SymExpr]:
    """Lattice join of two control-flow branch environments."""
    merged: dict[str, SymExpr] = {}
    for key in env_a.keys() | env_b.keys():
        val_a = env_a.get(key, UNKNOWN_SYM)
        val_b = env_b.get(key, UNKNOWN_SYM)
        merged[key] = val_a if val_a == val_b else UNKNOWN_SYM
    return merged


def _join_many_envs(envs: list[dict[str, SymExpr]]) -> dict[str, SymExpr]:
    if not envs:
        return {}
    acc = envs[0].copy()
    for other in envs[1:]:
        acc = _join_envs(acc, other)
    return acc


class ModuleAnalyzer:
    """
    Performs single-file AST static analysis:
    - Extracts module-level functions and direct methods of module-level classes.
    - Builds module-level symbol table (functions, classes, imports, aliases).
    - Analyzes lexical scopes, shadowing, comprehension scopes, local imports,
      local aliases, self/cls bindings, and constructor/method call sites.
    """

    def __init__(self, path: str, source: str) -> None:
        self.path = path
        self.source = source
        self.module_name, self.package_name = path_to_module_and_package(path)

    def _register_module_dep(self, mod_name: str, referenced: set[str]) -> None:
        if not mod_name:
            return
        parts = mod_name.split(".")
        for idx in range(1, len(parts) + 1):
            referenced.add(".".join(parts[:idx]))

    def _top_expr_to_sym(self, expr: ast.expr, current_symbols: dict[str, ModuleSymbol]) -> SymExpr:
        """Evaluates an RHS expression at module top-level against symbols defined so far."""
        if isinstance(expr, ast.Name):
            existing = current_symbols.get(expr.id)
            if existing is not None:
                return SymBound(existing)
            return UNKNOWN_SYM
        if isinstance(expr, ast.Attribute):
            base = self._top_expr_to_sym(expr.value, current_symbols)
            if isinstance(base, SymUnknown):
                return UNKNOWN_SYM
            return SymAttr(base=base, attr=expr.attr)
        if isinstance(expr, ast.Call):
            callee = self._top_expr_to_sym(expr.func, current_symbols)
            if isinstance(callee, SymUnknown):
                return UNKNOWN_SYM
            return SymCallResult(callee=callee)
        return UNKNOWN_SYM

    def _top_expr_to_mod_symbol(self, expr: ast.expr, current_symbols: dict[str, ModuleSymbol]) -> ModuleSymbol:
        if isinstance(expr, ast.Name):
            return current_symbols.get(expr.id, OPAQUE_MOD_SYM)
        sym = self._top_expr_to_sym(expr, current_symbols)
        if isinstance(sym, SymUnknown):
            return OPAQUE_MOD_SYM
        return ModAlias(expr=sym)

    def _bind_top_target(
        self,
        target: ast.expr,
        value: ast.expr,
        current_symbols: dict[str, ModuleSymbol],
        defs_by_name: dict[str, tuple[dict[str, CallableInfo], list[CallSite], str | None]],
    ) -> None:
        if isinstance(target, ast.Name):
            current_symbols[target.id] = self._top_expr_to_mod_symbol(value, current_symbols)
            defs_by_name.pop(target.id, None)
            return

        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
            and not any(isinstance(e, ast.Starred) for e in target.elts)
            and not any(isinstance(e, ast.Starred) for e in value.elts)
        ):
            for sub_t, sub_v in zip(target.elts, value.elts):
                self._bind_top_target(sub_t, sub_v, current_symbols, defs_by_name)
            return

        names: set[str] = set()
        _extract_target_names(target, names)
        for name in names:
            current_symbols[name] = OPAQUE_MOD_SYM
            defs_by_name.pop(name, None)

    @staticmethod
    def _method_decorator_flags(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool]:
        is_static = False
        is_classmethod = False
        for dec in func_node.decorator_list:
            if isinstance(dec, ast.Name):
                if dec.id == "staticmethod":
                    is_static = True
                elif dec.id == "classmethod":
                    is_classmethod = True
        return is_static, is_classmethod

    def _analyze_callable(
        self,
        func_node: ast.FunctionDef | ast.AsyncFunctionDef,
        qualified_name: str,
        kind: str,
        enclosing_class: str | None,
        dotted_imports: set[str],
        referenced_modules: set[str],
    ) -> tuple[CallableInfo, list[CallSite]]:
        scanner = _FunctionLocalScanner()
        local_names, global_names = scanner.scan(func_node)

        env: dict[str, SymExpr] = {}
        args = func_node.args
        positional_params = args.posonlyargs + args.args
        all_params = list(positional_params) + list(args.kwonlyargs)
        if args.vararg is not None:
            all_params.append(args.vararg)
        if args.kwarg is not None:
            all_params.append(args.kwarg)

        for param in all_params:
            if param.arg in local_names:
                env[param.arg] = UNKNOWN_SYM

        if kind == "method" and enclosing_class is not None and positional_params:
            is_static, is_classmethod = self._method_decorator_flags(func_node)
            first_param = positional_params[0].arg
            if not is_static and first_param not in global_names:
                if is_classmethod or func_node.name == "__new__":
                    env[first_param] = SymCls(class_name=enclosing_class)
                else:
                    env[first_param] = SymSelf(class_name=enclosing_class)

        call_sites: list[CallSite] = []

        def expr_to_sym(expr: ast.expr, curr_env: dict[str, SymExpr], comp_shadows: frozenset[str]) -> SymExpr:
            if isinstance(expr, ast.Name):
                name = expr.id
                if name in comp_shadows:
                    return UNKNOWN_SYM
                if name in local_names:
                    return curr_env.get(name, UNKNOWN_SYM)
                return SymName(name=name)
            if isinstance(expr, ast.Attribute):
                base_sym = expr_to_sym(expr.value, curr_env, comp_shadows)
                if isinstance(base_sym, SymUnknown):
                    return UNKNOWN_SYM
                return SymAttr(base=base_sym, attr=expr.attr)
            if isinstance(expr, ast.Call):
                callee_sym = expr_to_sym(expr.func, curr_env, comp_shadows)
                if isinstance(callee_sym, SymUnknown):
                    return UNKNOWN_SYM
                return SymCallResult(callee=callee_sym)
            if isinstance(expr, ast.NamedExpr):
                return expr_to_sym(expr.value, curr_env, comp_shadows)
            return UNKNOWN_SYM

        def visit_target_subexprs(target: ast.AST, curr_env: dict[str, SymExpr], comp_shadows: frozenset[str]) -> None:
            """Visits runtime-evaluated subexpressions inside an assignment target (e.g. a[f()] = 1)."""
            if isinstance(target, ast.Name):
                return
            if isinstance(target, ast.Attribute):
                visit_expr(target.value, curr_env, comp_shadows)
            elif isinstance(target, ast.Subscript):
                visit_expr(target.value, curr_env, comp_shadows)
                visit_expr(target.slice, curr_env, comp_shadows)
            elif isinstance(target, ast.Starred):
                visit_target_subexprs(target.value, curr_env, comp_shadows)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    visit_target_subexprs(elt, curr_env, comp_shadows)

        def bind_local_target(
            target: ast.expr,
            value: ast.expr,
            curr_env: dict[str, SymExpr],
            comp_shadows: frozenset[str],
        ) -> None:
            if isinstance(target, ast.Name):
                if target.id in local_names:
                    curr_env[target.id] = expr_to_sym(value, curr_env, comp_shadows)
                return

            if (
                isinstance(target, (ast.Tuple, ast.List))
                and isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)
                and not any(isinstance(e, ast.Starred) for e in target.elts)
                and not any(isinstance(e, ast.Starred) for e in value.elts)
            ):
                for sub_t, sub_v in zip(target.elts, value.elts):
                    bind_local_target(sub_t, sub_v, curr_env, comp_shadows)
                return

            names: set[str] = set()
            _extract_target_names(target, names)
            for name in names:
                if name in local_names:
                    curr_env[name] = UNKNOWN_SYM

        def visit_comprehension(
            generators: list[ast.comprehension],
            body_exprs: list[ast.expr],
            curr_env: dict[str, SymExpr],
            comp_shadows: frozenset[str],
        ) -> None:
            if not generators:
                return
            # First iterator is evaluated in the enclosing scope.
            visit_expr(generators[0].iter, curr_env, comp_shadows)

            comp_targets: set[str] = set()
            for gen in generators:
                _extract_target_names(gen.target, comp_targets)
            inner_shadows = comp_shadows | frozenset(comp_targets)

            for cond in generators[0].ifs:
                visit_expr(cond, curr_env, inner_shadows)

            for gen in generators[1:]:
                visit_expr(gen.iter, curr_env, inner_shadows)
                for cond in gen.ifs:
                    visit_expr(cond, curr_env, inner_shadows)

            for expr in body_exprs:
                visit_expr(expr, curr_env, inner_shadows)

        def visit_expr(
            expr: ast.AST,
            curr_env: dict[str, SymExpr],
            comp_shadows: frozenset[str],
        ) -> None:
            if isinstance(expr, ast.Call):
                visit_expr(expr.func, curr_env, comp_shadows)
                callee_sym = expr_to_sym(expr.func, curr_env, comp_shadows)
                if not isinstance(callee_sym, SymUnknown):
                    call_sites.append(CallSite(caller=qualified_name, callee=callee_sym))
                for arg in expr.args:
                    visit_expr(arg, curr_env, comp_shadows)
                for kw in expr.keywords:
                    visit_expr(kw.value, curr_env, comp_shadows)
                return

            if isinstance(expr, ast.NamedExpr):
                visit_expr(expr.value, curr_env, comp_shadows)
                if isinstance(expr.target, ast.Name) and expr.target.id in local_names:
                    curr_env[expr.target.id] = expr_to_sym(expr.value, curr_env, comp_shadows)
                return

            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
                visit_comprehension(expr.generators, [expr.elt], curr_env, comp_shadows)
                return

            if isinstance(expr, ast.DictComp):
                visit_comprehension(
                    expr.generators,
                    [expr.key, expr.value],
                    curr_env,
                    comp_shadows,
                )
                return

            if isinstance(expr, ast.Lambda):
                # Lambda body is a nested anonymous callable (outside the node model),
                # while its default parameter expressions evaluate in the enclosing scope.
                for default in expr.args.defaults:
                    visit_expr(default, curr_env, comp_shadows)
                for kw_default in expr.args.kw_defaults:
                    if kw_default is not None:
                        visit_expr(kw_default, curr_env, comp_shadows)
                return

            for child in ast.iter_child_nodes(expr):
                if isinstance(child, ast.expr):
                    visit_expr(child, curr_env, comp_shadows)
                elif isinstance(child, ast.keyword):
                    visit_expr(child.value, curr_env, comp_shadows)

        def visit_block(stmts: list[ast.stmt], curr_env: dict[str, SymExpr]) -> None:
            for stmt in stmts:
                visit_stmt(stmt, curr_env)

        def visit_stmt(stmt: ast.stmt, curr_env: dict[str, SymExpr]) -> None:
            empty_shadows: frozenset[str] = frozenset()

            if isinstance(stmt, ast.Assign):
                visit_expr(stmt.value, curr_env, empty_shadows)
                for target in stmt.targets:
                    visit_target_subexprs(target, curr_env, empty_shadows)
                    bind_local_target(target, stmt.value, curr_env, empty_shadows)
                return

            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    visit_expr(stmt.value, curr_env, empty_shadows)
                    visit_target_subexprs(stmt.target, curr_env, empty_shadows)
                    bind_local_target(stmt.target, stmt.value, curr_env, empty_shadows)
                else:
                    if isinstance(stmt.target, ast.Name):
                        # Bare annotation `x: T` does not overwrite an existing local value at runtime.
                        pass
                    else:
                        visit_target_subexprs(stmt.target, curr_env, empty_shadows)
                return

            if isinstance(stmt, ast.AugAssign):
                visit_expr(stmt.target, curr_env, empty_shadows)
                visit_expr(stmt.value, curr_env, empty_shadows)
                if isinstance(stmt.target, ast.Name) and stmt.target.id in local_names:
                    curr_env[stmt.target.id] = UNKNOWN_SYM
                return

            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    self._register_module_dep(alias.name, referenced_modules)
                    submods: set[str] = set()
                    if alias.asname:
                        bound_name = alias.asname
                        target_mod = alias.name
                    else:
                        parts = alias.name.split(".")
                        bound_name = parts[0]
                        target_mod = bound_name
                        for idx in range(2, len(parts) + 1):
                            submod = ".".join(parts[:idx])
                            submods.add(submod)
                            dotted_imports.add(submod)
                    if bound_name in local_names:
                        prev_local = curr_env.get(bound_name)
                        if (
                            not alias.asname
                            and isinstance(prev_local, SymLocalImport)
                            and prev_local.imported_name is None
                            and prev_local.module_name == target_mod
                        ):
                            merged_subs = prev_local.dotted_submodules | frozenset(submods)
                        else:
                            merged_subs = frozenset(submods)
                        curr_env[bound_name] = SymLocalImport(
                            module_name=target_mod,
                            imported_name=None,
                            dotted_submodules=merged_subs,
                        )
                return

            if isinstance(stmt, ast.ImportFrom):
                resolved_mod = resolve_relative_module(self.package_name, stmt.level, stmt.module)
                if resolved_mod is not None:
                    self._register_module_dep(resolved_mod, referenced_modules)
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    bound_name = alias.asname or alias.name
                    if resolved_mod is not None:
                        referenced_modules.add(f"{resolved_mod}.{alias.name}")
                    if bound_name in local_names:
                        if resolved_mod is None:
                            curr_env[bound_name] = UNKNOWN_SYM
                        else:
                            curr_env[bound_name] = SymLocalImport(module_name=resolved_mod, imported_name=alias.name)
                return

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Nested functions are not graph nodes; do not traverse their bodies.
                for dec in stmt.decorator_list:
                    visit_expr(dec, curr_env, empty_shadows)
                for default in stmt.args.defaults:
                    visit_expr(default, curr_env, empty_shadows)
                for kw_default in stmt.args.kw_defaults:
                    if kw_default is not None:
                        visit_expr(kw_default, curr_env, empty_shadows)
                if stmt.name in local_names:
                    curr_env[stmt.name] = UNKNOWN_SYM
                return

            if isinstance(stmt, ast.ClassDef):
                # Nested classes are not graph nodes; do not traverse their bodies.
                for dec in stmt.decorator_list:
                    visit_expr(dec, curr_env, empty_shadows)
                for base in stmt.bases:
                    visit_expr(base, curr_env, empty_shadows)
                for kw in stmt.keywords:
                    visit_expr(kw.value, curr_env, empty_shadows)
                if stmt.name in local_names:
                    curr_env[stmt.name] = UNKNOWN_SYM
                return

            if isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    visit_target_subexprs(target, curr_env, empty_shadows)
                    names: set[str] = set()
                    _extract_target_names(target, names)
                    for name in names:
                        if name in local_names:
                            curr_env[name] = UNKNOWN_SYM
                return

            if isinstance(stmt, ast.If):
                visit_expr(stmt.test, curr_env, empty_shadows)
                then_env = curr_env.copy()
                else_env = curr_env.copy()
                visit_block(stmt.body, then_env)
                visit_block(stmt.orelse, else_env)
                merged = _join_envs(then_env, else_env)
                curr_env.clear()
                curr_env.update(merged)
                return

            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                visit_expr(stmt.iter, curr_env, empty_shadows)
                visit_target_subexprs(stmt.target, curr_env, empty_shadows)
                mutated = _collect_mutated_names([stmt.target, *stmt.body, *stmt.orelse])
                for name in mutated & local_names:
                    curr_env[name] = UNKNOWN_SYM
                body_env = curr_env.copy()
                orelse_env = curr_env.copy()
                visit_block(stmt.body, body_env)
                visit_block(stmt.orelse, orelse_env)
                for name in mutated & local_names:
                    curr_env[name] = UNKNOWN_SYM
                return

            if isinstance(stmt, ast.While):
                mutated = _collect_mutated_names([stmt.test, *stmt.body, *stmt.orelse])
                for name in mutated & local_names:
                    curr_env[name] = UNKNOWN_SYM
                visit_expr(stmt.test, curr_env, empty_shadows)
                body_env = curr_env.copy()
                orelse_env = curr_env.copy()
                visit_block(stmt.body, body_env)
                visit_block(stmt.orelse, orelse_env)
                for name in mutated & local_names:
                    curr_env[name] = UNKNOWN_SYM
                return

            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    visit_expr(item.context_expr, curr_env, empty_shadows)
                    if item.optional_vars is not None:
                        visit_target_subexprs(item.optional_vars, curr_env, empty_shadows)
                        names = set()
                        _extract_target_names(item.optional_vars, names)
                        for name in names:
                            if name in local_names:
                                curr_env[name] = UNKNOWN_SYM
                visit_block(stmt.body, curr_env)
                return

            if isinstance(stmt, ast.Try) or (
                _TRY_STAR_TYPE is not None and isinstance(stmt, _TRY_STAR_TYPE)
            ):
                pre_try_env = curr_env.copy()
                try_env = curr_env.copy()
                visit_block(stmt.body, try_env)

                branch_envs: list[dict[str, SymExpr]] = []
                # Exception can be raised at any point in `try`, so handlers see conservative join.
                handler_base = _join_envs(pre_try_env, try_env)
                for handler in stmt.handlers:
                    h_env = handler_base.copy()
                    if handler.type is not None:
                        visit_expr(handler.type, h_env, empty_shadows)
                    if handler.name is not None and handler.name in local_names:
                        h_env[handler.name] = UNKNOWN_SYM
                    visit_block(handler.body, h_env)
                    if handler.name is not None and handler.name in local_names:
                        h_env[handler.name] = UNKNOWN_SYM
                    branch_envs.append(h_env)

                no_exc_env = try_env.copy()
                visit_block(stmt.orelse, no_exc_env)
                branch_envs.append(no_exc_env)

                after_try = _join_many_envs(branch_envs)
                visit_block(stmt.finalbody, after_try)
                curr_env.clear()
                curr_env.update(after_try)
                return

            if isinstance(stmt, ast.Match):
                visit_expr(stmt.subject, curr_env, empty_shadows)
                case_envs: list[dict[str, SymExpr]] = []
                has_irrefutable = False
                for case in stmt.cases:
                    c_env = curr_env.copy()
                    pat_names: set[str] = set()
                    _extract_pattern_names(case.pattern, pat_names)
                    for name in pat_names:
                        if name in local_names:
                            c_env[name] = UNKNOWN_SYM
                    if case.guard is not None:
                        visit_expr(case.guard, c_env, empty_shadows)
                    else:
                        if isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None:
                            has_irrefutable = True
                    visit_block(case.body, c_env)
                    case_envs.append(c_env)
                if not has_irrefutable:
                    case_envs.append(curr_env.copy())
                merged = _join_many_envs(case_envs)
                curr_env.clear()
                curr_env.update(merged)
                return

            if _TYPE_ALIAS_TYPE is not None and isinstance(stmt, _TYPE_ALIAS_TYPE):
                if isinstance(stmt.name, ast.Name) and stmt.name.id in local_names:
                    curr_env[stmt.name.id] = UNKNOWN_SYM
                return

            if isinstance(stmt, (ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                return

            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    visit_expr(child, curr_env, empty_shadows)

        visit_block(func_node.body, env)

        info = CallableInfo(
            qualified_name=qualified_name,
            kind=kind,
            is_async=isinstance(func_node, ast.AsyncFunctionDef),
        )
        return info, call_sites

    def analyze(self) -> ModuleAnalysis:
        tree = ast.parse(self.source)
        analysis = ModuleAnalysis(path=self.path, module_name=self.module_name, package_name=self.package_name)

        # Tracks latest active top-level callable/class definitions keyed by local symbol name.
        defs_by_name: dict[
            str,
            tuple[dict[str, CallableInfo], list[CallSite], str | None],
        ] = {}

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = (
                    f"{self.module_name}.{stmt.name}"
                    if self.module_name
                    else stmt.name
                )
                info, sites = self._analyze_callable(
                    func_node=stmt,
                    qualified_name=qname,
                    kind="function",
                    enclosing_class=None,
                    dotted_imports=analysis.dotted_imports,
                    referenced_modules=analysis.referenced_modules,
                )
                analysis.module_symbols[stmt.name] = ModCallable(qualified_name=qname)
                defs_by_name[stmt.name] = ({qname: info}, sites, None)

            elif isinstance(stmt, ast.ClassDef):
                cls_qname = (
                    f"{self.module_name}.{stmt.name}"
                    if self.module_name
                    else stmt.name
                )
                method_infos: dict[str, CallableInfo] = {}
                method_sites_by_name: dict[str, list[CallSite]] = {}

                for member in stmt.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        method_qname = f"{cls_qname}.{member.name}"
                        m_info, m_sites = self._analyze_callable(
                            func_node=member,
                            qualified_name=method_qname,
                            kind="method",
                            enclosing_class=cls_qname,
                            dotted_imports=analysis.dotted_imports,
                            referenced_modules=analysis.referenced_modules,
                        )
                        method_infos[method_qname] = m_info
                        method_sites_by_name[method_qname] = m_sites

                flat_method_sites: list[CallSite] = []
                for m_sites in method_sites_by_name.values():
                    flat_method_sites.extend(m_sites)

                analysis.module_symbols[stmt.name] = ModClass(qualified_name=cls_qname)
                defs_by_name[stmt.name] = (method_infos, flat_method_sites, cls_qname)

            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    self._register_module_dep(alias.name, analysis.referenced_modules)
                    submods: set[str] = set()
                    if alias.asname:
                        local_name = alias.asname
                        target_mod = alias.name
                    else:
                        parts = alias.name.split(".")
                        local_name = parts[0]
                        target_mod = local_name
                        for idx in range(2, len(parts) + 1):
                            submod = ".".join(parts[:idx])
                            submods.add(submod)
                            analysis.dotted_imports.add(submod)
                    prev_mod_sym = analysis.module_symbols.get(local_name)
                    if (
                        not alias.asname
                        and isinstance(prev_mod_sym, ModImport)
                        and prev_mod_sym.module_name == target_mod
                    ):
                        merged_subs = prev_mod_sym.dotted_submodules | frozenset(submods)
                    else:
                        merged_subs = frozenset(submods)
                    analysis.module_symbols[local_name] = ModImport(module_name=target_mod, dotted_submodules=merged_subs)
                    defs_by_name.pop(local_name, None)

            elif isinstance(stmt, ast.ImportFrom):
                resolved_mod = resolve_relative_module(self.package_name, stmt.level, stmt.module)
                if resolved_mod is not None:
                    self._register_module_dep(resolved_mod, analysis.referenced_modules)
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    local_name = alias.asname or alias.name
                    if resolved_mod is not None:
                        analysis.referenced_modules.add(f"{resolved_mod}.{alias.name}")
                    analysis.module_symbols[local_name] = ModImportFrom(
                        module_name=resolved_mod,
                        imported_name=alias.name,
                    )
                    defs_by_name.pop(local_name, None)

            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    self._bind_top_target(
                        target,
                        stmt.value,
                        analysis.module_symbols,
                        defs_by_name,
                    )

            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    self._bind_top_target(
                        stmt.target,
                        stmt.value,
                        analysis.module_symbols,
                        defs_by_name,
                    )

            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    analysis.module_symbols[stmt.target.id] = OPAQUE_MOD_SYM
                    defs_by_name.pop(stmt.target.id, None)

            elif isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    names: set[str] = set()
                    _extract_target_names(target, names)
                    for name in names:
                        analysis.module_symbols.pop(name, None)
                        defs_by_name.pop(name, None)

            elif _TYPE_ALIAS_TYPE is not None and isinstance(stmt, _TYPE_ALIAS_TYPE):
                if isinstance(stmt.name, ast.Name):
                    analysis.module_symbols[stmt.name.id] = OPAQUE_MOD_SYM
                    defs_by_name.pop(stmt.name.id, None)

        for callables_map, sites_list, cls_name in defs_by_name.values():
            analysis.callables.update(callables_map)
            analysis.call_sites.extend(sites_list)
            if cls_name is not None:
                analysis.classes.add(cls_name)

        return analysis


# ============================================================================
# 3. Cross-Module Symbol & Call Resolver
# ============================================================================


@dataclass(frozen=True)
class ResolvedModule:
    module_name: str
    dotted_submodules: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ResolvedClass:
    class_name: str


@dataclass(frozen=True)
class ResolvedInstance:
    class_name: str


@dataclass(frozen=True)
class ResolvedCallable:
    qualified_name: str


@dataclass(frozen=True)
class ResolvedOpaque:
    pass


ResolvedEntity: TypeAlias = (ResolvedModule | ResolvedClass | ResolvedInstance | ResolvedCallable | ResolvedOpaque)

OPAQUE_ENTITY = ResolvedOpaque()


class SymbolResolver:
    """
    Resolves symbolic call expressions against the current project snapshot:
    - Same-module functions, classes, and methods (including forward references)
    - Absolute and relative imports, dotted module imports, and import aliases
    - Transitive re-exports (including package __init__.py priority rules) with cycle safety
    - Module-level and function-local aliases
    - Instance methods (`self.m()`, `u = Cls(); u.m()`, `Cls().m()`),
      class/static methods (`cls.m()`, `Cls.m()`), constructors (`Cls()` -> `Cls.__init__`),
      and callable instances (`u()` -> `Cls.__call__`).
    """

    def __init__(
        self,
        modules_by_name: dict[str, ModuleAnalysis],
        known_modules: set[str],
        active_callables: set[str],
        active_classes: set[str],
    ) -> None:
        self._modules = modules_by_name
        self._known_modules = known_modules
        self._callables = active_callables
        self._classes = active_classes
        self._export_memo: dict[tuple[str, str], ResolvedEntity | None] = {}

    def reset_memo(self) -> None:
        self._export_memo = {}

    def _resolve_module_symbol(self, owner_module: str, mod_sym: ModuleSymbol, visited: frozenset[tuple[str, str]]) -> ResolvedEntity | None:
        if isinstance(mod_sym, ModCallable):
            if mod_sym.qualified_name in self._callables:
                return ResolvedCallable(mod_sym.qualified_name)
            return None

        if isinstance(mod_sym, ModClass):
            if mod_sym.qualified_name in self._classes:
                return ResolvedClass(mod_sym.qualified_name)
            return None

        if isinstance(mod_sym, ModImport):
            if mod_sym.module_name in self._known_modules:
                return ResolvedModule(
                    module_name=mod_sym.module_name,
                    dotted_submodules=mod_sym.dotted_submodules,
                )
            return None

        if isinstance(mod_sym, ModImportFrom):
            if mod_sym.module_name is None:
                return None
            return self._resolve_import_from(
                mod_sym.module_name,
                mod_sym.imported_name,
                visited,
            )

        if isinstance(mod_sym, ModAlias):
            return self._eval_sym_expr(owner_module, mod_sym.expr, visited)

        if isinstance(mod_sym, ModOpaque):
            return OPAQUE_ENTITY

        return None

    def _resolve_import_from(
        self,
        target_module: str,
        imported_name: str,
        visited: frozenset[tuple[str, str]],
    ) -> ResolvedEntity | None:
        """
        Resolves `from <target_module> import <imported_name>`:
        1. Explicit binding in `target_module` (e.g. `pkg/__init__.py` or `mod.py`) if present.
        2. Otherwise, submodule `<target_module>.<imported_name>` if it is a project module.
        3. Otherwise, None (unresolved).
        """
        if target_module not in self._known_modules:
            return None

        key = (target_module, imported_name)
        if not visited and key in self._export_memo:
            return self._export_memo[key]

        if key in visited:
            return None

        next_visited = visited | {key}
        mod_analysis = self._modules.get(target_module)

        result: ResolvedEntity | None = None
        if mod_analysis is not None and imported_name in mod_analysis.module_symbols:
            mod_sym = mod_analysis.module_symbols[imported_name]
            result = self._resolve_module_symbol(target_module, mod_sym, next_visited)
        else:
            candidate_submod = f"{target_module}.{imported_name}"
            if candidate_submod in self._known_modules:
                result = ResolvedModule(candidate_submod)

        if not visited:
            self._export_memo[key] = result
        return result

    def _resolve_attribute(
        self,
        caller_module: str,
        base_entity: ResolvedEntity | None,
        attr: str,
        visited: frozenset[tuple[str, str]],
    ) -> ResolvedEntity | None:
        if base_entity is None or isinstance(base_entity, ResolvedOpaque):
            return None

        if isinstance(base_entity, ResolvedModule):
            mod_name = base_entity.module_name
            mod_analysis = self._modules.get(mod_name)
            if mod_analysis is not None and attr in mod_analysis.module_symbols:
                key = (mod_name, attr)
                if key in visited:
                    return None
                return self._resolve_module_symbol(
                    mod_name,
                    mod_analysis.module_symbols[attr],
                    visited | {key},
                )

            candidate_submod = f"{mod_name}.{attr}"
            if candidate_submod in self._known_modules:
                caller_analysis = self._modules.get(caller_module)
                if candidate_submod in base_entity.dotted_submodules or (
                    caller_analysis is not None
                    and candidate_submod in caller_analysis.dotted_imports
                ):
                    return ResolvedModule(
                        module_name=candidate_submod,
                        dotted_submodules=base_entity.dotted_submodules,
                    )
            return None

        if isinstance(base_entity, (ResolvedClass, ResolvedInstance)):
            method_qname = f"{base_entity.class_name}.{attr}"
            if method_qname in self._callables:
                return ResolvedCallable(method_qname)
            return None

        return None

    def _eval_sym_expr(self, caller_module: str, expr: SymExpr, visited: frozenset[tuple[str, str]]) -> ResolvedEntity | None:
        if isinstance(expr, SymUnknown):
            return None

        if isinstance(expr, SymSelf):
            if expr.class_name in self._classes:
                return ResolvedInstance(expr.class_name)
            return None

        if isinstance(expr, SymCls):
            if expr.class_name in self._classes:
                return ResolvedClass(expr.class_name)
            return None

        if isinstance(expr, SymName):
            mod_analysis = self._modules.get(caller_module)
            if mod_analysis is None:
                return None
            mod_sym = mod_analysis.module_symbols.get(expr.name)
            if mod_sym is None:
                return None
            key = (caller_module, expr.name)
            if key in visited:
                return None
            return self._resolve_module_symbol(caller_module, mod_sym, visited | {key})

        if isinstance(expr, SymBound):
            return self._resolve_module_symbol(caller_module, expr.symbol, visited)

        if isinstance(expr, SymLocalImport):
            if expr.imported_name is None:
                if expr.module_name in self._known_modules:
                    return ResolvedModule(
                        module_name=expr.module_name,
                        dotted_submodules=expr.dotted_submodules,
                    )
                return None
            return self._resolve_import_from(expr.module_name, expr.imported_name, visited)

        if isinstance(expr, SymAttr):
            base_entity = self._eval_sym_expr(caller_module, expr.base, visited)
            return self._resolve_attribute(caller_module, base_entity, expr.attr, visited)

        if isinstance(expr, SymCallResult):
            callee_entity = self._eval_sym_expr(caller_module, expr.callee, visited)
            if isinstance(callee_entity, ResolvedClass) and callee_entity.class_name in self._classes:
                return ResolvedInstance(callee_entity.class_name)
            return None

        return None

    def resolve_call_site(self, caller_module: str, call_site: CallSite) -> str | None:
        entity = self._eval_sym_expr(caller_module, call_site.callee, frozenset())
        if isinstance(entity, ResolvedCallable):
            return entity.qualified_name if entity.qualified_name in self._callables else None

        if isinstance(entity, ResolvedClass):
            init_qname = f"{entity.class_name}.__init__"
            return init_qname if init_qname in self._callables else None

        if isinstance(entity, ResolvedInstance):
            call_qname = f"{entity.class_name}.__call__"
            return call_qname if call_qname in self._callables else None

        return None


# ============================================================================
# 4. Incremental Call Graph & Transitive Impact Engine
# ============================================================================


class CallGraphEngine:
    """
    Maintains the project's directed call graph G = (V, E) across file edits and
    answers transitive IMPACT queries efficiently.
    """

    _BATCH_PRECOMPUTE_THRESHOLD = 48

    def __init__(self, initial_files: list[SourceFile]) -> None:
        self._path_to_module: dict[str, str] = {}
        self._modules_by_name: dict[str, ModuleAnalysis] = {}
        self._known_modules: set[str] = set()
        self._active_callables: set[str] = set()
        self._active_classes: set[str] = set()

        # Reverse module dependency index: target_mod -> set of importing module names
        self._importers_by_module: dict[str, set[str]] = {}

        # Call graph storage:
        #   _edges_by_module[module_name] = set of (caller, callee) resolved in that module
        #   _incoming_callers[callee]     = set of callers with a direct edge caller -> callee
        self._edges_by_module: dict[str, set[tuple[str, str]]] = {}
        self._incoming_callers: dict[str, set[str]] = {}

        # Query caching & lazy Tarjan SCC batch index for heavy query workloads
        self._impact_cache: dict[str, int] = {}
        self._uncached_queries_since_change = 0
        self._scc_precomputed = False

        self._resolver = SymbolResolver(
            modules_by_name=self._modules_by_name,
            known_modules=self._known_modules,
            active_callables=self._active_callables,
            active_classes=self._active_classes,
        )

        self._initialize_project(initial_files)

    def _register_known_module_paths(self, path: str) -> None:
        module_name, _ = path_to_module_and_package(path)
        self._path_to_module[path] = module_name
        if module_name:
            parts = module_name.split(".")
            for idx in range(1, len(parts) + 1):
                self._known_modules.add(".".join(parts[:idx]))

    def _attach_module_metadata(self, analysis: ModuleAnalysis) -> None:
        mod_name = analysis.module_name
        self._modules_by_name[mod_name] = analysis
        self._active_callables.update(analysis.callables.keys())
        self._active_classes.update(analysis.classes)
        for dep in analysis.referenced_modules:
            bucket = self._importers_by_module.get(dep)
            if bucket is None:
                self._importers_by_module[dep] = {mod_name}
            else:
                bucket.add(mod_name)

    def _detach_module_metadata(self, analysis: ModuleAnalysis) -> None:
        mod_name = analysis.module_name
        self._active_callables.difference_update(analysis.callables.keys())
        self._active_classes.difference_update(analysis.classes)
        for dep in analysis.referenced_modules:
            importers = self._importers_by_module.get(dep)
            if importers is not None:
                importers.discard(mod_name)
                if not importers:
                    self._importers_by_module.pop(dep, None)

    def _recompute_module_edges(self, module_name: str) -> bool:
        """
        Re-resolves all call sites of `module_name` and updates `_incoming_callers`.
        Returns True if the directed edge set contributed by `module_name` changed.
        """
        analysis = self._modules_by_name.get(module_name)
        new_edges: set[tuple[str, str]] = set()

        if analysis is not None:
            for site in analysis.call_sites:
                if site.caller not in self._active_callables:
                    continue
                callee = self._resolver.resolve_call_site(module_name, site)
                if callee is not None and callee in self._active_callables:
                    new_edges.add((site.caller, callee))

        old_edges = self._edges_by_module.get(module_name, set())
        if new_edges == old_edges:
            if module_name not in self._edges_by_module:
                self._edges_by_module[module_name] = new_edges
            return False

        for caller, callee in old_edges:
            if (caller, callee) not in new_edges:
                callers_set = self._incoming_callers.get(callee)
                if callers_set is not None:
                    callers_set.discard(caller)
                    if not callers_set:
                        self._incoming_callers.pop(callee, None)

        for caller, callee in new_edges:
            if (caller, callee) not in old_edges:
                callers_set = self._incoming_callers.get(callee)
                if callers_set is None:
                    self._incoming_callers[callee] = {caller}
                else:
                    callers_set.add(caller)

        self._edges_by_module[module_name] = new_edges
        return True

    def _initialize_project(self, initial_files: list[SourceFile]) -> None:
        for sf in initial_files:
            self._register_known_module_paths(sf.path)

        for sf in initial_files:
            analysis = ModuleAnalyzer(path=sf.path, source=sf.source).analyze()
            self._attach_module_metadata(analysis)

        for mod_name in self._modules_by_name:
            self._recompute_module_edges(mod_name)

    def _collect_dependent_modules(self, root_module: str) -> set[str]:
        """Finds all loaded modules transitively importing `root_module`."""
        affected: set[str] = {root_module}
        work = [root_module]
        while work:
            curr = work.pop()
            importers = self._importers_by_module.get(curr)
            if importers:
                for imp in importers:
                    if imp not in affected:
                        affected.add(imp)
                        work.append(imp)
        return affected

    def _invalidate_query_state(self) -> None:
        self._impact_cache = {}
        self._uncached_queries_since_change = 0
        self._scc_precomputed = False

    def apply_edit(self, path: str, new_source: str) -> None:
        """
        Re-analyzes only the edited source file and incrementally re-resolves
        only modules whose call edges could be affected.
        """
        if path not in self._path_to_module:
            self._register_known_module_paths(path)

        module_name = self._path_to_module[path]
        old_analysis = self._modules_by_name.get(module_name)
        old_surface = old_analysis.public_surface() if old_analysis is not None else None

        new_analysis = ModuleAnalyzer(path=path, source=new_source).analyze()
        new_surface = new_analysis.public_surface()

        if old_analysis is not None:
            self._detach_module_metadata(old_analysis)
        self._attach_module_metadata(new_analysis)

        surface_changed = old_surface != new_surface
        if not surface_changed:
            # Fast path: only internal function/method bodies changed in `module_name`.
            edges_changed = self._recompute_module_edges(module_name)
            if edges_changed:
                self._invalidate_query_state()
            return

        # Public exports, classes, or callable definitions changed: clear export memo
        # and re-resolve all modules transitively importing `module_name`.
        self._resolver.reset_memo()
        modules_to_refresh = self._collect_dependent_modules(module_name)

        any_edge_change = False
        for mod_to_update in modules_to_refresh:
            if mod_to_update in self._modules_by_name:
                if self._recompute_module_edges(mod_to_update):
                    any_edge_change = True

        old_callables = old_surface[0] if old_surface is not None else frozenset()
        vertices_changed = old_callables != new_surface[0]
        if any_edge_change or vertices_changed:
            self._invalidate_query_state()

    def _precompute_all_impacts_tarjan(self) -> None:
        """
        Computes exact IMPACT counts for all active callables in one pass using
        iterative Tarjan's SCC decomposition on the reverse call graph followed
        by topological bitset propagation over the condensation DAG.
        """
        nodes = list(self._active_callables)
        num_nodes = len(nodes)
        if num_nodes == 0:
            self._scc_precomputed = True
            return

        node_to_id = {name: idx for idx, name in enumerate(nodes)}
        rev_adj: list[list[int]] = [[] for _ in range(num_nodes)]
        for callee, callers in self._incoming_callers.items():
            u = node_to_id.get(callee)
            if u is None:
                continue
            adj_u = rev_adj[u]
            for caller in callers:
                v = node_to_id.get(caller)
                if v is not None:
                    adj_u.append(v)

        tin = [-1] * num_nodes
        low = [0] * num_nodes
        on_stack = [False] * num_nodes
        tarjan_stack: list[int] = []
        comp_of = [-1] * num_nodes
        comp_members: list[list[int]] = []
        timer = 0

        call_stack: list[tuple[int, int]] = []
        for start in range(num_nodes):
            if tin[start] != -1:
                continue
            tin[start] = low[start] = timer
            timer += 1
            tarjan_stack.append(start)
            on_stack[start] = True
            call_stack.append((start, 0))

            while call_stack:
                v, edge_idx = call_stack[-1]
                neighbors = rev_adj[v]
                if edge_idx < len(neighbors):
                    call_stack[-1] = (v, edge_idx + 1)
                    w = neighbors[edge_idx]
                    if tin[w] == -1:
                        tin[w] = low[w] = timer
                        timer += 1
                        tarjan_stack.append(w)
                        on_stack[w] = True
                        call_stack.append((w, 0))
                    elif on_stack[w]:
                        if tin[w] < low[v]:
                            low[v] = tin[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if low[v] < low[parent]:
                            low[parent] = low[v]

                    if low[v] == tin[v]:
                        cid = len(comp_members)
                        members: list[int] = []
                        while True:
                            member = tarjan_stack.pop()
                            on_stack[member] = False
                            comp_of[member] = cid
                            members.append(member)
                            if member == v:
                                break
                        comp_members.append(members)

        num_comps = len(comp_members)
        comp_bits = [0] * num_comps
        for cid, members in enumerate(comp_members):
            bits = 0
            for m in members:
                bits |= 1 << m
            comp_bits[cid] = bits

        strict_external_bits = [0] * num_comps
        full_comp_reach = [0] * num_comps
        for cid in range(num_comps):
            ext_mask = 0
            seen_child_comps: set[int] = set()
            for u in comp_members[cid]:
                for w in rev_adj[u]:
                    child_cid = comp_of[w]
                    if child_cid != cid and child_cid not in seen_child_comps:
                        seen_child_comps.add(child_cid)
                        ext_mask |= full_comp_reach[child_cid]
            strict_external_bits[cid] = ext_mask
            full_comp_reach[cid] = comp_bits[cid] | ext_mask

        for cid, members in enumerate(comp_members):
            intra_scc_callers = len(members) - 1
            external_callers = strict_external_bits[cid].bit_count()
            impact_count = intra_scc_callers + external_callers
            for m in members:
                self._impact_cache[nodes[m]] = impact_count

        self._scc_precomputed = True

    def query_impact(self, target: str) -> int:
        """
        Returns |{ v in V \\ {target} : v ->+ target }|.
        """
        if target not in self._active_callables:
            return 0

        cached = self._impact_cache.get(target)
        if cached is not None:
            return cached

        if (
            not self._scc_precomputed
            and self._uncached_queries_since_change >= self._BATCH_PRECOMPUTE_THRESHOLD
            and len(self._active_callables) >= 64
        ):
            self._precompute_all_impacts_tarjan()
            return self._impact_cache.get(target, 0)

        self._uncached_queries_since_change += 1

        seen: set[str] = {target}
        work = [target]
        while work:
            curr = work.pop()
            direct_callers = self._incoming_callers.get(curr)
            if direct_callers:
                for caller in direct_callers:
                    if caller not in seen:
                        seen.add(caller)
                        work.append(caller)

        count = len(seen) - 1
        self._impact_cache[target] = count
        return count


# ============================================================================
# 5. Program Entrypoint
# ============================================================================


def execute_protocol(raw_input: str) -> str:
    """Runs the full protocol stream and returns formatted stdout text."""
    parsed = InputParser(raw_input).parse()
    engine = CallGraphEngine(parsed.files)

    outputs: list[str] = []
    for op in parsed.operations:
        if isinstance(op, ImpactQuery):
            outputs.append(str(engine.query_impact(op.qualified_name)))
        elif isinstance(op, EditOperation):
            engine.apply_edit(op.path, op.source)

    if not outputs:
        return ""
    return "\n".join(outputs) + "\n"


def main() -> int:
    # Guard against deep AST nesting in large generated expressions.
    if sys.getrecursionlimit() < 20000:
        sys.setrecursionlimit(20000)

    raw_data = sys.stdin.buffer.read().decode("utf-8")
    result = execute_protocol(raw_data)
    if result:
        sys.stdout.buffer.write(result.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())