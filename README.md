# Python Static Call Graph & Impact Analyzer

A self-contained static analysis engine for Python projects that constructs and incrementally maintains a function/method-level directed call graph across source edits and answers transitive impact queries (`IMPACT`) over standard input/output.

## Execution

```bash
python3 solution.py < input.txt
```

Run the automated test suite:

```bash
python3 -m unittest discover -s tests -v
```

No third-party dependencies, installation steps, or filesystem access are used during execution (`Python 3.10+`, standard library only).

---

## 1. Architecture

`solution.py` is organized into five decoupled layers with explicit data models between stages:

1. **`InputParser` (Protocol Layer)**  
   Reads the UTF-8 stream split strictly on `\n` (stripping at most a single trailing `\r` per line, never calling `str.splitlines()`), parses initial `FILE <path> <L>` blocks and sequential `IMPACT` / `EDIT` operations, preserves blank lines and indentation inside `L`-line bodies, and ignores any trailing stream content after the declared operation count `Q`.
2. **`ModuleAnalyzer` & `_FunctionLocalScanner` (Single-File AST & Scope Layer)**  
   Parses a single file with `ast.parse` and extracts:
   - Supported callable definitions (`def` / `async def` at module top level and direct methods of module-level classes).
   - Module-level symbol bindings (`ModCallable`, `ModClass`, `ModImport`, `ModImportFrom`, `ModAlias`, `ModOpaque`), applying Python's top-level redefinition semantics where the last unconditional definition wins.
   - Intra-procedural symbolic call sites (`CallSite`) expressed via module-independent symbolic expressions (`SymExpr`), so unedited files never need to be re-parsed when another module changes.
3. **`SymbolResolver` (Cross-Module Name & Call Resolution Layer)**  
   Evaluates symbolic call expressions against the current project snapshot—resolving modules, namespace packages, relative imports, transitive re-exports, aliases, constructors, and bound/unbound methods—with cycle-safe export memoization.
4. **`CallGraphEngine` (Incremental Graph & Query Layer)**  
   Maintains active graph vertices `V`, per-module forward edge sets, a global reverse adjacency map (`callee -> set[caller]`), a reverse module-dependency index (`target_module -> set[importer_module]`), query result caching, and adaptive Tarjan SCC batch indexing.
5. **`execute_protocol` / `main` (CLI Entrypoint)**  
   Streams exact decimal integers terminated by `\n` for each `IMPACT` query and produces empty stdout when no `IMPACT` operations occur.

---

## 2. Call Resolution

- **Modules & Namespace Packages**: File paths are canonicalized (`pkg/sub.py -> pkg.sub`, `pkg/__init__.py -> pkg`). Intermediate directories without `__init__.py` are registered as implicit namespace packages.
- **Same-Module & Forward Calls**: Functions and methods resolve unbound names against the enclosing module's final symbol table (`SymName`), supporting forward calls to callables defined later in the same file.
- **Direct, Dotted, Aliased & Relative Imports**:
  - Supports `import m`, `import m as alias`, `import pkg.sub.mod` (carrying accessible dotted submodules without leaking side-effects across unrelated files), and `from m import x [as y]`.
  - Relative imports (`from .helpers import task`, `from ..common import utility`, `from . import helpers`) are resolved against the importing file's package context (distinguishing regular modules from `__init__.py` packages). Relative imports climbing past the top-level package root are marked unresolved.
- **Re-exports & `__init__.py` Priority**:
  - `from pkg import name` resolves explicit symbols exported by `pkg/__init__.py` first; if absent, falls back to submodule `pkg.name` if it exists in the project; otherwise resolves to `None`.
  - Arbitrary transitive re-export chains resolve directly to the underlying canonical callable/class/module without turning intermediate aliases into graph nodes. Circular re-export chains are detected via a `visited` `(module, symbol)` set and safely treated as unresolved.
- **Lexical Scope, Shadowing & Local Aliases**:
  - `_FunctionLocalScanner` computes the exact function-local variable set following Python `symtable` rules: parameters, assignments, `:=` walrus targets (including PEP 572 leakage out of comprehensions), local `import`s, nested `def`/`class` names, `except ... as e`, and `match`/`case` pattern bindings, minus `global` declarations.
  - Names bound anywhere in a function scope do not fall back to module globals even prior to assignment (`UnboundLocalError` semantics).
  - Comprehension targets shadow outer names inside filters, subsequent generators, and element expressions, while keeping `generators[0].iter` in the enclosing scope and avoiding leakage after the comprehension.
  - Intra-procedural flow tracks module/local aliases (`fn = target; fn()`), local imports, and conservative lattice joins (`_join_envs`) across `if/else`, `try/except`, `match`, and loops.
- **Classes, Methods & Constructors**:
  - Instance methods bind their first positional parameter to `SymSelf(cls)`, resolving `self.method()` to `module.Class.method`.
  - `@classmethod` (and `__new__`) binds its first positional parameter to `SymCls(cls)`, resolving `cls.method()` and `cls()` (`Class.__init__`).
  - `@staticmethod` treats all parameters as ordinary locals (preventing false resolution if a parameter is named `self`).
  - Direct class calls `Cls()` resolve to `Cls.__init__` when defined on `Cls` (classes themselves are never counted as callable vertices).
  - Local instances (`u = Cls(); u.save()`), inline chained instantiations (`Cls().save()`), class-qualified calls (`Cls.method()`), and callable instances (`u()` -> `Cls.__call__`) are resolved when unambiguous.

---

## 3. Graph Model

- **Vertices (`V`)**: Canonical qualified names (`str`) of currently defined module-level functions (`module.func`) and direct methods of module-level classes (`module.Class.method`), both `def` and `async def`. Nested functions, lambdas, nested classes, and class symbols themselves are excluded from `V`.
- **Edges (`E`)**: Directed edges `u -> v` deduplicated via `set[tuple[str, str]]` per module and mirrored into `_incoming_callers: dict[str, set[str]]` (`v -> {u : u -> v}`). Repeated syntactic calls from `u` to `v` produce a single logical edge. Nested call arguments such as `second(first())` inside `caller` emit `caller -> second` and `caller -> first` (never `second -> first`).
- **Cycles**: Self-loops (`f -> f`) and multi-node cycles (`a -> b -> c -> a`) are stored naturally in `_incoming_callers` and handled without infinite traversal via explicit `seen` sets and SCC condensation.

---

## 4. Impact Queries

For a target `x`, `Impact(x) = |{ v in V \ {x} : v ->+ x }|`:

- If `x` is not in `V`, `query_impact(x)` immediately returns `0` in $O(1)$.
- **On-Demand Reverse Traversal + Memoization**: An iterative worklist traversal over `_incoming_callers` starting at `x` visits each ancestor once in $O(|V_{\text{anc}}| + |E_{\text{anc}}|)$ worst-case time, returning `len(seen) - 1` (excluding `x` itself) and caching `_impact_cache[x]`. Subsequent queries for `x` on the same graph snapshot run in **$O(1)$**.
- **Adaptive Batch SCC Acceleration**: When a single graph snapshot receives many distinct uncached queries ($\ge 48$ misses on graphs with $|V| \ge 64$), the engine runs an **iterative Tarjan Strongly Connected Components** pass on the reverse graph in $O(|V| + |E|)$ followed by bottom-up bitset union (`int` bitmasks) over the condensation DAG in $O((|V| + |E_{\text{dag}}|) \cdot |V| / w)$, populating exact counts for all vertices so every remaining query on that snapshot runs in **$O(1)$**.

---

## 5. Edit Processing

When `EDIT <path> <L>` replaces a file's contents:

1. **AST Re-Parsing**: Only the single edited file `<path>` is parsed and analyzed by `ModuleAnalyzer`. Unedited files are **never** re-parsed; their `ModuleAnalysis` and symbolic `CallSite` records are reused directly.
2. **Public-Surface Fast Path**: Each module exposes a `public_surface()` tuple `(callable_names, class_names, module_symbols, dotted_imports)`. If an edit only modifies internal function/method bodies without changing the module's public surface, **only that single module's call sites** are re-resolved; no other module can change its resolution.
3. **Selective Cross-File Re-Resolution**: When `public_surface()` changes (e.g., adding/deleting a callable or method, changing a re-export in `api.py`, or modifying `pkg/__init__.py`), the resolver's export memo is reset and `_collect_dependent_modules` traverses `_importers_by_module` to re-resolve call sites **only** in modules that directly or transitively import the edited module.
4. **Cache Invalidation**: `_impact_cache` and batch SCC state are invalidated whenever the vertex set `V` or any module's resolved edge set changes; no-op edits (e.g., comments/whitespace) preserve existing cached query answers.

---

## 6. Performance & Trade-Offs

| Optimization | Benefit | Trade-Off |
|---|---|---|
| Symbolic `SymExpr` call-site representation | Eliminates `ast.parse` on unedited files during cross-file edits | Slight memory overhead per call site vs raw strings |
| `public_surface()` check on `EDIT` | Body-only edits run in $O(\text{edited file})$ regardless of project size | Stores per-module symbol table dictionary |
| Reverse module-import index | Re-resolves only transitive importers on export/signature edits | Maintains reverse dependency sets on edit |
| Hybrid reverse DFS + lazy Tarjan bitset DP | Fast $O(\text{ancestors})$ for sparse/interleaved edits AND $O(1)$ amortized for heavy query batches | Bitset memory $O(|V|^2 / 64)$ only allocated when batch threshold is crossed |

---

## 7. Limitations

By design and specification, dynamic Python features outside the static contract are conservatively treated as unresolved rather than guessed:

- Inheritance hierarchies, MRO, and `super()` resolution.
- Higher-order functions (callbacks passed as arguments or returned from functions) and decorator call wrapping.
- Interprocedural data flow and general return-type / container-element type inference (`handlers[0]()`, `getattr(obj, name)()`, `eval`/`exec`).
- Nested functions, lambdas, closures, and nested classes as callable graph nodes.
- Wildcard imports (`from module import *`) and conditional runtime-mutated module globals.

---

## 8. Testing

`tests/test_solution.py` contains 20 end-to-end test cases covering all specification areas:

- **Protocol & Standalone Execution**: Exact specification sample, `\r\n` (CRLF) handling without `splitlines()`, embedded `FILE`/`EDIT`/`IMPACT` strings inside Python source, missing final newline, ignored trailing input after `Q`, `L = 0` empty files, empty stdout when no `IMPACT` queries exist, and subprocess execution of `solution.py` copied alone into an isolated temporary directory.
- **Aliases & Re-Exports**: Import aliases, dotted package imports, implicit namespace packages, relative imports (including `__init__.py` vs submodule package context and rejection of imports beyond project root), multi-hop re-exports, `pkg/__init__.py` explicit export priority over submodules, and circular re-export termination.
- **Lexical Scope & Shadowing**: Parameter shadowing, local variable shadowing (including `UnboundLocalError` lexical shadowing prior to assignment), nested `def` shadowing, comprehension target shadowing (preserving outer `generators[0].iter` and non-leakage after comprehension), `global` declarations, walrus (`:=`) expressions, branch lattice joins (`if/else`), and function-local imports.
- **OOP Resolution**: Instance methods (`self`), `@classmethod` (`cls`), `@staticmethod` parameter non-binding, `__init__` constructors, `__call__` instances, local instance variables, and chained constructor calls (`Repo().fetch()`).
- **Cycles, Edits & Caching**: Direct self-recursion (`0`), multi-node mutual recursion cycles, nested call expressions (`second(first())`), cross-file re-export edits, class-to-function symbol replacement edits, `pkg/__init__.py` override edits, unsupported dynamic calls, and a 200-node cyclic/chain batch query + cache invalidation test.