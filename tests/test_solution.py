from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from solution import execute_protocol


def build_stream(
    files: dict[str, str],
    operations: list[tuple[str, str] | tuple[str, str, str]],
    *,
    crlf: bool = False,
    trailing_newline: bool = True,
    extra_trailing_text: str = "",
) -> str:
    """Helper to serialize files and operations into exact stdin protocol format."""
    chunks: list[str] = [str(len(files))]

    for path, src in files.items():
        if src == "":
            chunks.append(f"FILE {path} 0")
        else:
            src_lines = src.split("\n")
            chunks.append(f"FILE {path} {len(src_lines)}")
            chunks.extend(src_lines)

    chunks.append(str(len(operations)))
    for op in operations:
        if op[0] == "IMPACT":
            chunks.append(f"IMPACT {op[1]}")
        elif op[0] == "EDIT":
            _, path, src = op
            if src == "":
                chunks.append(f"EDIT {path} 0")
            else:
                src_lines = src.split("\n")
                chunks.append(f"EDIT {path} {len(src_lines)}")
                chunks.extend(src_lines)
        else:
            raise ValueError(f"Unknown op: {op}")

    sep = "\r\n" if crlf else "\n"
    payload = sep.join(chunks)
    if trailing_newline:
        payload += sep
    if extra_trailing_text:
        payload += extra_trailing_text
    return payload


def run_impacts(
    files: dict[str, str],
    operations: list[tuple[str, str] | tuple[str, str, str]],
) -> list[int]:
    clean_files = {
        p: textwrap.dedent(code).strip("\n") if code else ""
        for p, code in files.items()
    }
    clean_ops: list[tuple[str, str] | tuple[str, str, str]] = []
    for op in operations:
        if op[0] == "EDIT":
            src = textwrap.dedent(op[2]).strip("\n") if op[2] else ""
            clean_ops.append(("EDIT", op[1], src))
        else:
            clean_ops.append(op)

    out = execute_protocol(build_stream(clean_files, clean_ops))
    if out == "":
        return []
    assert out.endswith("\n")
    return [int(x) for x in out[:-1].split("\n")]


class TestProtocolAndInterface(unittest.TestCase):
    def test_complete_sample_from_spec(self) -> None:
        raw = (
            "3\n"
            "FILE utils.py 5\n"
            "def helper():\n"
            "    return 1\n"
            "\n"
            "def parse(x):\n"
            "    return helper() + x\n"
            "FILE models.py 6\n"
            "class User:\n"
            "    def save(self):\n"
            "        self.validate()\n"
            "\n"
            "    def validate(self):\n"
            "        return True\n"
            "FILE service.py 8\n"
            "from utils import parse as p\n"
            "from models import User\n"
            "\n"
            "def run():\n"
            "    return p(1)\n"
            "\n"
            "def create():\n"
            "    User()\n"
            "5\n"
            "IMPACT utils.helper\n"
            "IMPACT models.User.validate\n"
            "EDIT service.py 8\n"
            "from utils import parse as p\n"
            "from models import User\n"
            "\n"
            "def run():\n"
            "    return 0\n"
            "\n"
            "def create():\n"
            "    User()\n"
            "IMPACT utils.helper\n"
            "IMPACT utils.parse\n"
        )
        self.assertEqual(execute_protocol(raw), "2\n1\n1\n0\n")

    def test_crlf_no_trailing_newline_protocol_keywords_in_source_and_trailing_garbage(
        self,
    ) -> None:
        src_a = (
            "def target():\n"
            '    msg = """\n'
            "FILE fake.py 99\n"
            "EDIT other.py 10\n"
            "IMPACT a.target\n"
            '"""\n'
            "    return msg"
        )
        src_b = "from a import target\ndef caller():\n    return target()"
        stream = build_stream(
            {"a.py": src_a, "b.py": src_b},
            [("IMPACT", "a.target")],
            crlf=True,
            trailing_newline=False,
            extra_trailing_text="\r\nIMPACT a.target\r\nEXTRA IGNORED DATA",
        )
        self.assertEqual(execute_protocol(stream), "1\n")

    def test_empty_files_and_no_impact_operations_produce_empty_stdout(self) -> None:
        stream = build_stream(
            {"empty.py": "", "mod.py": "def f():\n    pass"},
            [("EDIT", "mod.py", "")],
        )
        self.assertEqual(execute_protocol(stream), "")

    def test_whitespace_around_counts_and_carriage_return_inside_string(self) -> None:
        # Internal bare \r inside a line must NOT be split as a line break (unlike splitlines()).
        src = "def f():\n    s = 'abc\\rdef'\n    return g()\ndef g():\n    return 1"
        raw = f"  1  \nFILE m.py 5\n{src}\n  1 \nIMPACT m.g"
        self.assertEqual(execute_protocol(raw), "1\n")

    def test_standalone_execution_in_isolated_temp_directory(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        solution_src = repo_root / "solution.py"

        with tempfile.TemporaryDirectory() as tmp_dir:
            isolated_solution = Path(tmp_dir) / "solution.py"
            shutil.copy2(solution_src, isolated_solution)

            payload = build_stream(
                {
                    "a.py": "def leaf():\n    pass",
                    "b.py": "from a import leaf\ndef entry():\n    leaf()",
                },
                [("IMPACT", "a.leaf")],
            )
            proc = subprocess.run(
                [sys.executable, str(isolated_solution)],
                input=payload.encode("utf-8"),
                capture_output=True,
                cwd=tmp_dir,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr.decode("utf-8"))
            self.assertEqual(proc.stdout.decode("utf-8"), "1\n")
            # Ensure no extra cache/state files were written in tmp_dir.
            self.assertEqual(
                [p.name for p in Path(tmp_dir).iterdir() if p.name != "__pycache__"],
                ["solution.py"],
            )


class TestCallableDiscoveryAndGraphSemantics(unittest.TestCase):
    def test_sync_async_methods_nested_excluded_and_class_not_counted(self) -> None:
        res = run_impacts(
            {
                "svc.py": """
                def leaf():
                    pass

                async def async_step():
                    leaf()

                class Worker:
                    def start(self):
                        def nested_helper():
                            leaf()
                        class NestedCls:
                            def run(self):
                                leaf()
                        async_step()

                    async def finish(self):
                        self.start()
                """
            },
            [
                ("IMPACT", "svc.leaf"),
                ("IMPACT", "svc.Worker"),
                ("IMPACT", "svc.Worker.start.nested_helper"),
            ],
        )
        # async_step -> leaf, Worker.start -> async_step, Worker.finish -> Worker.start (total 3).
        # Nested function/class bodies do not add callers, and Worker itself is not a callable node.
        self.assertEqual(res, [3, 0, 0])

    def test_duplicate_redefinitions_keep_latest_unconditional_definition(self) -> None:
        res = run_impacts(
            {
                "mod.py": """
                def old_dep():
                    pass

                def new_dep():
                    pass

                def worker():
                    old_dep()

                def worker():
                    new_dep()

                class Handler:
                    def old_method(self):
                        old_dep()
                    def run(self):
                        old_dep()

                class Handler:
                    def run(self):
                        new_dep()
                    def run(self):
                        worker()
                """
            },
            [
                ("IMPACT", "mod.old_dep"),
                ("IMPACT", "mod.new_dep"),
                ("IMPACT", "mod.Handler.old_method"),
            ],
        )
        # worker -> new_dep; second Handler.run -> worker -> new_dep.
        self.assertEqual(res, [0, 2, 0])

    def test_duplicate_calls_references_and_nested_call_expressions(self) -> None:
        res = run_impacts(
            {
                "mod.py": """
                def first():
                    return 1

                def second(x, y=None):
                    return x

                def ref_only():
                    fn = first
                    items = [first, second]
                    return fn, items

                def caller():
                    first()
                    first()
                    second(first(), y=first())
                """
            },
            [
                ("IMPACT", "mod.first"),
                ("IMPACT", "mod.second"),
            ],
        )
        # Only `caller` calls `first` and `second`; `second` does NOT call `first`; `ref_only` calls neither.
        self.assertEqual(res, [1, 1])

    def test_self_recursion_and_cyclic_dependencies(self) -> None:
        res = run_impacts(
            {
                "cyc.py": """
                def solo():
                    solo()

                def a():
                    b()

                def b():
                    c()

                def c():
                    a()

                def entry():
                    a()
                """
            },
            [
                ("IMPACT", "cyc.solo"),
                ("IMPACT", "cyc.a"),
                ("IMPACT", "cyc.b"),
                ("IMPACT", "cyc.c"),
                ("IMPACT", "cyc.entry"),
            ],
        )
        # For a, b, c: each is reached by the other 2 in the cycle + `entry` = 3.
        self.assertEqual(res, [0, 3, 3, 3, 0])


class TestImportsAliasesAndReExports(unittest.TestCase):
    def test_direct_aliased_dotted_and_namespace_package_imports(self) -> None:
        res = run_impacts(
            {
                "utils.py": """
                def process():
                    pass
                """,
                "ns_pkg/sub/tools.py": """
                def action():
                    pass
                """,
                "c1.py": """
                from utils import process as execute
                def r1():
                    execute()
                """,
                "c2.py": """
                import utils as u
                def r2():
                    u.process()
                """,
                "c3.py": """
                import ns_pkg.sub.tools
                def r3():
                    ns_pkg.sub.tools.action()
                """,
                "c4.py": """
                from ns_pkg.sub import tools
                def r4():
                    tools.action()
                """,
            },
            [
                ("IMPACT", "utils.process"),
                ("IMPACT", "ns_pkg.sub.tools.action"),
            ],
        )
        self.assertEqual(res, [2, 2])

    def test_relative_imports_and_beyond_root_rejection(self) -> None:
        res = run_impacts(
            {
                "outside.py": """
                def utility():
                    pass
                """,
                "pkg/__init__.py": "",
                "pkg/common.py": """
                def utility():
                    pass
                """,
                "pkg/services/__init__.py": """
                from .helpers import task as exported_task
                """,
                "pkg/services/helpers.py": """
                def task():
                    pass
                """,
                "pkg/services/worker.py": """
                from .helpers import task
                from ..common import utility
                from . import helpers
                from ...outside import utility as invalid_rel

                def w1():
                    task()

                def w2():
                    helpers.task()

                def w3():
                    utility()

                def w4():
                    invalid_rel()
                """,
                "app.py": """
                from pkg.services import exported_task
                def main():
                    exported_task()
                """,
            },
            [
                ("IMPACT", "pkg.services.helpers.task"),
                ("IMPACT", "pkg.common.utility"),
                ("IMPACT", "outside.utility"),
            ],
        )
        # w1, w2, app.main -> task (3); w3 -> pkg.common.utility (1); w4 invalid relative -> 0.
        self.assertEqual(res, [3, 1, 0])

    def test_transitive_reexports_package_init_priority_and_circular_reexports(
        self,
    ) -> None:
        res = run_impacts(
            {
                "core.py": """
                def execute():
                    pass
                """,
                "api.py": """
                from core import execute as run
                """,
                "facade.py": """
                from api import run as launch
                """,
                "pkg/__init__.py": """
                def sub():
                    pass
                """,
                "pkg/sub.py": """
                def sub():
                    pass
                """,
                "cyc_a.py": """
                from cyc_b import loop_sym
                """,
                "cyc_b.py": """
                from cyc_a import loop_sym
                """,
                "main.py": """
                from facade import launch
                from pkg import sub
                from cyc_a import loop_sym

                def start():
                    launch()
                    sub()
                    loop_sym()
                """,
            },
            [
                ("IMPACT", "core.execute"),
                ("IMPACT", "pkg.sub"),
                ("IMPACT", "pkg.sub.sub"),
            ],
        )
        # Explicit `def sub` in pkg/__init__.py (`pkg.sub`) wins over submodule `pkg/sub.py`.
        self.assertEqual(res, [1, 1, 0])


class TestScopesShadowingAliasesAndOOP(unittest.TestCase):
    def test_parameter_local_nested_comprehension_and_global_shadowing(self) -> None:
        res = run_impacts(
            {
                "scope_mod.py": """
                def target():
                    return [1, 2]

                def param_shadow(target):
                    return target()

                def local_assign_shadow():
                    target = lambda: 0
                    return target()

                def unbound_before_local_assign(flag):
                    if not flag:
                        return target()
                    target = 123
                    return target

                def nested_def_shadow():
                    def target():
                        return 0
                    return target()

                def comp_shadow(items):
                    # Shadowed inside comprehension body, NOT shadowed after comprehension!
                    vals = [target() for target in items]
                    return vals

                def comp_iter_uses_outer():
                    # First comprehension iterator evaluates in outer scope -> calls target()!
                    return [target for target in target()]

                def comp_does_not_leak(items):
                    vals = [target for target in items]
                    target()
                    return vals

                def explicit_global():
                    global target
                    return target()
                """
            },
            [("IMPACT", "scope_mod.target")],
        )
        # Only `comp_iter_uses_outer`, `comp_does_not_leak`, and `explicit_global` call `scope_mod.target` -> 3!
        self.assertEqual(res, [3])

    def test_module_and_local_aliases_and_local_imports(self) -> None:
        res = run_impacts(
            {
                "lib.py": """
                def work():
                    pass
                def alt():
                    pass
                """,
                "consumer.py": """
                import lib

                mod_alias = lib.work

                def use_mod_alias():
                    mod_alias()

                def use_local_alias():
                    fn = lib.work
                    fn()
                    fn = lib.alt
                    fn()
                    fn = 42
                    fn()

                def use_local_import():
                    from lib import work as w
                    w()

                def other_func_cannot_see_local_import():
                    w()
                """,
            },
            [
                ("IMPACT", "lib.work"),
                ("IMPACT", "lib.alt"),
            ],
        )
        # lib.work called by: use_mod_alias, use_local_alias, use_local_import (3).
        # lib.alt called by: use_local_alias (1).
        self.assertEqual(res, [3, 1])

    def test_constructors_instance_methods_classmethods_staticmethods_and_dunder_call(
        self,
    ) -> None:
        res = run_impacts(
            {
                "oop.py": """
                class Repo:
                    def __init__(self):
                        self.setup()

                    def setup(self):
                        pass

                    def fetch(self):
                        return 1

                    @classmethod
                    def build(cls):
                        cls.check()
                        return cls()

                    @staticmethod
                    def check():
                        pass

                    @staticmethod
                    def static_shadow(self):
                        # `self` in a @staticmethod is an ordinary parameter, NOT Repo!
                        return self.fetch()

                    def __call__(self):
                        return self.fetch()

                def caller_local_instance():
                    r = Repo()
                    r.fetch()

                def caller_chained_instance():
                    Repo().fetch()

                def caller_classmethod():
                    Repo.build()

                def caller_callable_obj():
                    r = Repo()
                    r()
                """
            },
            [
                ("IMPACT", "oop.Repo.__init__"),
                ("IMPACT", "oop.Repo.setup"),
                ("IMPACT", "oop.Repo.fetch"),
                ("IMPACT", "oop.Repo.check"),
                ("IMPACT", "oop.Repo.__call__"),
            ],
        )
        # Repo.__init__: Repo.build, caller_local_instance, caller_chained_instance, caller_callable_obj,
        #                plus caller_classmethod -> Repo.build -> Repo.__init__ => 5!
        # Repo.setup: Repo.__init__ + those 5 => 6!
        # Repo.fetch: caller_local_instance, caller_chained_instance, Repo.__call__, caller_callable_obj => 4!
        # Repo.check: Repo.build, caller_classmethod => 2!
        # Repo.__call__: caller_callable_obj => 1!
        self.assertEqual(res, [5, 6, 4, 2, 1])

    def test_unsupported_dynamic_calls_are_ignored(self) -> None:
        res = run_impacts(
            {
                "dyn.py": """
                def target():
                    pass

                def get_fn():
                    return target

                def run_dynamic(callback):
                    callback()
                    getattr(callback, "target")()
                    eval("target()")
                    [target][0]()
                    {"k": target}["k"]()
                    get_fn()()
                    (lambda: target())()
                """
            },
            [
                ("IMPACT", "dyn.target"),
                ("IMPACT", "dyn.get_fn"),
            ],
        )
        # Zero static calls to `dyn.target`; `get_fn()` IS called directly once by `run_dynamic`.
        self.assertEqual(res, [0, 1])


class TestIncrementalEditsAndPerformance(unittest.TestCase):
    def test_cross_file_reexport_edit_definition_deletion_and_repeated_edits(
        self,
    ) -> None:
        res = run_impacts(
            {
                "a.py": """
                def first():
                    pass
                def second():
                    pass
                """,
                "api.py": """
                from a import first as selected
                """,
                "mid.py": """
                from api import selected as chosen
                """,
                "main.py": """
                from mid import chosen
                def run():
                    chosen()
                """,
            },
            [
                ("IMPACT", "a.first"),
                ("IMPACT", "a.second"),
                # Edit intermediate re-exporter api.py without touching mid.py or main.py!
                ("EDIT", "api.py", "from a import second as selected"),
                ("IMPACT", "a.first"),
                ("IMPACT", "a.second"),
                # Delete `second` from a.py
                ("EDIT", "a.py", "def first():\n    pass"),
                ("IMPACT", "a.second"),
                # Re-add `second` in a.py; untouched `main.py` -> `mid.py` -> `api.py` should reconnect!
                (
                    "EDIT",
                    "a.py",
                    "def first():\n    pass\ndef second():\n    first()",
                ),
                ("IMPACT", "a.second"),
                ("IMPACT", "a.first"),
                # Empty main.py with L = 0
                ("EDIT", "main.py", ""),
                ("IMPACT", "a.first"),
            ],
        )
        self.assertEqual(res, [1, 0, 0, 1, 0, 1, 2, 1])

    def test_package_init_edit_switches_between_explicit_export_and_submodule(
        self,
    ) -> None:
        res = run_impacts(
            {
                "pkg/__init__.py": "",
                "pkg/helpers.py": """
                def run():
                    pass
                """,
                "app.py": """
                from pkg import helpers
                def start():
                    helpers.run()
                """,
            },
            [
                ("IMPACT", "pkg.helpers.run"),
                # Editing pkg/__init__.py to define `helpers` overrides submodule `pkg.helpers`
                ("EDIT", "pkg/__init__.py", "def helpers():\n    pass"),
                ("IMPACT", "pkg.helpers.run"),
                # Clearing pkg/__init__.py restores resolution to submodule `pkg.helpers`
                ("EDIT", "pkg/__init__.py", ""),
                ("IMPACT", "pkg.helpers.run"),
            ],
        )
        self.assertEqual(res, [1, 0, 1])

    def test_large_cyclic_graph_batch_queries_and_cache_invalidation(self) -> None:
        # 200 callables: a 10-node cycle at the bottom + a 190-node chain feeding into it.
        lines: list[str] = []
        for i in range(10):
            nxt = (i + 1) % 10
            lines.append(f"def c{i}():\n    c{nxt}()")
        lines.append("def n0():\n    c0()")
        for i in range(1, 190):
            lines.append(f"def n{i}():\n    n{i - 1}()")

        files = {"big.py": "\n".join(lines)}
        ops: list[tuple[str, str] | tuple[str, str, str]] = []
        # 120 distinct queries trigger Tarjan SCC batch precomputation, plus repeated queries.
        for i in range(10):
            ops.append(("IMPACT", f"big.c{i}"))
        for i in range(110):
            ops.append(("IMPACT", f"big.n{i}"))
        # Repeat queries to exercise cache hits.
        ops.append(("IMPACT", "big.c0"))
        ops.append(("IMPACT", "big.n0"))

        # Break the link from n0 -> c0 via EDIT and verify cache invalidation.
        edited_lines = [
            line if line != "def n0():\n    c0()" else "def n0():\n    pass"
            for line in lines
        ]
        ops.append(("EDIT", "big.py", "\n".join(edited_lines)))
        ops.append(("IMPACT", "big.c0"))
        ops.append(("IMPACT", "big.n0"))

        t0 = time.perf_counter()
        results = run_impacts(files, ops)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 1.0)
        # Before edit: every c_i is reached by the other 9 cycle members + all 190 chain nodes = 199.
        for i in range(10):
            self.assertEqual(results[i], 199)
        # n_i is reached by n_{i+1}..n_{189} = 189 - i callers.
        for i in range(110):
            self.assertEqual(results[10 + i], 189 - i)
        self.assertEqual(results[120], 199)
        self.assertEqual(results[121], 189)
        # After breaking n0 -> c0: c0 only has the 9 other cycle nodes; n0 still has 189 callers.
        self.assertEqual(results[122], 9)
        self.assertEqual(results[123], 189)

    def test_class_to_function_edit_forward_refs_walrus_and_branch_join(self) -> None:
        res = run_impacts(
            {
                "defs.py": """
                class Entity:
                    def save(self):
                        pass

                def helper():
                    pass
                """,
                "caller.py": """
                from defs import Entity, helper

                def forward_caller():
                    later_defined()

                def later_defined():
                    (fn := helper)()
                    fn()

                def branch_same(cond):
                    if cond:
                        h = helper
                    else:
                        h = helper
                    h()

                def branch_ambiguous(cond):
                    if cond:
                        h = helper
                    else:
                        h = later_defined
                    h()

                def use_entity(items):
                    e = Entity()
                    for _ in items:
                        e.save()
                """,
            },
            [
                ("IMPACT", "defs.helper"),
                ("IMPACT", "defs.Entity.save"),
                # Replace class Entity in defs.py with a function Entity()!
                (
                    "EDIT",
                    "defs.py",
                    "def Entity():\n    helper()\ndef helper():\n    pass",
                ),
                ("IMPACT", "defs.Entity"),
                ("IMPACT", "defs.Entity.save"),
                ("IMPACT", "defs.helper"),
            ],
        )
        # Initially:
        #   defs.helper <- later_defined, forward_caller (-> later_defined), branch_same => 3
        #                  (branch_ambiguous is ambiguous so h() does not resolve).
        #   defs.Entity.save <- use_entity => 1.
        # After EDIT turning Entity into a function calling helper():
        #   defs.Entity <- use_entity => 1
        #   defs.Entity.save => 0 (deleted)
        #   defs.helper <- later_defined, forward_caller, branch_same, defs.Entity, use_entity => 5!
        self.assertEqual(res, [3, 1, 1, 0, 5])


if __name__ == "__main__":
    unittest.main()