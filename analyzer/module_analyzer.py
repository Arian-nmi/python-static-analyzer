import ast
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CallableDefinition:
    qualified_name: str
    kind: str
    is_async: bool = False


@dataclass
class CallSite:
    caller: str
    callee: ast.expr
    line: int
    column: int
    masked_names: frozenset[str] = frozenset()


@dataclass
class ModuleAnalysis:
    module_name: str
    callables: dict[str, CallableDefinition] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)
    call_sites: list[CallSite] = field(default_factory=list)


class LocalNameCollector(ast.NodeVisitor):
    """
    Collect names bound in a function's local scope.
    """

    def __init__(self):
        self.names: set[str] = set()
        self.global_names: set[str] = set()
        self.nonlocal_names: set[str] = set()

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Store):
            self.names.add(node.id)

    def visit_Global(self, node: ast.Global):
        self.global_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal):
        self.nonlocal_names.update(node.names)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Nested function has its own scope.
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        return

    def visit_ClassDef(self, node: ast.ClassDef):
        # Nested class has its own scope.
        return

    def visit_Lambda(self, node: ast.Lambda):
        return

    def visit_ListComp(self, node: ast.ListComp):
        self._visit_comprehension(node)

    def visit_SetComp(self, node: ast.SetComp):
        self._visit_comprehension(node)

    def visit_DictComp(self, node: ast.DictComp):
        self._visit_comprehension(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp):
        self._visit_comprehension(node)

    def _visit_comprehension(self, node):
        # Comprehension targets belong to the comprehension scope.
        for generator in node.generators:
            self.visit(generator.iter)

            for condition in generator.ifs:
                self.visit(condition)

        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)

    def collect(self, function_node) -> frozenset[str]:
        for argument in (
            function_node.args.posonlyargs
            + function_node.args.args
            + function_node.args.kwonlyargs
        ):
            self.names.add(argument.arg)

        if function_node.args.vararg:
            self.names.add(function_node.args.vararg.arg)

        if function_node.args.kwarg:
            self.names.add(function_node.args.kwarg.arg)

        for statement in function_node.body:
            self.visit(statement)

        self.names.difference_update(self.global_names)
        self.names.difference_update(self.nonlocal_names)

        return frozenset(self.names)
        

class CallVisitor(ast.NodeVisitor):
    """
    Collect function calls belonging to one callable.
    """

    def __init__(self, caller: str, masked_names: frozenset[str]):
        self.caller = caller
        self.masked_names = masked_names
        self.call_sites: list[CallSite] = []

    def visit_Call(self, node: ast.Call):
        self.call_sites.append(
            CallSite(
                caller=self.caller,
                callee=node.func,
                line=node.lineno,
                column=node.col_offset,
                masked_names=self.masked_names,
            )
        )

        # Important: also visit nested calls.
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Nested functions are not supported graph nodes.
        # Do not attribute their internal calls to the outer function.
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        return

    def visit_ClassDef(self, node: ast.ClassDef):
        # Nested classes are not supported graph nodes.
        return


class ModuleAnalyzer:

    def __init__(self, path: str, source: str):
        self.path = path
        self.source = source

    @staticmethod
    def _get_module_name(path: str) -> str:
        path = path.replace("\\", "/")

        if path.endswith(".py"):
            path = path.removesuffix(".py")

        if path.endswith("/__init__"):
            path = path.removesuffix("/__init__")
        elif path == "__init__":
            path = ""

        return path.replace("/", ".")

    def _analyze_callable(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        qualified_name: str,
        kind: str,
    ) -> tuple[CallableDefinition, list[CallSite]]:

        collector = LocalNameCollector()
        masked_names = collector.collect(node)
        visitor = CallVisitor(caller=qualified_name, masked_names=masked_names)

        for statement in node.body:
            visitor.visit(statement)

        definition = CallableDefinition(
            qualified_name=qualified_name,
            kind=kind,
            is_async=isinstance(node, ast.AsyncFunctionDef),
        )

        return definition, visitor.call_sites

    def analyze(self) -> ModuleAnalysis:
        tree = ast.parse(self.source)
        module_name = self._get_module_name(self.path)
        result = ModuleAnalysis(module_name=module_name)
        call_sites_by_caller: dict[str, list[CallSite]] = {}

        for node in tree.body:
            # Module-level functions
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):

                qualified_name = f"{module_name}.{node.name}"

                definition, call_sites = self._analyze_callable(
                    node=node,
                    qualified_name=qualified_name,
                    kind="function",
                )

                result.callables[qualified_name] = definition
                call_sites_by_caller[qualified_name] = call_sites

            # Module-level classes
            elif isinstance(node, ast.ClassDef):
                class_name = f"{module_name}.{node.name}"
                result.classes.add(class_name)

                # Only direct methods of module-level classes.
                for member in node.body:
                    if isinstance(member,(ast.FunctionDef, ast.AsyncFunctionDef)):
                        qualified_name = (f"{class_name}.{member.name}")

                        definition, call_sites = self._analyze_callable(
                            node=member,
                            qualified_name=qualified_name,
                            kind="method",
                        )

                        result.callables[qualified_name] = definition
                        call_sites_by_caller[qualified_name] = call_sites

        # Keep call sites from the latest definition of each callable.
        for call_sites in call_sites_by_caller.values():
            result.call_sites.extend(call_sites)

        return result


def describe_expression(node: ast.expr) -> str:
    """
    Convert a simple callable expression into readable text.
    """
    return ast.unparse(node)