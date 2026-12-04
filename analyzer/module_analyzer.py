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


@dataclass
class ModuleAnalysis:
    module_name: str
    callables: dict[str, CallableDefinition] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)
    call_sites: list[CallSite] = field(default_factory=list)


class CallVisitor(ast.NodeVisitor):
    """
    Collect function calls belonging to one callable.
    """

    def __init__(self, caller: str):
        self.caller = caller
        self.call_sites: list[CallSite] = []

    def visit_Call(self, node: ast.Call):
        self.call_sites.append(
            CallSite(
                caller=self.caller,
                callee=node.func,
                line=node.lineno,
                column=node.col_offset,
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

        visitor = CallVisitor(qualified_name)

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

        result = ModuleAnalysis(
            module_name=module_name
        )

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

                    if isinstance(
                        member,
                        (ast.FunctionDef, ast.AsyncFunctionDef)
                    ):

                        qualified_name = (
                            f"{class_name}.{member.name}"
                        )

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