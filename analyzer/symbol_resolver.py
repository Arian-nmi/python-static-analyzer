import ast
from dataclasses import dataclass
from analyzer.module_analyzer import ModuleAnalysis, CallSite


@dataclass(frozen=True)
class ImportBinding:
    local_name: str
    module_name: str
    imported_name: str | None = None


class SymbolResolver:
    def __init__(self, sources: dict[str, str], analyses: dict[str, ModuleAnalysis]):
        self.sources = sources
        self.analyses = analyses
        self.module_names = self._discover_modules()
        self.bindings: dict[str, dict[str, ImportBinding]] = {}
        self._collect_imports()

    @staticmethod
    def _module_name_from_path(path: str) -> str:
        path = path.replace("\\", "/")

        if path.endswith(".py"):
            path = path.removesuffix(".py")

        if path.endswith("/__init__"):
            path = path.removesuffix("/__init__")
        elif path == "__init__":
            path = ""

        return path.replace("/", ".")

    def _collect_imports(self) -> None:
        for path, source in self.sources.items():
            module_name = self._module_name_from_path(path)

            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue

            module_bindings = self.bindings.setdefault(
                module_name,
                {},
            )

            for node in ast.walk(tree):

                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname:
                            local_name = alias.asname
                            imported_module = alias.name
                        else:
                            local_name = alias.name.split(".")[0]
                            imported_module = local_name

                        if imported_module in self.module_names:
                            module_bindings[local_name] = ImportBinding(
                                local_name=local_name,
                                module_name=imported_module,
                            )

                elif isinstance(node, ast.ImportFrom):
                    if node.level != 0 or node.module is None:
                        continue

                    imported_module = node.module

                    for alias in node.names:
                        if alias.name == "*":
                            continue

                        local_name = alias.asname or alias.name

                        module_bindings[local_name] = ImportBinding(
                            local_name=local_name,
                            module_name=imported_module,
                            imported_name=alias.name,
                        )

    def resolve(self, module_name: str, expression: ast.expr, masked_names: frozenset[str] = frozenset()) -> str | None:
        if isinstance(expression, ast.Name):
            return self.resolve_name(module_name, expression.id, masked_names)

        if isinstance(expression, ast.Attribute):
            return self._resolve_attribute(module_name, expression)

        return None

    def _resolve_export(self, module_name: str, name: str, visited: set[tuple[str, str]] | None = None) -> str | None:
        if visited is None:
            visited = set()

        key = (module_name, name)

        if key in visited:
            return None

        visited.add(key)

        direct_target = f"{module_name}.{name}"

        if self._is_callable(direct_target):
            return direct_target

        binding = self.bindings.get(module_name, {}).get(name)

        if binding is not None:
            if binding.imported_name is not None:
                return self._resolve_export(binding.module_name, binding.imported_name, visited)

            return None

        submodule = f"{module_name}.{name}"

        if self._is_module(submodule):
            return submodule

        return None

    def resolve_name(self, module_name: str, name: str, masked_names: frozenset[str] = frozenset()) -> str | None:
        if name in masked_names:
            return None

        binding = self.bindings.get(module_name, {}).get(name)

        if binding is not None:
            if binding.imported_name is not None:
                return self._resolve_export(binding.module_name, binding.imported_name)

            return binding.module_name

        local_target = f"{module_name}.{name}"

        if self._is_callable(local_target):
            return local_target

        return None

    def _resolve_attribute(self, module_name: str, expression: ast.Attribute) -> str | None:
        parts = []
        current = expression

        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value

        if not isinstance(current, ast.Name):
            return None

        parts.append(current.id)
        parts.reverse()

        root_name = parts[0]
        binding = self.bindings.get(module_name, {}).get(root_name)

        if binding is None:
            return None

        if binding.imported_name:
            return None

        target = ".".join([binding.module_name] + parts[1:])

        if self._is_callable(target):
            return target

        return None

    def _is_callable(self, qualified_name: str) -> bool:
        for analysis in self.analyses.values():
            if qualified_name in analysis.callables:
                return True

        return False

    def resolve_call_site(self, module_name: str, call_site: CallSite) -> str | None:
        return self.resolve(module_name, call_site.callee)

    def _discover_modules(self) -> set[str]:
        modules = {analysis.module_name for analysis in self.analyses.values()}

        for path in self.sources:
            normalized_path = path.replace("\\", "/")

            if normalized_path.endswith(".py"):
                normalized_path = normalized_path.removesuffix(".py")

            parts = normalized_path.split("/")

            if parts[-1] == "__init__":
                parts = parts[:-1]

            for index in range(1, len(parts) + 1):
                package_name = ".".join(parts[:index])

                if package_name:
                    modules.add(package_name)

        return modules