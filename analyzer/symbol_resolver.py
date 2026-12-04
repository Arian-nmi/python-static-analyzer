import ast
from dataclasses import dataclass

from analyzer.module_analyzer import ModuleAnalysis


@dataclass(frozen=True)
class ImportBinding:
    local_name: str
    module_name: str
    imported_name: str | None = None


class SymbolResolver:

    def __init__(
        self,
        sources: dict[str, str],
        analyses: dict[str, ModuleAnalysis],
    ):
        self.sources = sources
        self.analyses = analyses

        self.module_names = {
            analysis.module_name
            for analysis in analyses.values()
        }

        self.module_trees: dict[str, ast.Module] = {}
        self.bindings: dict[
            str,
            dict[str, ImportBinding]
        ] = {}

        self.callables = {
            name
            for analysis in analyses.values()
            for name in analysis.callables
        }

        self.classes = {
            name
            for analysis in analyses.values()
            for name in analysis.classes
        }

        self._parse_modules()
        self._collect_imports()

    @staticmethod
    def module_name_from_path(path: str) -> str:
        path = path.replace("\\", "/")

        if path.endswith(".py"):
            path = path.removesuffix(".py")

        if path.endswith("/__init__"):
            path = path.removesuffix("/__init__")
        elif path == "__init__":
            path = ""

        return path.replace("/", ".")

    def _parse_modules(self) -> None:
        for path, source in self.sources.items():
            module_name = self.module_name_from_path(path)

            try:
                self.module_trees[module_name] = ast.parse(source)
            except SyntaxError:
                continue

    def _package_of(self, module_name: str) -> str:
        """
        Return the package containing a module.
        """

        if module_name in self.module_trees:
            # Package __init__.py is represented by its package name.
            path_matches = [
                path
                for path in self.sources
                if self.module_name_from_path(path) == module_name
            ]

            if any(path.endswith("__init__.py") for path in path_matches):
                return module_name

        if "." not in module_name:
            return ""

        return module_name.rsplit(".", 1)[0]

    def _resolve_relative_module(
        self,
        current_module: str,
        level: int,
        imported_module: str | None,
    ) -> str | None:

        package = self._package_of(current_module)

        if level <= 0:
            return imported_module

        parts = package.split(".") if package else []

        # level=1 means current package.
        remove_count = level - 1

        if remove_count > len(parts):
            return None

        if remove_count:
            parts = parts[:-remove_count]

        if imported_module:
            parts.extend(imported_module.split("."))

        return ".".join(parts)

    def _collect_imports(self) -> None:
        for module_name, tree in self.module_trees.items():
            module_bindings = self.bindings.setdefault(
                module_name,
                {},
            )

            # Only module-level imports are collected here.
            for node in tree.body:

                if isinstance(node, ast.Import):
                    self._handle_import(
                        module_name,
                        module_bindings,
                        node,
                    )

                elif isinstance(node, ast.ImportFrom):
                    self._handle_import_from(
                        module_name,
                        module_bindings,
                        node,
                    )

    def _handle_import(
        self,
        current_module: str,
        bindings: dict[str, ImportBinding],
        node: ast.Import,
    ) -> None:

        for alias in node.names:
            if alias.asname:
                local_name = alias.asname
                imported_module = alias.name
            else:
                local_name = alias.name.split(".")[0]
                imported_module = local_name

            if imported_module not in self.module_names:
                continue

            bindings[local_name] = ImportBinding(
                local_name=local_name,
                module_name=imported_module,
            )

    def _handle_import_from(
        self,
        current_module: str,
        bindings: dict[str, ImportBinding],
        node: ast.ImportFrom,
    ) -> None:

        imported_module = self._resolve_relative_module(
            current_module=current_module,
            level=node.level,
            imported_module=node.module,
        )

        if imported_module is None:
            return

        for alias in node.names:
            if alias.name == "*":
                continue

            local_name = alias.asname or alias.name

            bindings[local_name] = ImportBinding(
                local_name=local_name,
                module_name=imported_module,
                imported_name=alias.name,
            )

    def _is_callable(self, qualified_name: str) -> bool:
        return qualified_name in self.callables

    def _is_module(self, module_name: str) -> bool:
        return module_name in self.module_names

    def _resolve_export(
        self,
        module_name: str,
        name: str,
        visited: set[tuple[str, str]] | None = None,
    ) -> str | None:
        """
        Resolve an exported name through direct definitions
        and transitive re-exports.
        """

        if visited is None:
            visited = set()

        key = (module_name, name)

        if key in visited:
            return None

        visited.add(key)

        # A directly defined callable has priority.
        direct_target = f"{module_name}.{name}"

        if self._is_callable(direct_target):
            return direct_target

        # Follow an explicit import/re-export.
        binding = self.bindings.get(module_name, {}).get(name)

        if binding is not None:
            if binding.imported_name is not None:
                return self._resolve_export(
                    binding.module_name,
                    binding.imported_name,
                    visited,
                )

            return None

        # If the name refers to a submodule, resolve it as a module.
        submodule = f"{module_name}.{name}"

        if self._is_module(submodule):
            return submodule

        return None

    def resolve_name(
        self,
        module_name: str,
        name: str,
    ) -> str | None:

        binding = self.bindings.get(module_name, {}).get(name)

        if binding is not None:
            if binding.imported_name is not None:
                return self._resolve_export(
                    binding.module_name,
                    binding.imported_name,
                )

            return binding.module_name

        local_target = f"{module_name}.{name}"

        if self._is_callable(local_target):
            return local_target

        return None

    def resolve_attribute(
        self,
        module_name: str,
        expression: ast.Attribute,
    ) -> str | None:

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

        binding = self.bindings.get(
            module_name,
            {},
        ).get(root_name)

        if binding is None:
            return None

        if binding.imported_name is not None:
            return None

        target_module = binding.module_name

        for part in parts[1:-1]:
            target_module = f"{target_module}.{part}"

            if not self._is_module(target_module):
                return None

        if not parts[1:]:
            return None

        return self._resolve_export(
            target_module,
            parts[-1],
        )

    def resolve(
        self,
        module_name: str,
        expression: ast.expr,
    ) -> str | None:

        if isinstance(expression, ast.Name):
            return self.resolve_name(
                module_name,
                expression.id,
            )

        if isinstance(expression, ast.Attribute):
            return self.resolve_attribute(
                module_name,
                expression,
            )

        return None