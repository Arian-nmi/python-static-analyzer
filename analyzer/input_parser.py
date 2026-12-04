from dataclasses import dataclass
from typing import TypeAlias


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
    def __init__(self, data: str):
        self.lines = [
            line[:-1] if line.endswith("\r") else line
            for line in data.split("\n")
        ]
        self.position = 0

    def _next_line(self) -> str:
        if self.position >= len(self.lines):
            raise ValueError("Unexpected end of input")

        line = self.lines[self.position]
        self.position += 1
        return line

    def _read_count(self) -> int:
        line = self._next_line()

        try:
            count = int(line.strip())
        except ValueError:
            raise ValueError(f"Invalid count: {line!r}")

        if count < 0:
            raise ValueError("Count cannot be negative")

        return count

    def _read_source(self, line_count: int) -> str:
        if line_count < 0:
            raise ValueError("Line count cannot be negative")

        if self.position + line_count > len(self.lines):
            raise ValueError("Not enough source lines")

        source_lines = self.lines[
            self.position:self.position + line_count
        ]

        self.position += line_count

        return "\n".join(source_lines)

    def _parse_file(self) -> SourceFile:
        header = self._next_line().split()

        if len(header) != 3 or header[0] != "FILE":
            raise ValueError(f"Invalid FILE header: {header}")

        path = header[1]

        try:
            line_count = int(header[2])
        except ValueError:
            raise ValueError("Invalid FILE line count")

        if line_count < 0:
            raise ValueError("Line count cannot be negative")

        source = self._read_source(line_count)

        return SourceFile(
            path=path,
            source=source,
        )

    def _parse_operation(self) -> Operation:
        header = self._next_line().split()

        if not header:
            raise ValueError("Empty operation")

        command = header[0]

        if command == "IMPACT":
            if len(header) != 2:
                raise ValueError("Invalid IMPACT command")

            return ImpactQuery(
                qualified_name=header[1]
            )

        if command == "EDIT":
            if len(header) != 3:
                raise ValueError("Invalid EDIT header")

            path = header[1]

            try:
                line_count = int(header[2])
            except ValueError:
                raise ValueError("Invalid EDIT line count")

            if line_count < 0:
                raise ValueError("Line count cannot be negative")

            source = self._read_source(line_count)

            return EditOperation(
                path=path,
                source=source,
            )

        raise ValueError(f"Unknown operation: {command}")

    def parse(self) -> ParsedInput:
        file_count = self._read_count()

        files = [
            self._parse_file()
            for _ in range(file_count)
        ]

        operation_count = self._read_count()

        operations = [
            self._parse_operation()
            for _ in range(operation_count)
        ]

        return ParsedInput(
            files=files,
            operations=operations,
        )