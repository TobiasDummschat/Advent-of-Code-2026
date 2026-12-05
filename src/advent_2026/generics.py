import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    from dataclasses import dataclass
    from pathlib import Path
    from typing import Literal
    lazy from collections.abc import Callable, Mapping

    import dataframely as dy
    import marimo as mo
    import polars as pl

    DATA_DIR = Path(__file__).absolute().parents[2] / "data"
    Part = Literal[1, 2]

    class InputSchema(dy.Schema):
        line = dy.String()


@app.class_definition
class UnknownSolutionError(Exception): ...


@app.class_definition
@dataclass(frozen=True)
class Result:
    name: str
    type: Literal["success", "skip", "failure"]
    details: str | mo.Html | None = None

    def md(self) -> mo.Html:
        kind = {
            "success": "success",
            "skip": "neutral",
            "failure": "danger",
        }[self.type]
        return mo.callout(self.details, kind=kind, title=self.name)


@app.class_definition
@dataclass(frozen=True)
class Day[P: dy.Schema]:
    day: int
    schema: type[P]
    parse: Callable[[dy.DataFrame[InputSchema]], dy.DataFrame[P]]
    part_one: Callable[[dy.DataFrame[P]], str]
    part_two: Callable[[dy.DataFrame[P]], str]

    def extract(self, *, example: bool = False) -> dy.DataFrame[InputSchema]:
        filename = "example-input.txt" if example else "input.txt"
        path = DATA_DIR / f"day{self.day:0>2}" / filename
        path.touch(exist_ok=True)
        return pl.read_lines(path).pipe(InputSchema.validate)

    def _get_solution(self, part: Part, *, example: bool) -> str | None:
        filename = "example-solution.txt" if example else "solution.txt"
        path = DATA_DIR / f"day{self.day:0>2}" / filename
        path.touch(exist_ok=True)
        try:
            lines = path.read_text().splitlines()
            parts = list(filter(None, [line.strip() for line in lines]))
            return parts[part - 1]
        except IndexError:
            return None

    def _get_solver(self, part: Part) -> Callable[[dy.DataFrame[P]], str]:
        return [self.part_one, self.part_two][part - 1]

    def solve(self, part: Part, *, example: bool = False) -> str:
        return (
            self.extract(example=example).pipe(self.parse).pipe(self._get_solver(part))
        )

    def run(self, *, with_tests: bool = False) -> Result:
        to_run = (
            {
                "Extract example input": lambda: self._test_extract(example=True),
                "Extract actual input": lambda: self._test_extract(example=False),
                "Parse example input": lambda: self._test_parse(example=True),
                "Parse actual input": lambda: self._test_parse(example=False),
                "Solve example part 1": lambda: self._test_solve(part=1, example=True),
                "Solve example part 2": lambda: self._test_solve(part=2, example=True),
                "Solve actual part 1": lambda: self._test_solve(part=1, example=False),
                "Solve actual part 2": lambda: self._test_solve(part=2, example=False),
            }
            if with_tests
            else {
                "Solve part 1": lambda: self._test_solve(part=1, example=False),
                "Solve part 2": lambda: self._test_solve(part=2, example=False),
            }
        )
        results = run_tests(to_run)
        return to_overall_result(f"Day {self.day} results", results)

    def _test_extract(self, *, example: bool) -> None:
        # Act
        result = self.extract(example=example)

        # Assert
        InputSchema.validate(result)
        assert not result.is_empty(), "File is empty"

    def _test_parse(self, *, example: bool) -> None:
        # Arrange
        data = self.extract(example=example)

        # Act
        result = self.parse(data)

        # Assert
        self.schema.validate(result)
        assert not result.is_empty(), "Parsed result is empty"

    def _test_solve(self, *, part: Part, example: bool) -> str:
        # Arrange
        solver = self._get_solver(part)
        parsed = self.parse(self.extract(example=example))
        expected = self._get_solution(part, example=example)

        # Act & Assert
        solution = solver(parsed)

        # Assert
        assert isinstance(solution, str), (
            f"Expected result to be type 'str' but '{type(solution).__name__}'"
        )
        if not expected:
            raise UnknownSolutionError(solution)
        assert solution == expected, f"Expected {expected} but got {solution}"
        return solution


@app.function
def run_tests(tests: Mapping[str, Callable[[], str | None]]) -> list[Result]:
    results: list[Result] = []

    for name, test in tests.items():
        try:
            value = test()
            type_ = "success"
            details = value or ""

        except NotImplementedError:
            type_ = "skip"
            details = "Not implemented"

        except UnknownSolutionError as e:
            type_ = "skip"
            details = f"Got '{e.args[0]}' but solution unknown"

        except Exception as exc:  # noqa: BLE001 # we explicitly want to catch other exceptions here
            type_ = "failure"
            exc_class = type(exc).__name__
            details = exc_class + ": " + ", ".join(exc.args)

        finally:
            result = Result(name=name, type=type_, details=details)
            results.append(result)

    return results


@app.function
def to_overall_result(title: str, results: list[Result]) -> Result:
    if all(r.type == "success" for r in results):
        overall_result_type = "success"
    elif all(r.type != "failure" for r in results):
        overall_result_type = "skip"
    else:
        overall_result_type = "failure"

    return Result(
        title, type=overall_result_type, details=mo.vstack([r.md() for r in results])
    )


if __name__ == "__main__":
    app.run()
