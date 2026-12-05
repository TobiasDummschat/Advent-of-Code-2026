import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import logging
    from dataclasses import dataclass
    from pathlib import Path
    from typing import Literal
    lazy from collections.abc import Callable

    import dataframely as dy
    import polars as pl

    DATA_DIR = Path(__file__).absolute().parents[2] / "data"
    Part = Literal[1, 2]
    logger = logging.getLogger(__name__)

    class InputSchema(dy.Schema):
        line = dy.String()


@app.class_definition
@dataclass(frozen=True)
class Day[P: dy.Schema]:
    day: int
    schema: type[P]
    parse: Callable[[dy.DataFrame[InputSchema]], dy.DataFrame[P]]
    part_one: Callable[[dy.DataFrame[P]], str] | None = None
    part_two: Callable[[dy.DataFrame[P]], str] | None = None

    def extract(self, *, example: bool = False) -> dy.DataFrame[InputSchema]:
        filename = "example-input.txt" if example else "input.txt"
        path = DATA_DIR / f"day{self.day:0>2}" / filename
        return pl.read_lines(path).pipe(InputSchema.validate)

    def get_example_solution(self, part: Part) -> str:
        path = DATA_DIR / f"day{self.day:0>2}" / "example-solution.txt"
        parts = path.read_text().splitlines()
        return parts[part - 1].strip()

    def _get_solver(self, part: Part) -> Callable[[dy.DataFrame[P]], str]:
        solver = [self.part_one, self.part_two][part - 1]
        if solver is None:
            raise NotImplementedError
        return solver

    def solve(self, part: Part, *, example: bool = False) -> str:
        return (
            self.extract(example=example).pipe(self.parse).pipe(self._get_solver(part))
        )

    def test(self) -> None:
        tests = {
            "extract-example": lambda: self._test_extract(example=True),
            "extract-actual": lambda: self._test_extract(example=False),
            "parse-example": lambda: self._test_parse(example=True),
            "parse-actual": lambda: self._test_parse(example=False),
            "solve-example-part-1": lambda: self._test_solve_example(part=1),
            "solve-example-part-2": lambda: self._test_solve_example(part=2),
        }
        for name, test in tests.items():
            try:
                test()
                logger.info("✅ %s", name)
            except NotImplementedError:
                logger.warning("🔜 %s", name)
                raise
            except Exception:
                logger.exception("❌ %s", name)
                raise

    def _test_extract(self, *, example: bool) -> None:
        # Act
        result = self.extract(example=example)

        # Assert
        InputSchema.validate(result)
        assert not result.is_empty()

    def _test_parse(self, *, example: bool) -> None:
        # Arrange
        data = self.extract(example=example)

        # Act
        result = self.parse(data)

        # Assert
        self.schema.validate(result)
        assert not result.is_empty()

    def _test_solve_example(self, *, part: Part) -> None:
        # Arrange
        parsed = self.parse(self.extract(example=True))
        solver = self._get_solver(part)
        expected = self.get_example_solution(part)

        # Act
        solution = solver(parsed)

        # Assert
        assert isinstance(solution, str)
        assert solution == expected, f"Expected {expected} but got {solution}"


if __name__ == "__main__":
    app.run()
