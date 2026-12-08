import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import tomllib
    from pathlib import Path
    from typing import Literal
    lazy from collections.abc import Callable, Mapping

    import dataframely as dy
    import marimo as mo
    import polars as pl
    from pydantic import BaseModel

    DATA_DIR = Path(__file__).absolute().parents[2] / "data"
    Part = Literal[1, 2]

    class InputSchema(dy.Schema):
        line = dy.String()

    type Input = dy.DataFrame[InputSchema]
    type Answer = str | int | float
    type MaybeAnswer = Answer | None
    type TaskResult = MaybeAnswer | Exception
    type SubtaskResults = list[TaskResult]


@app.class_definition
class UnknownSolutionError(Exception): ...


@app.class_definition
class Result(BaseModel):
    name: str
    type: Literal["success", "skip", "failure"]
    details: Answer | mo.Html | None = None

    def md(self) -> mo.Html:
        kind = {
            "success": "success",
            "skip": "neutral",
            "failure": "danger",
        }[self.type]
        return mo.callout(self.details, kind=kind, title=self.name)


@app.class_definition
class IndexExamplesOfPart(BaseModel):
    raw: dict[str, Answer] | None = None
    path: dict[str, Answer] | None = None


@app.class_definition
class IndexPart(BaseModel):
    main: MaybeAnswer
    examples: IndexExamplesOfPart


@app.class_definition
class Index(BaseModel):
    part_one: IndexPart
    part_two: IndexPart


@app.class_definition
class InputWithMaybeAnswer(BaseModel):
    input: Input
    answer: MaybeAnswer


@app.class_definition
class Day[P: dy.Schema](BaseModel):
    day: int
    parsed_schema: type[P]
    parse: Callable[[Input], dy.DataFrame[P]]
    part_one: Callable[[dy.DataFrame[P]], Answer]
    part_two: Callable[[dy.DataFrame[P]], Answer]

    @property
    def _directory(self) -> Path:
        directory = DATA_DIR / f"day{self.day:0>2}"
        directory.mkdir(exist_ok=True, parents=True)
        return directory

    def _get_index(self) -> Index:
        path = self._directory / "index.toml"
        path.touch(exist_ok=True)
        return Index.model_validate(tomllib.loads(path.read_text()))

    def _get_inputs_with_maybe_answers(
        self, part: Part, *, use_examples: bool
    ) -> list[InputWithMaybeAnswer]:
        index = self._get_index()
        index_part = [index.part_one, index.part_two][part - 1]

        if not use_examples:
            return [
                InputWithMaybeAnswer(
                    input=self._get_input_from_file("main"),
                    answer=index_part.main,
                )
            ]

        results = []

        if index_part.examples.path:
            results.extend(
                [
                    InputWithMaybeAnswer(
                        input=self._get_input_from_file(path),
                        answer=answer,
                    )
                    for path, answer in index_part.examples.path.items()
                ]
            )

        if index_part.examples.raw:
            results.extend(
                [
                    InputWithMaybeAnswer(
                        input=self._get_input_from_key(key_input),
                        answer=answer,
                    )
                    for key_input, answer in index_part.examples.raw.items()
                ]
            )

        return results

    def _get_main_input(self, part: Part) -> Input:
        return self._get_inputs_with_maybe_answers(part=part, use_examples=False)[
            0
        ].input

    def _get_example_inputs(self, part: Part) -> list[Input]:
        return [
            o.input
            for o in self._get_inputs_with_maybe_answers(part=part, use_examples=True)
        ]

    def _get_input_from_file(self, filename: str) -> Input:
        path = self._directory.joinpath(*filename.split("/")).with_suffix(".txt")
        path.touch(exist_ok=True)
        return InputSchema.validate(pl.read_lines(path))

    def _get_input_from_key(self, key: str) -> Input:
        return InputSchema.validate(pl.DataFrame({InputSchema.line.name: [key]}))

    def _get_solver(self, part: Part) -> Callable[[dy.DataFrame[P]], Answer]:
        return [self.part_one, self.part_two][part - 1]

    def solve(self, part: Part, *, input_: Input | None = None) -> Answer:
        return (
            (self._get_main_input(part) if input_ is None else input_)
            .pipe(self.parse)
            .pipe(self._get_solver(part))
        )

    def run(self, *, with_parse: bool, with_examples: bool) -> Result:
        tasks = self._get_tasks(with_parse=with_parse, with_examples=with_examples)
        results = run_tests(tasks)
        return to_overall_result(f"Day {self.day} results", results)

    def _get_tasks(
        self, *, with_parse: bool, with_examples: bool
    ) -> Mapping[str, tuple[Callable[[Part, bool], SubtaskResults], Part, bool]]:
        return {
            **(
                {
                    f"Parse {'examples of ' if e else ''}part {p}": (
                        self._test_parse,
                        p,
                        e,
                    )
                    for p in [1, 2]
                    for e in sorted({False, with_examples})
                }
                if with_parse
                else {}
            ),
            **{
                f"Solve {'examples of ' if e else ''}part {p}": (
                    self._test_solve,
                    p,
                    e,
                )
                for p in [1, 2]
                for e in sorted({False, with_examples}, reverse=True)
            },
        }

    def _test_parse(self, part: Part, use_examples: bool) -> SubtaskResults:  # noqa: FBT001
        inputs = (
            self._get_example_inputs(part=part)
            if use_examples
            else [self._get_main_input(part=part)]
        )

        exceptions = []
        for i, input_ in enumerate(inputs):
            try:
                # Act
                result = self.parse(input_)

                # Assert
                self.parsed_schema.validate(result)
                assert not result.is_empty(), f"Parsed result {i} is empty"
                exceptions.append(None)
            except Exception as e:  # noqa: BLE001 # we explicitly want to catch any exceptions here
                exceptions.append(e)
        return exceptions

    def _test_solve(self, part: Part, use_examples: bool) -> SubtaskResults:  # noqa: FBT001
        # Arrange
        solver = self._get_solver(part)
        inputs_with_maybe_answers = self._get_inputs_with_maybe_answers(
            part, use_examples=use_examples
        )
        parsed_with_maybe_answers = [
            (self.parse(o.input), o.answer) for o in inputs_with_maybe_answers
        ]

        answers_or_exceptions = []
        for i, (parsed, expected) in enumerate(parsed_with_maybe_answers):
            try:
                # Act
                solution = solver(parsed)

                # Assert
                if not expected:
                    e = UnknownSolutionError(solution)
                    answers_or_exceptions.append(e)
                    continue
                assert str(solution) == str(expected), (
                    f"({i}) Expected {expected} but got {solution}"
                )
                answers_or_exceptions.append(solution)
            except Exception as e:  # noqa: BLE001 # we explicitly want to catch any exceptions here
                answers_or_exceptions.append(e)
        return answers_or_exceptions


@app.function
def run_tests(
    tests: Mapping[str, tuple[Callable[[Part, bool], SubtaskResults], Part, bool]],
) -> dict[str, list[Result]]:
    results: dict[str, list[Result]] = {}

    for name, (test, part, use_examples) in tests.items():
        try:
            subtask_results = test(part, use_examples)

            results[name] = [
                task_result_to_result(
                    (name if len(subtask_results) == 1 else f"Example {i}"),
                    r,
                )
                for i, r in enumerate(subtask_results)
            ]

        except Exception as exc:  # noqa: BLE001 # we explicitly want to catch other exceptions here
            exc_class = type(exc).__name__
            results[name] = [
                Result(
                    name=name,
                    type="failure",
                    details=exc_class + ": " + ", ".join(exc.args),
                )
            ]

    return results


@app.function
def task_result_to_result(name, r: TaskResult) -> Result:
    if not isinstance(r, BaseException):
        type_ = "success"
        details = r or ""
    elif isinstance(r, NotImplementedError):
        type_ = "skip"
        details = "Not implemented"
    elif isinstance(r, UnknownSolutionError):
        type_ = "skip"
        details = f"Got '{r.args[0]}' but solution unknown"
    else:
        type_ = "failure"
        exc_class = type(r).__name__
        details = exc_class + ": " + ", ".join(r.args)
    return Result(name=name, type=type_, details=details)


@app.function
def to_overall_result(title: str, results: dict[str, list[Result]]) -> Result:
    return join_results(
        title,
        [
            join_results(subtitle, subresults)
            for subtitle, subresults in results.items()
        ],
    )


@app.function
def join_results(title: str, results: list[Result]) -> Result:
    if len(results) == 1:
        r = results[0]
        r.name = title
        return r

    if all(r.type == "success" for r in results):
        overall_result_type = "success"
    elif all(r.type != "failure" for r in results):
        overall_result_type = "skip"
    else:
        overall_result_type = "failure"

    return Result(
        name=title,
        type=overall_result_type,
        details=mo.vstack([r.md() for r in results]),
    )


if __name__ == "__main__":
    app.run()
