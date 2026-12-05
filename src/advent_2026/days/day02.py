import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup(hide_code=True):
    import dataframely as dy
    import polars as pl

    from advent_2026.generics import Day, InputSchema

    DAY = int(__file__[-5:-3])


@app.class_definition
class Program(dy.Schema):
    goto = dy.UInt8(min=0, max=5)


@app.function
def parse(data: dy.DataFrame[InputSchema]) -> dy.DataFrame[Program]:
    colors_to_ints = dict(zip("roygbv", range(6), strict=True))
    return data.select(
        InputSchema.line.col.str.split("")
        .list.explode()
        .replace(colors_to_ints)
        .alias(Program.goto.name)
    ).pipe(Program.validate, cast=True)


@app.function
def part_one(data: dy.DataFrame[Program]) -> str:
    start = Program.cast(pl.DataFrame({"goto": [0]}))
    return str(
        start.extend(data)
        .select(diff=Program.goto.col.diff(1).mod(6).replace({0: 6}))
        .sum()
        .item(0, 0)
    )


@app.function
def part_two(data: dy.DataFrame[Program]) -> str:
    return str(data.height)


@app.function(hide_code=True)
def get_day() -> Day:
    return Day(DAY, Program, parse, part_one, part_two)


@app.cell(hide_code=True, expand_output=True)
def _():
    get_day().run(with_tests=True).md()


if __name__ == "__main__":
    app.run()
