import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", sql_output="lazy-polars")

with app.setup:
    import dataframely as dy
    import polars as pl

    from advent_2026 import Day, InputSchema


@app.class_definition
class ParsedSchema(dy.Schema):
    id = dy.Integer()


@app.function
def parse(data: dy.DataFrame[InputSchema]) -> dy.DataFrame[ParsedSchema]:
    return data.select(InputSchema.line.col.cast(int).alias(ParsedSchema.id.name)).pipe(
        ParsedSchema.validate
    )


@app.function
def part_one(data: dy.DataFrame[ParsedSchema]) -> str:
    return str(
        data.group_by(ParsedSchema.id.name)
        .agg(pl.len())
        .sort("len", descending=True)
        .head(3)
        .product()
        .item(0, 0)
    )


@app.function
def part_two(data: dy.DataFrame[ParsedSchema]) -> str:
    return str(
        data.group_by(ParsedSchema.id.name)
        .agg(pl.len())
        .sort("len", descending=True)
        .tail(3)
        .product()
        .item(0, 0)
    )


@app.function
def get_day() -> Day:
    return Day(1, ParsedSchema, parse, part_one, part_two)


@app.cell
def _():
    day_one = get_day()
    return (day_one,)


@app.cell
def _(day_one):
    day_one.test()


@app.cell
def _(day_one):
    day_one.solve(1), day_one.solve(2)


if __name__ == "__main__":
    app.run()
