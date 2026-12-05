import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup(hide_code=True):
    import dataframely as dy
    import polars as pl

    from advent_2026.generics import Day, InputSchema

    DAY = int(__file__[-5:-3])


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


@app.function(hide_code=True)
def get_day() -> Day:
    return Day(DAY, ParsedSchema, parse, part_one, part_two)


@app.cell(hide_code=True, expand_output=True)
def _():
    get_day().run(with_tests=True).md()


if __name__ == "__main__":
    app.run()
