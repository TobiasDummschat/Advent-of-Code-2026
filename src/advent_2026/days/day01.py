import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup(hide_code=True):
    import dataframely as dy
    import polars as pl

    from advent_2026.generics import Day, Input

    DAY = int(__file__[-5:-3])


@app.class_definition
class Containers(dy.Schema):
    id = dy.Integer()


@app.function
def parse(data: Input) -> dy.DataFrame[Containers]:
    return data.select(pl.col("line").cast(int).alias(Containers.id.name)).pipe(
        Containers.validate
    )


@app.function
def part_one(data: dy.DataFrame[Containers]) -> str:
    return str(
        data.group_by(Containers.id.name)
        .agg(pl.len())
        .sort("len", descending=True)
        .head(3)
        .product()
        .item(0, 0)
    )


@app.function
def part_two(data: dy.DataFrame[Containers]) -> str:
    return str(
        data.group_by(Containers.id.name)
        .agg(pl.len())
        .sort("len", descending=True)
        .tail(3)
        .product()
        .item(0, 0)
    )


@app.function(hide_code=True)
def get_day() -> Day:
    return Day(
        day=DAY,
        parsed_schema=Containers,
        parse=parse,
        part_one=part_one,
        part_two=part_two,
    )


@app.cell(hide_code=True, expand_output=True)
def _():
    get_day().run(with_parse=True, with_examples=True).md()


if __name__ == "__main__":
    app.run()
