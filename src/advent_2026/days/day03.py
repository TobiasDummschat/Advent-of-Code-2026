import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup(hide_code=True):
    import dataframely as dy
    import polars as pl

    from advent_2026.generics import Day, InputSchema

    DAY = int(__file__[-5:-3])


@app.class_definition
class Forest(dy.Schema):
    x = dy.UInt64()
    y = dy.UInt64()
    object = dy.UInt8()


@app.function
def parse(data: dy.DataFrame[InputSchema]) -> dy.DataFrame[Forest]:
    charmap = {o: i for i, o in enumerate(".#")}
    return (
        data.select(
            object=pl.col("line").str.split(""),
            y=pl.int_range(pl.len()),
            _n_cols=pl.col("line").str.len_chars(),
        )
        .explode("object")
        .with_columns(
            x=pl.int_range(pl.len()) % pl.col("_n_cols"),
        )
        .drop("_n_cols")
        .with_columns(pl.col("object").replace_strict(charmap, return_dtype=pl.Int64))
        .pipe(Forest.validate, cast=True)
    )


@app.function
def part_one(data: dy.DataFrame[Forest]) -> int:
    distances = pl.select(
        dist=pl.int_range(data.select("x", "y").max().min_horizontal().item()) + 1
    )
    directions = pl.DataFrame({"x_dir": [1, 1, 0, 0], "y_dir": [1, 0, 1, 0]})
    return (
        data.filter(object=1)
        .join(distances, how="cross")
        .join(directions, how="cross")
        .with_columns(
            right=pl.col("x") + pl.col("x_dir") * pl.col("dist"),
            bottom=pl.col("y") + pl.col("y_dir") * pl.col("dist"),
        )
        .filter(
            pl.col("right") > 0,
            pl.col("bottom") > 0,
            pl.col("right") <= pl.max("x"),
            pl.col("bottom") <= pl.max("y"),
        )
        .group_by("right", "bottom", "dist")
        .agg(corners_with_trees=pl.len())
        .filter(corners_with_trees=4)
        .height
    )


@app.function
def get_directional_distances(
    data: dy.DataFrame[Forest], direction: str
) -> pl.DataFrame:
    return pl.select(
        **{f"{direction}_dist": pl.int_range(data.select(direction).max().item() + 1)},
        eager=True,
    )


@app.function
def get_distances(data: dy.DataFrame[Forest]) -> pl.DataFrame:
    x_dist = data.pipe(get_directional_distances, "x")
    y_dist = data.pipe(get_directional_distances, "y")
    return x_dist.join(y_dist, how="cross").filter(
        pl.col("x_dist").gt(0),
        pl.sum_horizontal("x_dist", "y_dist") > 0,
        pl.sum_horizontal("x_dist", "y_dist")
        <= pl.max_horizontal(pl.max("x_dist"), pl.max("y_dist")),
    )


@app.function
def get_multipliers() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "x_dist_in_x": [0, 1, 0, 1],
            "y_dist_in_x": [0, 0, -1, -1],
            "x_dist_in_y": [0, 0, 1, 1],
            "y_dist_in_y": [0, 1, 0, 1],
        }
    )


@app.function
def get_steps(data: dy.DataFrame[Forest]) -> pl.DataFrame:
    distances = get_distances(data)
    mults = get_multipliers()
    return distances.join(mults, how="cross").select(
        step_id=pl.struct("x_dist", "y_dist"),
        x_step=(
            pl.col("x_dist") * pl.col("x_dist_in_x")
            + pl.col("y_dist") * pl.col("y_dist_in_x")
        ),
        y_step=(
            pl.col("x_dist") * pl.col("x_dist_in_y")
            + pl.col("y_dist") * pl.col("y_dist_in_y")
        ),
    )


@app.function
def part_two(data: dy.DataFrame[Forest]) -> int:
    steps = get_steps(data)
    return (
        data.lazy()
        .filter(object=1)
        .join(steps.lazy(), how="cross")
        .with_columns(
            right=pl.col("x") + pl.col("x_step"),
            bottom=pl.col("y") + pl.col("y_step"),
        )
        .filter(
            pl.col("right") > 0,
            pl.col("bottom") > 0,
            pl.col("right") <= pl.max("x"),
            pl.col("bottom") <= pl.max("y"),
        )
        .group_by("right", "bottom", "step_id")
        .agg(corners_with_trees=pl.len())
        .filter(corners_with_trees=4)
        .collect(engine="streaming")
        .height
    )


@app.function(hide_code=True)
def get_day() -> Day:
    return Day(
        day=DAY,
        parsed_schema=Forest,
        parse=parse,
        part_one=part_one,
        part_two=part_two,
    )


@app.cell(hide_code=True, expand_output=True)
def _():
    get_day().run(with_examples=True, with_parse=False).md()


if __name__ == "__main__":
    app.run()
