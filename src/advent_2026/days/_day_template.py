import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup(hide_code=True):
    import dataframely as dy

    from advent_2026.generics import Day, InputSchema

    DAY = int(__file__[-5:-3])


@app.class_definition
class ParsedSchema(dy.Schema): ...


@app.function
def parse(data: dy.DataFrame[InputSchema]) -> dy.DataFrame[ParsedSchema]:
    return data.pipe(ParsedSchema.validate)


@app.function
def part_one(data: dy.DataFrame[ParsedSchema]) -> str:
    return str(data.height)


@app.function
def part_two(data: dy.DataFrame[ParsedSchema]) -> str:
    return str(data.height)


@app.function(hide_code=True)
def get_day() -> Day:
    return Day(
        day=DAY,
        parsed_schema=ParsedSchema,
        parse=parse,
        part_one=part_one,
        part_two=part_two,
    )


@app.cell(hide_code=True, expand_output=True)
def _():
    get_day().run(with_parse=True, with_examples=True).md()


if __name__ == "__main__":
    app.run()
