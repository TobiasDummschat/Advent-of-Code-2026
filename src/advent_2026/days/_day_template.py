import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import dataframely as dy

    from advent_2026.generics import Day, InputSchema

    DAY = int(__file__[-5:-3])


@app.class_definition
class ParsedSchema(dy.Schema):
    raise NotImplementedError


@app.function
def parse(data: dy.DataFrame[InputSchema]) -> dy.DataFrame[ParsedSchema]:
    raise NotImplementedError


@app.function
def get_day() -> Day:
    return Day(DAY, ParsedSchema, parse, None, None)


@app.cell(expand_output=True)
def _():
    get_day().run(with_tests=True).md()


if __name__ == "__main__":
    app.run()
