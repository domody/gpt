from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
input_path = BASE_DIR / "data" / "input.txt"

class Tokenizer:
    def __init__(self, chars: list[str]) -> None:
        self.unique_chars = chars
        self.mappings = {char: i for i, char in enumerate(self.unique_chars)}
        self.inverse = {i: char for char, i in self.mappings.items()}

    @classmethod
    def from_file(cls) -> "Tokenizer":
        with open(input_path, encoding="utf-8") as file:
            text = file.read()

        return cls(sorted(set(text)))

    vocab_size = property(lambda self: len(self.unique_chars))

    def encode(self, text: str) -> list[int]:
        try:
            return [self.mappings[char] for char in text]
        except KeyError as error:
            raise ValueError(f"Cannot encode character: {error.args[0]!r}") from error

    def decode(self, vals: list[int]) -> str:
        try:
            return "".join(self.inverse[val] for val in vals)
        except KeyError as error:
            raise ValueError(f"Cannot decode token id: {error.args[0]!r}") from error


def expect_value_error(fn, *args, contains=None):
    try:
        fn(*args)
    except ValueError as error:
        if contains is not None and contains not in str(error):
            raise AssertionError(f"Wrong message: {error}") from error
        print(f"OK: {error}")
    else:
        raise AssertionError(f"{fn.__name__}{args} did not raise ValueError")

if __name__ == "__main__":
    tokenizer = Tokenizer.from_file()

    with open(input_path, encoding="utf-8") as file:
        text = file.read()

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print(decoded == text)

    expect_value_error(tokenizer.encode, ' " ', contains="Cannot encode character")
    expect_value_error(tokenizer.decode, [-1], contains="Cannot decode token id: -1")
    expect_value_error(tokenizer.decode, [65], contains="Cannot decode token id: 65")
