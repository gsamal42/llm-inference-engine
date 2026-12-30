from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("../../model/Qwen3-1.7B/tokenizer.json")

test_cases = [
    "Hello",
    " world",
    "playing",
    "computer",
    "Café",
    "你好",
]

for text in test_cases:
    output = tokenizer.encode(text, add_special_tokens=False)

    print(f"\nInput: {text}")
    print(f"Token IDs: {output.ids}")
    print(f"Tokens: {output.tokens}")

    