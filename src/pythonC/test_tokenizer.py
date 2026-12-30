from tokenizers import Tokenizer
import json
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


with open("../../model/Qwen3-1.7B/tokenizer.json") as f:
    config = json.load(f)

special_tokens = [
    t["content"]
    for t in config["added_tokens"]
    if t.get("special", False)
]

print("Special token count:", len(special_tokens))

for token in special_tokens:
    result = tokenizer.encode(token, add_special_tokens=False)

    print(
        token,
        "ID:", result.ids,
        "Count:", len(result.ids)
    )