from safetensors import safe_open

with safe_open(
    "../../model/Qwen3-1.7B/model-00001-of-00002.safetensors",
    framework="pt",
    device="cpu"
) as f:

    tensor = "model.embed_tokens.weight"

    if tensor in f.keys():
        print(f.get_tensor(tensor).dtype)
    else:
        print("Embedding tensor not in this shard")