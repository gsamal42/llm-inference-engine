# llm_project

C++ LLM inference project targeting `Qwen3-1.7B` (currently implementing the ByteLevel BPE tokenizer, with Python reference checks).

## Project Structure

```text
llm_project/
├── CMakeLists.txt
├── requirements.txt
├── model/                  # Local model weights (ignored by Git)
│   └── Qwen3-1.7B/
└── src/
    ├── cppF/
    │   ├── tokenizer/      # ByteLevel BPE tokenizer (PCRE2 + ICU + nlohmann/json)
    │   ├── wordEmbedding/  # Planned
    │   └── inference/
    │       ├── prefill/    # Planned (placeholder header)
    │       └── decode/     # Planned
    └── pythonC/
        └── test_tokenizer.py
```

## Prerequisites (Ubuntu / WSL)

```bash
sudo apt update
sudo apt install -y build-essential cmake nlohmann-json3-dev libpcre2-dev libicu-dev
```

## Model Setup

Model files are excluded from Git via `.gitignore`. Place the `Qwen/Qwen3-1.7B` files at:

```text
model/Qwen3-1.7B/
```

For example, using the Hugging Face CLI:

```bash
hf download Qwen/Qwen3-1.7B --local-dir model/Qwen3-1.7B
```

## Build and Run (C++)

```bash
cmake -B build
cmake --build build
./build/tokenizer model/Qwen3-1.7B/tokenizer.json
```

## Python Reference Test

```bash
pip install -r requirements.txt
cd src/pythonC && python3 test_tokenizer.py
```
