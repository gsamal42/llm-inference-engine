#include "embedding.hpp"
#include "../model/model.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[])
{
    const std::string model_path =
        (argc > 1) ? argv[1] : "../../../model/Qwen3-1.7B";

    // Step 1: Load model
    Model model;
    if (!model.load_embedding_weights(model_path))
    {
        std::cerr << "Failed to load embedding weights from: "
                  << model_path << std::endl;
        return 1;
    }

    // Step 2: Initialize embedding
    Embedding embedding(model.embed_tokens);

    // Step 3: Tokenizer output
    std::vector<int> tokens = {100, 200, 300};

    // Step 4: Generate embedding vectors
    Tensor embedding_output = embedding.forward(tokens);

    // Step 5: Verify output
    std::cout << "Embedding shape: ";
    for (int dim : embedding_output.shape)
        std::cout << dim << " ";
    std::cout << std::endl;

    delete[] static_cast<uint16_t*>(embedding_output.data);
    return 0;
}
