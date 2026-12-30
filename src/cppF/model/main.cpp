#include "model.hpp"
#include "../embedding/embedding.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static float bf16ToFloat(uint16_t bf16)
{
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(float));
    return value;
}

int main(int argc, char* argv[])
{
    const std::string model_path =
        (argc > 1) ? argv[1] : "../../../model/Qwen3-1.7B";

    Model model;
    if (!model.load_embedding_weights(model_path))
    {
        std::cerr << "Failed to load embedding weights from: "
                  << model_path << std::endl;
        return 1;
    }

    Embedding embedding(model.embed_tokens);

    std::vector<int> tokens = {100, 200, 300};
    Tensor output = embedding.forward(tokens);

    std::cout << "\nNumber of elements: " << output.num_elements << std::endl;
    std::cout << "Embedding shape: " << output.shape[0]
              << " x " << output.shape[1] << std::endl;

    const int embedding_dim = output.shape[1];
    const auto* output_data = static_cast<const uint16_t*>(output.data);

    for (int i = 0; i < output.shape[0]; i++)
    {
        std::cout << "\nToken ID: " << tokens[i] << "\nFirst 10 values: ";
        const int count = (embedding_dim < 10) ? embedding_dim : 10;
        for (int j = 0; j < count; j++)
        {
            const size_t index =
                static_cast<size_t>(i) * static_cast<size_t>(embedding_dim) + j;
            std::cout << bf16ToFloat(output_data[index]) << " ";
        }
        std::cout << std::endl;
    }

    delete[] static_cast<uint16_t*>(output.data);
    return 0;
}
