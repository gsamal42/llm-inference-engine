#include "embedding.hpp"

#include <cstring>
#include <stdexcept>

Embedding::Embedding(const Tensor& embedding_weights)
    : embedding_weights(embedding_weights)
{
    if (this->embedding_weights.shape.size() != 2)
        throw std::runtime_error(
            "Embedding weights must be 2D"
        );
}

Tensor Embedding::forward(
    const std::vector<int>& token_ids
)
{
    const int vocab_size =
        embedding_weights.shape[0];

    const int hidden_size =
        embedding_weights.shape[1];

    if (embedding_weights.data == nullptr)
        throw std::runtime_error(
            "Embedding weights are not loaded"
        );

    if (embedding_weights.dtype != DataType::BF16)
        throw std::runtime_error(
            "Embedding weights must have dtype BF16"
        );

    if (embedding_weights.device != DeviceType::CPU)
        throw std::runtime_error(
            "Embedding weights must reside on CPU"
        );

    if (vocab_size <= 0 || hidden_size <= 0)
        throw std::runtime_error(
            "Embedding weight dimensions must be positive"
        );

    // Validate token IDs
    for (int id : token_ids)
    {
        if (id < 0 || id >= vocab_size)
            throw std::runtime_error(
                "Invalid token ID"
            );
    }

    Tensor output;

    output.shape = {
        static_cast<int>(token_ids.size()),
        hidden_size
    };

    output.dtype = DataType::BF16;
    output.device = DeviceType::CPU;

    output.num_elements =
        token_ids.size() * static_cast<size_t>(hidden_size);

    output.data = new uint16_t[output.num_elements];

    const auto* embedding_data =
        static_cast<const uint16_t*>(
            embedding_weights.data
        );

    auto* output_data =
        static_cast<uint16_t*>(output.data);

    // Embedding lookup
    for (size_t i = 0; i < token_ids.size(); i++)
    {
        const uint16_t* source =
            embedding_data +
            static_cast<size_t>(token_ids[i]) *
            static_cast<size_t>(hidden_size);

        uint16_t* destination =
            output_data + i * static_cast<size_t>(hidden_size);

        std::memcpy(
            destination,
            source,
            static_cast<size_t>(hidden_size) * sizeof(uint16_t)
        );
    }

    return output;
}