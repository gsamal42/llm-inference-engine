#pragma once

#include "../tensor/tensor.hpp"

#include <vector>
#include <cstdint>
#include <string>

class Model
{
public:

    Model() = default;

    // Non-copyable because embed_tokens.data points into embedding_storage.
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    bool load_embedding_weights(
        const std::string& model_path
    );

    // Embedding weights
    Tensor embed_tokens;

private:

    // Model owns the actual memory.
    std::vector<uint16_t> embedding_storage;
};