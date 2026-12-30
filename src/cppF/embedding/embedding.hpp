#pragma once

#include "../tensor/tensor.hpp"
#include <vector>

class Embedding
{
public:

    explicit Embedding(const Tensor& weights);

    Tensor forward(
        const std::vector<int>& token_ids
    );

private:

    const Tensor& embedding_weights;
};