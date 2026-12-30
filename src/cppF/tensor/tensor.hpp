#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

enum class DataType
{
    BF16
};

enum class DeviceType
{
    CPU,
    GPU
};

class Tensor
{
public:

    // Tensor dimensions
    std::vector<int> shape;

    // Data type
    DataType dtype = DataType::BF16;

    // CPU or GPU
    DeviceType device = DeviceType::CPU;

    // Number of elements
    size_t num_elements = 0;

    // Actual memory address
    void* data = nullptr;
};