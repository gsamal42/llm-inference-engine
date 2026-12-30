#include "model.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
namespace fs = std::filesystem;

// --------------------------------------------------
// Load embedding tensor from Safetensors shard
// --------------------------------------------------

bool Model::load_embedding_weights(
    const std::string& model_path)
{
    const std::string tensor_name =
        "model.embed_tokens.weight";

    // Step 1: Locate the shard using index JSON.

    fs::path model_dir(model_path);

    fs::path index_path =
        model_dir / "model.safetensors.index.json";

    std::ifstream index_file(index_path);

    if (!index_file.is_open())
    {
        std::cerr << "Cannot open model index: "
                  << index_path << std::endl;
        return false;
    }

    json index_json;

    try
    {
        index_file >> index_json;
    }
    catch (const json::exception& e)
    {
        std::cerr << "Invalid index JSON: "
                  << e.what() << std::endl;
        return false;
    }

    if (!index_json.contains("weight_map") ||
        !index_json["weight_map"].is_object() ||
        !index_json["weight_map"].contains(tensor_name) ||
        !index_json["weight_map"][tensor_name].is_string())
    {
        std::cerr << "Embedding tensor not found in index"
                  << std::endl;
        return false;
    }

    std::string shard_name =
        index_json["weight_map"][tensor_name].get<std::string>();

    fs::path shard_path = model_dir / shard_name;

    // Step 2: Open Safetensors shard.

    std::ifstream file(
        shard_path,
        std::ios::binary | std::ios::ate
    );

    if (!file.is_open())
    {
        std::cerr << "Cannot open shard: "
                  << shard_path << std::endl;
        return false;
    }

    const std::streamsize file_size = file.tellg();

    if (file_size < 8)
    {
        std::cerr << "Invalid Safetensors file"
                  << std::endl;
        return false;
    }

    file.seekg(0, std::ios::beg);

    // Step 3: Read 8-byte header length.

    unsigned char header_bytes[8];

    if (!file.read(
            reinterpret_cast<char*>(header_bytes),
            8))
    {
        std::cerr << "Failed to read header length"
                  << std::endl;
        return false;
    }

    uint64_t header_size = 0;

    for (int i = 0; i < 8; i++)
    {
        header_size |=
            static_cast<uint64_t>(header_bytes[i])
            << (8 * i);
    }

    if (header_size >
        static_cast<uint64_t>(file_size - 8))
    {
        std::cerr << "Invalid Safetensors header size"
                  << std::endl;
        return false;
    }

    // Step 4: Read JSON header.

    std::string header(
        static_cast<size_t>(header_size),
        '\0'
    );

    if (!file.read(
            header.data(),
            static_cast<std::streamsize>(header_size)))
    {
        std::cerr << "Failed to read JSON header"
                  << std::endl;
        return false;
    }

    json header_json;

    try
    {
        header_json = json::parse(header);
    }
    catch (const json::exception& e)
    {
        std::cerr << "Invalid Safetensors header: "
                  << e.what() << std::endl;
        return false;
    }

    // Step 5: Locate embedding tensor metadata.

    if (!header_json.contains(tensor_name))
    {
        std::cerr << "Embedding tensor not present in shard"
                  << std::endl;
        return false;
    }

    const json& metadata = header_json[tensor_name];

    if (!metadata.is_object() ||
        !metadata.contains("dtype") ||
        !metadata["dtype"].is_string() ||
        !metadata.contains("shape") ||
        !metadata["shape"].is_array() ||
        !metadata.contains("data_offsets") ||
        !metadata["data_offsets"].is_array() ||
        metadata["data_offsets"].size() != 2)
    {
        std::cerr << "Malformed tensor metadata in Safetensors header"
                  << std::endl;
        return false;
    }

    std::string dtype =
        metadata["dtype"].get<std::string>();

    if (dtype != "BF16")
    {
        std::cerr << "Expected BF16, found: "
                  << dtype << std::endl;
        return false;
    }

    std::vector<int> shape;

    for (const auto& dim : metadata["shape"])
    {
        if (!dim.is_number_unsigned())
        {
            std::cerr << "Invalid tensor dimension"
                      << std::endl;
            return false;
        }

        uint64_t value = dim.get<uint64_t>();

        if (value == 0 ||
            value > static_cast<uint64_t>(
                std::numeric_limits<int>::max()))
        {
            std::cerr << "Invalid tensor dimension"
                      << std::endl;
            return false;
        }

        shape.push_back(static_cast<int>(value));
    }

    if (shape.size() != 2)
    {
        std::cerr << "Embedding tensor must be 2D"
                  << std::endl;
        return false;
    }

    if (!metadata["data_offsets"][0].is_number_unsigned() ||
        !metadata["data_offsets"][1].is_number_unsigned())
    {
        std::cerr << "Invalid tensor data offsets"
                  << std::endl;
        return false;
    }

    const uint64_t start =
        metadata["data_offsets"][0].get<uint64_t>();

    const uint64_t end =
        metadata["data_offsets"][1].get<uint64_t>();

    // Step 6: Validate tensor size and offsets.

    if (end < start)
    {
        std::cerr << "Invalid tensor data offsets"
                  << std::endl;
        return false;
    }

    const uint64_t elements =
        static_cast<uint64_t>(shape[0]) * shape[1];

    const uint64_t expected_bytes = elements * 2;

    if (end - start != expected_bytes)
    {
        std::cerr << "Embedding tensor size mismatch"
                  << std::endl;
        return false;
    }

    const uint64_t data_start = 8 + header_size;

    if (end > static_cast<uint64_t>(file_size) - data_start)
    {
        std::cerr << "Tensor data exceeds file boundaries"
                  << std::endl;
        return false;
    }

    // Step 7: Read BF16 tensor data.

    embedding_storage.resize(
        static_cast<size_t>(elements)
    );

    file.seekg(
        static_cast<std::streamoff>(data_start + start),
        std::ios::beg
    );

    if (!file.read(
            reinterpret_cast<char*>(embedding_storage.data()),
            static_cast<std::streamsize>(expected_bytes)))
    {
        embedding_storage.clear();

        std::cerr << "Failed to read embedding data"
                  << std::endl;
        return false;
    }

    // Step 8: Initialize Tensor metadata.

    embed_tokens.data = embedding_storage.data();

    embed_tokens.shape = shape;

    embed_tokens.dtype = DataType::BF16;

    embed_tokens.device = DeviceType::CPU;

    embed_tokens.num_elements =
        static_cast<size_t>(elements);

    std::cout << "Embedding weights loaded successfully!"
              << std::endl;

    std::cout << "Shape: "
              << shape[0] << " x " << shape[1]
              << std::endl;

    std::cout << "Dtype: " << dtype << std::endl;

    std::cout << "Elements: "
              << embed_tokens.num_elements
              << std::endl;

    return true;
}