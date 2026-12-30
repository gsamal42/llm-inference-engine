#pragma once

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <unordered_map>
#include <stdexcept>
#include <nlohmann/json.hpp>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <climits>

#include <unicode/normalizer2.h>
#include <unicode/unistr.h>
#include <unicode/stringpiece.h>
#include <unicode/utypes.h>

using json = nlohmann::json;
using namespace std;


// ByteLevel configuration
struct ByteLevelConfig
{
    bool add_prefix_space = false;
    bool trim_offsets = false;
    bool use_regex = false;
};


// Normalizer configuration
struct NormalizerConfig
{
    string type;
};


// Split configuration
struct SplitConfig
{
    string type;
    string regex;
    string behavior;
    bool invert = false;
};


// PreTokenizer configuration
struct PreTokenizerConfig
{
    string type;

    SplitConfig split;
    ByteLevelConfig byte_level;
};


// BPE configuration
struct BPEConfig
{
    string type;

    float dropout = 0.0f;

    string unk_token;
    string continuing_subword_prefix;
    string end_of_word_suffix;

    bool fuse_unk = false;
    bool byte_fallback = false;
    bool ignore_merges = false;
};


// PostProcessor configuration
struct PostProcessorConfig
{
    string type;
    ByteLevelConfig byte_level;
};


// Decoder configuration
struct DecoderConfig
{
    string type;
    ByteLevelConfig byte_level;
};


class Tokenizer
{
private:

    // ByteLevel alphabet mapping
    unordered_map<unsigned char, string> byte_encoder;
    unordered_map<uint32_t, unsigned char> byte_decoder;

    // Vocabulary
    unordered_map<string, int> vocab;
    unordered_map<int, string> decoder;

    // Tokens
    unordered_map<string, int> added_tokens;
    unordered_map<string, int> special_tokens;

    // BPE
    unordered_map<string, int> merge_ranks;

    // Configuration
    NormalizerConfig normalizer;
    PreTokenizerConfig pretokenizer;
    BPEConfig bpe;
    PostProcessorConfig post_processor;
    DecoderConfig decoder_config;

    // Internal initialization
    void initializeByteLevelAlphabet();

	pcre2_code* pretoken_regex = nullptr;
	
	vector<string> splitUtf8Symbols(const string& text);
public:

    Tokenizer(const string& tokenizer_path);

    // Stage 2: ByteLevel operations
    string byteLevelEncode(const string& text);
    string byteLevelDecode(const string& text);

    // Future stages
    string normalizeNFC(const string& text);
    vector<int> encode(const string& text);
    string decode(const vector<int>& token_ids);
	
	vector<string> preTokenize(const string& text);
	~Tokenizer();

	Tokenizer(const Tokenizer&) = delete;
	Tokenizer& operator=(const Tokenizer&) = delete;
	
	// Stage 4: BPE merging
	vector<int> bpeEncode(const string& text);
	

};

