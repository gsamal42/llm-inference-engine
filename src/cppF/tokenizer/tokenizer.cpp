#include "tokenizer.hpp"

Tokenizer::Tokenizer(const string& tokenizer_path)
{
    // =========================================
    // 1. Load tokenizer.json
    // =========================================

    ifstream file(tokenizer_path);

    if (!file.is_open())
    {
        throw runtime_error("Unable to open tokenizer.json");
    }

    json tokenizer_json;
    file >> tokenizer_json;

    cout << "Tokenizer JSON loaded successfully!\n";

    // Basic validation
    if (!tokenizer_json.contains("model") ||
        !tokenizer_json["model"].contains("vocab") ||
        !tokenizer_json["model"].contains("merges"))
    {
        throw runtime_error("Invalid tokenizer.json");
    }

    // =========================================
    // 2. Load Vocabulary
    // =========================================

    const auto& vocab_json = tokenizer_json["model"]["vocab"];

    for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it)
    {
        int id = it.value().get<int>();

        vocab[it.key()] = id;
        decoder[id] = it.key();
    }

    cout << "Vocabulary size: " << vocab.size() << '\n';

    // =========================================
    // 3. Load Added and Special Tokens
    // =========================================

    if (tokenizer_json.contains("added_tokens"))
    {
        const auto& added_tokens_json = tokenizer_json["added_tokens"];

        for (const auto& token : added_tokens_json)
        {
            if (!token.is_object() ||
                !token.contains("content") ||
                !token.contains("id"))
            {
                throw runtime_error("Invalid added_tokens entry in tokenizer.json");
            }

            string content = token["content"].get<string>();
            int id = token["id"].get<int>();

            bool special = token.value("special", false);

            added_tokens.emplace(content, id);

            // Include added tokens in reverse decoder
            decoder[id] = content;

            if (special)
            {
                special_tokens.emplace(content, id);
            }
        }
    }

    cout << "Added tokens: " << added_tokens.size() << '\n';
    cout << "Special tokens: " << special_tokens.size() << '\n';

    // =========================================
    // 4. Load BPE Merge Ranks
    // =========================================

    const auto& merges_json = tokenizer_json["model"]["merges"];

    int rank = 0;

    for (const auto& merge : merges_json)
    {
        string merge_rule;

		if (merge.is_array() && merge.size() == 2)
		{
			merge_rule =
				merge[0].get<string>() + " " +
				merge[1].get<string>();
		}
		else if (merge.is_string())
		{
			merge_rule = merge.get<string>();
		}
		else
		{
			throw runtime_error("Invalid BPE merge format");
		}

        merge_ranks.emplace(merge_rule, rank++);
    }

    cout << "BPE merge ranks: " << merge_ranks.size() << '\n';

    // =========================================
    // 5. Load Normalizer
    // =========================================

    if (tokenizer_json.contains("normalizer") &&
        !tokenizer_json["normalizer"].is_null())
    {
        const auto& normalizer_json = tokenizer_json["normalizer"];

        normalizer.type = normalizer_json.value("type", "");
    }

    cout << "Normalizer: " << normalizer.type << '\n';

    // =========================================
    // 6. Load PreTokenizer
    // =========================================

    if (tokenizer_json.contains("pre_tokenizer") &&
        !tokenizer_json["pre_tokenizer"].is_null())
    {
        const auto& pretokenizer_json = tokenizer_json["pre_tokenizer"];

        pretokenizer.type = pretokenizer_json.value("type", "");

        if (pretokenizer.type == "Sequence")
        {
            if (!pretokenizer_json.contains("pretokenizers") ||
                !pretokenizer_json["pretokenizers"].is_array())
            {
                throw runtime_error("Invalid Sequence pre_tokenizer in tokenizer.json");
            }

            const auto& pretokenizers = pretokenizer_json["pretokenizers"];

            for (const auto& item : pretokenizers)
            {
                string type = item.value("type", "");

                // Split configuration
                if (type == "Split")
                {
                    pretokenizer.split.type = type;

                    if (item.contains("pattern") &&
                        item["pattern"].is_object() &&
                        item["pattern"].contains("Regex") &&
                        item["pattern"]["Regex"].is_string())
                    {
                        pretokenizer.split.regex =
                            item["pattern"]["Regex"].get<string>();
                    }

                    pretokenizer.split.behavior =
                        item.value("behavior", "");

                    pretokenizer.split.invert =
                        item.value("invert", false);
                }

                // ByteLevel configuration
                else if (type == "ByteLevel")
                {
                    pretokenizer.byte_level.add_prefix_space =
                        item.value("add_prefix_space", false);

                    pretokenizer.byte_level.trim_offsets =
                        item.value("trim_offsets", false);

                    pretokenizer.byte_level.use_regex =
                        item.value("use_regex", true);
                }
            }
        }
    }

    cout << "PreTokenizer: " << pretokenizer.type << '\n';
    cout << "Split type: " << pretokenizer.split.type << '\n';
    cout << "Split behavior: " << pretokenizer.split.behavior << '\n';

    // =========================================
    // 7. Load BPE Configuration
    // =========================================

    const auto& model_json = tokenizer_json["model"];

    bpe.type = model_json.value("type", "");

    if (model_json.contains("dropout") &&
        model_json["dropout"].is_number())
    {
        bpe.dropout = model_json["dropout"].get<float>();
    }

	if (model_json.contains("unk_token") &&
		!model_json["unk_token"].is_null())
	{
		bpe.unk_token =
			model_json["unk_token"].get<string>();
	}
	else
	{
		bpe.unk_token = "";
	}

    bpe.continuing_subword_prefix =
        model_json.value("continuing_subword_prefix", "");

    bpe.end_of_word_suffix =
        model_json.value("end_of_word_suffix", "");

    bpe.fuse_unk =
        model_json.value("fuse_unk", false);

    bpe.byte_fallback =
        model_json.value("byte_fallback", false);

    bpe.ignore_merges =
        model_json.value("ignore_merges", false);

    cout << "BPE Type: " << bpe.type << '\n';
    cout << "BPE Dropout: " << bpe.dropout << '\n';

    // =========================================
    // 8. Load PostProcessor
    // =========================================

    if (tokenizer_json.contains("post_processor") &&
        !tokenizer_json["post_processor"].is_null())
    {
        const auto& post_json = tokenizer_json["post_processor"];

        post_processor.type = post_json.value("type", "");

        if (post_processor.type == "ByteLevel")
        {
            post_processor.byte_level.add_prefix_space =
                post_json.value("add_prefix_space", false);

            post_processor.byte_level.trim_offsets =
                post_json.value("trim_offsets", false);

            post_processor.byte_level.use_regex =
                post_json.value("use_regex", true);
        }
    }

    cout << "PostProcessor: " << post_processor.type << '\n';

    // =========================================
    // 9. Load Decoder Configuration
    // =========================================

    if (tokenizer_json.contains("decoder") &&
        !tokenizer_json["decoder"].is_null())
    {
        const auto& decoder_json = tokenizer_json["decoder"];

        decoder_config.type = decoder_json.value("type", "");

        if (decoder_config.type == "ByteLevel")
        {
            decoder_config.byte_level.add_prefix_space =
                decoder_json.value("add_prefix_space", false);

            decoder_config.byte_level.trim_offsets =
                decoder_json.value("trim_offsets", false);

            decoder_config.byte_level.use_regex =
                decoder_json.value("use_regex", true);
        }
    }

    cout << "Decoder: " << decoder_config.type << '\n';

	// =========================================
	// 10. Final Validation
	// =========================================
	
	if (vocab.size() != decoder.size())
	{
		cout << "Note: Vocabulary and decoder sizes differ.\n";
	}
	
	initializeByteLevelAlphabet();
	
	// =========================================
	// 11. Compile Qwen3 pre-tokenization regex
	// =========================================
	
	if (pretokenizer.type != "Sequence" ||
		pretokenizer.split.type != "Split")
	{
		throw runtime_error("Unsupported pre-tokenizer configuration");
	}
	
	if (pretokenizer.split.behavior != "Isolated" ||
		pretokenizer.split.invert != false)
	{
		throw runtime_error("Unsupported Split configuration");
	}
	
	if (pretokenizer.split.regex.empty())
	{
		throw runtime_error("Pre-tokenization regex is empty");
	}
	
	int error_code = 0;
	PCRE2_SIZE error_offset = 0;
	
	pretoken_regex = pcre2_compile(
		reinterpret_cast<PCRE2_SPTR>(
			pretokenizer.split.regex.c_str()
		),
		pretokenizer.split.regex.size(),
		PCRE2_UTF | PCRE2_UCP,
		&error_code,
		&error_offset,
		nullptr
	);
	
	if (pretoken_regex == nullptr)
	{
		PCRE2_UCHAR error_message[256];
	
		int message_length = pcre2_get_error_message(
			error_code,
			error_message,
			sizeof(error_message)
		);
	
		string error_text = "Unknown PCRE2 error";
	
		if (message_length >= 0)
		{
			error_text =
				reinterpret_cast<const char*>(error_message);
		}
	
		throw runtime_error(
			"Regex compilation failed at offset " +
			to_string(error_offset) + ": " + error_text
		);
	}
	
	cout << "Qwen3 pre-tokenization regex compiled successfully"
		<< endl;


    cout << "\n========== TOKENIZER SUMMARY ==========\n";

    cout << "Vocabulary: " << vocab.size() << '\n';
    cout << "Decoder: " << decoder.size() << '\n';
    cout << "Added tokens: " << added_tokens.size() << '\n';
    cout << "Special tokens: " << special_tokens.size() << '\n';
    cout << "BPE merges: " << merge_ranks.size() << '\n';

    cout << "Normalizer: " << normalizer.type << '\n';
    cout << "PreTokenizer: " << pretokenizer.type << '\n';
    cout << "BPE: " << bpe.type << '\n';
    cout << "PostProcessor: " << post_processor.type << '\n';
    cout << "Decoder: " << decoder_config.type << '\n';

    cout << "=======================================\n";

}

void Tokenizer::initializeByteLevelAlphabet()
{
    vector<int> bytes;
    vector<uint32_t> codepoints;

    // Step 1: Printable ASCII
    for (int b = 33; b <= 126; b++)
    {
        bytes.push_back(b);
    }

    // Step 2: Additional Latin-1 ranges
    for (int b = 161; b <= 172; b++)
    {
        bytes.push_back(b);
    }

    for (int b = 174; b <= 255; b++)
    {
        bytes.push_back(b);
    }

    // Initially, byte values map to identical codepoints
    for (int b : bytes)
    {
        codepoints.push_back(static_cast<uint32_t>(b));
    }

    // Step 3: Assign Unicode codepoints to remaining bytes
    int n = 0;

    for (int b = 0; b < 256; b++)
    {
        bool found = false;

        for (int existing : bytes)
        {
            if (existing == b)
            {
                found = true;
                break;
            }
        }

        if (!found)
        {
            bytes.push_back(b);
            codepoints.push_back(256 + n);
            n++;
        }
    }

    // Step 4: Create forward and reverse mappings
    for (size_t i = 0; i < bytes.size(); i++)
    {
        unsigned char byte =
            static_cast<unsigned char>(bytes[i]);

        uint32_t codepoint = codepoints[i];

        // Convert Unicode codepoint to UTF-8
        string symbol;

        if (codepoint <= 0x7F)
        {
            symbol += static_cast<char>(codepoint);
        }
        else if (codepoint <= 0x7FF)
        {
            symbol += static_cast<char>(0xC0 | (codepoint >> 6));
            symbol += static_cast<char>(0x80 | (codepoint & 0x3F));
        }
        else
        {
            symbol += static_cast<char>(0xE0 | (codepoint >> 12));
            symbol += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
            symbol += static_cast<char>(0x80 | (codepoint & 0x3F));
        }

        byte_encoder[byte] = symbol;

        byte_decoder[codepoint] = byte;
    }

    cout << "ByteLevel alphabet initialized: "
         << byte_encoder.size() << " entries\n";
}

string Tokenizer::byteLevelEncode(const string& text)
{
    string output;

    for (unsigned char byte : text)
    {
        auto it = byte_encoder.find(byte);

        if (it == byte_encoder.end())
        {
            throw runtime_error("ByteLevel mapping not found");
        }

        output += it->second;
    }

    return output;
}



string Tokenizer::byteLevelDecode(const string& text)
{
    string output;

    size_t i = 0;

    while (i < text.size())
    {
        unsigned char first =
            static_cast<unsigned char>(text[i]);

        uint32_t codepoint = 0;

        size_t length = 0;

        // Decode UTF-8 codepoint
        if ((first & 0x80) == 0)
        {
            codepoint = first;
            length = 1;
        }
        else if ((first & 0xE0) == 0xC0)
        {
            codepoint = first & 0x1F;
            length = 2;
        }
        else if ((first & 0xF0) == 0xE0)
        {
            codepoint = first & 0x0F;
            length = 3;
        }
        else if ((first & 0xF8) == 0xF0)
        {
            codepoint = first & 0x07;
            length = 4;
        }
        else
        {
            throw runtime_error("Invalid UTF-8 sequence");
        }

        if (i + length > text.size())
        {
            throw runtime_error("Incomplete UTF-8 sequence");
        }

        for (size_t j = 1; j < length; j++)
        {
            unsigned char next =
                static_cast<unsigned char>(text[i + j]);

            if ((next & 0xC0) != 0x80)
            {
                throw runtime_error("Invalid UTF-8 continuation byte");
            }

            codepoint =
                (codepoint << 6) | (next & 0x3F);
        }
		
		// Validate Unicode codepoint
		if ((length == 2 && codepoint < 0x80) ||
			(length == 3 && codepoint < 0x800) ||
			(length == 4 && codepoint < 0x10000) ||
			codepoint > 0x10FFFF ||
			(codepoint >= 0xD800 && codepoint <= 0xDFFF))
		{
			throw runtime_error("Invalid Unicode codepoint");
		}
		
        // Recover original byte
        auto it = byte_decoder.find(codepoint);

        if (it == byte_decoder.end())
        {
            throw runtime_error("ByteLevel decoding failed");
        }

        output += static_cast<char>(it->second);

        i += length;
    }

    return output;
}


Tokenizer::~Tokenizer()
{
    if (pretoken_regex != nullptr)
    {
        pcre2_code_free(pretoken_regex);
        pretoken_regex = nullptr;
    }
}

vector<string> Tokenizer::preTokenize(const string& text)
{
    vector<string> tokens;

    if (pretoken_regex == nullptr)
    {
        throw runtime_error("Pre-tokenization regex is not initialized");
    }

    if (text.empty())
        return tokens;

    // Allocate matching data
    pcre2_match_data* match_data =
        pcre2_match_data_create_from_pattern(
            pretoken_regex,
            nullptr
        );

    if (match_data == nullptr)
    {
        throw runtime_error("Failed to allocate regex match data");
    }

    PCRE2_SIZE offset = 0;
    PCRE2_SIZE last_end = 0;

    const PCRE2_SIZE text_length = text.size();

    while (offset < text_length)
    {
        int result = pcre2_match(
            pretoken_regex,
            reinterpret_cast<PCRE2_SPTR>(text.data()),
            text_length,
            offset,
            0,
            match_data,
            nullptr
        );

        if (result == PCRE2_ERROR_NOMATCH)
            break;

        if (result < 0)
        {
            pcre2_match_data_free(match_data);
            throw runtime_error(
                "PCRE2 matching failed: " + to_string(result)
            );
        }

        PCRE2_SIZE* ovector =
            pcre2_get_ovector_pointer(match_data);

        PCRE2_SIZE match_start = ovector[0];
        PCRE2_SIZE match_end = ovector[1];

        // Preserve unmatched text before this match.
        if (match_start > last_end)
        {
            tokens.push_back(
                text.substr(last_end, match_start - last_end)
            );
        }

        // Preserve the matched piece.
        if (match_end > match_start)
        {
            tokens.push_back(
                text.substr(match_start, match_end - match_start)
            );
        }

        last_end = match_end;

        // Avoid infinite loops for zero-length matches.
        if (match_end <= offset)
            break;

        offset = match_end;
    }

    // Preserve remaining text after the last match.
    if (last_end < text_length)
    {
        tokens.push_back(text.substr(last_end));
    }

    pcre2_match_data_free(match_data);

    return tokens;
}

vector<string> Tokenizer::splitUtf8Symbols(const string& text)
{
    vector<string> symbols;

    size_t i = 0;

    while (i < text.size())
    {
        unsigned char c =
            static_cast<unsigned char>(text[i]);

        size_t length = 0;

        if ((c & 0x80) == 0)
            length = 1;
        else if ((c & 0xE0) == 0xC0)
            length = 2;
        else if ((c & 0xF0) == 0xE0)
            length = 3;
        else if ((c & 0xF8) == 0xF0)
            length = 4;
        else
            throw runtime_error("Invalid UTF-8 leading byte");

        if (i + length > text.size())
            throw runtime_error("Incomplete UTF-8 symbol");

        symbols.push_back(text.substr(i, length));

        i += length;
    }

    return symbols;
}

vector<int> Tokenizer::bpeEncode(const string& text)
{
    // Step 1: ByteLevel encoding
    string byte_text = byteLevelEncode(text);

    // Step 2: Split into individual Unicode symbols
    vector<string> symbols = splitUtf8Symbols(byte_text);

    // Step 3: Repeatedly merge the lowest-ranked pair
    while (symbols.size() > 1)
    {
        int best_rank = INT_MAX;
        size_t best_position = symbols.size();

        // Find the adjacent pair with the lowest merge rank
        for (size_t i = 0; i + 1 < symbols.size(); i++)
        {
            string merge_key =
                symbols[i] + " " + symbols[i + 1];

            auto it = merge_ranks.find(merge_key);

            if (it != merge_ranks.end() &&
                it->second < best_rank)
            {
                best_rank = it->second;
                best_position = i;
            }
        }

        // No more valid merges
        if (best_position == symbols.size())
            break;

        // Merge the selected pair
        symbols[best_position] += symbols[best_position + 1];

        symbols.erase(symbols.begin() + best_position + 1);
    }

    // Step 4: Convert final symbols into vocabulary IDs
    vector<int> token_ids;

    for (const auto& symbol : symbols)
    {
        auto it = vocab.find(symbol);

        if (it == vocab.end())
        {
            throw runtime_error(
                "BPE result not found in vocabulary: " + symbol
            );
        }

        token_ids.push_back(it->second);
    }

    return token_ids;
}

string Tokenizer::decode(const vector<int>& token_ids)
{
    string output;
    string byte_text;

    for (int id : token_ids)
    {
        auto it = decoder.find(id);

        if (it == decoder.end())
        {
            throw runtime_error(
                "Token ID not found: " + to_string(id)
            );
        }

        const string& token = it->second;

        // Is this a special token?
        if (special_tokens.find(token) != special_tokens.end())
        {
            // Decode accumulated ordinary tokens.
            if (!byte_text.empty())
            {
                output += byteLevelDecode(byte_text);
                byte_text.clear();
            }

            // Append special token directly.
            output += token;
        }
        else
        {
            byte_text += token;
        }
    }

    // Decode remaining ordinary tokens.
    if (!byte_text.empty())
    {
        output += byteLevelDecode(byte_text);
    }

    return output;
}

string Tokenizer::normalizeNFC(const string& text)
{
    if (normalizer.type != "NFC")
        return text;

    UErrorCode status = U_ZERO_ERROR;

    const icu::Normalizer2* nfc =
        icu::Normalizer2::getNFCInstance(status);

    if (U_FAILURE(status))
    {
        throw runtime_error("Failed to initialize ICU NFC normalizer");
    }

    icu::UnicodeString input =
        icu::UnicodeString::fromUTF8(icu::StringPiece(text));

    icu::UnicodeString normalized;

    nfc->normalize(input, normalized, status);

    if (U_FAILURE(status))
    {
        throw runtime_error("NFC normalization failed");
    }

    string output;
    normalized.toUTF8String(output);

    return output;
}

vector<int> Tokenizer::encode(const string& text)
{
    vector<int> token_ids;

    // Processes ordinary text through NFC -> Regex -> BPE
    auto process_normal_text = [&](const string& normal_text)
    {
        if (normal_text.empty())
            return;

        // Step 1: NFC normalization
        string normalized = normalizeNFC(normal_text);

        // Step 2: Regex pre-tokenization
        vector<string> pieces = preTokenize(normalized);

        // Step 3: ByteLevel + BPE
        for (const auto& piece : pieces)
        {
            vector<int> ids = bpeEncode(piece);

            token_ids.insert(
                token_ids.end(),
                ids.begin(),
                ids.end()
            );
        }
    };

    size_t i = 0;
    size_t normal_start = 0;

    while (i < text.size())
    {
        string matched_token;
        int matched_id = -1;

        // Find the longest special token matching at this position.
        for (const auto& entry : special_tokens)
        {
            const string& token = entry.first;

            if (token.empty())
                continue;

            if (token.size() > matched_token.size() &&
                i + token.size() <= text.size() &&
                text.compare(i, token.size(), token) == 0)
            {
                matched_token = token;
                matched_id = entry.second;
            }
        }

        if (matched_id != -1)
        {
            // Process ordinary text before the special token.
            process_normal_text(
                text.substr(normal_start, i - normal_start)
            );

            // Append special token ID directly.
            token_ids.push_back(matched_id);

            i += matched_token.size();
            normal_start = i;
        }
        else
        {
            ++i;
        }
    }

    // Process remaining ordinary text.
    process_normal_text(text.substr(normal_start));

    return token_ids;
}