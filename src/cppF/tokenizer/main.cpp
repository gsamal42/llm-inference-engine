#include "tokenizer.hpp"

int main(int argc, char* argv[])
{
	try
    {
        const string tokenizer_path =
            (argc > 1) ? argv[1] : "../../../model/Qwen3-1.7B/tokenizer.json";
        Tokenizer tokenizer(tokenizer_path);

		vector<string> test_cases = {
			"Hello",
			" world",
			"playing",
			"computer",
			"Café",
			"你好"
		};
	
		for (const auto& input : test_cases)
		{
			cout << "\nInput: " << input << endl;
	
			vector<int> ids = tokenizer.bpeEncode(input);
	
			cout << "Token IDs: ";
	
			for (int id : ids)
			{
				cout << id << " ";
			}
	
			cout << "\nNumber of tokens: " << ids.size() << endl;
			
			// Decode token IDs
			string decoded = tokenizer.decode(ids);
			
			cout << "Decoded: " << decoded << endl;
			
			// Compare original and decoded text
			if (decoded == input)
				cout << "PASS: Round-trip successful\n";
			else
				cout << "FAIL: Round-trip mismatch\n";
		}
		
		cout << "\n========== NFC TEST ==========\n";
	
		string composed = "\xC3\xA9";       // é
		string decomposed = "e\xCC\x81";    // e + combining acute
	
		vector<int> ids_composed = tokenizer.encode(composed);
		vector<int> ids_decomposed = tokenizer.encode(decomposed);
	
		cout << "Composed IDs: ";
	
		for (int id : ids_composed)
			cout << id << " ";
	
		cout << "\nDecomposed IDs: ";
	
		for (int id : ids_decomposed)
			cout << id << " ";
	
		cout << "\n";
	
		if (ids_composed == ids_decomposed)
		{
			cout << "PASS: NFC normalization successful\n";
		}
		else
		{
			cout << "FAIL: NFC normalization mismatch\n";
		}
	
		cout << "==============================\n";
		
		cout << "\n====== SPECIAL TOKEN TEST ======\n";

		test_cases = {
			"<|im_start|>",
			"<|im_end|>",
			"<|endoftext|>"
		};
	
		for (const auto& input : test_cases)
		{
			cout << "\nInput: " << input << endl;
	
			vector<int> ids = tokenizer.encode(input);
	
			cout << "Token IDs: ";
	
			for (int id : ids)
				cout << id << " ";
	
			cout << "\nToken count: " << ids.size() << endl;
	
			string decoded = tokenizer.decode(ids);
	
			cout << "Decoded: " << decoded << endl;
	
			if (decoded == input && ids.size() == 1)
				cout << "PASS\n";
			else
				cout << "FAIL\n";
		}
	
		cout << "================================\n";
		
		cout << "\n====== MIXED TOKEN TEST ======\n";

		string input =
			"<|im_start|>user<|im_sep|>Hello world!<|im_end|>";
	
		vector<int> ids = tokenizer.encode(input);
	
		cout << "Input: " << input << endl;
	
		cout << "Token IDs: ";
	
		for (int id : ids)
			cout << id << " ";
	
		cout << "\nToken count: " << ids.size() << endl;
	
		string decoded = tokenizer.decode(ids);
	
		cout << "Decoded: " << decoded << endl;
	
		if (decoded == input)
			cout << "PASS: Mixed special-token round trip\n";
		else
			cout << "FAIL: Mixed special-token round trip\n";
	
		cout << "================================\n";
	
    }
    catch (const exception& e)
    {
        cerr << e.what() << endl;
    }

    return 0;

}
