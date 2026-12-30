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
    }
    catch (const exception& e)
    {
        cerr << e.what() << endl;
    }

    return 0;

}
