#include "tokenizer.hpp"



// opens the file and reads it (takes in file path location)
std::string OpenReadFile(const std::string& file_path) {
    std::ifstream OpenFile(file_path, std::ios::binary);
    // if unable to open the file
    if(!OpenFile) {
        std::cerr << "Unable to Open File :" << file_path << std::endl;
        return "";
    }
    return std::string(std::istreambuf_iterator<char>(OpenFile), {});
}

// this basically converts every letter into their int
// eg. ["apple"] -> [ASCII("a"), ASCII("p"), ...]
std::vector<int> Tokenizer::TextToIds(const std::string& text_passage) {
    std::vector<int> List;
    for(char c: text_passage) {
        List.push_back(static_cast<unsigned char>(c));
    }
    return List;
}

std::pair<std::pair<int, int>, int> Tokenizer::GetMostCommonPair(const std::vector<int>& text_passage) {

    // this keep track of what is the most count
    std::unordered_map<std::pair<int, int>, int, PairHash> counts;

    // loops through the entire passage
    int prev = -1;
    for(int c : text_passage) {
        if(prev == -1) { prev = c; continue; }
        
        counts[{prev, c}]++;
        prev = c;
    }

    // now i need to get the largest
    std::pair<int, int> Best{-1, -1};
    int BestCount = 1;

    for(const auto& [p, count] : counts) {
        if(!std::isalpha(static_cast<unsigned char>(Vocab[p.second][0]))) continue;
        if(count > BestCount) {
            Best = p;
            BestCount = count;
        }
    }
    return {Best, BestCount};
}
    
std::vector<int> Tokenizer::MergeMostCommonPair(const std::vector<int>& old_text_passage,
    std::pair<int, int> MostCommon, int newId) {
        std::vector<int> new_text_passage;

        for(int c : old_text_passage) {
            // check if its empty first, if it matches the MostCommon:
            if(!new_text_passage.empty() && new_text_passage.back() == MostCommon.first
            && c == MostCommon.second) {
                new_text_passage.back() = newId; 
            }
                else {
                 new_text_passage.push_back(c);
            }
        }
    return new_text_passage;
    }

void Tokenizer::Train(const std::string& original_text, int VocabSize) {
    /*Vocab.clear(); // can remove this in the case where i am training a new set of text.
    Merges.clear(); // this is a safety feature
    Rules.clear();*/

    // create the first few ASCII for the vocab (init for the vocab)
    // this will eventually be removed i guess
    for (int i = 0; i < 256; i++) {
        Vocab.push_back(std::string(1, static_cast<unsigned char>(i)));
    }

    std::vector<int> ids = TextToIds(original_text);

    while(Vocab.size() < VocabSize) {
        // Find the pair that is the most common
        std::pair<std::pair<int, int>, int> MostCommon = GetMostCommonPair(ids);

        // basically everything has the same occurence level (then break)
        if (MostCommon.first.first == -1 || MostCommon.second == 1) break;

        // 
        int newID = static_cast<int>(Vocab.size());
        Merges[MostCommon.first] = newID;
        Vocab.push_back(Vocab[MostCommon.first.first] + Vocab[MostCommon.first.second]);

        Rules.push_back(MostCommon.first);

        // then ensure that it merges
        ids = MergeMostCommonPair(ids, MostCommon.first, newID);
    }
}

std::vector<int> Tokenizer::EncodeText(const std::string& text) {
    std::vector<int> new_ids = TextToIds(text);

    for(const auto& p : Rules) {
        int newID = Merges[p];
        new_ids = MergeMostCommonPair(new_ids, p, newID);
    }

    return new_ids;
}

void Tokenizer::PrintVocabList() {
    std::cout << "--- Words (Vocab ID) ---" << "\n";
    for(int i = 0; i < Vocab.size(); i++) {
        std::cout << "ID: " << i << " " << Vocab[i] << "\n";
    }
}

std::string Tokenizer::DecodeText(const std::vector<int>& ids) {
    std::string DecodedText = "";

    for(int id : ids) DecodedText += Vocab[id];
    return DecodedText;
}

bool Tokenizer::save(const std::string& file_location) {
    std::string actual_location = file_location +  "/vocab.csv";
    std::ofstream file(actual_location);

    if(!file) {
        std::cerr << "File location not found!" << "\n";
        return false;
    }

    for(const auto& x : Rules) {
        file << x.first << "," << x.second << "\n";
    }

    std::cout << "File successful saved at: " << actual_location << "\n";

    return true;
}

bool Tokenizer::load(const std::string& file_location) {
    // i will clear everything before first.
    Vocab.clear(); Merges.clear(); Rules.clear();

    // there are 3 i need to load Merges, Vocab and Rules
    std::string actual_location = file_location +  "/vocab.csv";
    std::ifstream file(actual_location);

    if(!file) {
        std::cerr << "File location not found!" << "\n";
        return false;
    }

    // loading up the rules:
    int first_rule, second_rule;
    char comma;

    while(file >> first_rule >> comma >> second_rule) {
        // rmb to delete
        std::cout << "First: " << first_rule << comma << second_rule << std::endl;

        Rules.push_back({first_rule, second_rule});
    }

    // create the first few ASCII for the vocab (init for the vocab)
    for (int i = 0; i < 256; i++) {
        Vocab.push_back(std::string(1, static_cast<unsigned char>(i)));
    }

    for(int i = 0; i < Rules.size(); i++) {
        const std::pair<int, int>& x = Rules[i];
        Merges[x] = Vocab.size();
        Vocab.push_back(Vocab[x.first] + Vocab[x.second]);
        
    }

    return true;
}

/*
int main() {
    std::string textmsg = OpenReadFile("text.txt");

    Tokenizer t;

    t.Train(textmsg, 300);

    std::vector<int> a = t.EncodeText(textmsg);

    for(int c : a) {
        std::cout << c << " ";
    }

}
*/