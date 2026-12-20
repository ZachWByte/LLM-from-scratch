#pragma once
#include <string>
#include <iostream>
#include <fstream>
#include <iterator>
#include <vector>
#include <utility>
#include <cctype>
#include "hash.hpp"

struct Tokenizer {
private:
    int vocab_size;
    // position: ID, letter / chars : string
    std::vector<std::string> Vocab; // vocab is like a dictionary

    // // this stores the rule fo the merge
    // basically [(131, 120)] -> is a rule for the merge to store with the vocab, with the new ID (within VOCAB)
    std::unordered_map<std::pair<int, int>, int, PairHash> Merges;

    // the rules store the merges in a fixed order:
    std::vector<std::pair<int, int>> Rules;

    // the initialister to convert the texts to ids (basically every character:)
    std::vector<int> TextToIds(const std::string& text_passage);


    // obtain the most common pair eg <"a", "c"> in integers, 
    std::pair<std::pair<int, int>, int> GetMostCommonPair(const std::vector<int>& text_passage);

    // this function merges the "new" most common pair, returning a new Text
    std::vector<int> MergeMostCommonPair(const std::vector<int>& old_text_passage,
        std::pair<int, int> MostCommon, int newId);



public:
    // now i can tokenize it fully
    void Train(const std::string& original_text);

    // encoder (pass it a text and it encodes it into std::vector using the vocab that it learnt)
    std::vector<int> EncodeText(const std::string& text);

    // decoder (convert the std::vector<int> back into text):
    std::string DecodeText(const std::vector<int>& ids);

    // this is jsut print the ID with the vocab of the word:
    void PrintVocabList();

    // keep in mind i only need to save  rules because 
    bool save(const std::string& file_location);
    bool load(const std::string& file_location);

    Tokenizer(int vocabSize) : vocab_size(vocabSize) {};
};

std::string OpenReadFile(const std::string& file_path);