#pragma once
#include "attention.hpp"
#include "embedding.hpp"

struct ModelConfig {
    int vocab_size;
    int dimension;
    int max_chunk_size;
    int head_size;
    int number_blocks;

    ModelConfig(int VocabSize, int Dimension, int MaxChunkSize, int HeadSize, int NumberBlocks) : 
    vocab_size(VocabSize), dimension(Dimension), max_chunk_size(MaxChunkSize), head_size(HeadSize), 
    number_blocks(NumberBlocks) {


        // this is just a fun way to check that the head size is legit:
        if (head_size < 1) head_size = 1;
        if (head_size > dimension) head_size = dimension;

        while(dimension % head_size != 0) head_size++;
    };
};

struct Model {

    ModelConfig Config;

    std::mt19937& rng;

    // tokenizer and embedding:
    Tokenizer tokenizer_model;
    embed embed_model;


    std::vector<block> BlockLists;

    // the final getting tensor --> scores (for the word selection)
    // the size of this should be (dimension by vocab_size):
    ts::Tensor TensorToScore; 

    // keep track of the tensor value before i give it to tensortoscore
    ts::Tensor BeforeTensorToScore;

    AdamW adamTTS{TensorToScore};


    Model(ModelConfig m, std::mt19937& RNG) : Config(m), 
    tokenizer_model({Config.vocab_size}), 
    rng(RNG), 
    embed_model({Config.vocab_size, Config.dimension, Config.max_chunk_size, rng}),
    TensorToScore({Config.dimension, Config.vocab_size}),
    BeforeTensorToScore({0,0}) {

        std::normal_distribution<float> Generator(0.0f, 0.02f);

        // initialise the BlockLists
        for(int i = 0; i < Config.number_blocks; i++) BlockLists.push_back({Config.dimension, 
            Config.max_chunk_size, Config.head_size, rng});

        // intialise the TensorToscore:
        for(float& f : TensorToScore.Data) f = Generator(rng);

    };

    ts::Tensor Forward(const std::vector<int>& Chunk);

    // create a load and save function (eventually)
    int PredictNextToken(const std::vector<int>& Chunk);

    void Train(const std::string& Text, int epochs, int steps, float LR);

    void BackWard(const ts::Tensor& Difference, float LR);

    // saving feature of the model:
    bool SaveConfig(const std::string& path);
    static ModelConfig LoadConfig(const std::string& path);

    bool SaveEmbed(const std::string& path);
    bool LoadEmbed(const std::string& path);

    bool SaveBlock(const std::string& path);
    bool LoadBlock(const std::string& path);

    bool SaveTTS(const std::string& path);
    bool LoadTTS(const std::string& path);

    Model(const std::string& path, std::mt19937& rng) : Model(LoadConfig(path), rng) {
        tokenizer_model.load(path);
        LoadEmbed(path);
        LoadBlock(path);
        LoadTTS(path);
    };

    bool SaveModel(const std::string& path);
    
};

