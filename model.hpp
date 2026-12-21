#pragma once
#include "attention.hpp"
#include "embedding.hpp"

struct Model {
    int vocab_size, dimension, max_chunk_size, head_size;

    std::mt19937& rng;

    // tokenizer and embedding:
    Tokenizer tokenizer_model;
    embed embed_model;

    // for training purposes
    int number_blocks;  // this is the size of BlockLists
    std::vector<block> BlockLists;

    // the final getting tensor --> scores (for the word selection)
    // the size of this should be (dimension by vocab_size):
    ts::Tensor TensorToScore; 

    // keep track of the tensor value before i give it to tensortoscore
    ts::Tensor BeforeTensorToScore;


    Model(int VOCAB_SIZE, int DIMENSION, int MAXCHUNKSIZE, int NUMBEROFBLOCKS, 
    int HEADSIZE, std::mt19937& RNG) : vocab_size(VOCAB_SIZE), dimension(DIMENSION),
    tokenizer_model({vocab_size}), 
    rng(RNG), max_chunk_size(MAXCHUNKSIZE), number_blocks(NUMBEROFBLOCKS), head_size(HEADSIZE),
    embed_model({vocab_size, dimension, max_chunk_size, rng}),
    TensorToScore({dimension, vocab_size}),
    BeforeTensorToScore({0,0}) {

        std::normal_distribution<float> Generator(0.0f, 0.02f);

        // initialise the BlockLists
        for(int i = 0; i < number_blocks; i++) BlockLists.push_back({dimension, max_chunk_size, head_size, rng});

        // intialise the TensorToscore:
        for(float& f : TensorToScore.Data) f = Generator(rng);

    };

    ts::Tensor Forward(const std::vector<int>& Chunk);

    // create a load and save function (eventually)
    int PredictNextToken(const std::vector<int>& Chunk);

    void Train(const std::string& Text, int epochs, int steps, float LR);

    void BackWard(const ts::Tensor& Difference, float LR);
};

