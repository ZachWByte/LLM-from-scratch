#pragma once
#include "tensor.hpp"
#include <random>
#include <vector>
#include <utility>
#include <cmath>
#include <iostream>
#include "tokenizer.hpp"


struct embed {
    int dimension = 0;
    int vocab_size = 0;
    int maxchunk_size = 0; // how long is one phrase in particular (to analyse the position emb)
    ts::Tensor EmbedValues;
    ts::Tensor ContextValues;
    ts::Tensor PosEmbedValues;

    AdamW adamE{EmbedValues, 0.0f}; 
    AdamW adamP{PosEmbedValues, 0.0f};

    // P is the chunk position size (ie. how large can a chunk be.)
    embed(int V, int D, int P, std::mt19937& rng) : 
    vocab_size(V), dimension(D), maxchunk_size(P), EmbedValues({vocab_size, dimension}), 
    ContextValues({vocab_size, dimension}), PosEmbedValues({maxchunk_size, dimension})
    {
        std::uniform_real_distribution<float> dist(-0.5f / dimension, 0.5f / dimension);
        std::uniform_real_distribution<float> dist2(0.0f, 0.015f);
        
        // set the Embed Values to random values:
        for(float& ED : EmbedValues.Data) {
            ED = dist(rng); 
        }
        for(float& CD : ContextValues.Data) {
            CD = 0.0f;
        }

        // this has an average of 0.0f and a very small spread as it is added on (if that makes sense)
        for(float& PD : PosEmbedValues.Data) {
            PD = dist2(rng);
        }
    };

    void TrainEmbeddings(const std::vector<int>& text, int epoch, 
    int number_per_epoch, float LC, int max_window, std::mt19937& rng);
    
    void ErrorCorrection(float LC, int word1, int word2, int rndword, 
        float Error_legit, float Error_Fake);

    float WordsSimilarCalculation(Tokenizer& t, const std::string& word1, const std::string& word2);

    void TrainPosEmbeddings(const std::vector<int>& text, int epoch, int number_per_epoch,
    float LC, std::mt19937& rng);

    std::vector<int> SavedText;

    // this looks at the position of the text relative to its chunk
    // then adds the positioner embeder (if that makes sense)
    // returning a tensor we call x

    ts::Tensor ChunkEmbedder(const std::vector<int>& text);

    void Backward(const ts::Tensor& dE, float LR);
    
};

namespace ts {
    float DotProduct(const Tensor& a, const Tensor& b, int pos_a, int pos_b);

    float sigmoid(float val);

    float Length(const Tensor& a, int pos_a);
}