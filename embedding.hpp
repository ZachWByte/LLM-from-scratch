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
    ts::Tensor EmbedValues;
    ts::Tensor ContextValues;

    embed(int V, int D, std::mt19937& rng) : 
    vocab_size(V), dimension(D), EmbedValues({vocab_size, dimension}), ContextValues({vocab_size, dimension})
    {
        std::uniform_real_distribution<float> dist(-0.5f / dimension, 0.5f / dimension);
        
        // set the Embed Values to random values:
        for(float& ED : EmbedValues.Data) {
            ED = dist(rng); 
        }
        for(float& CD : ContextValues.Data) {
            CD = 0.0f;
        }
    }

    void TrainEmbeddings(const std::vector<int>& text, int epoch, 
    int number_per_epoch, float LC, int max_window, std::mt19937& rng);
    
    void ErrorCorrection(float LC, int word1, int word2, int rndword, 
        float Error_legit, float Error_Fake);

    float WordsSimilarCalculation(Tokenizer& t, const std::string& word1, const std::string& word2);
};

namespace ts {
    float DotProduct(const Tensor& a, const Tensor& b, int pos_a, int pos_b);

    float sigmoid(float val);

    float Length(const Tensor& a, int pos_a);
}