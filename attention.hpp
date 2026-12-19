#pragma once
#include "tensor.hpp"
#include <random>
#include <cmath>

// each head consists of something that a particular thing focuses on 
// it should consists of Wq, Wk, and Wv which are 2D vectors
struct head {
    public:
    int dimension = 0;
    int maxchunk_size = 0;

    ts::Tensor WeightQ, WeightK, WeightV;
    // Query, K, Values

    ts::Tensor Q, K, V;
    // this is the results after cross product

    head(int Dim, int MaxChunkSize, std::mt19937& rng) : dimension(Dim), maxchunk_size(MaxChunkSize),
    WeightQ({dimension, dimension}), WeightK({dimension, dimension}), WeightV({dimension, dimension}),
    Q({0,0}), K({0,0}), V({0,0}) {
        std::normal_distribution<float> Generator(0.00f, 0.02f);

        for(int i = 0; i < dimension * dimension; i++) {
            WeightK.Data[i] = Generator(rng);
            WeightQ.Data[i] = Generator(rng);
            WeightV.Data[i] = Generator(rng);
        }
    };

    ts::Tensor Forward(const ts::Tensor& t);

    private:
    void Calculate(const ts::Tensor& t);

    
};