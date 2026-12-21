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

    // this is for backpropagation
    ts::Tensor SavedA, SavedX;

    head(int Dim, int MaxChunkSize, std::mt19937& rng) : dimension(Dim), maxchunk_size(MaxChunkSize),
    WeightQ({dimension, dimension}), WeightK({dimension, dimension}), WeightV({dimension, dimension}),
    Q({0,0}), K({0,0}), V({0,0}), SavedA({0,0}), SavedX({0,0}) {
        std::normal_distribution<float> Generator(0.00f, 0.02f);

        for(int i = 0; i < dimension * dimension; i++) {
            WeightK.Data[i] = Generator(rng);
            WeightQ.Data[i] = Generator(rng);
            WeightV.Data[i] = Generator(rng);
        }
    };

    ts::Tensor Forward(const ts::Tensor& t);

    // for backpropagtion:
    ts::Tensor BackWard(const ts::Tensor& t, float LR);
    void NudgeWeights(const ts::Tensor& dQ, const ts::Tensor& dK, const ts::Tensor& dV, float LR);

    private:
    void Calculate(const ts::Tensor& t);
};

struct feedforward {
    // feedforward help to stretch the thing and 
    // storing most of the information here
    int scale = 4; // default scale
    int dimension;

    ts::Tensor FirstWeight, FirstBias;
    ts::Tensor SecondWeight, SecondBias;

    // this is mainly for backpropagation:
    ts::Tensor BeforeFF, BeforeGeLU, AfterGeLU;

    feedforward(int scaling, int dim, std::mt19937& rng) : scale(scaling), dimension(dim),
    FirstWeight({dimension, dimension * scaling}), FirstBias({1, dimension * scaling}),
    SecondWeight({dimension * scaling, dimension}), SecondBias({1, dimension}),
    BeforeFF({0,0}), BeforeGeLU({0,0}), AfterGeLU({0,0 }) {
        std::normal_distribution<float> Generator(0.00f, 0.02f);

        for(float& f : FirstWeight.Data) f = Generator(rng);
        for(float& f : SecondWeight.Data) f = Generator(rng);
        for(float& f : FirstBias.Data) f = Generator(rng);
        for(float& f : SecondBias.Data) f = Generator(rng);
    }

    ts::Tensor Forward(const ts::Tensor& t);

    ts::Tensor BackWard(const ts::Tensor& t, float LR);
    void NudgeWeights(const ts::Tensor& dFW, const ts::Tensor& dFB, 
        const ts::Tensor& dSW, const ts::Tensor& dSB, float LR);

};

// this is a block that will contain a head and a feedforward
struct block {
    int dimension;
    int max_chunksize;
    head h;
    feedforward ff;
    
    block(int dim, int maxchunksize, std::mt19937& rng) : dimension(dim), max_chunksize(maxchunksize),
    h({dimension, max_chunksize, rng}), 
    ff({5, dimension, rng}) {

    };

    ts::Tensor Forward(const ts::Tensor& t);

    ts::Tensor Backward(const ts::Tensor& t, float LR);

    
};