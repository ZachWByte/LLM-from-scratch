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
    int head_size = 0;

    ts::Tensor WeightQ, WeightK, WeightV;
    // Query, K, Values

    ts::Tensor Q, K, V;
    // this is the results after cross product

    // this is for the adam optimiser:
    AdamW adamQ{WeightQ}, adamK{WeightK}, adamV{WeightV};

    // this is for backpropagation
    ts::Tensor SavedA, SavedX;

    head(int Dim, int MaxChunkSize, int headsize, std::mt19937& rng) : dimension(Dim), 
    maxchunk_size(MaxChunkSize), head_size(headsize),
    WeightQ({dimension, head_size}), WeightK({dimension, head_size}), WeightV({dimension, head_size}),
    Q({0,0}), K({0,0}), V({0,0}), SavedA({0,0}), SavedX({0,0}) {
        std::normal_distribution<float> Generator(0.00f, 0.02f);

        for (float& f : WeightQ.Data) f = Generator(rng);
        for (float& f : WeightK.Data) f = Generator(rng);
        for (float& f : WeightV.Data) f = Generator(rng);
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

    AdamW adamFW{FirstWeight}, adamFB{FirstBias, 0.0f}; AdamW adamSW{SecondWeight}, adamSB{SecondBias, 0.0f};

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
    int head_size;

    std::vector<head> HeadsStorage;
    feedforward ff;

    ts::Tensor SavedJoined; // this is for backpropagation
    ts::Tensor HeadCombiner; // this [dimension, dimension]

    AdamW adamHC{HeadCombiner};
    
    block(int dim, int maxchunksize, int headsize, std::mt19937& rng) : 
    dimension(dim), max_chunksize(maxchunksize), head_size(headsize), SavedJoined({0,0}),
    ff({5, dimension, rng}), HeadCombiner({dimension, dimension}) {

        // there should be some check before this to ensure u can divide (or multiply it before)
        int numberOfheads = static_cast<int>(dimension / headsize);

        // head(int Dim, int MaxChunkSize, int headsize, std::mt19937& rng)
        for(int i = 0; i < numberOfheads; i++)
            HeadsStorage.push_back({dimension, max_chunksize, head_size, rng});

        std::normal_distribution<float> Generator(0.0f, 0.02f);
        for(float& f : HeadCombiner.Data) {
            f = Generator(rng);
        }
    };

    ts::Tensor Forward(const ts::Tensor& t);



    ts::Tensor Backward(const ts::Tensor& t, float LR);

private:
// this gives the results by looping through the entire heads vector
    ts::Tensor ForwardHeads(const ts::Tensor& t);

    // this is for the backpropagation
    ts::Tensor BackwardHeads(const ts::Tensor& t, float LR);
};