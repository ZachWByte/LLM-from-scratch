#pragma once
#include <iostream>
#include <vector>
#include <utility>
#include <cmath>
#include <fstream>
#include <iomanip>

// this is going to be a float tensor
namespace ts {
    class Tensor {
    public:
        std::vector<int> Shape;
        std::vector<float> Data; // compressed into a 1D vector
        

        // the __init__ is the shape 
        Tensor(const std::vector<int>& s) : Shape(s) {
            int total = 1;
            for(int i : Shape) {
                total *= i;
            }
            Data.resize(total, 0.0f);
        }

        // get the value of a certain position of the vector:
        float GetValue(const std::vector<int>& position);

        void SetValue(const std::vector<int>& position, float value);

        std::vector<int> ReverseIndex(int Index) const;
        
    private:
        // call it by calling {3,5,6}, get the index ("flattened")
        int GetIndex(const std::vector<int>& position);

        
    };

    // here are some functions to help
    Tensor TensorAdd(const Tensor& a, const Tensor& b);
    Tensor TensorAddThree(const Tensor& a, const Tensor& b, const Tensor& c); // this is jsut optimisation LOOl

    Tensor TensorSubtract(const Tensor& a, const Tensor& b);

    Tensor TensorMultiply(const Tensor& a, const Tensor& b);

    Tensor TensorTranspose(const Tensor& t, int d1, int d2);

    // matrix mutliplication for the last 2 layers of the tensor 
    Tensor TensorMatrixMult(const Tensor& a, const Tensor& b);

    // go through all the rows and normalise it (using softmax)
    Tensor TensorSoftMax(const Tensor& t);


    Tensor TensorScale(const Tensor& t, float scale);

    Tensor TensorGeLU(const Tensor& t);
    Tensor ReverseGeLU(const Tensor& t, const Tensor& gradT);

    Tensor ReverseSoftMax(const Tensor& t, const Tensor& gradT);


    // this collapses the rows (the first 0th pos shape in the vector) - for the bias function
    Tensor TensorSumRows(const Tensor& t);


    // this is for saving / loading
    bool SaveTensor(std::ofstream& f, const Tensor& t);

    bool LoadTensor(std::ifstream& f, Tensor& t);
};

struct AdamW {
    ts::Tensor m, v;    
    int step = 0;
    float decay;

    AdamW(const ts::Tensor& weight, float Decay = 0.01f)
        : m(weight.Shape), v(weight.Shape), decay(Decay) {}

    void Update(ts::Tensor& w, const ts::Tensor& grad, float LR) {
        step++;
        float fixM = 1.0f - std::pow(0.9f, (float)step);
        float fixV = 1.0f - std::pow(0.999f, (float)step);

        for (size_t i = 0; i < w.Data.size(); i++) {
            float g = grad.Data[i];
            m.Data[i] = 0.9f   * m.Data[i] + 0.1f   * g;        
            v.Data[i] = 0.999f * v.Data[i] + 0.001f * g * g;     
            float change = (m.Data[i] / fixM) / (std::sqrt(v.Data[i] / fixV) + 1e-8f);
            w.Data[i] -= LR * (change + decay * w.Data[i]);
        }
    }
};
