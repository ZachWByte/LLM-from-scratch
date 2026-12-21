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
}
