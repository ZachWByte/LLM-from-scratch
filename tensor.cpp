#include "tensor.hpp"


namespace ts {
    int Tensor::GetIndex(const std::vector<int>& position) {
        int i = 0;
        for(int j = 0; j < position.size(); j++) {
            i = i * Shape[j] + position[j];
        }
            return i;
    }

    std::vector<int> Tensor::ReverseIndex(int Index) const {
        std::vector<int> pos(Shape.size());
        for (int d = static_cast<int>(Shape.size() - 1); d >= 0; d--) {
            pos[d] = Index % Shape[d];
            Index /= Shape[d];
        }
        return pos;
    }

    float Tensor::GetValue(const std::vector<int>& position) {
        return Data[GetIndex(position)];
    }

    void Tensor::SetValue(const std::vector<int>& position, float value) {
        Data[GetIndex(position)] = value;
    }

    Tensor TensorAdd(const Tensor& a, const Tensor& b) {
        // check that its the same shape
        if(a.Shape != b.Shape && b.Data.size() != a.Shape.back()) 
            std::cerr << "Shape does not match (Addition)" << std::endl;

        // create a new tensor
        Tensor NewTensor = a;
        int size_b = b.Data.size();
        for(int i = 0; i < a.Data.size(); i++) {
            NewTensor.Data[i] += b.Data[i % size_b];
        }
        return NewTensor;
    }

    Tensor TensorAddThree(const Tensor& a, const Tensor& b, const Tensor& c) {
        if (a.Shape != b.Shape || a.Shape != c.Shape) {
            std::cerr << "Shape does not match (Addition of Three Tensors!)" << std::endl;
        }

        Tensor NewTensor(a.Shape);
        for(int i = 0; i < a.Data.size(); i++) {
            NewTensor.Data[i] = a.Data[i] + b.Data[i] + c.Data[i];
        }
        return NewTensor;
    }

    Tensor TensorSubtract(const Tensor& a, const Tensor& b) {
        // check that its the same shape
        if(a.Shape != b.Shape && b.Data.size() != a.Shape.back()) 
            std::cerr << "Shape does not match (Subtract)" << std::endl;

        // create a new tensor
        Tensor NewTensor = a;
        int size_b = b.Data.size();
        for(int i = 0; i < a.Data.size(); i++) {
            NewTensor.Data[i] -= b.Data[i % size_b];
        }
        return NewTensor;
    }

    

    Tensor TensorMultiply(const Tensor& a, const Tensor& b) {
        if(a.Shape != b.Shape) std::cerr << "Shape does not match (Multiplication)" << std::endl;

        Tensor NewTensor(a.Shape);
        for(int i = 0; i < a.Data.size(); i++) {
            NewTensor.Data[i] = a.Data[i] * b.Data[i];
        }
        return NewTensor;
    }

    

    // this transpose 2 layers (any two dimension that you choose from)
    Tensor TensorTranspose(const Tensor& t, int d1, int d2) {
        int dims = t.Shape.size();

        // the new have the same shape, except the 2-axis that are swapped:
        std::vector<int> NewTensorShape = t.Shape;
        std::swap(NewTensorShape[d1], NewTensorShape[d2]);

        // create a new tensor
        Tensor NewTensor(NewTensorShape);

        for(int i = 0; i < t.Data.size(); i++) {
            int temp = i;
            std::vector<int> pos = t.ReverseIndex(i);
            std::swap(pos[d1], pos[d2]);
            NewTensor.SetValue(pos, t.Data[i]);
        }

        return NewTensor;
    }

    Tensor TensorMatrixMult(const Tensor& a, const Tensor& b) {
        // Check the shapes of both tensor:
        int d = a.Shape.size();

        // if its smalelr than 2-D
        if (d < 2) std::cerr << "Tensor too small for matrix multiplication!" << std::endl;

        // if the columns don't match with the row
        if (a.Shape.size() != b.Shape.size() || a.Shape[d-1] != b.Shape[d-2]) {
            std::cerr << "Shape Mismatch:";
            std::cerr << "First Shape" << std::endl;
            for (int s : a.Shape) std::cerr << s << " ";

            std::cerr << "Second Shape" << std::endl;
            for (int s : b.Shape) std::cerr << s << " ";
            
            std::cerr << "\n";
        }

        int B = 1; // this is the batch number
        for (int i = 0; i < d - 2; i++) {
            if(a.Shape[i] != b.Shape[i]) {
                std::cerr << "Batch Size does not match" << std::endl;
            }
            B *= a.Shape[i];
        }

        // gather the output shape of it
        int lasttwo = a.Shape[d-2];
        int lastone = a.Shape[d-1];
        std::vector<int> NewShape = a.Shape;
        NewShape[d-1] = b.Shape[d-1];
        Tensor NewTensor(NewShape);

        int bcols = b.Shape[d-1];
        for (int x = 0; x < B; x++) {
            const float* A = a.Data.data() + x * lasttwo * lastone;
            const float* B = b.Data.data() + x * lastone * bcols;
            float* O = NewTensor.Data.data() + x * lasttwo * bcols;

            // 2 D matrix multplication here:
            for (int i = 0; i < lasttwo; i++) {
                for(int k = 0; k < lastone; k++) {
                    for(int j = 0; j < bcols; j++) {
                        O[i * bcols + j] += A[i * lastone + k] * B[k * bcols + j];
                    }
                }
            }
        }

        return NewTensor;
    }

    Tensor TensorSoftMax(const Tensor& t) {
        int d = t.Shape.size();

        // how it works is that i have a pointer + (Multiplied by the rest except for the row):
        int cols = t.Shape[d-1];
        int rows = 1;

        // (Multiply by everything except for the last row) -- the last row is getting "softmaxed"
        for (int i = 0; i < d - 1; i++) {
            rows *= t.Shape[i];
        }

        Tensor NewTensor(t.Shape);

        int ptr = 0;
        // this loop through the entire rows
        for(int i = 0; i < rows; i++) {
            
            // find the biggest number to avoid integer overflow
            float largest_number = *std::max_element(t.Data.begin() + ptr, t.Data.begin() + ptr + cols);

            float total_sum = 0.0f;
            // loop through get the total sum
            for(int i = 0; i < cols; i++) {
                NewTensor.Data[ptr + i] = std::exp(t.Data[ptr + i] - largest_number);
                total_sum += NewTensor.Data[ptr + i];
            }

            // divide each by the total:
            for (int i = 0; i < cols; i++) {
                NewTensor.Data[ptr + i] /= total_sum;
            }

            ptr += cols;
        }
        return NewTensor;
    }

    Tensor TensorScale(const Tensor& t, float scale) {
        Tensor NewTensor(t.Shape);
        for(int i = 0; i < t.Data.size(); i++) {
            NewTensor.Data[i] = t.Data[i] * scale;
        }
        return NewTensor;
    }

    Tensor TensorGeLU(const ts::Tensor& t) {
        Tensor NewTensor = t;
        for(float& v : NewTensor.Data) {
            v = 0.5f * v * (1.0f + std::erf(v / std::sqrt(2.0f)));
        }
        return NewTensor;
    }

    Tensor ReverseGeLU(const Tensor& t, const Tensor& gradT) {
        Tensor Newtensor(t.Shape);

        for(int i = 0; i < t.Data.size(); i++) {
            float val = t.Data[i];
            float cdf = 0.5f * (1.0f + std::erf(val / std::sqrt(2.0f)));
            float pdf = std::exp(-0.5f * val * val) / std::sqrt(2.0f * 3.141592f);
            Newtensor.Data[i] = gradT.Data[i] * (cdf + val * pdf);
        }
        return Newtensor;
    }

    Tensor ReverseSoftMax(const Tensor& t, const Tensor& gradT) {
        // ensure that the shpae matches
        if(t.Shape != gradT.Shape) {
            std::cerr << "ReverseSoftMax: The shape does not match!" << std::endl;
        }

        Tensor gradS(t.Shape);
        
        int columns = t.Shape.back();
        int rows = t.Shape.size() / columns;

        for(int i = 0; i < rows; i++) {
            int start = i * columns;

            float average = 0.0f;

            for(int j = 0; j < columns; j++) {
                average += t.Data[start + j] * gradT.Data[start + j];
            }

            for (int j = 0; j < columns; j++) {
                gradS.Data[start+j] = t.Data[start + j] * (gradT.Data[start+j] - average);
            }
        }

        return gradS;
    }

    Tensor TensorSumRows(const Tensor& t) {
        std::vector<int> NewShape = t.Shape;
        NewShape[0] = 1;
        Tensor NewTensor(NewShape);

        int columns = NewTensor.Data.size();

        for(int i =0; i < t.Data.size(); i++) {
            NewTensor.Data[i % columns] += t.Data[i];
        }

        return NewTensor;
    }

    // saving and loading tensor:
    bool SaveTensor(std::ofstream& f, const Tensor& t) {
        int dimensions = t.Shape.size();
        
        f << std::setprecision(9); // the precision for floating point
        f << dimensions << "\n";

        for (int layer : t.Shape) {
            f << layer << ",";
        }
        f << "\n";

        // check that the data represents the shape
        for (float value : t.Data) f << value << ",";
        f << "\n";

        return f.good();
    }

    bool LoadTensor(std::ifstream& f, Tensor& t) {
        char comma;

        // create the tensor
        int dimensions;
        f >> dimensions;

        std::vector<int> Shape;
        int times = 1;
        for(int i = 0; i < dimensions; i++) {
            int x;
            f >> x >> comma;
            times *= x;
            Shape.push_back(x);
        }

        Tensor NewTensor(Shape);

        for(int j = 0; j < times; j++) {
            float x;
            f >> x >> comma;
            NewTensor.Data[j] = x;
        }

        t = NewTensor;

        return true;

        

    }
}
