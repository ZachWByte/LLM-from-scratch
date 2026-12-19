#include "attention.hpp"

void head::Calculate(const ts::Tensor& t) {
    Q = TensorMatrixMult(t, WeightQ);
    K = TensorMatrixMult(t, WeightK);
    V = TensorMatrixMult(t, WeightV);
}

ts::Tensor head::Forward(const ts::Tensor& t) {

    Calculate(t); // obtain the values for Q, K and V

    int chunk_size = t.Shape[0];

    // multiply the entire score tensor by each of the 
    /*
    word 0:   Q[0]·K[0]
    word 1:   Q[1]·K[0]   Q[1]·K[1]
    word 2:   Q[2]·K[0]   Q[2]·K[1]   Q[2]·K[2]
    (chunk_attention)
    */
    ts::Tensor ScoreTensor = ts::TensorMatrixMult(Q, ts::TensorTranspose(K, 0, 1));

    // this part is to mkae it smaller so its 
    ScoreTensor = ts::TensorScale(ScoreTensor, 1.0f / std::sqrt(static_cast<float>(dimension)));

    // ensure that the parts are masked eg. the parts where Q[m]K[n] where n > m
    for (int i = 0; i < maxchunk_size; i++) {
        for(int j = i + 1; j < maxchunk_size; j++) {
            ScoreTensor.Data[i * maxchunk_size + j] = -INFINITY;
        }
    }

    ScoreTensor = ts::TensorSoftMax(ScoreTensor);
    return ts::TensorMatrixMult(ScoreTensor, V);
}