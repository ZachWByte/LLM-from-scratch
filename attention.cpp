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
    SavedX = t;
    ts::Tensor ScoreTensor = ts::TensorMatrixMult(Q, ts::TensorTranspose(K, 0, 1));

    // this part is to mkae it smaller so its 
    ScoreTensor = ts::TensorScale(ScoreTensor, 1.0f / std::sqrt(static_cast<float>(dimension)));

    // ensure that the parts are masked eg. the parts where Q[m]K[n] where n > m
    for (int i = 0; i < chunk_size; i++) {
        for(int j = i + 1; j < chunk_size; j++) {
            ScoreTensor.Data[i * chunk_size + j] = -INFINITY;
        }
    }

    ScoreTensor = ts::TensorSoftMax(ScoreTensor);
    SavedA = ScoreTensor;
    return ts::TensorMatrixMult(ScoreTensor, V);
}

ts::Tensor head::BackWard(const ts::Tensor& t, float LR) {
    int chunk_size = t.Shape[0];
    
    // to undo the first line: TensorMatrixMult:
    ts::Tensor gradV = ts::TensorMatrixMult(ts::TensorTranspose(SavedA, 0, 1), t);
    ts::Tensor gradA = ts::TensorMatrixMult(t, ts::TensorTranspose(V, 0, 1));

    // to undo the softmax and the squareroot:
    ts::Tensor gradScores = ts::TensorScale(ts::ReverseSoftMax(SavedA, gradA), 1.f/std::sqrt(static_cast<float>(dimension)));

    // undo the Q x trnapose(K):
    ts::Tensor gradQ = ts::TensorMatrixMult(gradScores, K);
    ts::Tensor gradK = ts::TensorMatrixMult(ts::TensorTranspose(gradScores, 0, 1), Q);

    // edit the weight:
    ts::Tensor TransposedX = ts::TensorTranspose(SavedX, 0, 1);
    ts::Tensor gradWeightQ = ts::TensorMatrixMult(TransposedX, gradQ);
    ts::Tensor gradWeightK = ts::TensorMatrixMult(TransposedX, gradK);
    ts::Tensor gradWeightV = ts::TensorMatrixMult(TransposedX, gradV);

    // the pass for the next value
    
    ts::Tensor NextGrad = ts::TensorAddThree(ts::TensorMatrixMult(gradQ, ts::TensorTranspose(WeightQ,0,1)),
    ts::TensorMatrixMult(gradK, ts::TensorTranspose(WeightK,0,1)),
    ts::TensorMatrixMult(gradV, ts::TensorTranspose(WeightV,0,1)));
    
    NudgeWeights(gradWeightQ, gradWeightK, gradWeightV, LR);
    return NextGrad;

}

void head::NudgeWeights(const ts::Tensor& dQ, const ts::Tensor& dK, const ts::Tensor& dV, float LR) {
    WeightQ = ts::TensorSubtract(WeightQ, ts::TensorScale(dQ, LR));
    WeightK = ts::TensorSubtract(WeightK, ts::TensorScale(dK, LR));
    WeightV = ts::TensorSubtract(WeightV, ts::TensorScale(dV, LR));
}

ts::Tensor feedforward::Forward(const ts::Tensor& t) {
    BeforeFF = t;

    BeforeGeLU = ts::TensorAdd(ts::TensorMatrixMult(t, FirstWeight), FirstBias);

    AfterGeLU = ts::TensorGeLU(BeforeGeLU);

    return ts::TensorAdd(ts::TensorMatrixMult(AfterGeLU, SecondWeight), SecondBias);
}

ts::Tensor feedforward::BackWard(const ts::Tensor& t, float LR) {
    // first step unod the SecondBias
    ts::Tensor gradSecBias = ts::TensorSumRows(t);

    // undo the AfterGeLU and SecondWeight:
    ts::Tensor gradSecWeight = ts::TensorMatrixMult(ts::TensorTranspose(AfterGeLU, 1, 0), t);
    ts::Tensor gradAfterGeLU = ts::TensorMatrixMult(t, ts::TensorTranspose(SecondWeight, 1, 0));

    // undo the GeLU
    ts::Tensor gradBeforeGeLU = ts::ReverseGeLU(BeforeGeLU, gradAfterGeLU);

    // undo the first bias:
    ts::Tensor gradFirstBias = ts::TensorSumRows(gradBeforeGeLU);

    // undo the first weight:
    ts::Tensor gradFirstWeight = ts::TensorMatrixMult(ts::TensorTranspose(BeforeFF, 1, 0), gradBeforeGeLU);

    // hte back
    ts::Tensor NextGrad = ts::TensorMatrixMult(gradBeforeGeLU, ts::TensorTranspose(FirstWeight, 1, 0));

    // edit the weigths
    NudgeWeights(gradFirstWeight, gradFirstBias, gradSecWeight, gradSecBias, LR);

    return NextGrad;
}

void feedforward::NudgeWeights(const ts::Tensor& dFW, const ts::Tensor& dFB, 
        const ts::Tensor& dSW, const ts::Tensor& dSB, float LR) {

    FirstBias = ts::TensorSubtract(FirstBias, ts::TensorScale(dFB, LR));
    FirstWeight = ts::TensorSubtract(FirstWeight, ts::TensorScale(dFW, LR));
    SecondBias = ts::TensorSubtract(SecondBias, ts::TensorScale(dSB, LR));
    SecondWeight = ts::TensorSubtract(SecondWeight, ts::TensorScale(dSW, LR));
}

// this is to add the residual obtains from both the head and feedforward networks
ts::Tensor block::Forward(const ts::Tensor& t) {
    ts::Tensor NewTensor = t;
    ts::Tensor resultH = ForwardHeads(t);
    NewTensor = ts::TensorAdd(NewTensor, resultH);
    ts::Tensor resultFF = ff.Forward(NewTensor);
    return ts::TensorAdd(NewTensor, resultFF);
    
}

ts::Tensor block::ForwardHeads(const ts::Tensor& t) {
    SavedJoined = ts::Tensor({t.Shape[0], dimension});

    // loop through all the heads and call its forward
    // before conceniatiing them together 
    for(int i = 0; i < HeadsStorage.size(); i++) {
        // this size should be [token_size, head_size]
        ts::Tensor EachHeadResult = HeadsStorage[i].Forward(t); 

        for(int ii = 0; ii < t.Shape[0]; ii++) {
            for(int jj = 0; jj < head_size; jj++){
                SavedJoined.Data[ii * dimension + i * head_size + jj] = EachHeadResult.Data[ii * head_size + jj];
            }
        }
    }

    return ts::TensorMatrixMult(SavedJoined, HeadCombiner);
}

// finalise backpropgation for block for both the FF and the head
ts::Tensor block::Backward(const ts::Tensor& t, float LR) {
    // undo the output for the ff first
    ts::Tensor gradFF = ff.BackWard(t, LR);
    ts::Tensor gradMiddle = ts::TensorAdd(t, gradFF);

    ts::Tensor gradH = BackwardHeads(gradMiddle, LR);
    return ts::TensorAdd(gradMiddle, gradH);
}

ts::Tensor block::BackwardHeads(const ts::Tensor& t, float LR) {
    int T = t.Shape[0];

    ts::Tensor gradCombiner = ts::TensorMatrixMult(ts::TensorTranspose(SavedJoined, 0, 1), t);
    ts::Tensor gradJoined = ts::TensorMatrixMult(t, ts::TensorTranspose(HeadCombiner, 0, 1));

    ts::Tensor gradIn({T, dimension});
    for (int i = 0; i < (int)HeadsStorage.size(); i++) {
        ts::Tensor piece({T, head_size});
        for (int ii = 0; ii < T; ii++)
            for (int jj = 0; jj < head_size; jj++)
                piece.Data[ii * head_size + jj] = gradJoined.Data[ii * dimension + i * head_size + jj];

        gradIn = ts::TensorAdd(gradIn, HeadsStorage[i].BackWard(piece, LR));
    }

    HeadCombiner = ts::TensorSubtract(HeadCombiner, ts::TensorScale(gradCombiner, LR));
    return gradIn;
}


