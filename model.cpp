#include "model.hpp"

ts::Tensor Model::Forward(const std::vector<int>& Chunk) {
    ts::Tensor NewTensor = embed_model.ChunkEmbedder(Chunk);

    for(block& b : BlockLists) {
        NewTensor = b.Forward(NewTensor);
    }

    BeforeTensorToScore = NewTensor;

    return ts::TensorMatrixMult(BeforeTensorToScore, TensorToScore);
}

int Model::PredictNextToken(const std::vector<int>& Chunk) {

    // returns a matrix of (Chunk_size by Total Vocab Size)
    // to see whats the prediction look at the last row of this matrix of scores
    ts::Tensor scores = Forward(Chunk); 

    int start = (scores.Shape[0] - 1) * vocab_size;

    float best_score = scores.Data[start];
    int best_id = 0;
    for (int j = 1; j < vocab_size; j++) {
        if (scores.Data[start + j] > best_score) {
            best_score = scores.Data[start + j];
            best_id = j;
        }
    }
    return best_id;
}


int main() {
    std::string textmsg = OpenReadFile("text.txt");

    int vocab_size = 500;
    int dimension_size = 20;
    int chunk_size = 10;


    std::mt19937 rng(std::random_device{}());

    Model LLM(vocab_size, dimension_size, chunk_size, 4, rng);

    // loads the training data
    LLM.tokenizer_model.load("training");

    // this is to train you own training data (for future use)
    //t.Train(textmsg, vocab_size); // not need if can load
    //t.save("training");

    // probably need a way to make thi sless 
    LLM.embed_model.TrainEmbeddings(LLM.tokenizer_model.EncodeText(textmsg), 1000, 1000, 0.1, 3, rng);

    auto& t = LLM.tokenizer_model;
    LLM.tokenizer_model.PrintVocabList();
    std::cout << "Words Similarlity Calculator" << std::endl;
    std::cout << LLM.embed_model.WordsSimilarCalculation(t, " woman", " man") << std::endl;
    std::cout << LLM.embed_model.WordsSimilarCalculation(t, " story", " man") << std::endl;
    std::cout << LLM.embed_model.WordsSimilarCalculation(t, " end", " man") << std::endl;
    std::cout << LLM.embed_model.WordsSimilarCalculation(t, " rabbit", " horse") << std::endl;
    std::cout << LLM.embed_model.WordsSimilarCalculation(t, " woman", " girl") << std::endl;

    // now time to encode the text (haven't train it yet)
    std::vector<int> Short_Chunk = t.EncodeText("One sheep");
    std::cout << "number of tokens: " << Short_Chunk.size() << std::endl;

    // output the token number
    for(const int& x : Short_Chunk)
    std::cout << x << " ";

    int x = LLM.PredictNextToken(Short_Chunk);

    std::cout << " the next id is " << x << std::endl;


}

