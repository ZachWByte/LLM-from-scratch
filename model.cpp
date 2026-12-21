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

// the main training for the blocks
void Model::Train(const std::string& Text, int epochs, int steps, float LR) {
    std::vector<int> EncodedText = tokenizer_model .EncodeText(Text);

    std::uniform_int_distribution<int> RNGLength(3, max_chunk_size);
    

    for(int e = 0; e < epochs; e++) {
        int randomLength = RNGLength(rng);
        std::uniform_int_distribution<int> RNGPosition(0, EncodedText.size() - 1 - randomLength);

        float total_loss = 0.0f;

        // for each epoch the length is fixed
        for (int s = 0; s < steps; s++) {
            int start = RNGPosition(rng);
            std::vector<int> Chunk(EncodedText.begin() + start, EncodedText.begin() + start + randomLength);
            std::vector<int> Answers(EncodedText.begin() + start + 1, 
                EncodedText.begin() + start + randomLength + 1);

            // obtain the score and softmax
            ts::Tensor Prob = Forward(Chunk);
            ts::Tensor ProbSoftMaxed = ts::TensorSoftMax(Prob);

            // calculate the loss (this is just to see the model's eff)
            for(int i = 0; i < randomLength; i++) {
                int spot = i * vocab_size + Answers[i];
                total_loss += -std::log(ProbSoftMaxed.Data[spot]); // this is just to keep track of loss over time
                ProbSoftMaxed.Data[spot] -= 1.0f; // only subtract away the correct answer
                // the loss for previous is literally just - of the current value (because its 0)
            }
            BackWard(ProbSoftMaxed, LR);

            // run it throuhg the backpropagation
        }

        std::cout << " ---- Epoch " << e << " -----" << "\n";
        std::cout << "Loss: " << total_loss / (steps * randomLength) << "\n";

        
    }
}

// this function takes in the difference and blame each part (and alters the weight)
void Model::BackWard(const ts::Tensor& Difference, float LR) {
    // blame TensorToScore:
    int chunk_size = Difference.Shape[0];
    ts::Tensor DifferenceTTS = ts::TensorScale(Difference, 1.0f/chunk_size);

    // get the past gradient Descent
    ts::Tensor GradTTS = ts::TensorMatrixMult(ts::TensorTranspose(BeforeTensorToScore, 0, 1), DifferenceTTS);


    ts::Tensor AfterTTS = ts::TensorMatrixMult(DifferenceTTS, ts::TensorTranspose(TensorToScore,0,1));
    // to adjust the weight of TensorToScore
    TensorToScore = ts::TensorSubtract(TensorToScore, ts::TensorScale(GradTTS,LR));


    // now adjust the blocks:
    ts::Tensor gradBlock = AfterTTS;
    for(int i = BlockLists.size() - 1; i >= 0; i--) {
        gradBlock = BlockLists[i].Backward(gradBlock, LR);
    }

    // left with postiioal embeddings and e,beddings;
    
}


int main() {
    std::string textmsg = OpenReadFile("text.txt");

    int vocab_size = 500;
    int dimension_size = 20;
    int chunk_size = 10;
    int head_size = 5;


    std::mt19937 rng(std::random_device{}());

    Model LLM(vocab_size, dimension_size, chunk_size, head_size, 4, rng);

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
    


    //

    LLM.Train(textmsg, 100, 105, 0.01f);

    std::vector<std::string> PossiblePrompts = {
        "One sheep", "My cat", "We cooked", "The farmer", "One Sheep"
    };

    for(const std::string& s : PossiblePrompts) {
        std::vector<int> Short_Chunk = t.EncodeText(s);
        int x = LLM.PredictNextToken(Short_Chunk);
        std::cout << s << t.DecodeText({x}) << std::endl;
    }


    
    


}




