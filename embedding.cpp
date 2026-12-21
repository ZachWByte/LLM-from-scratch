#include "embedding.hpp"

float ts::DotProduct(const Tensor& a, const Tensor& b, int pos_a, int pos_b) {
    // get the dimensions:
    int Dimension = a.Shape[1];

    const float* ptr_a = a.Data.data() + pos_a * Dimension;
    const float* ptr_b = b.Data.data() + pos_b * Dimension;

    float dot_value = 0.0f;
    for (int i = 0; i < Dimension; i++) {
        dot_value += ptr_a[i] * ptr_b[i];
    }
    return dot_value;
}

float ts::Length(const Tensor& a, int pos_a) {
    int Dimension = a.Shape[1];

    const float* ptr_a = a.Data.data() + pos_a * Dimension;

    float length = 0.0f;
    for(int i = 0; i < Dimension; i++) {
        length += std::pow(ptr_a[i], 2);
    }

    return std::sqrt(length);
}

float embed::WordsSimilarCalculation(Tokenizer& t, const std::string& word1, 
    const std::string& word2) {
    // get the two words ID first:
    std::vector<int> a = t.EncodeText(word1);
    std::vector<int> b = t.EncodeText(word2);

    if (a.empty() || b.empty()) std::cerr << "either one is empty" << std::endl;

    int word1_id = a[0];
    int word2_id = b[0];

    float val = ts::DotProduct(EmbedValues, EmbedValues, word1_id, word2_id);
    float both_length = ts::Length(EmbedValues, word1_id) * ts::Length(EmbedValues, word2_id);

    return val / both_length;
}

void embed::ErrorCorrection(float LC, int word1, int word2, int rndword, 
    float Error_legit, float Error_Fake) {
    float* ptr_first = EmbedValues.Data.data() + word1 * dimension;
    float* ptr_second = ContextValues.Data.data() + word2 * dimension;
    float* ptr_random = ContextValues.Data.data() + rndword * dimension;

    for(int i = 0; i < dimension; i++) {
        float Old_first = ptr_first[i];
        float Old_second = ptr_second[i];
        float Old_random = ptr_random[i];

        ptr_first[i] -= LC * (Error_legit * Old_second + Error_Fake * Old_random);
        ptr_second[i] -= LC * (Error_legit * Old_first);
        ptr_random[i] -= LC * Error_Fake * Old_first;
    }
}

float ts::sigmoid(float val) {
    return 1.0f / (1.0f + std::exp(-val));
}

void embed::TrainEmbeddings(const std::vector<int>& text, int epoch, 
    int number_per_epoch, float LC, int max_window, std::mt19937& rng) {

        std::uniform_int_distribution<int> RandomPosition(0, text.size() - 1);
        std::uniform_real_distribution<float> RandomChance(0.0f, 1.0f);
        std::uniform_int_distribution<int> RandomWindow(1, max_window);

        for(int e = 0; e < epoch; e++) {
            for(int each_pair = 0; each_pair < number_per_epoch; each_pair++) {
                int p = RandomPosition(rng);
                int w = RandomWindow(rng);

                if(p + w >= text.size()) {
                    each_pair--;
                    continue;
                }

                int first_word = text[p];
                int second_word = text[p + w];

                if(RandomChance(rng) < 0.5f) {
                    std::swap(first_word, second_word);
                }

                // this is to nudge the word futher apart
                int random_word = text[RandomPosition(rng)];


                // dot product (should be ebtween 0 and 1)
                float LegitValue = ts::sigmoid(DotProduct(EmbedValues, ContextValues, first_word, second_word));
                float FakeValue = ts::sigmoid(DotProduct(EmbedValues, ContextValues, first_word, random_word));

                float ErrorLegit = LegitValue - 1.0f;
                float ErrorFake = FakeValue - 0.0f;

                ErrorCorrection(LC / w, first_word, second_word, random_word, ErrorLegit, ErrorFake);
            }
        }
    }

ts::Tensor embed::ChunkEmbedder(const std::vector<int>& text) {
    // can think of this as adding a bias (that is based on the position within itself in the text)
    int text_size = text.size();
    ts::Tensor x({text_size, dimension});

    // safety check
    if(text_size > maxchunk_size) std::cerr << "Text too large" << std::endl;

    // this is for backpropagation:
    SavedText = text;

    for(int i = 0; i < text_size; i++) {
        int text_id = text[i];

        for(int j = 0; j < dimension; j++) {
            int position = i * dimension + j;
            x.Data[position] = EmbedValues.Data[text_id * dimension + j] + PosEmbedValues.Data[position];
        }
    }

    return x;
}

void embed::Backward(const ts::Tensor& dE, float LR) {
    int textSize = SavedText.size();

    ts::Tensor gradE(EmbedValues.Shape);
    ts::Tensor gradP(PosEmbedValues.Shape);

    for(int i = 0; i < textSize; i++) {
        int TextID = SavedText[i];
        for (int j = 0; j < dimension; j++) {
            int position = i * dimension + j;

            gradE.Data[TextID * dimension + j] += dE.Data[position];
            gradP.Data[position] += dE.Data[position];
        }
    }

    adamE.Update(EmbedValues, gradE, LR);
    adamP.Update(PosEmbedValues, gradP, LR);
}

/*
int main() {
    std::string textmsg = OpenReadFile("text.txt");

    int vocab_size = 500;
    int dimension_size = 20;
    int chunk_size = 10;
    std::mt19937 rng(std::random_device{}());

    Tokenizer t(vocab_size);
    embed e(vocab_size, dimension_size, chunk_size, rng);

    //t.Train(textmsg); // not need if can load
    //t.save("training");

    t.load("training");
    e.TrainEmbeddings(t.EncodeText(textmsg), 1000, 1000, 0.1, 3, rng);

    t.PrintVocabList();
    std::cout << e.WordsSimilarCalculation(t, " woman", " man") << std::endl;
    std::cout << e.WordsSimilarCalculation(t, " story", " man") << std::endl;
    std::cout << e.WordsSimilarCalculation(t, " end", " man") << std::endl;
    std::cout << e.WordsSimilarCalculation(t, " rabbit", " horse") << std::endl;
    std::cout << e.WordsSimilarCalculation(t, " woman", " girl") << std::endl;

}
    */