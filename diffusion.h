#pragma once 
#include <string>
#include <random>
class mlp{
    struct Layer{
        std::vector<float> weights; // 2d adjacency matrix of input size x output size
        std::vector<float> bias; // 1d vector with the biases of each neuron in this layer
        int input_size;
        int output_size;
        std::vector<float> lastin;
        std::vector<float> lastout;
        std::vector<float> bias_grad;
        std::vector<float> weight_grad;
    };
    public:
    mlp(std::vector<int> layers, std::string activation_function="relu");
    std::vector<float> forward_pass(std::vector<float> data);
    void backprop(std::vector<float> data, std::vector<float> actual, int batch_size);
    void update(float learning_rate);
    void debug();
    private:
    std::vector<Layer> layers_;
    std::mt19937 rng{std::random_device{}()};

};
class diffusion{
    public:
    diffusion(mlp* curr_model, float learning_rate, int batch_size);
    int reverseInt(int i);
    void readMNIST(std::string path);
    void displayImage(unsigned char* image_data) const;
    float train_step(bool debug=false);
    std::vector<float> sample();
    std::vector<float>  model(float* x_t, int t);
    private:
    int T=1000;
    int number_of_images;
    int batch_size_;
    float learning_rate_;
    unsigned char* images;
    std::vector<float> betas;
    std::vector<float> alpha_bars;
    mlp* model_;
    std::mt19937 rng{std::random_device{}()};

};
