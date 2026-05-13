#pragma once

#include <string>
#include <random>
#include <vector>

class base_model;

class diffusion{
    public:
    diffusion(base_model* curr_model, float learning_rate, int batch_size);
    int reverseInt(int i);
    void readMNIST(std::string path);
    void filterByDigit(std::string labels_path, int digit);
    void displayImage(unsigned char* image_data) const;
    void saveImage(unsigned char* image_data, const std::string& path) const;
    float train_step(bool debug=false);
    std::vector<float> sample();
    std::vector<float>  model(float* x_t, int t);
    private:
    int T=1000;
    int number_of_images;
    int batch_size_;
    float learning_rate_;
    unsigned char* images;
    std::vector<int> filtered_indices;
    std::vector<float> betas;
    std::vector<float> alpha_bars;
    base_model* model_;
    std::mt19937 rng{std::random_device{}()};

};
