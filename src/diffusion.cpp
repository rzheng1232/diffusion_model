#include "diffusion.h"
#include "models.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

#include <opencv2/opencv.hpp>

diffusion::diffusion(base_model* model, float learning_rate, int batch_size): model_(model), learning_rate_(learning_rate), batch_size_(batch_size){
    readMNIST("../mnist/train-images.idx3-ubyte");
    float alpha_bar = 1.0f;
    betas.resize(T);
    alpha_bars.resize(T);
    for (int t = 0; t < T; t++) {
        betas[t] = 1e-4f + (0.02 - 1e-4f) * t / (T - 1);
        float alpha = 1.0f - betas[t];
        alpha_bar *= alpha;
        alpha_bars[t] = alpha_bar;
    }
}
int diffusion::reverseInt(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255;
    c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255;
    c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}
void diffusion::readMNIST(std::string path) {
    std::ifstream file(path, std::ios::binary);
    if (file.is_open()) {
        int magic_number = 0;
        int rows = 0;
        int cols = 0;
        file.read((char*)&magic_number, 4);
        magic_number = reverseInt(magic_number);
        file.read((char*)&number_of_images, 4);
        number_of_images = reverseInt(number_of_images);
        file.read((char*)&rows, 4);
        rows = reverseInt(rows);
        file.read((char*)&cols, 4);
        cols = reverseInt(cols);
        std::cout << "Magic: " << magic_number << " (Expected 2051)" << std::endl;
        std::cout << "Count: " << number_of_images << " (Expected 60000)" << std::endl;
        std::cout << "Size: " << rows << "x" << cols << " (Expected 28x28)" << std::endl;
        images = new unsigned char[number_of_images * rows * cols];
        file.read((char*)images, number_of_images * rows * cols);
    } else {
        std::cerr<<"failed to open\n";
    }
}
void diffusion::filterByDigit(std::string labels_path, int digit) {
    std::ifstream file(labels_path, std::ios::binary);
    if (!file.is_open()) { std::cerr << "failed to open labels\n"; return; }
    int magic, count;
    file.read((char*)&magic, 4);  magic = reverseInt(magic);
    file.read((char*)&count, 4);  count = reverseInt(count);
    filtered_indices.clear();
    for (int i = 0; i < count; i++) {
        unsigned char label;
        file.read((char*)&label, 1);
        if (label == digit) filtered_indices.push_back(i);
    }
    std::cout << "Filtered to " << filtered_indices.size() << " images of digit " << digit << std::endl;
}
void diffusion::saveImage(unsigned char* image_data, const std::string& path) const{
    cv::Mat img(28, 28, CV_8UC1, image_data);
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(280, 280), 0, 0, cv::INTER_NEAREST);
    cv::imwrite(path, resized);
}
void diffusion::displayImage(unsigned char* image_data) const{
    cv::Mat img(28, 28, CV_8UC1, image_data);
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(280, 280), 0, 0, cv::INTER_NEAREST);
    cv::imshow("MNIST Digit", resized);
    cv::waitKey(0); // Wait for a key press to close
}
float diffusion::train_step(bool debug){
    // sample random image from dataset
    // pointer to randomly chosen image
    float* x_t = new float[784];
    float* eps = new float[784];
    float loss = 0;
    for (int b = 0; b < batch_size_; b++){
        int img_idx;
        if (!filtered_indices.empty()) {
            std::uniform_int_distribution<int> image_range(0, filtered_indices.size()-1);
            img_idx = filtered_indices[image_range(rng)];
        } else {
            std::uniform_int_distribution<int> image_range(0, number_of_images-1);
            img_idx = image_range(rng);
        }
        unsigned char* x_0 = &images[img_idx * 784];
        // random timestep
        std::uniform_int_distribution<int> timestep_range(0, T-1);
        int curr_t = timestep_range(rng);

        // beta is uniformly distributed (not learned), amount of singal decay per timestep
        // alpha is 1  - beta, amount of signal remaining
        float scale_alpha = sqrt(alpha_bars[curr_t]);
        float scale_beta = sqrt(1-alpha_bars[curr_t]);
        std::normal_distribution<float> gaussian(0.0f, 1.0f);
        for (int i = 0; i < 784; i++){
            float x_0_norm = x_0[i] / 255.0f * 2.0f - 1.0f;
            eps[i] = gaussian(rng);
            x_t[i] = scale_alpha*x_0_norm + scale_beta * eps[i];
        }
        std::vector<float> predicted_eps = model(x_t, curr_t);
        model_->backprop(predicted_eps, std::vector<float>(eps, eps+784), batch_size_);
        float loss_this = 0;
        for (int i = 0; i < 784; i++){
            loss_this += pow(predicted_eps[i] - eps[i], 2);
        }
        loss_this /= 784;
        loss += loss_this;
    
    }
    loss /= batch_size_;
    delete[] eps;
    delete[] x_t;
    if (debug) model_->debug();
    model_->update(learning_rate_);
    
    return loss;
    
}
// std::vector<float> diffusion::model(float* x_t, int t){
//     // basic mlp model with nonlinear leaky relu activation function
//     std::vector<float> data_in(785);
//     for (int i = 0; i < 784; i++) data_in[i] = x_t[i];
//     data_in[784] = static_cast<float>(t) / T;
//     return model_->forward_pass(data_in);
// }
std::vector<float> diffusion::model(float* x_t, int t) {
    float t_norm = static_cast<float>(t) / T;
    std::vector<float> data_in(784 * 2 + 1);  // image + time channel + scalar
    for (int i = 0; i < 784; i++) data_in[i] = x_t[i];
    for (int i = 0; i < 784; i++) data_in[784 + i] = t_norm;  // constant time channel
    data_in[784 * 2] = t_norm;  // still pass scalar at end for the FC layer
    return model_->forward_pass(data_in);
}
std::vector<float> diffusion::sample(){
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::vector<float> x_t (784);
    for (int i = 0; i < 784; i++){
        x_t[i] = gaussian(rng);
    }
    for (int t = T-1; t >= 0; t--){
        std::vector<float> eps_pred = model(x_t.data(), t);
        // x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_pred)
        for (int i = 0; i < eps_pred.size(); i++){
            x_t[i] = (1/sqrt(1-betas[t]))*(x_t[i] - (betas[t] / sqrt(1-alpha_bars[t])) * eps_pred[i]);
            if (t > 0){
                x_t[i] += sqrt(betas[t]) * gaussian(rng);
            }
            x_t[i] = std::max(-3.0f, std::min(3.0f, x_t[i]));
        }
    }
    return x_t;

}

