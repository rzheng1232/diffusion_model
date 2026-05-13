#include "models.h"

#include <fstream>
#include <iostream>

mlp::mlp(std::vector<int> layers, std::string activation_function){
    int prev_size = layers[0];
    for (int i = 1; i < (int)layers.size(); i++){
        bool use_relu = (i != (int)layers.size()-1);
        layers_.push_back(FCLayer(prev_size, layers[i], use_relu));
        prev_size = layers[i];
    }
}
std::vector<float> mlp::forward_pass(std::vector<float> data){
    std::vector<float> x = data;
    // assume input size =first layer size
    for (int l = 0; l < layers_.size(); l++) {
        x = layers_[l].forward(x);
    }
    return x;
}
void mlp::backprop(std::vector<float> pred, std::vector<float> actual, int batch_size){
    
    std::vector<float> grad_input (pred.size(), 0.0f); 
    for (int i = 0; i < pred.size(); i++){ 
        grad_input[i] = 2.0f*(pred[i] - actual[i]) / (784*batch_size);
    }

    for (int l = layers_.size()-1; l >=0; l--){
        grad_input = layers_[l].backward(grad_input);
    }
    input_grad_ = grad_input;
}
void mlp::backprop(std::vector<float> grad_input){

    for (int l = layers_.size()-1; l >=0; l--){
        grad_input = layers_[l].backward(grad_input);
    }
    input_grad_ = grad_input;
}
void mlp::update(float learning_rate){
    for (FCLayer& layer: layers_){
        // new weight = old weight - learning rate * gradient
        layer.update(learning_rate, 0.9, 0.999, true);
    }
}
void mlp::debug(){
    std::cout << "LAST layer first 5 grads: ";
    for (int i = 0; i < 5; i++){
        std::cout << layers_.back().weight_grad[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "FIRST layer first 5 grads: ";
    for (int i = 0; i < 5; i++){
        std::cout << layers_[0].weight_grad[i] << " ";
    }
    std::cout << std::endl;
}

cnn::cnn(std::vector<Layer*> layers, float beta_1, float beta_2): layers_(layers), beta_1_(beta_1), beta_2_(beta_2){}
void cnn::add_layer(Layer* l){
    layers_.push_back(l);
}
std::vector<float> cnn::forward_pass(std::vector<float> input){
    float t = input.back();
    std::vector<float> x(input.begin(), input.begin() + 784*2);
    std::vector<float> x0(input.begin(), input.begin() + 784); // original x_t for skip connection
    // conv layers only
    for (int l = 0; l < (int)layers_.size() - 2; l++){
        x = layers_[l]->forward(x);
    }
    // skip connection: give FC layers direct access to original pixels
    x.insert(x.end(), x0.begin(), x0.end());
    x.push_back(t);
    // FC layers
    for (int l = (int)layers_.size() - 2; l < (int)layers_.size(); l++){
        x = layers_[l]->forward(x);
    }
    return x;
}
void cnn::backprop(std::vector<float> pred, std::vector<float> actual, int batch_size){
    std::vector<float> grad_input (pred.size(), 0.0f);
    for (int i = 0; i < pred.size(); i++){
        grad_input[i] = 2.0f*(pred[i] - actual[i]) / (784*batch_size);
    }
    // FC layers backward
    for (int l = (int)layers_.size()-1; l >= (int)layers_.size()-2; l--){
        grad_input = layers_[l]->backward(grad_input);
    }
    // drop gradients for skip pixels (784) and t scalar (1) — these don't flow to conv layers
    grad_input.erase(grad_input.end() - 785, grad_input.end());
    // conv layers backward
    for (int l = (int)layers_.size()-3; l >= 0; l--){
        grad_input = layers_[l]->backward(grad_input);
    }
}
void cnn::update(float learning_rate){
    for (Layer* layer: layers_){
        layer->update(learning_rate, beta_1_, beta_2_, true);
    }
}
void cnn::saveWeights(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    for (Layer* layer : layers_) {
        // dynamic_cast to check type, write whichever arrays apply
        if (auto* fc = dynamic_cast<FCLayer*>(layer)) {
            f.write((char*)fc->weights.data(), fc->weights.size() * sizeof(float));
            f.write((char*)fc->bias.data(),    fc->bias.size()    * sizeof(float));
        } else if (auto* conv = dynamic_cast<ConvLayer*>(layer)) {
            f.write((char*)conv->kernel.data(), conv->kernel.size() * sizeof(float));
            f.write((char*)conv->bias.data(),   conv->bias.size()   * sizeof(float));
        }
    }
}
void cnn::loadWeights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    for (Layer* layer : layers_) {
        if (auto* fc = dynamic_cast<FCLayer*>(layer)) {
            f.read((char*)fc->weights.data(), fc->weights.size() * sizeof(float));
            f.read((char*)fc->bias.data(),    fc->bias.size()    * sizeof(float));
        } else if (auto* conv = dynamic_cast<ConvLayer*>(layer)) {
            f.read((char*)conv->kernel.data(), conv->kernel.size() * sizeof(float));
            f.read((char*)conv->bias.data(),   conv->bias.size()   * sizeof(float));
        }
    }
}
