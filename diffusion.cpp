
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include "diffusion.h"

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
void diffusion::displayImage(unsigned char* image_data) const{
    // Create a 28x28 matrix from the raw byte pointer
    cv::Mat img(28, 28, CV_8UC1, image_data);
    
    // Resize it so it's not tiny on your screen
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
        std::uniform_int_distribution<int> image_range(0, number_of_images-1);
        unsigned char* x_0 = &images[image_range(rng)*784];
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
std::vector<float> diffusion::model(float* x_t, int t){
    // basic mlp model with nonlinear leaky relu activation function
    std::vector<float> data_in(785);
    for (int i = 0; i < 784; i++) data_in[i] = x_t[i];
    data_in[784] = static_cast<float>(t) / T;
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
                x_t[i] +=sqrt(betas[t]) * gaussian(rng);
            }
        }
    }
    return x_t;

}
mlp::mlp(std::vector<int> layers, std::string activation_function){
    int prev_size = layers[0]; // assuming 0th layer of layers is going to be size input size.
    // He initialization
    for (int i = 1; i < layers.size(); i++){
        int num_neurons = layers[i];
        std::normal_distribution<float> weight_init(0.0f, sqrt(2.0f / prev_size));
        std::vector<float> weights(prev_size * num_neurons);
        
        for (float& w : weights) w = weight_init(rng);
        layers_.push_back(FCLayer{
            weights,
            std::vector<float>(num_neurons, 0.0f),            // bias
            (i == layers.size()-1)? false : true, // relu on
            prev_size,
            num_neurons,
            std::vector<float>(),                              // lastin (filled in forward pass)
            std::vector<float>(num_neurons, 0.0f),             // lastout
            std::vector<float>(num_neurons, 0.0f),             // bias_grad
            std::vector<float>(num_neurons * prev_size, 0.0f)  // weight_grad
        });
        prev_size = num_neurons;

    }
}
std::vector<float> mlp::forward_pass(std::vector<float> data){
    layers_[0].lastin = data; 
    float alpha = 0.01f;
    auto relu = [alpha](float x){ return x > 0.0f ? x : alpha * x; };
    // assume input size =first layer size
    for (int l = 0; l < layers_.size(); l++) {
        layers_[l].lastin = (l == 0) ? data : layers_[l-1].lastout;
        layers_[l].lastout = std::vector<float>(layers_[l].output_size);
        for (int i = 0; i < layers_[l].output_size; i++) {
            layers_[l].lastout[i] += layers_[l].bias[i];
            for (int j = 0; j < layers_[l].lastin.size(); j++) {
                layers_[l].lastout[i] += layers_[l].lastin[j] * layers_[l].weights[i * layers_[l].input_size + j];
            }
            if (l != layers_.size()-1){
                layers_[l].lastout[i] = relu(layers_[l].lastout[i]);
            }
            
        }
    }
    return layers_.back().lastout;
}
void mlp::backprop(std::vector<float> pred, std::vector<float> actual, int batch_size){
    
    std::vector<float> grad_input (layers_.back().lastin.size(), 0.0f); // propogator of error  to prev layer
    for (int i = 0; i < pred.size(); i++){ // initial loop to calculate derivative of output loss of each output neuron
        float delta = 2*(pred[i] - actual[i]) / (pred.size() * batch_size);
        layers_.back().bias_grad[i] += delta;
        for (int j = 0; j < layers_.back().lastin.size(); j++){
            layers_.back().weight_grad[i * layers_.back().lastin.size() + j] +=  delta * layers_.back().lastin[j];
            grad_input[j] += delta * layers_.back().weights[i * layers_.back().lastin.size() + j];
        }
    }
    float alpha = 0.01f;
    auto relu_der = [alpha](float x){ return x > 0.0f ? 1.0f : alpha; };
    for (int l = layers_.size()-2; l >=0; l--){
        std::vector<float> new_grad_input(layers_[l].input_size, 0.0f);
        for (int i = 0; i < layers_[l].lastout.size(); i++){
            float delta = grad_input[i] * relu_der(layers_[l].lastout[i]);
            layers_[l].bias_grad[i] += delta; // if relu zeroed output, did not contribute anything
            for (int j = 0; j < layers_[l].lastin.size(); j++){
                layers_[l].weight_grad[i * layers_[l].lastin.size() + j] += delta * layers_[l].lastin[j];
                new_grad_input[j] += delta * layers_[l].weights[i * layers_[l].lastin.size() + j];
            } 
        }
        grad_input = new_grad_input;
    }
    input_grad_ = grad_input;
}
void mlp::backprop(std::vector<float> grad_output){
    std::vector<float> grad_input (layers_.back().lastin.size(), 0.0f); // propogator of error  to prev layer
    for (int i = 0; i < layers_.back().output_size; i++){ // initial loop to calculate derivative of output loss of each output neuron
        float delta =grad_output[i];
        layers_.back().bias_grad[i] += delta;
        for (int j = 0; j < layers_.back().lastin.size(); j++){
            layers_.back().weight_grad[i * layers_.back().lastin.size() + j] +=  delta * layers_.back().lastin[j];
            grad_input[j] += delta * layers_.back().weights[i * layers_.back().lastin.size() + j];
        }
    }
    float alpha = 0.01f;
    auto relu_der = [alpha](float x){ return x > 0.0f ? 1.0f : alpha; };
    for (int l = layers_.size()-2; l >=0; l--){
        std::vector<float> new_grad_input(layers_[l].input_size, 0.0f);
        for (int i = 0; i < layers_[l].lastout.size(); i++){
            float delta = grad_input[i] * relu_der(layers_[l].lastout[i]);
            layers_[l].bias_grad[i] += delta; // if relu zeroed output, did not contribute anything
            for (int j = 0; j < layers_[l].lastin.size(); j++){
                layers_[l].weight_grad[i * layers_[l].lastin.size() + j] += delta * layers_[l].lastin[j];
                new_grad_input[j] += delta * layers_[l].weights[i * layers_[l].lastin.size() + j];
            } 
        }
        grad_input = new_grad_input;
    }
    input_grad_ = grad_input;
}
void mlp::update(float learning_rate){
    for (FCLayer& layer: layers_){
        // new weight = old weight - learning rate * gradient
        for (int i = 0; i < layer.lastout.size(); i++){
            layer.bias[i] = layer.bias[i] - learning_rate * layer.bias_grad[i];
            layer.bias_grad[i] = 0.0f;
            for (int j = 0; j < layer.lastin.size(); j++){
                layer.weights[i * layer.lastin.size() + j] = layer.weights[i * layer.lastin.size() + j] - learning_rate * layer.weight_grad[i * layer.lastin.size() + j];
                layer.weight_grad[i * layer.lastin.size() + j] = 0.0f;
            }
        }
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


lat_mlp::lat_mlp(mlp col_mlp, mlp row_mlp, mlp joint_mlp): col_mlp_(col_mlp), row_mlp_(row_mlp), joint_mlp_(joint_mlp), cached_rows_(28), cached_cols_(28){  }
// note TODO, forgot to distribute the time correctly
std::vector<float> lat_mlp::forward_pass(std::vector<float> data){
    
    std::vector<float> all_row_out;
    std::vector<float> all_col_out;
    for (int i = 0; i < 28; i++){ // process each row and each column using respective mlp
        std::vector<float> row(28);
        for (int j = 0; j < 28; j++){
            row[j] = data[i * 28 + j];
        }        
        std::vector<float> col(28);
        for (int j = 0; j < 28; j++){
            col[j] = data[j * 28 + i];
        }
        row.push_back(data.back());
        col.push_back(data.back());
        cached_rows_[i] = row;
        cached_cols_[i] = col;
        std::vector<float> col_mlp_out = col_mlp_.forward_pass(col);
        std::vector<float> row_mlp_out = row_mlp_.forward_pass(row);
        
        all_row_out.insert(all_row_out.end(), row_mlp_out.begin(), row_mlp_out.end());
        all_col_out.insert(all_col_out.end(), col_mlp_out.begin(), col_mlp_out.end());
    }
    std::vector<float> merged;
    merged.insert(merged.end(), all_row_out.begin(), all_row_out.end());
    merged.insert(merged.end(), all_col_out.begin(), all_col_out.end());
    merged.push_back(data.back());
    return joint_mlp_.forward_pass(merged);
}  

void lat_mlp::backprop(std::vector<float> data, std::vector<float> actual, int batch_size){
    joint_mlp_.backprop(data, actual, batch_size);
    // 0 to 28 * row_mlp_.out.size
    //28*row_mlp.out.size to 28*row_mlp.out.size + 28 * col_mlp.out.size 
    std::vector<float> merged_grad = joint_mlp_.input_grad_;
    int row_total = row_mlp_.layers_.back().output_size * 28;
    int col_total = col_mlp_.layers_.back().output_size * 28;
    std::vector<float> row_grad(merged_grad.begin(), merged_grad.begin() + row_total);
    std::vector<float> col_grad(merged_grad.begin() + row_total, merged_grad.begin() + row_total + col_total);
    for (int i = 0; i < 28; i++){
        std::vector<float> this_row_grad(row_grad.begin() + i * row_mlp_.layers_.back().output_size, row_grad.begin() + (i+1) * row_mlp_.layers_.back().output_size);
        for (float& g : this_row_grad) g /= 28.0f;
        row_mlp_.forward_pass(cached_rows_[i]);
        row_mlp_.backprop(this_row_grad);
        std::vector<float> this_col_grad(col_grad.begin() + i * col_mlp_.layers_.back().output_size, col_grad.begin() + (i+1) * col_mlp_.layers_.back().output_size);
        for (float& g : this_col_grad) g /= 28.0f;
        col_mlp_.forward_pass(cached_cols_[i]);
        col_mlp_.backprop(this_col_grad);
    }

}

void lat_mlp::update(float learning_rate){
    col_mlp_.update(learning_rate);
    row_mlp_.update(learning_rate);
    joint_mlp_.update(learning_rate);
}
std::vector<float> FCLayer::forward(std::vector<float> input){
    lastin = input;
    float alpha = 0.01f;
    auto relu = [alpha](float x){ return x > 0.0f ? x : alpha * x; };
    lastout = std::vector<float>(output_size);
    for (int i = 0; i < output_size; i++) {
        lastout[i] += bias[i];
        for (int j = 0; j < input.size(); j++) {
            lastout[i] += input[j] * weights[i * input_size + j];
        }
        if (relu_on){
            lastout[i] = relu(lastout[i]);
        }
        
    }
    return lastout;
}
std::vector<float> ConvLayer::forward(std::vector<float> input){
    float alpha = 0.01f;
    auto leaky_relu = [alpha](float x){ return x > 0.0f ? x : alpha * x; };
    int pad = K / 2;
    int num_patches = H_in* W_in;
    std::vector<float> col(num_patches * K * K*C_in, 0.0f);
    
    for (int i = 0; i < H_in; i++){
        for (int j = 0; j < W_in; j++){
            int curr_patch_start = i*W_in + j;
            for (int c = 0; c < C_in; c++){
                for (int ki = 0; ki < K; ki++){
                    for (int kj = 0; kj < K; kj++){
                        int in_row = i + ki - pad;
                        int in_col = j + kj - pad;
                        int col_idx = ki*K + kj;
                        if (in_row >= 0 && in_row < H_in && in_col >= 0 && in_col < W_in){
                            col[curr_patch_start * K*K*C_in + c*K*K + col_idx] = input[c * H_in * W_in+ in_row * W_in + in_col];
                        }
                    }
                }
            }
        }
    }
    col_cache = col;
    std::vector<float> matmulout(num_patches*C_out, 0.0f);
    for (int i = 0; i < num_patches; i++){
        for (int c = 0; c < C_out; c++){
            float this_mul = bias[c];
            for (int j = 0; j < K*K*C_in; j++){
                this_mul += col[i*K*K *C_in + j] * kernel[j*C_out + c];
            }
            matmulout[i*C_out+c] = leaky_relu(this_mul);
        }        
    }
    lastout = matmulout;
    return matmulout;
}
cnn::cnn(std::vector<Layer*> layers): layers_(layers){
}
void cnn::add_layer(Layer* l){
    layers_.push_back(l);
}
std::vector<float> cnn::forward_pass(std::vector<float> input){
    float t = input.back();
    std::vector<float> time_emb = time_mlp.forward_pass({t});
    std::vector<float> x(input.begin(), input.begin() + 784);
    for (Layer* layer : layers_){
        x = layer->forward(x);
    }
    return x;  // 784 predicted noise values
}