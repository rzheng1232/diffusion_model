#pragma once

#include <cmath>
#include <random>
#include <vector>

inline float relu(float x, float alpha = 0.01f) {
    return x > 0.0f ? x : alpha * x;
}

inline float relu_der(float x, float alpha = 0.01f) {
    return x > 0.0f ? 1.0f : alpha;
}
struct Layer{
    virtual std::vector<float> forward(std::vector<float> input) = 0;
    virtual std::vector<float> backward(std::vector<float> grad) = 0;
    virtual void update(float learning_rate, float beta_1, float beta_2, bool adam_on=false) = 0;
    virtual ~Layer() {}
};
struct FCLayer: public Layer{
    std::vector<float> weights;
    std::vector<float> bias;
    bool relu_on;
    int input_size;
    int output_size;
    std::vector<float> lastin;
    std::vector<float> lastout;
    std::vector<float> bias_grad;
    std::vector<float> weight_grad;
    std::vector<float> bias_m;
    std::vector<float> bias_v;
    std::vector<float> weight_m;
    std::vector<float> weight_v;
    float adam_step_counter=0;
    std::vector<float> forward(std::vector<float> input);
    std::vector<float> backward(std::vector<float> grad);    
    void update(float learning_rate, float beta_1, float beta_2, bool adam_on=false);
    FCLayer(std::vector<float> weights, std::vector<float> bias, bool relu_on, int input_size, int output_size,
            std::vector<float> lastin, std::vector<float> lastout,
            std::vector<float> bias_grad, std::vector<float> weight_grad)
        : weights(weights), bias(bias), relu_on(relu_on), input_size(input_size), output_size(output_size),
          lastin(lastin), lastout(lastout), bias_grad(bias_grad), weight_grad(weight_grad) {}
    FCLayer(int in_size, int out_size, bool use_relu) :
        input_size(in_size),
        output_size(out_size),
        relu_on(use_relu),
        bias(out_size, 0.0f),
        bias_grad(out_size, 0.0f),
        bias_m(out_size, 0.0f),
        bias_v(out_size, 0.0f),
        weight_grad(in_size * out_size, 0.0f),
        weight_m(in_size * out_size, 0.0f),
        weight_v(in_size * out_size, 0.0f)
    {
        std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> init(0.0f, sqrt(2.0f / in_size));
        weights.resize(in_size * out_size);
        for (float& w : weights) w = init(rng);
    }
};
struct ConvLayer : public Layer {
    int C_in, C_out, K;
    int H_in, W_in;
    int num_patches;
    bool relu_on;
    std::vector<float> lastout;
    std::vector<float> kernel;    // [K*K*C_in x C_out]
    std::vector<float> bias;      // [C_out]
    std::vector<float> col_cache; // im2col output, cached for backprop
    std::vector<float> kernel_grad;
    std::vector<float> bias_grad;
    std::vector<float> input_grad;
    std::vector<float> bias_m;
    std::vector<float> bias_v;
    std::vector<float> kernel_m;
    std::vector<float> kernel_v;
    float adam_step_counter=0;
    std::vector<float> forward(std::vector<float> input);
    std::vector<float> backward(std::vector<float> grad);
    void update(float learning_rate, float beta_1, float beta_2, bool adam_on=false);
    ConvLayer(int h, int w, int k, int c_in, int c_out, bool use_relu) :
        H_in(h), W_in(w), K(k), C_in(c_in), C_out(c_out),
        num_patches(h * w),
        bias(c_out, 0.0f),
        bias_grad(c_out, 0.0f),
        bias_m(c_out, 0.0f),
        bias_v(c_out, 0.0f),
        kernel_grad(k*k*c_in * c_out, 0.0f),
        kernel_m(k*k*c_in * c_out, 0.0f),
        kernel_v(k*k*c_in * c_out, 0.0f),
        input_grad(c_in * h * w, 0.0f),
        relu_on(use_relu)
    {
        std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> init(0.0f, sqrt(2.0f / (k*k*c_in)));
        kernel.resize(k*k*c_in * c_out);
        for (float& w : kernel) w = init(rng);
    }
    
};
