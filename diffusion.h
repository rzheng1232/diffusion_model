#pragma once 
#include <string>
#include <random>
struct Layer{
    virtual std::vector<float> forward(std::vector<float> input) = 0;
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
    
    std::vector<float> forward(std::vector<float> input);
    FCLayer(std::vector<float> weights, std::vector<float> bias, bool relu_on, int input_size, int output_size,
            std::vector<float> lastin, std::vector<float> lastout,
            std::vector<float> bias_grad, std::vector<float> weight_grad)
        : weights(weights), bias(bias), relu_on(relu_on), input_size(input_size), output_size(output_size),
          lastin(lastin), lastout(lastout), bias_grad(bias_grad), weight_grad(weight_grad) {}
};
struct ConvLayer : public Layer {
    int C_in, C_out, K;
    int H_in, W_in;
    std::vector<float> lastout;
    std::vector<float> kernel;    // [K*K*C_in x C_out]
    std::vector<float> bias;      // [C_out]
    std::vector<float> col_cache; // im2col output, cached for backprop
    std::vector<float> kernel_grad;
    std::vector<float> bias_grad;
    std::vector<float> input_grad;
    std::vector<float> forward(std::vector<float> input);
};
class base_model {
    public:
    virtual std::vector<float> forward_pass(std::vector<float> data) = 0;  // pure virtual
    virtual void backprop(std::vector<float> pred, std::vector<float> actual, int batch_size) = 0;
    virtual void update(float learning_rate) = 0;
    virtual void debug() {}  // optional, default empty implementation
    virtual ~base_model() {}  // virtual destructor, important for inheritance
};
class cnn : public base_model{
    public:
    cnn::cnn(std::vector<Layer*> layers);
    std::vector<float> forward_pass(std::vector<float> data);
    void backprop(std::vector<float> data, std::vector<float> actual, int batch_size);
    void update(float learning_rate);
    void add_layer(Layer* l);
    private:
    std::vector<Layer*> layers_;
    
};

class mlp : public base_model{
    
    public:
    mlp(std::vector<int> layers, std::string activation_function="relu");
    std::vector<float> forward_pass(std::vector<float> data);
    void backprop(std::vector<float> data, std::vector<float> actual, int batch_size);
    void backprop(std::vector<float> grad_input);
    void update(float learning_rate);
    void debug();
    std::vector<FCLayer> layers_;
    std::vector<float> input_grad_;
    private:
    
    std::mt19937 rng{std::random_device{}()};

};
class lat_mlp : public base_model{
    public: 
    lat_mlp(mlp col_mlp, mlp row_mlp, mlp joint_mlp);
    std::vector<float> forward_pass(std::vector<float> data);
    void backprop(std::vector<float> data, std::vector<float> actual, int batch_size);
    void update(float learning_rate);
    private:
    mlp col_mlp_;
    mlp row_mlp_;
    mlp joint_mlp_;
    std::vector<std::vector<float>> cached_rows_;
    std::vector<std::vector<float>> cached_cols_;

};
class diffusion{
    public:
    diffusion(base_model* curr_model, float learning_rate, int batch_size);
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
    base_model* model_;
    std::mt19937 rng{std::random_device{}()};

};
