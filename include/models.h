#pragma once

#include <string>
#include <random>
#include <vector>

#include "layers.h"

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
    cnn(std::vector<Layer*> layers, float beta_1=0.9f, float beta_2=0.999f);
    std::vector<float> forward_pass(std::vector<float> data);
    void backprop(std::vector<float> pred, std::vector<float> actual, int batch_size);
    void update(float learning_rate);
    void add_layer(Layer* l);
    void saveWeights(const std::string& path);
    void loadWeights(const std::string& path);
    ~cnn(){
        for (Layer* layer : layers_){
            delete layer;
        }
    }
    private:
    std::vector<Layer*> layers_;
    float beta_1_, beta_2_;
    
    
};

class mlp : public base_model{
    
    public:
    mlp(std::vector<int> layers, std::string activation_function="relu");
    std::vector<float> forward_pass(std::vector<float> data);
    void backprop(std::vector<float> pred, std::vector<float> actual, int batch_size);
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
