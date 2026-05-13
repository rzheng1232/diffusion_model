#include "layers.h"

std::vector<float> FCLayer::forward(std::vector<float> input){
    lastin = input;

    lastout = std::vector<float>(output_size);
    #pragma omp parallel for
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

    int pad = K / 2;
    num_patches = H_in* W_in;
    std::vector<float> col(num_patches * K * K*C_in, 0.0f);

    #pragma omp parallel for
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
    #pragma omp parallel for
    for (int i = 0; i < num_patches; i++){
        for (int c = 0; c < C_out; c++){
            float this_mul = bias[c];
            for (int j = 0; j < K*K*C_in; j++){
                this_mul += col[i*K*K *C_in + j] * kernel[j*C_out + c];
            }
            matmulout[c*num_patches+i] = (relu_on)? relu(this_mul): this_mul;
        }        
    }
    lastout = matmulout;
    return matmulout;
}
std::vector<float> FCLayer::backward(std::vector<float> grad){
    std::vector<float> new_grad_input(input_size, 0.0f);
    for (int i = 0; i < lastout.size(); i++){
        float delta = relu_on ? grad[i] * relu_der(lastout[i]) : grad[i];
        bias_grad[i] += delta; // if relu zeroed output, did not contribute anything
        for (int j = 0; j < lastin.size(); j++){
            weight_grad[i * lastin.size() + j] += delta * lastin[j];
            new_grad_input[j] += delta * weights[i * lastin.size() + j];
        } 
    }
    return new_grad_input;
}
std::vector<float> ConvLayer::backward(std::vector<float> grad){
    int pad = K / 2;
    for (int i = 0; i < grad.size(); i++){
        grad[i] *= (relu_on)? relu_der(lastout[i]): 1.0f;
    }
    // to get the bias gradient for each channel, get sum of grad across all spatial patches
    for (int p = 0; p < num_patches; p++){
        for (int c = 0; c < C_out; c++){
            bias_grad[c] += grad[c*num_patches + p];
        }
    }
    // to get kernel gradient, we do col_cache(lastinput) transpose * grad
    for (int i = 0; i < K*K*C_in; i++){
        for (int j = 0; j < C_out; j++){
            for (int p = 0; p < num_patches; p++){
                kernel_grad[i * C_out + j] += col_cache[p*K*K*C_in + i] * grad[j*num_patches + p ];
            }
        }
    }
    std::vector<float> col_grad(num_patches * K*K*C_in, 0.0f);
    for (int p = 0; p < num_patches; p++){
        for (int i = 0; i < K*K*C_in; i++){
            for (int j = 0; j < C_out; j++)  {
                col_grad[p*K*K*C_in + i] += grad[j*num_patches + p] * kernel[i*C_out + j];
            }
        }
    }
    input_grad.assign(C_in * H_in * W_in, 0.0f);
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
                            input_grad[c * H_in * W_in+ in_row * W_in + in_col] += col_grad[curr_patch_start * K*K*C_in + c*K*K + col_idx];
                        }
                    }
                }
            }
        }
    }
    return input_grad;
}
void FCLayer::update(float learning_rate, float beta_1, float beta_2, bool adam_on){
    adam_step_counter++;
    float correction_m = (1-pow(beta_1, adam_step_counter));
    float correction_v = (1-pow(beta_2, adam_step_counter));
    for (int i = 0; i < lastout.size(); i++){
        if (adam_on){
            bias_m[i] = beta_1 * bias_m[i] + (1-beta_1)*bias_grad[i];
            bias_v[i] = beta_2 * bias_v[i] + (1-beta_2)*(bias_grad[i]*bias_grad[i]);
            float bias_m_hat = bias_m[i] / correction_m;
            float bias_v_hat = bias_v[i] / correction_v;
            bias[i] = bias[i] - learning_rate * (bias_m_hat/(sqrt(bias_v_hat) + 1e-8));
        } else {
            bias[i] -= learning_rate * bias_grad[i];
        }
        
        bias_grad[i] = 0.0f;
        for (int j = 0; j < lastin.size(); j++){
            if (adam_on){
                weight_m[i * lastin.size() + j] = beta_1 * weight_m[i * lastin.size() + j] + (1-beta_1)*weight_grad[i * lastin.size() + j];
                weight_v[i * lastin.size() + j] = beta_2 * weight_v[i * lastin.size() + j] + (1-beta_2)*(weight_grad[i * lastin.size() + j]*weight_grad[i * lastin.size() + j]);
                float weight_m_hat = weight_m[i * lastin.size() + j] / correction_m;
                float weight_v_hat = weight_v[i * lastin.size() + j] / correction_v;
                weights[i * lastin.size() + j] = weights[i * lastin.size() + j] - learning_rate * (weight_m_hat/(sqrt(weight_v_hat) + 1e-8));
            } else {
                weights[i * lastin.size() + j] -= learning_rate * weight_grad[i * lastin.size() + j];
            }
            weight_grad[i * lastin.size() + j] = 0.0f;
        }
    }
}
void ConvLayer::update(float learning_rate, float beta_1, float beta_2, bool adam_on){
    adam_step_counter++;
    float correction_m = (1-pow(beta_1, adam_step_counter));
    float correction_v = (1-pow(beta_2, adam_step_counter));

    for (int i = 0; i < kernel.size(); i++){
        if (adam_on){
            kernel_m[i] = beta_1 * kernel_m[i] + (1-beta_1)*kernel_grad[i];
            kernel_v[i] = beta_2 * kernel_v[i] + (1-beta_2)*(kernel_grad[i]*kernel_grad[i]);
            float kernel_m_hat = kernel_m[i] / correction_m;
            float kernel_v_hat = kernel_v[i] / correction_v;
            kernel[i] = kernel[i] - learning_rate * (kernel_m_hat/(sqrt(kernel_v_hat) + 1e-8));
        } else {
            kernel[i] -= learning_rate * kernel_grad[i];
        }
        kernel_grad[i] = 0.0f;
    }
    for (int i = 0; i < bias.size(); i++){
        if (adam_on){
            bias_m[i] = beta_1 * bias_m[i] + (1-beta_1)*bias_grad[i];
            bias_v[i] = beta_2 * bias_v[i] + (1-beta_2)*(bias_grad[i]*bias_grad[i]);
            float bias_m_hat = bias_m[i] / correction_m;
            float bias_v_hat = bias_v[i] / correction_v;
            bias[i] = bias[i] - learning_rate * (bias_m_hat/(sqrt(bias_v_hat) + 1e-8));
        } else {
            bias[i] -= learning_rate * bias_grad[i];
        }
        bias_grad[i] = 0.0f;
    }
}
