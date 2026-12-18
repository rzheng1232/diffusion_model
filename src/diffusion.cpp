#include "diffusion.h"
#include "models.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <iostream>

diffusion::diffusion(base_model* curr_model, float learning_rate, int batch_size)
    : model_(curr_model), learning_rate_(learning_rate), batch_size_(batch_size)
{
    auto [imgs, count] = readMNIST("../mnist/train-images.idx3-ubyte");
    images = imgs;
    number_of_images = count;

    float alpha_bar = 1.0f;
    betas.resize(T);
    alpha_bars.resize(T);
    for (int t = 0; t < T; t++) {
        betas[t] = 1e-4f + (0.02f - 1e-4f) * t / (T - 1);
        float alpha = 1.0f - betas[t];
        alpha_bar *= alpha;
        alpha_bars[t] = alpha_bar;
    }
}

void diffusion::setFilteredIndices(const std::vector<int>& indices) {
    filtered_indices = indices;
}

float diffusion::train_step(bool debug) {
    float* x_t = new float[784];
    float* eps  = new float[784];
    float loss = 0;
    for (int b = 0; b < batch_size_; b++) {
        int img_idx;
        if (!filtered_indices.empty()) {
            std::uniform_int_distribution<int> image_range(0, filtered_indices.size() - 1);
            img_idx = filtered_indices[image_range(rng)];
        } else {
            std::uniform_int_distribution<int> image_range(0, number_of_images - 1);
            img_idx = image_range(rng);
        }
        unsigned char* x_0 = &images[img_idx * 784];

        std::uniform_int_distribution<int> timestep_range(0, T - 1);
        int curr_t = timestep_range(rng);

        float scale_alpha = sqrt(alpha_bars[curr_t]);
        float scale_beta  = sqrt(1 - alpha_bars[curr_t]);
        std::normal_distribution<float> gaussian(0.0f, 1.0f);
        for (int i = 0; i < 784; i++) {
            float x_0_norm = x_0[i] / 255.0f * 2.0f - 1.0f;
            eps[i] = gaussian(rng);
            x_t[i] = scale_alpha * x_0_norm + scale_beta * eps[i];
        }
        std::vector<float> predicted_eps = model(x_t, curr_t);
        model_->backprop(predicted_eps, std::vector<float>(eps, eps + 784), batch_size_);
        float loss_this = 0;
        for (int i = 0; i < 784; i++) {
            loss_this += (predicted_eps[i] - eps[i]) * (predicted_eps[i] - eps[i]);
        }
        loss += loss_this / 784;
    }
    delete[] eps;
    delete[] x_t;
    if (debug) model_->debug();
    model_->update(learning_rate_);
    return loss / batch_size_;
}

std::vector<float> diffusion::model(float* x_t, int t) {
    float t_norm = static_cast<float>(t) / T;
    std::vector<float> data_in(784 * 2 + 1);
    for (int i = 0; i < 784; i++) data_in[i] = x_t[i];
    for (int i = 0; i < 784; i++) data_in[784 + i] = t_norm;
    data_in[784 * 2] = t_norm;
    return model_->forward_pass(data_in);
}

std::vector<float> diffusion::sample() {
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::vector<float> x_t(784);
    for (int i = 0; i < 784; i++) x_t[i] = gaussian(rng);
    for (int t = T - 1; t >= 0; t--) {
        std::vector<float> eps_pred = model(x_t.data(), t);
        for (int i = 0; i < (int)eps_pred.size(); i++) {
            x_t[i] = (1.0f / sqrt(1 - betas[t])) * (x_t[i] - (betas[t] / sqrt(1 - alpha_bars[t])) * eps_pred[i]);
            if (t > 0) x_t[i] += sqrt(betas[t]) * gaussian(rng);
            x_t[i] = std::max(-3.0f, std::min(3.0f, x_t[i]));
        }
    }
    return x_t;
}
