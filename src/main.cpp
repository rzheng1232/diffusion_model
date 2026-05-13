#include "diffusion.h"
#include "models.h"

#include <algorithm>
#include <iostream>
int main(){
    float learning_rate = 1e-4f;
    int batch_size = 32;
    int epochs = 50000; 
    cnn model(std::vector<Layer*>{});
    model.add_layer(new ConvLayer(28, 28, 3, 2, 32, true));   // conv1
    model.add_layer(new ConvLayer(28, 28, 3, 32, 32, true));  // conv2
    // model.add_layer(new ConvLayer(28, 28, 1, 32, 1, false));   // conv3
    model.add_layer(new FCLayer(25873, 1024, true));         // fc1: 25088 conv + 784 skip + 1 t
    model.add_layer(new FCLayer(1024, 784, false)); 
    diffusion n = diffusion(&model, learning_rate, batch_size);
    model.loadWeights("weights_step_full5000.bin");
    int num_samples = 10;
    for (int s = 0; s < num_samples; s++){
        std::vector<float> sample_image_raw = n.sample();
        unsigned char img_bytes[784];
        for(int i = 0; i < 784; i++){
            float clamped = std::max(-1.0f, std::min(1.0f, sample_image_raw[i]));
            img_bytes[i] = (unsigned char)((clamped + 1.0f) / 2.0f * 255.0f);
        }
        n.saveImage(img_bytes, "../images_full_dataset/sample_" + std::to_string(s) + ".png");
    }
}
