#include "diffusion.h"
#include "models.h"

#include <algorithm>
#include <iostream>
int main(){
    float learning_rate = 1e-4f;
    int batch_size = 32;
    int epochs = 50000; 
    // mlp model({1569, 512, 512, 784});
    // diffusion n = diffusion(&model, 1e-3f, 32);
    // n.filterByDigit("../mnist/train-labels.idx1-ubyte", 2);
    
    cnn model(std::vector<Layer*>{});
    model.add_layer(new ConvLayer(28, 28, 3, 2, 32, true));   // conv1
    model.add_layer(new ConvLayer(28, 28, 3, 32, 32, true));  // conv2
    // model.add_layer(new ConvLayer(28, 28, 1, 32, 1, false));   // conv3
    model.add_layer(new FCLayer(25873, 1024, true));         // fc1: 25088 conv + 784 skip + 1 t
    model.add_layer(new FCLayer(1024, 784, false)); 
    diffusion n = diffusion(&model, learning_rate, batch_size);
    // n.filterByDigit("../mnist/train-labels.idx1-ubyte", 2);
    for (int i = 0; i < epochs; i++){
        
        if (i % 100 == 0){
            float loss = n.train_step();
            std::cout << "step " << i << " loss: " << loss << std::endl;
            
        } if (i % 5000 == 0 && i > 0) {
            model.saveWeights("weights_step_full" + std::to_string(i) + ".bin");
        }else{
            n.train_step();
        }
    }
    std::vector<float> sample_image_raw = n.sample();
    unsigned char img_bytes[784];
    for(int i = 0; i < 784; i++){
        float clamped = std::max(-1.0f, std::min(1.0f, sample_image_raw[i]));
        img_bytes[i] = (unsigned char)((clamped + 1.0f) / 2.0f * 255.0f);
    }
    model.saveWeights("weights.bin");
    n.displayImage(img_bytes);
}
