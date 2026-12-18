#include "diffusion.h"
#include "models.h"

#include <algorithm>
#include <iostream>
int main(){
    float learning_rate = 1e-3f;
    int batch_size = 32;
    int epochs = 30000; 
    lat_mlp model( mlp({29, 128, 64}), mlp({29, 128, 64}),mlp({3585, 512, 512, 784}) );
    diffusion n = diffusion(&model, learning_rate, batch_size);
    for (int i = 0; i < epochs; i++){
        
        if (i % 100 == 0){
            float loss = n.train_step();
            std::cout << "step " << i << " loss: " << loss << std::endl;
            
        } else{
            n.train_step();
        }
    }
    std::vector<float> sample_image_raw = n.sample();
    unsigned char img_bytes[784];
    for(int i = 0; i < 784; i++){
        float clamped = std::max(-1.0f, std::min(1.0f, sample_image_raw[i]));
        img_bytes[i] = (unsigned char)((clamped + 1.0f) / 2.0f * 255.0f);
    }
    // n.displayImage(img_bytes);
}
