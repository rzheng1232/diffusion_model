# Diffusion model from scratch in C++

A denoising diffusion model (DDPM) that generates MNIST digits, written in C++ with no ML frameworks. The layers, backprop, Adam optimizer and diffusion process are all hand-written. OpenCV is only used to save and display images, and OpenMP parallelizes the forward passes.

![samples](images_full_dataset/sample_0.png)

## How it works
- **Diffusion:** 1000 timesteps with a linear beta schedule (1e-4 to 0.02). The model learns to predict the noise added to an image at a random timestep, and sampling runs that in reverse starting from pure noise.
- **Noise predictor:** a CNN with two 3x3 conv layers (32 channels each), a skip connection that feeds the raw input pixels and the timestep straight into the fully connected layers, then two fully connected layers (1024 hidden, 784 out).
- **Optimizer:** Adam, implemented by hand for both conv and fully connected layers.

## What I tried
Getting this to work took a few attempts:

1. **Plain MLP:** the first noise predictor was a basic MLP with forward pass and backprop. Loss only dropped to around 1, which basically means it was predicting nothing.
2. **Lateral MLP:** a simple architecture aimed more at spatial processing. One MLP processes each row of the image, another processes each column, and a joint MLP combines them. It performed the same as the plain MLP.
3. **CNN:** switched to a CNN since it's much better at processing images. Loss still got stuck at 1.
4. **CNN + Adam:** replacing plain SGD with an Adam optimizer finally got the loss dropping below 1. Samples were still nonsense at first, though.
5. **Training on one digit:** even with Adam the loss plateaued around 0.7 and samples were basically noise. So I tried training on only one digit class to see if noise prediction would improve (`filterByDigit`).

Samples from training on a single digit are in `images/`, and samples from training on the full dataset are in `images_full_dataset/`.

## Requirements
- CMake and a C++17 compiler
- OpenMP (on macOS: `brew install libomp`)
- OpenCV, installed to `opencv_install/` in the repo root (see `CMakeLists.txt`)
- The MNIST dataset files in `mnist/` in the repo root (`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`)

## To run
```
mkdir build && cd build
cmake ..
make -j$(sysctl -n hw.logicalcpu)
```
To train the cnn:
```
./cnn
```
To sample an image:
```
./app
```
(i know the naming kinda sucks, when i get a chance lol)

If you want to use my pretrained weights, move the binaries from the pretrained weights directory into your build directory and run the sampler:
```
cd build
cp ../pretrained_weights/weights_step_full5000.bin .
./app
```
