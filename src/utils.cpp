#include "utils.h"
#include <algorithm>
#include <iostream>
#include <fstream>
#include <opencv2/opencv.hpp>
std::vector<float> softmax(const std::vector<float>& raw_vec){
    float max_val = *std::max_element(raw_vec.begin(), raw_vec.end());
    std::vector<float> out(raw_vec.size());
    float tot = 0;
    for (int i = 0; i < (int)raw_vec.size(); i++){
        out[i] = exp(raw_vec[i] - max_val);
        tot += out[i];
    }
    for (int i = 0; i < (int)raw_vec.size(); i++){
        out[i] /= tot;
    }
    return out;
}
int reverseInt(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255;
    c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255;
    c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

std::pair<unsigned char*, int> readMNIST(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "failed to open " << path << "\n";
        return {nullptr, 0};
    }
    int magic_number = 0, count = 0, rows = 0, cols = 0;
    file.read((char*)&magic_number, 4);  magic_number = reverseInt(magic_number);
    file.read((char*)&count, 4);         count         = reverseInt(count);
    file.read((char*)&rows, 4);          rows          = reverseInt(rows);
    file.read((char*)&cols, 4);          cols          = reverseInt(cols);
    std::cout << "Magic: " << magic_number << " (Expected 2051)\n";
    std::cout << "Count: " << count << " (Expected 60000)\n";
    std::cout << "Size: " << rows << "x" << cols << " (Expected 28x28)\n";
    unsigned char* images = new unsigned char[count * rows * cols];
    file.read((char*)images, count * rows * cols);
    return {images, count};
}

std::vector<unsigned char> readMNISTLabels(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "failed to open " << path << "\n";
        return {};
    }
    int magic, count;
    file.read((char*)&magic, 4);  magic = reverseInt(magic);
    file.read((char*)&count, 4);  count = reverseInt(count);
    std::vector<unsigned char> labels(count);
    file.read((char*)labels.data(), count);
    return labels;
}

std::vector<int> filterByDigit(const std::string& labels_path, int digit) {
    std::ifstream file(labels_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "failed to open labels\n";
        return {};
    }
    int magic, count;
    file.read((char*)&magic, 4);  magic = reverseInt(magic);
    file.read((char*)&count, 4);  count = reverseInt(count);
    std::vector<int> indices;
    for (int i = 0; i < count; i++) {
        unsigned char label;
        file.read((char*)&label, 1);
        if (label == digit) indices.push_back(i);
    }
    std::cout << "Filtered to " << indices.size() << " images of digit " << digit << "\n";
    return indices;
}

void saveImage(unsigned char* image_data, const std::string& path) {
    cv::Mat img(28, 28, CV_8UC1, image_data);
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(280, 280), 0, 0, cv::INTER_NEAREST);
    cv::imwrite(path, resized);
}

void displayImage(unsigned char* image_data) {
    cv::Mat img(28, 28, CV_8UC1, image_data);
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(280, 280), 0, 0, cv::INTER_NEAREST);
    cv::imshow("MNIST Digit", resized);
    cv::waitKey(0);
}
