#pragma once
#include <string>
#include <vector>
std::vector<float> softmax(const std::vector<float>& raw_vec);
int reverseInt(int i);
std::pair<unsigned char*, int> readMNIST(const std::string& path);
std::vector<unsigned char> readMNISTLabels(const std::string& path);
std::vector<int> filterByDigit(const std::string& labels_path, int digit);
void saveImage(unsigned char* image_data, const std::string& path);
void displayImage(unsigned char* image_data);
