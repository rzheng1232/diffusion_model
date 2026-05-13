#include "models.h"

lat_mlp::lat_mlp(mlp col_mlp, mlp row_mlp, mlp joint_mlp): col_mlp_(col_mlp), row_mlp_(row_mlp), joint_mlp_(joint_mlp), cached_rows_(28), cached_cols_(28){  }
// note TODO, forgot to distribute the time correctly
std::vector<float> lat_mlp::forward_pass(std::vector<float> data){
    
    std::vector<float> all_row_out;
    std::vector<float> all_col_out;
    for (int i = 0; i < 28; i++){ // process each row and each column using respective mlp
        std::vector<float> row(28);
        for (int j = 0; j < 28; j++){
            row[j] = data[i * 28 + j];
        }        
        std::vector<float> col(28);
        for (int j = 0; j < 28; j++){
            col[j] = data[j * 28 + i];
        }
        row.push_back(data.back());
        col.push_back(data.back());
        cached_rows_[i] = row;
        cached_cols_[i] = col;
        std::vector<float> col_mlp_out = col_mlp_.forward_pass(col);
        std::vector<float> row_mlp_out = row_mlp_.forward_pass(row);
        
        all_row_out.insert(all_row_out.end(), row_mlp_out.begin(), row_mlp_out.end());
        all_col_out.insert(all_col_out.end(), col_mlp_out.begin(), col_mlp_out.end());
    }
    std::vector<float> merged;
    merged.insert(merged.end(), all_row_out.begin(), all_row_out.end());
    merged.insert(merged.end(), all_col_out.begin(), all_col_out.end());
    merged.push_back(data.back());
    return joint_mlp_.forward_pass(merged);
}  

void lat_mlp::backprop(std::vector<float> data, std::vector<float> actual, int batch_size){
    joint_mlp_.backprop(data, actual, batch_size);
    // 0 to 28 * row_mlp_.out.size
    //28*row_mlp.out.size to 28*row_mlp.out.size + 28 * col_mlp.out.size 
    std::vector<float> merged_grad = joint_mlp_.input_grad_;
    int row_total = row_mlp_.layers_.back().output_size * 28;
    int col_total = col_mlp_.layers_.back().output_size * 28;
    std::vector<float> row_grad(merged_grad.begin(), merged_grad.begin() + row_total);
    std::vector<float> col_grad(merged_grad.begin() + row_total, merged_grad.begin() + row_total + col_total);
    for (int i = 0; i < 28; i++){
        std::vector<float> this_row_grad(row_grad.begin() + i * row_mlp_.layers_.back().output_size, row_grad.begin() + (i+1) * row_mlp_.layers_.back().output_size);
        for (float& g : this_row_grad) g /= 28.0f;
        row_mlp_.forward_pass(cached_rows_[i]);
        row_mlp_.backprop(this_row_grad);
        std::vector<float> this_col_grad(col_grad.begin() + i * col_mlp_.layers_.back().output_size, col_grad.begin() + (i+1) * col_mlp_.layers_.back().output_size);
        for (float& g : this_col_grad) g /= 28.0f;
        col_mlp_.forward_pass(cached_cols_[i]);
        col_mlp_.backprop(this_col_grad);
    }

}

void lat_mlp::update(float learning_rate){
    col_mlp_.update(learning_rate);
    row_mlp_.update(learning_rate);
    joint_mlp_.update(learning_rate);
}
