/**
 * @file inspector_methods.cpp
 * @brief Implementation of Inspector class methods for ONNX-based object detection and segmentation
 * @author Generated Code
 * @date 2025-08-13
 * 
 * This file contains the implementation of the Inspector class methods including:
 * - Mask processing and segmentation
 * - Batch prediction for multiple images
 * - Anomaly data processing
 * - Single image prediction
 */

#include "utils.h"
#include <iostream>
#include <algorithm>
#include <numeric>

using namespace Ort;

//=============================================================================
// Global Variables
//=============================================================================

/// Global variable to store processed anomaly data
std::vector<AnomalyData> outputData;

//=============================================================================
// Private Helper Methods
//=============================================================================

/**
 * @brief Extract and process mask from network output for instance segmentation
 * @param maskProposals Mask proposals from the network
 * @param maskProtos Mask prototypes from the network
 * @param output Output parameters to store the processed mask
 * @param maskParams Parameters for mask processing
 * 
 * This method processes the raw mask output from the neural network and generates
 * a binary mask for the detected object instance.
 */
void Inspector::GetMask2(const cv::Mat& maskProposals, const cv::Mat& maskProtos, 
                        OutputParams& output, const MaskParams& maskParams) {
    
    // Extract mask processing parameters
    int net_width = maskParams.netWidth;
    int net_height = maskParams.netHeight;
    int seg_channels = maskProtos.size[1];
    int seg_height = maskProtos.size[2];
    int seg_width = maskProtos.size[3];
    float mask_threshold = maskParams.maskThreshold;
    cv::Vec4f params = maskParams.params;
    cv::Size src_img_shape = maskParams.srcImgShape;

    cv::Rect temp_rect = output.box;
    
    // Calculate crop region for mask processing
    int rang_x = floor((temp_rect.x * params[0] + params[2]) / net_width * seg_width);
    int rang_y = floor((temp_rect.y * params[1] + params[3]) / net_height * seg_height);
    int rang_w = ceil(((temp_rect.x + temp_rect.width) * params[0] + params[2]) / net_width * seg_width) - rang_x;
    int rang_h = ceil(((temp_rect.y + temp_rect.height) * params[1] + params[3]) / net_height * seg_height) - rang_y;

    // Prevent errors with small rectangles
    rang_w = MAX(rang_w, 1);
    rang_h = MAX(rang_h, 1);
    
    // Boundary checks for width
    if (rang_x + rang_w > seg_width) {
        if (seg_width - rang_x > 0)
            rang_w = seg_width - rang_x;
        else
            rang_x -= 1;
    }
    
    // Boundary checks for height
    if (rang_y + rang_h > seg_height) {
        if (seg_height - rang_y > 0)
            rang_h = seg_height - rang_y;
        else
            rang_y -= 1;
    }

    // Define ROI ranges for cropping
    std::vector<cv::Range> roi_rangs;
    roi_rangs.push_back(cv::Range(0, 1));                          // Batch dimension
    roi_rangs.push_back(cv::Range::all());                         // Channel dimension
    roi_rangs.push_back(cv::Range(rang_y, rang_h + rang_y));      // Height range
    roi_rangs.push_back(cv::Range(rang_x, rang_w + rang_x));      // Width range

    // Crop and reshape mask prototypes
    cv::Mat temp_mask_protos = maskProtos(roi_rangs).clone();
    cv::Mat protos = temp_mask_protos.reshape(0, { seg_channels, rang_w * rang_h });
    
    // Matrix multiplication to get mask features
    cv::Mat matmul_res = (maskProposals * protos).t();
    cv::Mat masks_feature = matmul_res.reshape(1, { rang_h, rang_w });
    cv::Mat dest, mask;

    // Apply sigmoid activation
    cv::exp(-masks_feature, dest);
    dest = 1.0 / (1.0 + dest);

    // Calculate final mask position
    int left = floor((net_width / seg_width * rang_x - params[2]) / params[0]);
    int top = floor((net_height / seg_height * rang_y - params[3]) / params[1]);
    int width = ceil(net_width / seg_width * rang_w / params[0]);
    int height = ceil(net_height / seg_height * rang_h / params[1]);

    // Resize mask to target size
    resize(dest, mask, cv::Size(width, height), cv::INTER_NEAREST);
    
    // Apply mask region and threshold
    cv::Rect mask_rect = temp_rect - cv::Point(left, top);
    mask_rect &= cv::Rect(0, 0, width, height);
    mask = mask(mask_rect) > mask_threshold;
    
    // Final resize if needed
    if (mask.rows != temp_rect.height || mask.cols != temp_rect.width) {
        resize(mask, mask, temp_rect.size(), cv::INTER_NEAREST);
    }
    
    output.boxMask = mask;
}

//=============================================================================
// Public Methods
//=============================================================================

/**
 * @brief Perform batch prediction on multiple images
 * @param srcImgs Vector of input images to process
 * @param output Vector to store detection results for each image
 * @return true if prediction successful, false otherwise
 * 
 * This method processes multiple images in a single batch, which is more efficient
 * than processing images individually. It handles preprocessing, inference, and
 * post-processing including NMS and mask generation.
 */
bool Inspector::BatchPredict(std::vector<cv::Mat>& srcImgs, std::vector<std::vector<OutputParams>>& output) {
    std::vector<cv::Vec4d> params;
    std::vector<cv::Mat> input_images;
    cv::Size input_size(_netWidth, _netHeight);
    
    // =========================================================================
    // Preprocessing Phase
    // =========================================================================
    PreProcessing(srcImgs, input_images, params);
    cv::Mat blob = cv::dnn::blobFromImages(input_images, 1 / 255.0, input_size, cv::Scalar(0, 0, 0), true, false);
    
    // =========================================================================
    // Inference Phase
    // =========================================================================
    int64_t input_tensor_length = VectorProduct(_inputTensorShape);
    std::vector<Ort::Value> input_tensors;
    std::vector<Ort::Value> output_tensors;
    
    // Create input tensor
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        _OrtMemoryInfo, 
        (float*)blob.data, 
        input_tensor_length, 
        _inputTensorShape.data(), 
        _inputTensorShape.size()
    ));
    
    // Run inference
    output_tensors = _OrtSession->Run(
        Ort::RunOptions{ nullptr },
        _inputNodeNames.data(),
        input_tensors.data(),
        _inputNodeNames.size(),
        _outputNodeNames.data(),
        _outputNodeNames.size()
    );
    
    std::cout << "Inference completed" << std::endl;
    
    // =========================================================================
    // Post-processing Phase
    // =========================================================================
    float* all_data = output_tensors[0].GetTensorMutableData<float>();
    _outputTensorShape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    _outputMaskTensorShape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
    
    // Calculate tensor dimensions
    std::vector<int> mask_protos_shape = { 
        1, 
        (int)_outputMaskTensorShape[1], 
        (int)_outputMaskTensorShape[2], 
        (int)_outputMaskTensorShape[3] 
    };
    int mask_protos_length = VectorProduct(mask_protos_shape);
    int64_t one_output_length = VectorProduct(_outputTensorShape) / _outputTensorShape[0];
    int net_width = (int)_outputTensorShape[1];
    int socre_array_length = net_width - 4 - _outputMaskTensorShape[1];
    
    // Process each image in the batch
    for (int img_index = 0; img_index < srcImgs.size(); ++img_index) {
        cv::Mat output0 = cv::Mat(cv::Size((int)_outputTensorShape[2], (int)_outputTensorShape[1]), CV_32F, all_data).t();
        all_data += one_output_length;
        
        float* pdata = (float*)output0.data;
        int rows = output0.rows;
        
        // Containers for detection results
        std::vector<int> class_ids;
        std::vector<float> confidences;
        std::vector<cv::Rect> boxes;
        std::vector<std::vector<float>> picked_proposals;
        
        // Parse detection results
        for (int r = 0; r < rows; ++r) {
            cv::Mat scores(1, socre_array_length, CV_32F, pdata + 4);
            cv::Point classIdPoint;
            double max_class_socre;
            minMaxLoc(scores, 0, &max_class_socre, 0, &classIdPoint);
            max_class_socre = (float)max_class_socre;
            
            if (max_class_socre >= _classThreshold) {
                // Extract mask proposal
                std::vector<float> temp_proto(pdata + 4 + socre_array_length, pdata + net_width);
                picked_proposals.push_back(temp_proto);
                
                // Extract bounding box coordinates [x, y, w, h]
                float x = (pdata[0] - params[img_index][2]) / params[img_index][0];
                float y = (pdata[1] - params[img_index][3]) / params[img_index][1];
                float w = pdata[2] / params[img_index][0];
                float h = pdata[3] / params[img_index][1];
                
                // Convert to top-left corner format
                int left = MAX(int(x - 0.5 * w + 0.5), 0);
                int top = MAX(int(y - 0.5 * h + 0.5), 0);
                
                class_ids.push_back(classIdPoint.x);
                confidences.push_back(max_class_socre);
                boxes.push_back(cv::Rect(left, top, int(w + 0.5), int(h + 0.5)));
            }
            pdata += net_width;
        }

        // Apply Non-Maximum Suppression
        std::vector<int> nms_result;
        cv::dnn::NMSBoxes(boxes, confidences, _classThreshold, _nmsThreshold, nms_result);
        
        // Prepare final results
        std::vector<std::vector<float>> temp_mask_proposals;
        cv::Rect holeImgRect(0, 0, srcImgs[img_index].cols, srcImgs[img_index].rows);
        std::vector<OutputParams> temp_output;
        
        for (int i = 0; i < nms_result.size(); ++i) {
            int idx = nms_result[i];
            OutputParams result;
            result.id = class_ids[idx];
            result.confidence = confidences[idx];
            result.box = boxes[idx] & holeImgRect;
            
            if (result.box.area() < 1)
                continue;
                
            temp_mask_proposals.push_back(picked_proposals[idx]);
            temp_output.push_back(result);
        }

        // Generate masks for detected objects
        MaskParams mask_params;
        mask_params.params = params[img_index];
        mask_params.srcImgShape = srcImgs[img_index].size();
        mask_params.netHeight = _netHeight;
        mask_params.netWidth = _netWidth;
        mask_params.maskThreshold = _maskThreshold;
        
        cv::Mat mask_protos = cv::Mat(
            mask_protos_shape, 
            CV_32F, 
            output_tensors[1].GetTensorMutableData<float>() + img_index * mask_protos_length
        );
        
        for (int i = 0; i < temp_mask_proposals.size(); ++i) {
            GetMask2(cv::Mat(temp_mask_proposals[i]).t(), mask_protos, temp_output[i], mask_params);
            
            // Extract contours from the binary mask
            if (!temp_output[i].boxMask.empty()) {
                std::vector<std::vector<cv::Point>> contours;
                std::vector<cv::Vec4i> hierarchy;
                
                // Find contours in the binary mask
                cv::findContours(temp_output[i].boxMask.clone(), contours, hierarchy, 
                                cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                
                // Store contours and calculate area
                if (!contours.empty()) {
                    // Convert contours to absolute coordinates (add bounding box offset)
                    for (auto& contour : contours) {
                        for (auto& point : contour) {
                            point.x += temp_output[i].box.x;
                            point.y += temp_output[i].box.y;
                        }
                    }
                    
                    temp_output[i].contours = contours;
                    
                    // Calculate and store the area of the largest contour
                    double maxArea = 0.0;
                    for (const auto& contour : contours) {
                        double area = cv::contourArea(contour);
                        if (area > maxArea) {
                            maxArea = area;
                        }
                    }
                    temp_output[i].contourArea = maxArea;
                }
            }
        }

        output.push_back(temp_output);
    }

    return !output.empty();
}

/**
 * @brief Process detection outputs and convert to anomaly data format
 * @param outputs Vector of detection results from multiple images
 * @param classNames Vector of class names for label mapping
 * @return Vector of processed anomaly data
 * 
 * This method converts raw detection outputs into a structured anomaly data format
 * that can be used for further analysis and reporting.
 */
ResultData Inspector::ProcessAnomalyData(
    std::vector<std::vector<OutputParams>> outputs, 
    ResultData resultData,
    const std::vector<std::string>& classNames) {
    
    outputData.clear(); // Clear previous data
    int count = 0;
    ResultData result;
    for (const auto& output : outputs) {
        if (!output.empty()) {
            AnomalyData anomalydata;
            count++;
            anomalydata.count = count;
            anomalydata.confidence = output[0].confidence;
            // Map class ID to class name
            if (output[0].id >= 0 && output[0].id < classNames.size()) {
                anomalydata.className = classNames[output[0].id];
            } else {
                anomalydata.className = "UNKNOWN";
            }
            anomalydata.box = output[0].box;
            anomalydata.contours = output[0].contours;  // Copy contours from OutputParams
            anomalydata.contourArea = output[0].contourArea;  // Copy contour area
            outputData.push_back(anomalydata);
        }
    }
    result.count = count;
    if (count > 0) {
        result.category = "NG"; // Set category based on first anomaly
    } else {
        result.category = "OK"; // Set category to OK if no anomalies found
    }
    result.anomalies = outputData;
    return result;
}

/**
 * @brief Perform prediction on a single image
 * @param srcImg Input image for prediction
 * @param output Vector to store detection results
 * @return true if prediction successful, false otherwise
 * 
 * This is a convenience method that wraps BatchPredict for single image processing.
 * It's recommended to use BatchPredict directly for better performance when
 * processing multiple images.
 */
bool Inspector::Predict(cv::Mat& srcImg, std::vector<OutputParams>& output) {
    std::vector<cv::Mat> input_data = { srcImg };
    std::vector<std::vector<OutputParams>> temp_output;
    
    if (BatchPredict(input_data, temp_output)) {
        output = temp_output[0];
        std::cout << std::endl << "Single image inference completed" << std::endl;
        return true;
    } else {
        std::cerr << "Prediction failed for single image" << std::endl;
        return false;
    }
}
