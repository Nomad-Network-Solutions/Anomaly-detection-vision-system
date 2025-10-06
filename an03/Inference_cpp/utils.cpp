/**
 * @file utils.cpp
 * @brief Implementation of utility functions and Inspector class methods
 * @author Generated Code
 * @date 2025-08-13
 * 
 * This file contains:
 * - Utility functions for file operations and image processing
 * - Inspector class constructor, destructor, and core methods
 * - Model loading and initialization functions
 * - Image preprocessing and visualization functions
 */

#include "utils.h"
#include <iostream>
#include <random>
#include <filesystem>

using namespace Ort;

//=============================================================================
// Utils Namespace Implementation
//=============================================================================

namespace Utils {

/**
 * @brief Create a directory if it doesn't exist
 */
bool CreateDirectory(const std::string& dirPath) {
    if (ACCESS(dirPath.c_str(), 0) == -1) {
        return MKDIR(dirPath.c_str()) == 0;
    }
    return true; // Directory already exists
}

/**
 * @brief Check if a file exists
 */
bool FileExists(const std::string& filePath) {
    return ACCESS(filePath.c_str(), 0) == 0;
}

/**
 * @brief Extract filename from full path
 */
std::string GetFileName(const std::string& filePath) {
    size_t lastSlash = filePath.find_last_of("/\\");
    if (lastSlash == std::string::npos) {
        return filePath;
    }
    return filePath.substr(lastSlash + 1);
}

std::vector<cv::Scalar> GenerateRandomColors(int count) {
    std::vector<cv::Scalar> colors;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, 255);
    
    for (int i = 0; i < count; i++) {
        int b = dis(gen);
        int g = dis(gen);
        int r = dis(gen);
        colors.push_back(cv::Scalar(b, g, r));
    }
    return colors;
}

void ShowTimingInfo(const std::string& operation, 
                   std::chrono::high_resolution_clock::time_point start, 
                   std::chrono::high_resolution_clock::time_point end) {
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << operation << ": " << duration << " ms" << std::endl;
}

std::vector<cv::String> GetImagePaths(const std::string& folderPath) {
    std::vector<cv::String> imagePaths;
    cv::glob(folderPath, imagePaths);
    return imagePaths;
}

cv::Mat CreateMergedImage(const cv::Mat& original, const cv::Mat& processed) {
    cv::Mat merged;
    cv::hconcat(original, processed, merged);
    return merged;
}

} // namespace Utils


// Inspector class implementation

Inspector::Inspector(const std::string& modelPath, bool isCuda)
    : _OrtMemoryInfo(Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeCPUOutput)) {
    _modelPath = modelPath;
    _isCuda = true;
    
    if (!ReadModel(modelPath, isCuda)) {
        std::cerr << "Failed to load model from path: " << _modelPath << std::endl;
    } else {
        std::cout << "Loaded model successfully" << std::endl;
    }
}

Inspector::~Inspector() {
    if (_OrtSession != nullptr) {
        delete _OrtSession;
    }
}

void Inspector::DrawRotatedBox(cv::Mat& srcImg, cv::RotatedRect box, cv::Scalar color, int thickness) {
    cv::Point2f p[4];
    box.points(p);
    for (int l = 0; l < 4; ++l) {
        line(srcImg, p[l], p[(l + 1) % 4], color, thickness, 8);
    }
}

void Inspector::DrawPred(cv::Mat& img, std::vector<OutputParams> result, 
                        std::vector<std::string> classNames, std::vector<cv::Scalar> color, bool isVideo) {
    cv::Mat mask = img.clone();
    for (int i = 0; i < result.size(); i++) {
        int left = 0, top = 0;
        
        if (result[i].box.area() > 0) {
            rectangle(img, result[i].box, color[result[i].id], 2, 8);
            left = result[i].box.x;
            top = result[i].box.y;
        }
        if (result[i].rotatedBox.size.width * result[i].rotatedBox.size.height > 0) {
            DrawRotatedBox(img, result[i].rotatedBox, color[result[i].id], 2);
            left = result[i].rotatedBox.center.x;
            top = result[i].rotatedBox.center.y;
        }
        if (result[i].boxMask.rows && result[i].boxMask.cols > 0) {
            mask(result[i].box).setTo(color[result[i].id], result[i].boxMask);
        }
        
        std::string label = classNames[result[i].id] + ":" + std::to_string(result[i].confidence);
        int baseLine;
        cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        top = MAX(top, labelSize.height);
        putText(img, label, cv::Point(left, top), cv::FONT_HERSHEY_SIMPLEX, 1, color[result[i].id], 2);
    }
    cv::addWeighted(img, 0.5, mask, 0.5, 0, img); // add mask to src
    // cv::imwrite("output.jpg", img); // Comment out to avoid overwriting
    if (!isVideo) {
        // cv::waitKey(); // Removed - this was causing the hang
    }
}

bool Inspector::CheckModelPath(const std::string& modelPath) {
    if (!Utils::FileExists(modelPath)) {
        std::cout << "Model path does not exist, please check: " << modelPath << std::endl;
        return false;
    }
    return true;
}

void Inspector::LetterBox(const cv::Mat& image, cv::Mat& outImage, cv::Vec4d& params, const cv::Size& newShape,
    bool autoShape, bool scaleFill, bool scaleUp, int stride, const cv::Scalar& color) {
    
    if (false) {
        int maxLen = MAX(image.rows, image.cols);
        outImage = cv::Mat::zeros(cv::Size(maxLen, maxLen), CV_8UC3);
        image.copyTo(outImage(cv::Rect(0, 0, image.cols, image.rows)));
        params[0] = 1;
        params[1] = 1;
        params[3] = 0;
        params[2] = 0;
    }

    cv::Size shape = image.size();
    float r = std::min((float)newShape.height / (float)shape.height,
        (float)newShape.width / (float)shape.width);
    if (!scaleUp)
        r = std::min(r, 1.0f);

    float ratio[2]{ r, r };
    int new_un_pad[2] = { (int)std::round((float)shape.width * r),(int)std::round((float)shape.height * r) };

    auto dw = (float)(newShape.width - new_un_pad[0]);
    auto dh = (float)(newShape.height - new_un_pad[1]);

    if (autoShape) {
        dw = (float)((int)dw % stride);
        dh = (float)((int)dh % stride);
    } else if (scaleFill) {
        dw = 0.0f;
        dh = 0.0f;
        new_un_pad[0] = newShape.width;
        new_un_pad[1] = newShape.height;
        ratio[0] = (float)newShape.width / (float)shape.width;
        ratio[1] = (float)newShape.height / (float)shape.height;
    }

    dw /= 2.0f;
    dh /= 2.0f;

    if (shape.width != new_un_pad[0] && shape.height != new_un_pad[1]) {
        cv::resize(image, outImage, cv::Size(new_un_pad[0], new_un_pad[1]));
    } else {
        outImage = image.clone();
    }

    int top = int(std::round(dh - 0.1f));
    int bottom = int(std::round(dh + 0.1f));
    int left = int(std::round(dw - 0.1f));
    int right = int(std::round(dw + 0.1f));
    params[0] = ratio[0];
    params[1] = ratio[1];
    params[2] = left;
    params[3] = top;
    cv::copyMakeBorder(outImage, outImage, top, bottom, left, right, cv::BORDER_CONSTANT, color);
}

int Inspector::PreProcessing(const std::vector<cv::Mat>& srcImgs, std::vector<cv::Mat>& outSrcImgs, std::vector<cv::Vec4d>& params) {
    outSrcImgs.clear();
    cv::Size input_size = cv::Size(_netWidth, _netHeight);
    for (int i = 0; i < srcImgs.size(); ++i) {
        cv::Mat temp_img = srcImgs[i];
        cv::Vec4d temp_param = { 1,1,0,0 };
        if (temp_img.size() != input_size) {
            cv::Mat borderImg;
            LetterBox(temp_img, borderImg, temp_param, input_size, false, false, true, 32);
            outSrcImgs.push_back(borderImg);
            params.push_back(temp_param);
        } else {
            outSrcImgs.push_back(temp_img);
            params.push_back(temp_param);
        }
    }

    int lack_num = srcImgs.size() % _batchSize;
    if (lack_num != 0) {
        for (int i = 0; i < lack_num; ++i) {
            cv::Mat temp_img = cv::Mat::zeros(input_size, CV_8UC3);
            cv::Vec4d temp_param = { 1,1,0,0 };
            outSrcImgs.push_back(temp_img);
            params.push_back(temp_param);
        }
    }
    return 0;
}
