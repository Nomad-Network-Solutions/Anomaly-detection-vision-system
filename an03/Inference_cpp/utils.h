/**
 * @file utils.h
 * @brief Header file for ONNX-based object detection and segmentation utilities
 * @author Generated Code
 * @date 2025-08-13
 * 
 * This header file contains:
 * - Structure definitions for detection outputs and configurations
 * - Inspector class for ONNX model inference
 * - Utility functions for image processing and file operations
 * - Cross-platform compatibility definitions
 */

#pragma once

//=============================================================================
// System Includes
//=============================================================================
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/highgui.hpp>
#include <onnxruntime/onnxruntime_cxx_api.h>

//=============================================================================
// Standard Library Includes
//=============================================================================
#include <vector>
#include <string>
#include <memory>
#include <numeric>
#include <chrono>
#include <iostream>
#include <algorithm>

//=============================================================================
// Platform-Specific Definitions
//=============================================================================
#ifdef _WIN32
    #include <direct.h>
    #include <io.h>
    #define ACCESS _access
    #define MKDIR(dir) _mkdir(dir)
#else
    #include <unistd.h>
    #include <sys/stat.h>
    #define ACCESS access
    #define MKDIR(dir) mkdir(dir, 0755)
#endif

//=============================================================================
// Namespace Aliases
//=============================================================================
using namespace cv;
using namespace std;

//=============================================================================
// Structure Definitions
//=============================================================================

/**
 * @brief Structure representing a pose keypoint with coordinates and confidence
 */
struct PoseKeyPoint {
    float x = 0;            ///< X coordinate of the keypoint
    float y = 0;            ///< Y coordinate of the keypoint
    float confidence = 0;   ///< Confidence score of the keypoint detection
};

/**
 * @brief Structure for storing anomaly detection data
 */
struct AnomalyData {
    int count;                                      ///< Sequential count of detected anomalies
    float confidence;                               ///< Confidence score of the detection
    string className;                               ///< Name of the detected class
    cv::Rect box;                                  ///< Bounding box of the detected anomaly
    std::vector<std::vector<cv::Point>> contours;  ///< Contour polygons for the detected region
    double contourArea;                            ///< Area of the contour in pixels
};

struct ResultData {
    string category;
    int count;
    std::vector<AnomalyData> anomalies; 
};

/**
 * @brief Structure for storing detection output parameters
 */
struct OutputParams {
    int id;                                      ///< Result class ID
    float confidence;                           ///< Result confidence score
    cv::Rect box;                              ///< Bounding rectangle
    cv::RotatedRect rotatedBox;                ///< Oriented bounding box (OBB)
    cv::Mat boxMask;                           ///< Binary mask for the detected region
    std::vector<std::vector<cv::Point>> contours; ///< Contours extracted from the mask
    double contourArea = 0.0;                  ///< Area of the largest contour
    std::vector<PoseKeyPoint> keyPoints;       ///< Pose keypoints (if applicable)
};

/**
 * @brief Structure for mask processing parameters
 */
struct MaskParams {
    int netWidth = 0;                          ///< Network input width (set dynamically)
    int netHeight = 0;                         ///< Network input height (set dynamically)
    float maskThreshold = 0.5;                 ///< Threshold for mask binarization
    cv::Size srcImgShape;                      ///< Source image dimensions
    cv::Vec4d params;                          ///< Transformation parameters
};

//=============================================================================
// Main Inspector Class Declaration
//=============================================================================

/**
 * @brief Main class for ONNX-based object detection and segmentation
 * 
 * This class provides a complete pipeline for:
 * - Loading ONNX models
 * - Preprocessing images
 * - Running inference
 * - Post-processing results including NMS and mask generation
 * - Visualization and output formatting
 */
class Inspector {
public:
    //=========================================================================
    // Constructor & Destructor
    //=========================================================================
    
    /**
     * @brief Constructor for Inspector class
     * @param modelPath Path to the ONNX model file
     * @param isCuda Whether to use CUDA acceleration (default: false)
     */
    Inspector(const std::string& modelPath, bool isCuda = false);
    
    /**
     * @brief Destructor
     */
    ~Inspector();

    //=========================================================================
    // Utility Template Functions
    //=========================================================================
    
    /**
     * @brief Calculate the product of all elements in a vector
     * @tparam T Numeric type
     * @param v Input vector
     * @return Product of all elements
     */
    template <typename T>
    T VectorProduct(const std::vector<T>& v) {
        return std::accumulate(v.begin(), v.end(), 1, std::multiplies<T>());
    }

    //=========================================================================
    // Main Prediction Functions
    //=========================================================================
    
    /**
     * @brief Perform prediction on a single image
     * @param srcImg Input image
     * @param output Vector to store detection results
     * @return true if successful, false otherwise
     */
    bool Predict(cv::Mat& srcImg, std::vector<OutputParams>& output);
    
    /**
     * @brief Perform batch prediction on multiple images
     * @param srcImgs Vector of input images
     * @param output Vector to store detection results for each image
     * @return true if successful, false otherwise
     */
    bool BatchPredict(std::vector<cv::Mat>& srcImgs, std::vector<std::vector<OutputParams>>& output);

    //=========================================================================
    // Visualization Functions
    //=========================================================================
    
    /**
     * @brief Draw a rotated bounding box on an image
     * @param srcImg Target image
     * @param box Rotated rectangle to draw
     * @param color Color for the box
     * @param thickness Line thickness
     */
    void DrawRotatedBox(cv::Mat& srcImg, cv::RotatedRect box, cv::Scalar color, int thickness);
    
    /**
     * @brief Draw prediction results on an image
     * @param img Target image
     * @param result Detection results
     * @param classNames Vector of class names
     * @param color Vector of colors for each class
     * @param isVideo Whether this is for video processing
     */
    void DrawPred(cv::Mat& img, std::vector<OutputParams> result, 
                  std::vector<std::string> classNames, std::vector<cv::Scalar> color, bool isVideo = false);

    //=========================================================================
    // Mask Processing Functions
    //=========================================================================
    
    /**
     * @brief Generate mask for detected objects
     * @param maskProposals Mask proposals from network
     * @param maskProtos Mask prototypes from network
     * @param output Output parameters to store the mask
     * @param maskParams Parameters for mask processing
     */
    void GetMask2(const cv::Mat& maskProposals, const cv::Mat& maskProtos, 
                  OutputParams& output, const MaskParams& maskParams);
    
    /**
     * @brief Process detection outputs into anomaly data format
     * @param outputs Vector of detection results from multiple images
     * @param classNames Vector of class names for mapping
     * @return Vector of processed anomaly data
     */
    ResultData ProcessAnomalyData(std::vector<std::vector<OutputParams>> outputs, ResultData resultData, const std::vector<std::string>& classNames);

    //=========================================================================
    // Public Configuration
    //=========================================================================
    
    /// Class names for detection (can be modified by user)
    std::vector<std::string> _className = {"Head-Crack"};

private:
    //=========================================================================
    // ONNX Runtime Components
    //=========================================================================
    
    bool _isCuda = false;                      ///< CUDA acceleration flag
    std::string _modelPath;                    ///< Path to the ONNX model
    Ort::SessionOptions _OrtSessionOptions;   ///< ONNX session options
    Ort::Session* _OrtSession = nullptr;      ///< ONNX runtime session
    Ort::MemoryInfo _OrtMemoryInfo;           ///< Memory info for tensors
    Ort::Env _OrtEnv;                         ///< ONNX runtime environment

    //=========================================================================
    // Model Node Information
    //=========================================================================
    
    #if ORT_API_VERSION < ORT_OLD_VISON
        char* _inputName, * _output_name0, * _output_name1;
    #else
        std::shared_ptr<char> _inputName, _output_name0, _output_name1;
    #endif

    std::vector<char*> _inputNodeNames;       ///< Input node names
    std::vector<char*> _outputNodeNames;      ///< Output node names

    size_t _inputNodesNum = 0;                ///< Input node count
    size_t _outputNodesNum = 0;               ///< Output node count

    ONNXTensorElementDataType _inputNodeDataType;   ///< Input tensor data type
    ONNXTensorElementDataType _outputNodeDataType;  ///< Output tensor data type
    std::vector<int64_t> _inputTensorShape;         ///< Input tensor shape
    std::vector<int64_t> _outputTensorShape;        ///< Output tensor shape
    std::vector<int64_t> _outputMaskTensorShape;    ///< Output mask tensor shape

    //=========================================================================
    // Network Configuration Parameters
    //=========================================================================
    
    int _netWidth = 1024;                       ///< Network input width (dynamic, read from model)
    int _netHeight = 1024;                      ///< Network input height (dynamic, read from model)
    int _batchSize = 1;                         ///< Batch size for inference
    bool _isDynamicShape = false;               ///< Dynamic shape support flag
    float _classThreshold = 0.2;                ///< Classification threshold
    float _nmsThreshold = 0.45;                 ///< Non-maximum suppression threshold
    float _maskThreshold = 0.5;                 ///< Mask threshold for segmentation

    //=========================================================================
    // Private Helper Functions
    //=========================================================================
    
    /**
     * @brief Check if model path exists and is valid
     * @param modelPath Path to the model file
     * @return true if valid, false otherwise
     */
    bool CheckModelPath(const std::string& modelPath);
    
    /**
     * @brief Load and initialize the ONNX model
     * @param modelPath Path to the model file
     * @param isCuda Whether to use CUDA
     * @param cudaID CUDA device ID
     * @param warmUp Whether to perform warmup inference
     * @return true if successful, false otherwise
     */
    bool ReadModel(const std::string& modelPath, bool isCuda = false, int cudaID = 0, bool warmUp = true);
    
    /**
     * @brief Apply letterbox transformation to maintain aspect ratio
     * @param image Input image
     * @param outImage Output transformed image
     * @param params Transformation parameters
     * @param newShape Target shape
     * @param autoShape Auto shape adjustment
     * @param scaleFill Scale to fill
     * @param scaleUp Allow scaling up
     * @param stride Stride alignment
     * @param color Padding color
     */
    void LetterBox(const cv::Mat& image, cv::Mat& outImage, cv::Vec4d& params, const cv::Size& newShape,
                   bool autoShape = false, bool scaleFill = false, bool scaleUp = true, int stride = 32, 
                   const cv::Scalar& color = cv::Scalar(114, 114, 114));
    
    /**
     * @brief Preprocess images for batch inference
     * @param srcImgs Input images
     * @param outSrcImgs Output preprocessed images
     * @param params Transformation parameters for each image
     * @return Number of successfully processed images
     */
    int PreProcessing(const std::vector<cv::Mat>& srcImgs, std::vector<cv::Mat>& outSrcImgs, std::vector<cv::Vec4d>& params);
};

//=============================================================================
// Utility Functions Namespace
//=============================================================================

/**
 * @brief Namespace containing utility functions for file operations and image processing
 */
namespace Utils {
    
    //=========================================================================
    // File and Directory Utilities
    //=========================================================================
    
    /**
     * @brief Create a directory (cross-platform)
     * @param dirPath Path to the directory to create
     * @return true if successful or already exists, false otherwise
     */
    bool CreateDirectory(const std::string& dirPath);
    
    /**
     * @brief Check if a file exists
     * @param filePath Path to the file
     * @return true if file exists, false otherwise
     */
    bool FileExists(const std::string& filePath);
    
    /**
     * @brief Extract filename from full path
     * @param filePath Full path to the file
     * @return Filename without path
     */
    std::string GetFileName(const std::string& filePath);
    
    //=========================================================================
    // Image Processing Utilities
    //=========================================================================
    
    /**
     * @brief Generate random colors for visualization
     * @param count Number of colors to generate
     * @return Vector of random colors
     */
    std::vector<cv::Scalar> GenerateRandomColors(int count);
    
    /**
     * @brief Display timing information for performance monitoring
     * @param operation Name of the operation
     * @param start Start time point
     * @param end End time point
     */
    void ShowTimingInfo(const std::string& operation, 
                       std::chrono::high_resolution_clock::time_point start, 
                       std::chrono::high_resolution_clock::time_point end);
    
    //=========================================================================
    // Batch Processing Utilities
    //=========================================================================
    
    /**
     * @brief Get all image file paths from a directory
     * @param folderPath Path to the folder containing images
     * @return Vector of image file paths
     */
    std::vector<cv::String> GetImagePaths(const std::string& folderPath);
    
    /**
     * @brief Create a side-by-side merged image
     * @param original Original image
     * @param processed Processed image with predictions
     * @return Horizontally concatenated image
     */
    cv::Mat CreateMergedImage(const cv::Mat& original, const cv::Mat& processed);
}
