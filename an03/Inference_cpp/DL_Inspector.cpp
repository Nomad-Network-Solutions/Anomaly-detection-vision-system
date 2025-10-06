/**
 * @file DL_Inspector.cpp
 * @brief Main application for ONNX-based object detection and segmentation
 * @author Generated Code
 * @date 2025-08-13
 * 
 * This application provides a complete pipeline for:
 * - Loading ONNX models for object detection/segmentation
 * - Processing images from a specified directory
 * - Running inference and generating predictions
 * - Visualizing results with bounding boxes and masks
 * - Saving processed images with timing information
 * - Comprehensive error handling and logging
 */

//=============================================================================
// System Includes
//=============================================================================
#include "utils.h"
#include <iostream>
#include <chrono>

//=============================================================================
// Namespace Aliases
//=============================================================================
using namespace cv;
using namespace cv::dnn;
using namespace std;

//=============================================================================
// Platform-Specific Library Linking (Windows)
//=============================================================================
#ifdef _WIN32
#ifdef _DEBUG
#pragma comment(lib,"opencv_world470d.lib")
#pragma comment(lib,"onnxruntime.lib")
#pragma comment(lib,"onnxruntime_providers_shared.lib")
#else
#pragma comment(lib,"opencv_world470.lib")
#pragma comment(lib,"onnxruntime.lib")
#pragma comment(lib,"onnxruntime_providers_shared.lib")
#endif
#endif

//=============================================================================
// Configuration Constants
//=============================================================================

/// Enable debug output for local development
bool DEBUG_LOCALLY = true;

//=============================================================================
// Main Application Entry Point
//=============================================================================

/**
 * @brief Main function implementing the complete inference pipeline
 * @return 0 on success, -1 on error
 * 
 * This function:
 * 1. Loads the ONNX model and initializes the Inspector
 * 2. Sets up input/output directories and processing parameters
 * 3. Processes all images in the specified directory
 * 4. Runs inference on each image with comprehensive error handling
 * 5. Generates visualizations and saves results
 * 6. Provides detailed timing information for performance analysis
 */
int main() {
	try {
		//=====================================================================
		// Model Initialization Phase
		//=====================================================================
		
		std::string modelPath = "/home/keval/Projects/anomaly-vision/cpp/an03-seg-1024-20251004.onnx";  // ONNX model path
		auto start_model = std::chrono::high_resolution_clock::now();
		
		std::cout << "Initializing Inspector with model: " << modelPath << std::endl;
		Inspector inspector(modelPath, false);  // false = use CPU inference
		auto end_model = std::chrono::high_resolution_clock::now();
		
		Utils::ShowTimingInfo("Model loading", start_model, end_model);

		//=====================================================================
		// Directory Setup and Configuration
		//=====================================================================
		
		std::string folder_path = "*.*";        // Input image directory pattern
		std::string output_folder = "inference_images"; // Output directory for results

		// Create output directory if it doesn't exist
		if (!Utils::CreateDirectory(output_folder)) {
			std::cerr << "Failed to create output directory: " << output_folder << std::endl;
			return -1;
		}

		// Get image paths
		std::vector<cv::String> image_paths = Utils::GetImagePaths(folder_path);
		if (image_paths.empty()) {
			std::cout << "No images found in path: " << folder_path << std::endl;
			return -1;
		}

		// Generate colors for visualization (only red for now as in original)
		std::vector<cv::Scalar> color;
		for (int i = 0; i < 80; i++) {
			color.push_back(cv::Scalar(0, 0, 255)); // Red color
		}

		// Process each image
		for (const auto& image_path : image_paths) {
			try {
				auto start_total = std::chrono::high_resolution_clock::now();

				// Read image
				auto start_read = std::chrono::high_resolution_clock::now();
				cv::Mat img = cv::imread(image_path);
				auto end_read = std::chrono::high_resolution_clock::now();

				if (img.empty()) {
					std::cerr << "Failed to load: " << image_path << std::endl;
					continue;
				}

				cv::Mat image_copy = img.clone();

				// Predict
				std::vector<OutputParams> output;
				auto start_pred = std::chrono::high_resolution_clock::now();
				bool res = inspector.Predict(img, output);
				auto end_pred = std::chrono::high_resolution_clock::now();

				// Wrap single output vector in another vector for ProcessAnomalyData
				std::vector<std::vector<OutputParams>> batch_output = {output};
				ResultData resultData;
				resultData = inspector.ProcessAnomalyData(batch_output, ResultData{}, inspector._className);
				//print the result data 
				std::cout << "Processed Result Data: " << std::endl;
				std::cout << "Category: " << resultData.category << std::endl;
				std::cout << "Count: " << resultData.count << std::endl;
				for (const auto& anomaly : resultData.anomalies) {
					std::cout << "Anomaly Class: " << anomaly.className 
					          << ", Confidence: " << anomaly.confidence 
					          << ", Box: " << anomaly.box << std::endl;
				}
				

				


				std::cout << "Prediction success: " << std::boolalpha << res << std::endl;
				
				// Generate output path for this image
				std::string filename = cv::String(image_path).substr(cv::String(image_path).find_last_of("/\\") + 1);
				std::string output_path = output_folder + "/" + filename;
				
				if (DEBUG_LOCALLY)
				{
					// Draw predictions
					std::cout << "Starting drawing predictions..." << std::endl;
					auto start_draw = std::chrono::high_resolution_clock::now();
					inspector.DrawPred(img, output, inspector._className, color);
					auto end_draw = std::chrono::high_resolution_clock::now();
					std::cout << "Drawing completed." << std::endl;
					
					// Save the result image
					cv::imwrite(output_path, img);

					auto end_total = std::chrono::high_resolution_clock::now();

					// Show timing information
					std::cout << "Saved: " << output_path << std::endl;
					std::cout << "Timing (ms): ";
					Utils::ShowTimingInfo("Read", start_read, end_read);
					Utils::ShowTimingInfo("Predict", start_pred, end_pred);
					Utils::ShowTimingInfo("Draw", start_draw, end_draw);
					Utils::ShowTimingInfo("Total", start_total, end_total);
					std::cout << std::endl;

					// Display result (uncomment if you want to show images)
					// cv::namedWindow("merged", cv::WINDOW_NORMAL);
					// cv::imshow("merged", merged_image);
					// cv::waitKey(0); // Moved inside the commented block
				}
			}
			catch (const cv::Exception& e) {
				std::cerr << "OpenCV error while processing " << image_path << ": " << e.what() << std::endl;
				continue;
			}
			catch (const std::exception& e) {
				std::cerr << "Error while processing " << image_path << ": " << e.what() << std::endl;
				continue;
			}
		}

		return 0;
	}
	catch (const std::exception& e) {
		std::cerr << "Fatal error during initialization: " << e.what() << std::endl;
		return -1;
	}
	catch (...) {
		std::cerr << "Unknown fatal error occurred during initialization" << std::endl;
		return -1;
	}
}
