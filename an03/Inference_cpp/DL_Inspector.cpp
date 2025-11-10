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
#include <iomanip>
#include <chrono>
#include <string>
#include <algorithm>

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
		
		std::string modelPath = "an03-seg-1024-20251004.onnx";  // ONNX model path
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

			// Extract filename early for logging
			std::string filename = cv::String(image_path).substr(cv::String(image_path).find_last_of("/\\") + 1);

			// Predict
			std::vector<OutputParams> output;
			auto start_pred = std::chrono::high_resolution_clock::now();
			bool res = inspector.Predict(img, output);
			auto end_pred = std::chrono::high_resolution_clock::now();				// Wrap single output vector in another vector for ProcessAnomalyData
				std::vector<std::vector<OutputParams>> batch_output = {output};
				ResultData resultData;
				resultData = inspector.ProcessAnomalyData(batch_output, ResultData{}, inspector._className);
				
				// ============================================================
				// Print comprehensive result data
				// ============================================================
				std::cout << "\n" << std::string(70, '=') << std::endl;
				std::cout << "RESULT DATA SUMMARY FOR: " << filename << std::endl;
				std::cout << std::string(70, '=') << std::endl;
				
				std::cout << "Category:        " << resultData.category 
				          << " (" << (resultData.category == "OK" ? "No defects" : "Defects detected") << ")" << std::endl;
				std::cout << "Total Anomalies: " << resultData.count << std::endl;
				std::cout << std::string(70, '-') << std::endl;
				
				if (resultData.anomalies.empty()) {
					std::cout << "No anomalies detected - Image is OK" << std::endl;
				} else {
					for (size_t i = 0; i < resultData.anomalies.size(); ++i) {
						const auto& anomaly = resultData.anomalies[i];
						
						std::cout << "\n[ANOMALY #" << anomaly.count << "]" << std::endl;
						std::cout << "  Class:          " << anomaly.className << std::endl;
						std::cout << "  Confidence:     " << std::fixed << std::setprecision(4) 
						          << (anomaly.confidence * 100.0f) << "%" << std::endl;
						
						// Bounding Box Information
						std::cout << "  Bounding Box:   [x=" << anomaly.box.x 
						          << ", y=" << anomaly.box.y 
						          << ", w=" << anomaly.box.width 
						          << ", h=" << anomaly.box.height << "]" << std::endl;
						std::cout << "  Box Area:       " << anomaly.box.area() << " pixels" << std::endl;
						
						// Contour Information
						std::cout << "  Contours:       " << anomaly.contours.size() << " contour(s) detected" << std::endl;
						std::cout << "  Total Area:     " << std::fixed << std::setprecision(2) 
						          << anomaly.contourArea << " pixels²" << std::endl;
						
						// Detailed contour breakdown
						if (!anomaly.contours.empty()) {
							double totalPerimeter = 0.0;
							for (size_t c = 0; c < anomaly.contours.size(); ++c) {
								const auto& contour = anomaly.contours[c];
								double area = cv::contourArea(contour);
								double perimeter = cv::arcLength(contour, true);
								totalPerimeter += perimeter;
								
								// Calculate shape properties
								double compactness = (area > 0) ? (4 * CV_PI * area) / (perimeter * perimeter) : 0.0;
								
								// Get bounding rect for this contour
								cv::Rect cBoundRect = cv::boundingRect(contour);
								
								std::cout << "    Contour[" << c << "]: " << contour.size() << " points, "
								          << "Area=" << std::fixed << std::setprecision(2) << area << " px², "
								          << "Perimeter=" << std::fixed << std::setprecision(2) << perimeter << " px" << std::endl;
								std::cout << "              Compactness=" << std::fixed << std::setprecision(3) << compactness 
								          << " (1.0=perfect circle)" << std::endl;
								std::cout << "              BoundRect=[x=" << cBoundRect.x << ", y=" << cBoundRect.y 
								          << ", w=" << cBoundRect.width << ", h=" << cBoundRect.height << "]" << std::endl;
								
								// Show first few points as sample
								if (contour.size() > 0) {
									std::cout << "              Points: ";
									int pointsToShow = std::min((int)contour.size(), 5);
									for (int p = 0; p < pointsToShow; ++p) {
										std::cout << "(" << contour[p].x << "," << contour[p].y << ")";
										if (p < pointsToShow - 1) std::cout << ", ";
									}
									if (contour.size() > 5) {
										std::cout << " ... (+" << (contour.size() - 5) << " more)";
									}
									std::cout << std::endl;
								}
							}
							
							// Summary statistics
							std::cout << "  Summary:" << std::endl;
							std::cout << "    Total Perimeter: " << std::fixed << std::setprecision(2) 
							          << totalPerimeter << " pixels" << std::endl;
							std::cout << "    Area/Box Ratio:  " << std::fixed << std::setprecision(3) 
							          << (anomaly.box.area() > 0 ? anomaly.contourArea / anomaly.box.area() : 0.0) 
							          << " (mask fill ratio)" << std::endl;
						}
					}
				}
				
				std::cout << std::string(70, '=') << std::endl << std::endl;
				

				


			std::cout << "Prediction success: " << std::boolalpha << res << std::endl;
			
			// Generate output path for this image
			std::string output_path = output_folder + "/" + filename;				if (DEBUG_LOCALLY)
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
