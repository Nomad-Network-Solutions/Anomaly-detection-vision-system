/**
 * @file model_loader.cpp
 * @brief Implementation of ONNX model loading and initialization functionality
 * @author Generated Code
 * @date 2025-08-13
 * 
 * This file contains:
 * - ONNX model loading and validation
 * - ONNX Runtime session configuration
 * - GPU/CPU execution provider setup
 * - Model warmup and initialization
 * - Tensor shape and node information extraction
 */

#include "utils.h"
#include <iostream>

// Define version threshold for API compatibility
#define ORT_OLD_VISON 16

using namespace Ort;

//=============================================================================
// Model Loading and Initialization
//=============================================================================

/**
 * @brief Load and initialize the ONNX model with specified configuration
 * @param modelPath Path to the ONNX model file
 * @param isCuda Whether to use CUDA acceleration
 * @param cudaID CUDA device ID (if using CUDA)
 * @param warmUp Whether to perform warmup inference
 * @return true if model loaded successfully, false otherwise
 */
bool Inspector::ReadModel(const std::string& modelPath, bool isCuda, int cudaID, bool warmUp) {
    // Ensure minimum batch size
    if (_batchSize < 1) _batchSize = 1;
    
    try {
        // Validate model path
        if (!CheckModelPath(modelPath)) {
            std::cerr << "Invalid model path: " << modelPath << std::endl;
            return false;
        }
        
        // Check available execution providers
        std::vector<std::string> available_providers = Ort::GetAvailableProviders();
        auto cuda_available = std::find(available_providers.begin(), available_providers.end(), "CUDAExecutionProvider");
        std::cout << "Available Execution Providers: ";
        std::cout << "[ ";
        for (const auto& provider : available_providers) {
                std::cout << provider << " ";
        }
        isCuda = true;
        std::cout << isCuda << " ";
        std::cout << "]" << std::endl;

        //=====================================================================
        // Execution Provider Configuration
        //=====================================================================
        
        // GPU configuration (commented out in original code for compatibility)
        
        if (isCuda && (cuda_available == available_providers.end())) {
            std::cout << "Your ORT build without GPU. Change to CPU." << std::endl;
            std::cout << "************* Infer model on CPU! *************" << std::endl;
            isCuda = false; // Fall back to CPU instead of exiting
        } else if (isCuda && (cuda_available != available_providers.end())) {
            std::cout << "************* Infer model on GPU! *************" << std::endl;
#if ORT_API_VERSION < ORT_OLD_VISON
            OrtCUDAProviderOptions cudaOption;
            cudaOption.device_id = cudaID;
            _OrtSessionOptions.AppendExecutionProvider_CUDA(cudaOption);
#else
            // Use modern CUDA provider setup for ONNX Runtime API version 17+
            OrtCUDAProviderOptions cudaOption{};
            cudaOption.device_id = cudaID;
            cudaOption.arena_extend_strategy = 0;
            cudaOption.gpu_mem_limit = SIZE_MAX;
            cudaOption.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
            cudaOption.do_copy_in_default_stream = 1;
            _OrtSessionOptions.AppendExecutionProvider_CUDA(cudaOption);
#endif
        } else {
            std::cout << "************* Infer model on CPU! *************" << std::endl;
        }
        
        
        _OrtSessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

#ifdef _WIN32
        std::wstring model_path(modelPath.begin(), modelPath.end());
        _OrtSession = new Ort::Session(_OrtEnv, model_path.c_str(), _OrtSessionOptions);
#else
        _OrtSession = new Ort::Session(_OrtEnv, modelPath.c_str(), _OrtSessionOptions);
#endif

        Ort::AllocatorWithDefaultOptions allocator;
        
        // Initialize input
        _inputNodesNum = _OrtSession->GetInputCount();
#if ORT_API_VERSION < ORT_OLD_VISON
        _inputName = _OrtSession->GetInputName(0, allocator);
        _inputNodeNames.push_back(_inputName);
#else
        _inputName = std::move(_OrtSession->GetInputNameAllocated(0, allocator));
        _inputNodeNames.push_back(_inputName.get());
#endif

        Ort::TypeInfo inputTypeInfo = _OrtSession->GetInputTypeInfo(0);
        auto input_tensor_info = inputTypeInfo.GetTensorTypeAndShapeInfo();
        _inputNodeDataType = input_tensor_info.GetElementType();
        _inputTensorShape = input_tensor_info.GetShape();

        // Extract network dimensions from model input shape
        // Input shape is typically [batch, channels, height, width]
        if (_inputTensorShape.size() >= 4) {
            // If dimensions are not dynamic (-1), use them from the model
            if (_inputTensorShape[2] > 0 && _inputTensorShape[3] > 0) {
                _netHeight = static_cast<int>(_inputTensorShape[2]);
                _netWidth = static_cast<int>(_inputTensorShape[3]);
                std::cout << "Extracted model input size from ONNX: " 
                          << _netWidth << "x" << _netHeight << std::endl;
            } else {
                std::cout << "Model has dynamic input dimensions. Using default: " 
                          << _netWidth << "x" << _netHeight << std::endl;
            }
        }

        if (_inputTensorShape[0] == -1) {
            _isDynamicShape = true;
            _inputTensorShape[0] = _batchSize;
        }
        if (_inputTensorShape[2] == -1 || _inputTensorShape[3] == -1) {
            _isDynamicShape = true;
            _inputTensorShape[2] = _netHeight;
            _inputTensorShape[3] = _netWidth;
        }
        
        // Initialize output
        _outputNodesNum = _OrtSession->GetOutputCount();
        if (_outputNodesNum != 2) {
            std::cout << "This model has " << _outputNodesNum << " output, which is not a segmentation model. Please check your model name or path!" << std::endl;
            return false;
        }
        
#if ORT_API_VERSION < ORT_OLD_VISON
        _output_name0 = _OrtSession->GetOutputName(0, allocator);
        _output_name1 = _OrtSession->GetOutputName(1, allocator);
#else
        _output_name0 = std::move(_OrtSession->GetOutputNameAllocated(0, allocator));
        _output_name1 = std::move(_OrtSession->GetOutputNameAllocated(1, allocator));
#endif
        
        Ort::TypeInfo type_info_output0(nullptr);
        Ort::TypeInfo type_info_output1(nullptr);
        bool flag = false;
#if ORT_API_VERSION < ORT_OLD_VISON
        flag = strcmp(_output_name0, _output_name1) < 0;
#else
        flag = strcmp(_output_name0.get(), _output_name1.get()) < 0;
#endif
        
        if (flag) { // make sure "output0" is in front of "output1"
            type_info_output0 = _OrtSession->GetOutputTypeInfo(0);  // output0
            type_info_output1 = _OrtSession->GetOutputTypeInfo(1);  // output1
#if ORT_API_VERSION < ORT_OLD_VISON
            _outputNodeNames.push_back(_output_name0);
            _outputNodeNames.push_back(_output_name1);
#else
            _outputNodeNames.push_back(_output_name0.get());
            _outputNodeNames.push_back(_output_name1.get());
#endif
        } else {
            type_info_output0 = _OrtSession->GetOutputTypeInfo(1);  // output0
            type_info_output1 = _OrtSession->GetOutputTypeInfo(0);  // output1
#if ORT_API_VERSION < ORT_OLD_VISON
            _outputNodeNames.push_back(_output_name1);
            _outputNodeNames.push_back(_output_name0);
#else
            _outputNodeNames.push_back(_output_name1.get());
            _outputNodeNames.push_back(_output_name0.get());
#endif
        }

        auto tensor_info_output0 = type_info_output0.GetTensorTypeAndShapeInfo();
        _outputNodeDataType = tensor_info_output0.GetElementType();
        _outputTensorShape = tensor_info_output0.GetShape();
        auto tensor_info_output1 = type_info_output1.GetTensorTypeAndShapeInfo();

        // Warm up
        if (isCuda && warmUp) {
            std::cout << "Start warming up" << std::endl;
            size_t input_tensor_length = VectorProduct(_inputTensorShape);
            float* temp = new float[input_tensor_length];
            std::vector<Ort::Value> input_tensors;
            std::vector<Ort::Value> output_tensors;
            input_tensors.push_back(Ort::Value::CreateTensor<float>(
                _OrtMemoryInfo, temp, input_tensor_length, _inputTensorShape.data(),
                _inputTensorShape.size()));
            for (int i = 0; i < 3; ++i) {
                output_tensors = _OrtSession->Run(Ort::RunOptions{ nullptr },
                    _inputNodeNames.data(),
                    input_tensors.data(),
                    _inputNodeNames.size(),
                    _outputNodeNames.data(),
                    _outputNodeNames.size());
            }
            delete[] temp;
        }
    } catch (const std::exception& e) {
        std::cerr << "Exception in ReadModel: " << e.what() << std::endl;
        return false;
    }
    return true;
}
