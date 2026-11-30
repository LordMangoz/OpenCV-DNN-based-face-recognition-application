#pragma once

#include "face_recognition.hpp"
#include <string>
#include <vector>

// Evaluates recognition accuracy and inference latency
// using a separate testing dataset.
void benchmark_faces(
    const std::string& dataset_path,
    const cv::Ptr<cv::FaceDetectorYN>& detector,
    const cv::Ptr<cv::FaceRecognizerSF>& recognizer,
    const TrainedModel& model,
    const std::vector<EnrolledFace>& enrolled_faces,
    float scale,
    double similarity_threshold
);