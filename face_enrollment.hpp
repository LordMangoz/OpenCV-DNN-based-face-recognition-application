#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/objdetect.hpp>
#include <string>
#include <vector>

struct EnrolledFace
{
    std::string subject;
    cv::Mat embedding;
};

// Extracts a facial embedding from an image containing one face.
// Returns true if feature extraction is successful.
bool extract_embedding(
    const cv::Mat& image,
    const cv::Ptr<cv::FaceDetectorYN>& detector,
    const cv::Ptr<cv::FaceRecognizerSF>& recognizer,
    cv::Mat& embedding,
    float scale
);

// Processes enrollment photographs and returns their labeled embeddings.
std::vector<EnrolledFace> enroll_faces(
    const std::string& dataset_path,
    const cv::Ptr<cv::FaceDetectorYN>& detector,
    const cv::Ptr<cv::FaceRecognizerSF>& recognizer,
    float scale
);