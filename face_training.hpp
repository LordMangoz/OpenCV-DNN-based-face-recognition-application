#pragma once

#include "face_enrollment.hpp"
#include <opencv2/ml.hpp>
#include <string>
#include <vector>

// Stores the trained classifier and its subject labels.
struct TrainedModel
{
    cv::Ptr<cv::ml::SVM> classifier;
    std::vector<std::string> subjects;
};

// Trains an SVM classifier using enrolled facial embeddings.
TrainedModel train_model(
    const std::vector<EnrolledFace>& enrolled_faces
);