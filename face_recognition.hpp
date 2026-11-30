#pragma once

#include "face_training.hpp"
#include <string>
#include <vector>

// Stores the result of a face recognition attempt.
struct RecognitionResult
{
    std::string subject;
    double similarity;
};

// Predicts the subject of a facial embedding.
RecognitionResult recognize_face(
    const cv::Mat& embedding,
    const TrainedModel& model,
    const std::vector<EnrolledFace>& enrolled_faces,
    double similarity_threshold
);