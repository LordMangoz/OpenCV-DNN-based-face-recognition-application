#pragma once

#include "face_recognition.hpp"
#include <opencv2/videoio.hpp>
#include <opencv2/highgui.hpp>

void run_live_recognition(
    const cv::Ptr<cv::FaceDetectorYN>& detector,
    const cv::Ptr<cv::FaceRecognizerSF>& recognizer,
    const TrainedModel& model,
    const std::vector<EnrolledFace>& enrolled_faces,
    double similarity_threshold,
    int camera_index,
    bool motion_enabled
);