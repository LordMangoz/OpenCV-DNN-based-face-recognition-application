#include "face_benchmark.hpp"
#include <filesystem>
#include <iostream>
#include <chrono>
#include <algorithm>

using namespace cv;
using namespace std;

namespace fs = std::filesystem;

/*
 * Benchmarks recognition accuracy and inference latency
 * using photographs that were not used for training.
 */
void benchmark_faces(
    const string& dataset_path,
    const Ptr<FaceDetectorYN>& detector,
    const Ptr<FaceRecognizerSF>& recognizer,
    const TrainedModel& model,
    const vector<EnrolledFace>& enrolled_faces,
    float scale,
    double similarity_threshold)
{
    if (!fs::is_directory(dataset_path))
    {
        cerr << "Cannot find testing directory: "
             << dataset_path << endl;

        return;
    }

    int total_images = 0;
    int correct_predictions = 0;
    int incorrect_predictions = 0;
    int extraction_failures = 0;
    int unknown_rejections = 0;

    double total_inference_time = 0.0;

    cout << "\nStarting recognition benchmark..." << endl;

    for (const auto& subject_dir :
         fs::directory_iterator(dataset_path))
    {
        if (!subject_dir.is_directory())
        {
            continue;
        }

        string actual_subject =
            subject_dir.path().filename().string();

        // Subjects not present in training are considered unknown.
        bool known_subject = find(
            model.subjects.begin(),
            model.subjects.end(),
            actual_subject
        ) != model.subjects.end();

        string expected_subject =
            known_subject ? actual_subject : "Unknown";

        int subject_total = 0;
        int subject_correct = 0;

        cout << "\nTesting " << actual_subject << endl;

        for (const auto& image_file :
             fs::directory_iterator(subject_dir.path()))
        {
            if (!image_file.is_regular_file())
            {
                continue;
            }

            string extension =
                image_file.path().extension().string();

            if (extension != ".jpg" &&
                extension != ".jpeg" &&
                extension != ".png" &&
                extension != ".JPG" &&
                extension != ".JPEG" &&
                extension != ".PNG")
            {
                continue;
            }

            total_images++;
            subject_total++;

            Mat image = imread(image_file.path().string());
            Mat embedding;

            RecognitionResult result = {"Unknown", -1.0};
            bool success = false;

            auto start_time = chrono::steady_clock::now();

            try
            {
                success = extract_embedding(
                    image,
                    detector,
                    recognizer,
                    embedding,
                    scale
                );

                if (success)
                {
                    result = recognize_face(
                        embedding,
                        model,
                        enrolled_faces,
                        similarity_threshold
                    );
                }
            }
            catch (const cv::Exception& error)
            {
                cerr << "OpenCV error: "
                     << error.what() << endl;

                success = false;
            }

            auto end_time = chrono::steady_clock::now();

            double inference_time =
                chrono::duration<double, milli>(
                    end_time - start_time
                ).count();

            total_inference_time += inference_time;

            if (!success)
            {
                extraction_failures++;

                cout << image_file.path().filename().string()
                     << " | Face extraction failed"
                     << " | " << inference_time << " ms"
                     << endl;

                continue;
            }

            if (result.subject == "Unknown")
            {
                unknown_rejections++;
            }

            bool correct = result.subject == expected_subject;

            if (correct)
            {
                correct_predictions++;
                subject_correct++;
            }
            else
            {
                incorrect_predictions++;
            }

            cout << image_file.path().filename().string()
                 << " | Expected: " << expected_subject
                 << " | Predicted: " << result.subject
                 << " | Similarity: " << result.similarity
                 << " | " << inference_time << " ms"
                 << " | " << (correct ? "Correct" : "Incorrect")
                 << endl;
        }

        cout << "\nSubject: " << actual_subject << endl;
        cout << "Testing images: " << subject_total << endl;
        cout << "Correct predictions: " << subject_correct << endl;

        if (subject_total > 0)
        {
            double subject_accuracy =
                100.0 * subject_correct / subject_total;

            cout << "Subject accuracy: "
                 << subject_accuracy << "%" << endl;
        }
    }

    cout << "\n========== BENCHMARK SUMMARY =========="
         << endl;

    cout << "Total testing images: "
         << total_images << endl;

    cout << "Correct predictions: "
         << correct_predictions << endl;

    cout << "Incorrect predictions: "
         << incorrect_predictions << endl;

    cout << "Face extraction failures: "
         << extraction_failures << endl;

    cout << "Unknown rejections: "
         << unknown_rejections << endl;

    cout << "Similarity threshold: "
         << similarity_threshold << endl;

    cout << "Total inference time: "
         << total_inference_time << " ms" << endl;

    if (total_images > 0)
    {
        double accuracy =
            100.0 * correct_predictions / total_images;

        double average_inference_time =
            total_inference_time / total_images;

        cout << "Overall recognition accuracy: "
             << accuracy << "%" << endl;

        cout << "Average inference latency: "
             << average_inference_time << " ms per image"
             << endl;
    }

    cout << "=======================================" << endl;
}