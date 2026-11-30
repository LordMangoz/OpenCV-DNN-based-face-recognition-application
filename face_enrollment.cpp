#include "face_enrollment.hpp"
#include <filesystem>
#include <iostream>
#include <chrono>

using namespace cv;
using namespace std;

namespace fs = std::filesystem;

/*
 * Extracts a facial embedding from a single photograph.
 * Returns false if the image is invalid or does not
 * contain exactly one detectable face.
 */
bool extract_embedding(
    const Mat& image,
    const Ptr<FaceDetectorYN>& detector,
    const Ptr<FaceRecognizerSF>& recognizer,
    Mat& embedding,
    float scale)
{
    embedding.release();

    if (image.empty() || scale <= 0)
    {
        return false;
    }

    // Resize the image without modifying the original.
    int imageWidth = int(image.cols * scale);
    int imageHeight = int(image.rows * scale);

    if (imageWidth <= 0 || imageHeight <= 0)
    {
        return false;
    }

    Mat resized_image;

    resize(image, resized_image,
           Size(imageWidth, imageHeight));

    // Detect faces using YuNet.
    detector->setInputSize(resized_image.size());

    Mat faces;
    detector->detect(resized_image, faces);

    // Enrollment photographs should contain exactly one face.
    if (faces.rows != 1)
    {
        return false;
    }

    // Align and crop the detected face using SFace.
    Mat aligned_face;

    recognizer->alignCrop(
        resized_image,
        faces.row(0),
        aligned_face
    );

    // Extract facial features.
    recognizer->feature(aligned_face, embedding);

    // Preserve the embedding independently of the model's buffer.
    embedding = embedding.clone();

    return !embedding.empty();
}

/*
 * Processes all photographs in the enrollment directory.
 * Each subdirectory represents a different subject.
 * Returns a vector containing subject labels and embeddings.
 */
vector<EnrolledFace> enroll_faces(
    const string& dataset_path,
    const Ptr<FaceDetectorYN>& detector,
    const Ptr<FaceRecognizerSF>& recognizer,
    float scale)
{
    vector<EnrolledFace> enrolled_faces;

    int total_images = 0;
    int successful_images = 0;
    int failed_images = 0;

    if (!fs::is_directory(dataset_path))
    {
        cerr << "Cannot find enrollment directory: "
             << dataset_path << endl;

        return enrolled_faces;
    }

    auto start_time = chrono::steady_clock::now();

    cout << "\nStarting face enrollment..." << endl;

    // Iterate through each subject directory.
    for (const auto& subject_dir :
         fs::directory_iterator(dataset_path))
    {
        if (!subject_dir.is_directory())
        {
            continue;
        }

        string subject =
            subject_dir.path().filename().string();

        int subject_successful = 0;
        int subject_failed = 0;

        cout << "\nProcessing " << subject << endl;

        // Iterate through each photograph of the subject.
        for (const auto& image_file :
             fs::directory_iterator(subject_dir.path()))
        {
            if (!image_file.is_regular_file())
            {
                continue;
            }

            string extension =
                image_file.path().extension().string();

            // Only process supported image files.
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

            string image_path = image_file.path().string();

            Mat image = imread(image_path);
            Mat embedding;

            bool success = false;

            try
            {
                success = extract_embedding(
                    image,
                    detector,
                    recognizer,
                    embedding,
                    scale
                );
            }
            catch (const cv::Exception& error)
            {
                cerr << "OpenCV error: "
                     << error.what() << endl;
            }

            if (success)
            {
                EnrolledFace enrolled_face;

                enrolled_face.subject = subject;
                enrolled_face.embedding = embedding;

                enrolled_faces.push_back(enrolled_face);

                successful_images++;
                subject_successful++;

                cout << "Enrolled: "
                     << image_file.path().filename().string()
                     << endl;
            }
            else
            {
                failed_images++;
                subject_failed++;

                cout << "Failed: "
                     << image_file.path().filename().string()
                     << endl;
            }
        }

        cout << "\nSubject: " << subject << endl;
        cout << "Successful: " << subject_successful << endl;
        cout << "Failed: " << subject_failed << endl;
    }

    auto end_time = chrono::steady_clock::now();

    double elapsed_time =
        chrono::duration<double>(end_time - start_time).count();

    // Display enrollment statistics.
    cout << "\n========== ENROLLMENT SUMMARY ==========" << endl;
    cout << "Total images: " << total_images << endl;
    cout << "Successful enrollments: " << successful_images << endl;
    cout << "Failed enrollments: " << failed_images << endl;
    cout << "Total embeddings: " << enrolled_faces.size() << endl;
    cout << "Enrollment time: " << elapsed_time << " seconds" << endl;

    if (total_images > 0)
    {
        double success_rate =
            100.0 * successful_images / total_images;

        cout << "Enrollment success rate: "
             << success_rate << "%" << endl;

        cout << "Average processing time: "
             << elapsed_time * 1000 / total_images
             << " ms per image" << endl;
    }

    cout << "========================================" << endl;

    return enrolled_faces;
}