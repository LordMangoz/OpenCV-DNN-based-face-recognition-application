#include "face_training.hpp"
#include <iostream>
#include <algorithm>
#include <chrono>

using namespace cv;
using namespace cv::ml;
using namespace std;

/*
 * Trains a subject-specific SVM classifier using
 * facial embeddings extracted by SFace.
 */
TrainedModel train_model(
    const vector<EnrolledFace>& enrolled_faces)
{
    TrainedModel model;

    if (enrolled_faces.empty())
    {
        cerr << "No enrolled faces available for training."
             << endl;

        return model;
    }

    Mat training_data;
    Mat training_labels;

    auto start_time = chrono::steady_clock::now();

    cout << "\nStarting classifier training..." << endl;

    // Prepare training data and numerical subject labels.
    for (const EnrolledFace& face : enrolled_faces)
    {
        auto position = find(
            model.subjects.begin(),
            model.subjects.end(),
            face.subject
        );

        int label;

        if (position == model.subjects.end())
        {
            label = static_cast<int>(model.subjects.size());
            model.subjects.push_back(face.subject);
        }
        else
        {
            label = static_cast<int>(
                position - model.subjects.begin()
            );
        }

        // Convert the embedding into a normalized row vector.
        Mat feature = face.embedding.reshape(1, 1);
        Mat normalized_feature;

        feature.convertTo(normalized_feature, CV_32F);

        normalize(
            normalized_feature,
            normalized_feature,
            1.0,
            0.0,
            NORM_L2
        );

        training_data.push_back(normalized_feature);
        training_labels.push_back(label);
    }

    if (model.subjects.size() < 2)
    {
        cerr << "At least two subjects are required."
             << endl;

        return model;
    }

    // Create and configure the SVM classifier.
    model.classifier = SVM::create();

    model.classifier->setType(SVM::C_SVC);
    model.classifier->setKernel(SVM::LINEAR);
    model.classifier->setC(1.0);

    // Train the classifier.
    bool success = model.classifier->train(
        training_data,
        ROW_SAMPLE,
        training_labels
    );

    auto end_time = chrono::steady_clock::now();

    if (!success)
    {
        cerr << "Classifier training failed." << endl;
        model.classifier.release();

        return model;
    }

    double elapsed_time =
        chrono::duration<double, milli>(
            end_time - start_time
        ).count();

    cout << "\n========== TRAINING SUMMARY =========="
         << endl;

    cout << "Training samples: "
         << training_data.rows << endl;

    cout << "Features per sample: "
         << training_data.cols << endl;

    cout << "Number of subjects: "
         << model.subjects.size() << endl;

    cout << "Classifier: Linear SVM" << endl;

    cout << "Training time: "
         << elapsed_time << " ms" << endl;

    cout << "\nSubject labels:" << endl;

    for (size_t i = 0; i < model.subjects.size(); i++)
    {
        cout << i << ": " << model.subjects[i] << endl;
    }

    cout << "Training completed successfully." << endl;
    cout << "======================================" << endl;

    return model;
}