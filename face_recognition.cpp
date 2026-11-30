#include "face_recognition.hpp"

using namespace cv;
using namespace std;

/*
 * Predicts a subject using the trained SVM classifier.
 * Uses cosine similarity to reject unknown faces.
 */
RecognitionResult recognize_face(
    const Mat& embedding,
    const TrainedModel& model,
    const vector<EnrolledFace>& enrolled_faces,
    double similarity_threshold)
{
    RecognitionResult result = {"Unknown", -1.0};

    if (embedding.empty() || model.classifier.empty())
    {
        return result;
    }

    // Normalize the embedding using the same method
    // used during classifier training.
    Mat feature = embedding.reshape(1, 1);
    Mat normalized_feature;

    feature.convertTo(normalized_feature, CV_32F);

    normalize(
        normalized_feature,
        normalized_feature,
        1.0,
        0.0,
        NORM_L2
    );

    // Predict the numerical subject label.
    int predicted_label = static_cast<int>(
        model.classifier->predict(normalized_feature)
    );

    if (predicted_label < 0 ||
        predicted_label >= static_cast<int>(model.subjects.size()))
    {
        return result;
    }

    string predicted_subject = model.subjects[predicted_label];

    // Compare against enrolled embeddings of the predicted subject.
    double best_similarity = -1.0;

    for (const EnrolledFace& face : enrolled_faces)
    {
        if (face.subject != predicted_subject)
        {
            continue;
        }

        Mat enrolled_feature = face.embedding.reshape(1, 1);
        Mat normalized_enrolled_feature;

        enrolled_feature.convertTo(
            normalized_enrolled_feature,
            CV_32F
        );

        normalize(
            normalized_enrolled_feature,
            normalized_enrolled_feature,
            1.0,
            0.0,
            NORM_L2
        );

        // Dot product of normalized vectors gives cosine similarity.
        double similarity = normalized_feature.dot(
            normalized_enrolled_feature
        );

        if (similarity > best_similarity)
        {
            best_similarity = similarity;
        }
    }

    result.similarity = best_similarity;

    // Accept the prediction only if similarity is high enough.
    if (best_similarity >= similarity_threshold)
    {
        result.subject = predicted_subject;
    }

    return result;
}