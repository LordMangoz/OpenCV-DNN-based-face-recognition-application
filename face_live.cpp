#include "face_live.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <chrono>
#include <algorithm>

using namespace cv;
using namespace std;

namespace {
    constexpr int FRAME_WIDTH = 640;
    constexpr int FRAME_HEIGHT = 480;
    constexpr int CAMERA_FPS = 30;
    constexpr int ESCAPE_KEY = 27;
    constexpr int BOX_THICKNESS = 2;

    // Motion detection settings.
    constexpr int BLUR_SIZE = 5;
    constexpr int MOTION_PIXEL_THRESHOLD = 25;
    constexpr double MOTION_RATIO_THRESHOLD = 0.01;
    constexpr int REFRESH_INTERVAL = 15;
}

// Determines whether enough pixels have changed between frames.
static bool detect_motion(
    const Mat& frame,
    Mat& previous_gray
) {
    Mat gray;
    cvtColor(frame, gray, COLOR_BGR2GRAY);

    GaussianBlur(
        gray,
        gray,
        Size(BLUR_SIZE, BLUR_SIZE),
        0
    );

    if (previous_gray.empty()) {
        previous_gray = gray.clone();
        return true;
    }

    Mat difference;
    absdiff(previous_gray, gray, difference);

    Mat motion_mask;

    threshold(
        difference,
        motion_mask,
        MOTION_PIXEL_THRESHOLD,
        255,
        THRESH_BINARY
    );

    double motion_ratio =
        static_cast<double>(countNonZero(motion_mask))
        / motion_mask.total();

    previous_gray = gray.clone();

    return motion_ratio >= MOTION_RATIO_THRESHOLD;
}

void run_live_recognition(
    const Ptr<FaceDetectorYN>& detector,
    const Ptr<FaceRecognizerSF>& recognizer,
    const TrainedModel& model,
    const vector<EnrolledFace>& enrolled_faces,
    double similarity_threshold,
    int camera_index,
    bool motion_enabled
) {
    VideoCapture capture;
    capture.open(camera_index, CAP_V4L2);

    if (!capture.isOpened()) {
        cerr << "Unable to open camera." << endl;
        return;
    }

    capture.set(
        CAP_PROP_FOURCC,
        VideoWriter::fourcc('M', 'J', 'P', 'G')
    );

    capture.set(CAP_PROP_FRAME_WIDTH, FRAME_WIDTH);
    capture.set(CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT);
    capture.set(CAP_PROP_FPS, CAMERA_FPS);

    int total_frames = 0;
    int total_faces = 0;
    int processed_frames = 0;
    int skipped_frames = 0;

    double total_processing_time = 0.0;

    Mat previous_gray;

    cout << "\nStarting real-time face recognition..." << endl;

    cout << "Motion detection: "
         << (motion_enabled ? "Enabled" : "Disabled")
         << endl;

    cout << "Press Q or ESC to exit." << endl;

    auto session_start = chrono::steady_clock::now();

    while (true) {
        Mat frame;

        if (!capture.read(frame) || frame.empty()) {
            cerr << "Unable to read camera frame." << endl;
            break;
        }

        auto start_time = chrono::steady_clock::now();

        total_frames++;

        bool motion_detected = false;

        if (motion_enabled) {
            motion_detected = detect_motion(
                frame,
                previous_gray
            );
        }

        bool refresh_due =
            total_frames % REFRESH_INTERVAL == 0;

        bool should_process =
            !motion_enabled ||
            motion_detected ||
            refresh_due;

        Mat result = frame.clone();
        Mat faces;

        if (should_process) {
            processed_frames++;

            detector->setInputSize(frame.size());
            detector->detect(frame, faces);

            for (int i = 0; i < faces.rows; i++) {
                Mat aligned_face;
                Mat embedding;

                recognizer->alignCrop(
                    frame,
                    faces.row(i),
                    aligned_face
                );

                recognizer->feature(
                    aligned_face,
                    embedding
                );

                RecognitionResult recognition =
                    recognize_face(
                        embedding,
                        model,
                        enrolled_faces,
                        similarity_threshold
                    );

                int x = static_cast<int>(
                    faces.at<float>(i, 0)
                );

                int y = static_cast<int>(
                    faces.at<float>(i, 1)
                );

                int width = static_cast<int>(
                    faces.at<float>(i, 2)
                );

                int height = static_cast<int>(
                    faces.at<float>(i, 3)
                );

                Scalar color;

                if (recognition.subject == "Unknown") {
                    color = Scalar(0, 0, 255);
                } else {
                    color = Scalar(0, 255, 0);
                }

                rectangle(
                    result,
                    Rect(x, y, width, height),
                    color,
                    BOX_THICKNESS
                );

                string label =
                    recognition.subject +
                    format(" (%.2f)", recognition.similarity);

                putText(
                    result,
                    label,
                    Point(x, max(y - 10, 20)),
                    FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    BOX_THICKNESS
                );

                total_faces++;
            }

        } else {
            skipped_frames++;
        }

        auto end_time = chrono::steady_clock::now();

        double processing_time =
            chrono::duration<double, milli>(
                end_time - start_time
            ).count();

        total_processing_time += processing_time;

        double fps = processing_time > 0
            ? 1000.0 / processing_time
            : 0.0;

        putText(
            result,
            format("Processing FPS: %.2f", fps),
            Point(10, 25),
            FONT_HERSHEY_SIMPLEX,
            0.6,
            Scalar(0, 255, 255),
            BOX_THICKNESS
        );

        string face_status = should_process
            ? format("Faces: %d", faces.rows)
            : "Faces: Not evaluated";

        putText(
            result,
            face_status,
            Point(10, 50),
            FONT_HERSHEY_SIMPLEX,
            0.6,
            Scalar(0, 255, 255),
            BOX_THICKNESS
        );

        string motion_status;

        if (!motion_enabled) {
            motion_status = "Motion detection: OFF";
        } else if (motion_detected) {
            motion_status = "Motion detected";
        } else if (refresh_due) {
            motion_status = "Periodic refresh";
        } else {
            motion_status = "Idle - DNN skipped";
        }

        putText(
            result,
            motion_status,
            Point(10, 75),
            FONT_HERSHEY_SIMPLEX,
            0.6,
            Scalar(0, 255, 255),
            BOX_THICKNESS
        );

        imshow("Live Face Recognition", result);

        int key = waitKey(1);

        if (key == ESCAPE_KEY || key == 'q' || key == 'Q') {
            break;
        }
    }

    auto session_end = chrono::steady_clock::now();

    double session_time =
        chrono::duration<double>(
            session_end - session_start
        ).count();

    capture.release();
    destroyAllWindows();

    cout << "\n========== LIVE RECOGNITION SUMMARY =========="
         << endl;

    cout << "Motion detection: "
         << (motion_enabled ? "Enabled" : "Disabled")
         << endl;

    cout << "Total frames captured: "
         << total_frames << endl;

    cout << "DNN processed frames: "
         << processed_frames << endl;

    cout << "Skipped frames: "
         << skipped_frames << endl;

    cout << "Total face detections: "
         << total_faces << endl;

    cout << "Session duration: "
         << session_time << " seconds" << endl;

    if (total_frames > 0) {
        cout << "Percentage of DNN frames skipped: "
             << 100.0 * skipped_frames / total_frames
             << "%" << endl;

        cout << "Average processing latency: "
             << total_processing_time / total_frames
             << " ms per frame" << endl;
    }

    if (session_time > 0) {
        cout << "Average actual FPS: "
             << total_frames / session_time << endl;
    }

    cout << "=============================================="
         << endl;
}