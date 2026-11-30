#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/objdetect.hpp>
#include "face_detect.cpp"
#include "face_enrollment.hpp"
#include "face_training.hpp"
#include "face_recognition.hpp"
#include "face_benchmark.hpp"
#include "face_live.hpp"

#include <iostream>

using namespace cv;
using namespace std;

int main(int argc, char **argv)
{
    CommandLineParser parser(argc, argv,
                             "{help  h           |            | Print this message}"
                             "{image1 i1         |            | Path to the input image1. Omit for detecting through VideoCapture}"
                             "{image2 i2         |            | Path to the input image2. When image1 and image2 parameters given then the program try to find a face on both images and runs face recognition algorithm}"
                             "{video v           | 0          | Path to the input video}"
                             "{enroll | | Path to the enrollment dataset}"
                             "{test | | Path to the testing dataset}"
                             "{live | false | Enable real-time face recognition}"
                             "{motion | false | Enable motion detection}"
                             "{scale sc          | 1.0        | Scale factor used to resize input video frames}"
                             "{fd_model fd       | face_detection_yunet_2021dec.onnx| Path to the model. Download yunet.onnx in https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet}"
                             "{fr_model fr       | face_recognition_sface_2021dec.onnx | Path to the face recognition model. Download the model at https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface}"
                             "{score_threshold   | 0.9        | Filter out faces of score < score_threshold}"
                             "{nms_threshold     | 0.3        | Suppress bounding boxes of iou >= nms_threshold}"
                             "{top_k             | 5000       | Keep top_k bounding boxes before NMS}"
                             "{save s            | false      | Set true to save results. This flag is invalid when using camera}");
    if (parser.has("help"))
    {
        parser.printMessage();
        return 0;
    }

    String fd_modelPath = "models/face_detection_yunet.onnx";
    String fr_modelPath = "models/face_recognition_sface.onnx";

    float scoreThreshold = parser.get<float>("score_threshold");
    float nmsThreshold = parser.get<float>("nms_threshold");
    int topK = parser.get<int>("top_k");

    bool save = parser.get<bool>("save");
    float scale = parser.get<float>("scale");

    double cosine_similar_thresh = 0.363;
    double l2norm_similar_thresh = 1.128;

    //! [initialize_FaceDetectorYN]
    // Initialize FaceDetectorYN
    Ptr<FaceDetectorYN> detector = FaceDetectorYN::create(fd_modelPath, "", Size(320, 320), scoreThreshold, nmsThreshold, topK);
    //! [initialize_FaceDetectorYN]

    TickMeter tm;

    if (parser.has("enroll"))
{
    String dataset_path = parser.get<String>("enroll");

    Ptr<FaceRecognizerSF> faceRecognizer =
        FaceRecognizerSF::create(fr_modelPath, "");

    vector<EnrolledFace> enrolled_faces = enroll_faces(
        dataset_path,
        detector,
        faceRecognizer,
        scale
    );

    if (enrolled_faces.empty())
{
    return 1;
}

TrainedModel trained_model = train_model(enrolled_faces);

if (trained_model.classifier.empty())
{
    return 1;
}

if (parser.has("test"))
{
    String testing_path = parser.get<String>("test");

    benchmark_faces(
        testing_path,
        detector,
        faceRecognizer,
        trained_model,
        enrolled_faces,
        scale,
        cosine_similar_thresh
    );
}

if (parser.get<bool>("live"))
{
    run_live_recognition(
        detector,
        faceRecognizer,
        trained_model,
        enrolled_faces,
        cosine_similar_thresh,
        parser.get<int>("video"),
        parser.get<bool>("motion")
    );
}

return 0;
}

    // If input is an image
    if (parser.has("image1"))
    {
        String input1 = parser.get<String>("image1");
        Mat image1 = imread(samples::findFile(input1));
        if (image1.empty())
        {
            std::cerr << "Cannot read image: " << input1 << std::endl;
            return 2;
        }

        int imageWidth = int(image1.cols * scale);
        int imageHeight = int(image1.rows * scale);
        resize(image1, image1, Size(imageWidth, imageHeight));
        tm.start();

        //! [inference]
        // Set input size before inference
        detector->setInputSize(image1.size());

        Mat faces1;
        detector->detect(image1, faces1);
        if (faces1.rows < 1)
        {
            std::cerr << "Cannot find a face in " << input1 << std::endl;
            return 1;
        }
        //! [inference]

        tm.stop();

// Create a copy for visualization
Mat result1 = image1.clone();
visualize(result1, -1, faces1, tm.getFPS());

// Save results if save is true
if (save)
{
    cout << "Saving result.jpg...\n";
    imwrite("result.jpg", result1);
}

// Visualize results
imshow("image1", result1);
pollKey();

        if (parser.has("image2"))
        {
            String input2 = parser.get<String>("image2");
            Mat image2 = imread(samples::findFile(input2));
            if (image2.empty())
            {
                std::cerr << "Cannot read image2: " << input2 << std::endl;
                return 2;
            }

            int image2Width = int(image2.cols * scale);
int image2Height = int(image2.rows * scale);

resize(image2, image2, Size(image2Width, image2Height));

            tm.reset();
            tm.start();
            detector->setInputSize(image2.size());

            Mat faces2;
            detector->detect(image2, faces2);
            if (faces2.rows < 1)
            {
                std::cerr << "Cannot find a face in " << input2 << std::endl;
                return 1;
            }
            tm.stop();

// Create a copy for visualization
Mat result2 = image2.clone();
visualize(result2, -1, faces2, tm.getFPS());

if (save)
{
    cout << "Saving result2.jpg...\n";
    imwrite("result2.jpg", result2);
}
imshow("image2", result2);
pollKey();

            //! [initialize_FaceRecognizerSF]
            // Initialize FaceRecognizerSF
            Ptr<FaceRecognizerSF> faceRecognizer = FaceRecognizerSF::create(fr_modelPath, "");
            //! [initialize_FaceRecognizerSF]

            //! [facerecognizer]
            // Aligning and cropping facial image through the first face of faces detected.
            Mat aligned_face1, aligned_face2;
            faceRecognizer->alignCrop(image1, faces1.row(0), aligned_face1);
            faceRecognizer->alignCrop(image2, faces2.row(0), aligned_face2);

            // Run feature extraction with given aligned_face
            Mat feature1, feature2;
            faceRecognizer->feature(aligned_face1, feature1);
            feature1 = feature1.clone();
            faceRecognizer->feature(aligned_face2, feature2);
            feature2 = feature2.clone();
            //! [facerecognizer]

            //! [match]
            double cos_score = faceRecognizer->match(feature1, feature2, FaceRecognizerSF::DisType::FR_COSINE);
            double L2_score = faceRecognizer->match(feature1, feature2, FaceRecognizerSF::DisType::FR_NORM_L2);
            //! [match]

            if (cos_score >= cosine_similar_thresh)
            {
                std::cout << "They have the same identity;";
            }
            else
            {
                std::cout << "They have different identities;";
            }
            std::cout << " Cosine Similarity: " << cos_score << ", threshold: " << cosine_similar_thresh << ". (higher value means higher similarity, max 1.0)\n";

            if (L2_score <= l2norm_similar_thresh)
            {
                std::cout << "They have the same identity;";
            }
            else
            {
                std::cout << "They have different identities.";
            }
            std::cout << " NormL2 Distance: " << L2_score << ", threshold: " << l2norm_similar_thresh << ". (lower value means higher similarity, min 0.0)\n";
        }
        cout << "Press any key to exit..." << endl;
        waitKey(0);
    }
    else
    {
        int frameWidth, frameHeight;
        VideoCapture capture;
        std::string video = parser.get<string>("video");

        if (video.size() == 1 && isdigit(video[0]))
        {
            capture.open(parser.get<int>("video"), CAP_V4L2);

            capture.set(CAP_PROP_FOURCC,
                        VideoWriter::fourcc('M', 'J', 'P', 'G'));
            capture.set(CAP_PROP_FRAME_WIDTH, 640);
            capture.set(CAP_PROP_FRAME_HEIGHT, 480);
            capture.set(CAP_PROP_FPS, 30);
        }
        else
            capture.open(samples::findFileOrKeep(video)); // keep GStreamer pipelines
        if (capture.isOpened())
        {
            frameWidth = int(capture.get(CAP_PROP_FRAME_WIDTH) * scale);
            frameHeight = int(capture.get(CAP_PROP_FRAME_HEIGHT) * scale);
            cout << "Video " << video
                 << ": width=" << frameWidth
                 << ", height=" << frameHeight
                 << endl;
        }
        else
        {
            cout << "Could not initialize video capturing: " << video << "\n";
            return 1;
        }

        detector->setInputSize(Size(frameWidth, frameHeight));

        cout << "Press 'SPACE' to save frame, any other key to exit..." << endl;
        int nFrame = 0;
        for (;;)
        {
            // Get frame
            Mat frame;
            if (!capture.read(frame))
            {
                cerr << "Can't grab frame! Stop\n";
                break;
            }

            resize(frame, frame, Size(frameWidth, frameHeight));

            // Inference
            Mat faces;
            tm.start();
            detector->detect(frame, faces);
            tm.stop();

            Mat result = frame.clone();
            // Draw results on the input image
            visualize(result, nFrame, faces, tm.getFPS());

            // Visualize results
            imshow("Live", result);

            int key = waitKey(1);
            bool saveFrame = save;
            if (key == ' ')
            {
                saveFrame = true;
                key = 0; // handled
            }

            if (saveFrame)
            {
                std::string frame_name = cv::format("frame_%05d.png", nFrame);
                std::string result_name = cv::format("result_%05d.jpg", nFrame);
                cout << "Saving '" << frame_name << "' and '" << result_name << "' ...\n";
                imwrite(frame_name, frame);
                imwrite(result_name, result);
            }

            ++nFrame;

            if (key > 0)
                break;
        }
        cout << "Processed " << nFrame << " frames" << endl;
    }
    cout << "Done." << endl;
    return 0;
}