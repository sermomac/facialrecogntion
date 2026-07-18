"""
Face Recognition Service using LBPH Algorithm

Purpose:
    Recognize registered users from camera input using
    OpenCV's LBPH face recognition algorithm.

Design:
    - Model loading is separated from prediction.
    - Face detection is separated from recognition.
    - Errors are handled safely.
    - Recognition output is returned as structured data.
"""

import cv2
import logging
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime


# Configure application logging
logging.basicConfig(level=logging.INFO)


@dataclass
class RecognitionResult:
    """
    Stores the output of the recognition process.
    """

    user_id: str | None
    confidence: float
    timestamp: datetime
    success: bool


class FaceRecognitionService:
    """
    Handles the complete face recognition pipeline.
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 70
    ):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold

        # Create LBPH recognizer
        self.recognizer = (
            cv2.face.LBPHFaceRecognizer_create()
        )

    def load_model(self) -> bool:
        """
        Loads trained LBPH model.

        Returns:
            True  -> model loaded successfully
            False -> loading failed
        """

        try:
            if not self.model_path.exists():
                logging.error(
                    "Model file does not exist."
                )
                return False

            self.recognizer.read(
                str(self.model_path)
            )
            logging.info(
                "Recognition model loaded successfully."
            )
            return True

        except Exception as error:
            logging.exception(
                f"Model loading error: {error}"
            )
            return False


    def detect_face(self, image):
        """
        Detects and extracts face region from image.

        Returns:
            Cropped grayscale face image
            None if detection fails
        """

        try:
            grayscale_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            face_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_frontalface_default.xml"
            )

            detected_faces = (
                face_detector.detectMultiScale(
                    grayscale_image,
                    scaleFactor=1.3,
                    minNeighbors=5
                )
            )

            if len(detected_faces) == 0:
                logging.info(
                    "No face detected."
                )
                return None


            x_coordinate, y_coordinate, width, height = (
                detected_faces[0]
            )
            cropped_face = grayscale_image[
                y_coordinate:y_coordinate + height,
                x_coordinate:x_coordinate + width
            ]
            return cropped_face


        except Exception as error:
            logging.exception(f"Face detection error: {error}")
            return None

    def recognize(
        self,
        face_image
    ) -> RecognitionResult:
        """
        Performs identity prediction using LBPH.
        """
        try:
            predicted_label, confidence_score = (
                self.recognizer.predict(face_image)
            )

            # LBPH confidence works inversely:
            # Lower confidence value = better match
            if confidence_score > self.confidence_threshold:

                return RecognitionResult(
                    user_id=None,
                    confidence=confidence_score,
                    timestamp=datetime.now(),
                    success=False
                )


            return RecognitionResult(
                user_id=str(predicted_label),
                confidence=confidence_score,
                timestamp=datetime.now(),
                success=True
            )


        except Exception as error:

            logging.exception(
                f"Recognition error: {error}"
            )

            return RecognitionResult(
                user_id=None,
                confidence=0,
                timestamp=datetime.now(),
                success=False
            )



def main():

    """
    Main application flow.

    Steps:
        1. Load trained model
        2. Capture camera input
        3. Detect face
        4. Run recognition
        5. Display result
    """


    recognition_service = FaceRecognitionService(
        model_path="trained_model.yml",
        confidence_threshold=70
    )
    try:
        # Load trained AI model
        model_loaded = (recognition_service.load_model())
        if not model_loaded:
            logging.error("Application stopped: model unavailable.")
            return
        # Capture image from camera
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            logging.error("Camera could not be opened.")
            return
        image_captured, frame = camera.read()
        camera.release()
        if not image_captured:
            logging.error("Image capture failed.")
            return
        # Extract face from image
        face_image = (recognition_service.detect_face(frame))
        if face_image is None:
            logging.info("No valid face found.")
            return
        # Perform AI inference
        result = (recognition_service.recognize(face_image))
        # Handle final result
        if result.success:
            logging.info(f"Recognized user: {result.user_id}")
        else:
            logging.info("Unknown user detected.")
        logging.info(f"Confidence: {result.confidence}")
        logging.info(f"Time: {result.timestamp}")

    except Exception as error:
        logging.exception(
            f"Unexpected system failure: {error}"
        )

# Program execution starts here
if __name__ == "__main__":
    main()