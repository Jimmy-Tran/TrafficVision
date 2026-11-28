import cv2

from ultralytics import YOLO
from vidgear.gears import CamGear

from trackers import ByteTrackTracker

from supervision import (
    Point,
    LineZone,
    Detections,
    BoxAnnotator,
    TraceAnnotator,
    LineZoneAnnotator,
    LabelAnnotator
)

class CarTracking:
    def __init__(self, model_path, livestream_url):
        self.model = YOLO(model_path)
        self.livestream_url = livestream_url
        self.model.fuse()

        self.line_begin = Point(500, 270)
        self.line_end = Point(955, 270)
        self.line = LineZone(start=self.line_begin, end=self.line_end)

        self.box_annotator = BoxAnnotator(thickness=2)
        self.label_annotator = LabelAnnotator()
        self.trace_annotator = TraceAnnotator(thickness=2, trace_length=20)
        self.byte_tracker = ByteTrackTracker(
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1
        )
        self.linezone_annotator = LineZoneAnnotator(thickness=2)

    def predict(self, frame):
        results = self.model(frame, verbose=False)
        detections = Detections.from_ultralytics(results)
        detections = self.byte_tracker.update(detections)

        labels = []

        if detections.tracker_id is not None:
            labels = [
                f"#{tracker_id} {confidence:0.2f}"
                for tracker_id, confidence in zip(detections.tracker_id, detections.confidence)
            ]

        annotated_frame = (self.trace_annotator.annotate
        (
            scene=frame.copy(),
            detections=detections
        ))

        annotated_frame = (self.box_annotator.annotate
        (
            scene=annotated_frame,
            detections=detections
        ))

        annotated_frame = (self.label_annotator.annotate
        (
            scene=annotated_frame,
            detections=detections,
            labels=labels
        ))

        self.line.trigger(detections)

        annotated_frame = (self.linezone_annotator.annotate
        (
            annotated_frame,
            line_counter=self.line
        ))

        return annotated_frame

    def start(self):
        stream = CamGear(source=self.livestream_url, stream_mode=True).start()

        try:
            while True:
                frame = stream.read()
                if frame is None:
                    break

                annotated_frame = self.predict(frame)

                cv2.imshow("Livestream car counter", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            stream.stop()
            cv2.destroyAllWindows()





