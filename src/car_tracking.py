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

        self.line_points = []
        self.line = None

        self.box_annotator = BoxAnnotator(thickness=2)
        self.label_annotator = LabelAnnotator()
        self.trace_annotator = TraceAnnotator(thickness=2, trace_length=20)
        self.byte_tracker = ByteTrackTracker(
            track_activation_threshold=0.30,
            minimum_consecutive_frames=1
        )
        self.linezone_annotator = LineZoneAnnotator(thickness=2)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:

            if len(self.line_points) < 2:
                self.line_points.append(Point(x, y))

                print(f"Point selected: X={x}, Y={y}")

            if len(self.line_points) == 2:
                self.line = LineZone(
                    start=self.line_points[0],
                    end=self.line_points[1]
                )

                print("Counting line created!")

    def draw_counting_line(self, frame):

        for point in self.line_points:
            cv2.circle(
                frame,
                (point.x, point.y),
                6,
                (0, 255, 0),
                -1
            )

        if len(self.line_points) == 2:
            cv2.line(
                frame,
                (self.line_points[0].x, self.line_points[0].y),
                (self.line_points[1].x, self.line_points[1].y),
                (0, 255, 0),
                3
            )

        return frame

    def predict(self, frame):
        results = self.model(
            frame,
            imgsz=1280,
            conf=0.30,
            verbose=False
        )

        detections = Detections.from_ultralytics(results[0])

        detections = self.byte_tracker.update(detections)

        labels = []

        if detections.tracker_id is not None:
            labels = [
                f"#{tracker_id} {confidence:.2f}"
                for tracker_id, confidence in zip(
                    detections.tracker_id,
                    detections.confidence
                )
            ]

        annotated_frame = self.trace_annotator.annotate(
            frame.copy(),
            detections=detections
        )

        annotated_frame = self.box_annotator.annotate(
            annotated_frame,
            detections=detections
        )

        annotated_frame = self.label_annotator.annotate(
            annotated_frame,
            detections=detections,
            labels=labels
        )

        if self.line is not None:
            crossed_in, crossed_out = self.line.trigger(detections)

            total_count = self.line.in_count + self.line.out_count

            cv2.putText(
                annotated_frame,
                f"Vehicles: {total_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        return annotated_frame

    def start(self):
        stream = CamGear(source=self.livestream_url, stream_mode=True).start()

        cv2.namedWindow("Livestream car counter")

        cv2.setMouseCallback(
            "Livestream car counter",
            self.mouse_callback
        )

        try:
            while True:
                frame = stream.read()
                if frame is None:
                    break

                annotated_frame = self.predict(frame)
                annotated_frame = self.draw_counting_line(annotated_frame)

                cv2.imshow("Livestream car counter", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            stream.stop()
            cv2.destroyAllWindows()





