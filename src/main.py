from car_tracking import CarTracking
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "runs" / "detect" / "outputs" / "trafficvision_ai-5" / "weights" / "best.pt"
livestream_url = "https://www.youtube.com/watch?v=Jy1Y9f8NEY0"

if __name__ == "__main__":
    tracker = CarTracking(MODEL_PATH, livestream_url)
    tracker.start()