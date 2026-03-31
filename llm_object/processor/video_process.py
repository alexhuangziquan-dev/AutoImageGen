"""Video keyframe extraction using content change, uniform sampling, or brightness."""

import os

import cv2
import numpy as np


class VideoKeyframeExtractor:
    """Extracts keyframes from a video file using various methods.

    Args:
        video_path: Path to the video file.
        interval: Sampling interval in seconds for uniform extraction.
    """

    def __init__(self, video_path: str, interval: int = 1):
        self.video_path = video_path
        self.cap = None
        self.keyframes = []
        self.interval = interval

    def load_video(self) -> bool:
        """Opens the video file for reading.

        Returns:
            True if the video was loaded successfully, False otherwise.
        """
        if not os.path.exists(self.video_path):
            print(f"Error: video file {self.video_path} does not exist")
            return False

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print(f"Error: failed to open video file {self.video_path}")
            return False

        print(f"Video loaded: {self.video_path}")
        return True

    def extract_keyframes(
        self, method: str = "content_change", threshold: float = 30.0
    ) -> list:
        """Extracts keyframes from the loaded video.

        Args:
            method: Extraction strategy. One of "content_change", "uniform",
                or "brightness".
            threshold: Sensitivity threshold for change-based methods.
                Higher values produce fewer keyframes.

        Returns:
            A list of (frame_index, frame_array) tuples.
        """
        if self.cap is None and not self.load_video():
            return []

        self.keyframes = []
        prev_frame = None
        frame_count = 0
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)

        print(f"Total frames: {total_frames}, FPS: {fps}")

        if method == "uniform":
            interval = int(fps * self.interval)
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break
                if frame_count % interval == 0:
                    self.keyframes.append((frame_count, frame))
                    print(f"Keyframe extracted: {frame_count}/{total_frames}")
                frame_count += 1

        elif method == "brightness":
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break
                if prev_frame is None:
                    self.keyframes.append((frame_count, frame))
                    prev_frame = frame
                else:
                    curr_brightness = np.mean(frame)
                    prev_brightness = np.mean(prev_frame)
                    diff = abs(curr_brightness - prev_brightness)
                    if diff > threshold:
                        self.keyframes.append((frame_count, frame))
                        print(
                            f"Keyframe extracted: {frame_count}/{total_frames}, "
                            f"brightness delta: {diff:.2f}"
                        )
                        prev_frame = frame
                frame_count += 1

        else:  # content_change
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break
                if prev_frame is None:
                    self.keyframes.append((frame_count, frame))
                    prev_frame = frame
                else:
                    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    diff = cv2.absdiff(prev_gray, curr_gray)
                    diff_score = np.mean(diff)
                    if diff_score > threshold:
                        self.keyframes.append((frame_count, frame))
                        print(
                            f"Keyframe extracted: {frame_count}/{total_frames}, "
                            f"diff score: {diff_score:.2f}"
                        )
                        prev_frame = frame
                frame_count += 1

        self.cap.release()
        print(f"Extracted {len(self.keyframes)} keyframes total")
        return self.keyframes

    def save_keyframes(self, output_dir: str = "keyframes") -> list[str]:
        """Saves extracted keyframes as JPEG files.

        Args:
            output_dir: Directory to save the keyframe images.

        Returns:
            A list of saved file paths.
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        if not self.keyframes:
            print("No keyframes to save")
            return []

        saved_paths = []
        video_name = os.path.splitext(os.path.basename(self.video_path))[0]

        for idx, (frame_idx, frame) in enumerate(self.keyframes):
            filename = f"{video_name}_frame_{frame_idx:06d}.jpg"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, frame)
            saved_paths.append(filepath)
            print(
                f"Saved keyframe {idx + 1}/{len(self.keyframes)}: {filepath}"
            )

        print(f"All keyframes saved to: {output_dir}")
        return saved_paths

    def process_video(
        self,
        method: str = "content_change",
        threshold: float = 30.0,
        output_dir: str = "keyframes",
    ) -> list[str]:
        """Runs the full pipeline: load, extract, and save keyframes.

        Args:
            method: Extraction strategy.
            threshold: Change detection threshold.
            output_dir: Directory to save keyframe images.

        Returns:
            A list of saved file paths, or an empty list on failure.
        """
        if self.load_video():
            self.extract_keyframes(method, threshold)
            return self.save_keyframes(output_dir)
        return []


if __name__ == "__main__":
    extractor = VideoKeyframeExtractor(
        r"E:\桌面\demo\dataset\进球视频录制\VID_20250408_193434.mp4",
        interval=0.5,
    )
    res = extractor.process_video(
        method="uniform",
        threshold=10.0,
        output_dir="output_keyframes",
    )
    print(f"Extracted keyframe files: {res}")
