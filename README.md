# Pouce 🖐️

**Pouce** (French for "Thumb") is a real-time hand gesture control interface built with Python, MediaPipe, and OpenCV. It provides an intuitive, touchless way to interact with your computer through various modes, ranging from virtual drawing to games.

## 🌟 Features

- **Robust Finger Detection**: Uses a multi-criteria approach (joint angles and palm center reference) for accurate finger counting and state detection, including the complex thumb movement. Detection is invariant to hand rotation.
- **Multiple Modes**:
  - **Energy Ball & Screenshot (`ball`)**: Visualize the pinch gesture between thumb and index. Pinching captures a screenshot.
  - **Air Painter (`paint`)**: Draw in the air! Pinch to spray paint, and hold all 5 fingers for half a second to clear the canvas.
  - **Finger Count (`number`)**: Real-time finger counting for up to two hands simultaneously.
  - **Rock Paper Scissors (`rps`)**: Play the classic game against the CPU with a 3-second countdown.
  - **Virtual Mouse (`mouse`)**: Control your cursor with hand movements. Pinch to click, use two hands to drag.
  - **Camera Zoom (`zoom`)**: Use two hands to zoom. Spread apart to zoom in, pinch together to zoom out.
- **High Performance**: Optimized using asynchronous MediaPipe processing for 30+ FPS fluid interaction.

## 🛠️ Tech Stack

- **Language**: Python 3.13
- **Vision**: [MediaPipe](https://mediapipe.dev/) (Hand Landmarker), [OpenCV](https://opencv.org/)
- **Package Management**: [uv](https://github.com/astral-sh/uv)

## 🚀 Getting Started

### Prerequisites

- A webcam
- [uv](https://github.com/astral-sh/uv) installed on your system

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/MrTsunami4/pouce.git
   cd pouce
   ```

2. Download the MediaPipe Hand Landmarker model:
   The application expects `hand_landmarker.task` in the root directory. You can download it from the [MediaPipe documentation](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker#models). If the model is missing, the app exits with a message pointing to the download page.

3. Install dependencies and set up the environment:
   ```bash
   uv sync
   ```

### Usage

Run the application using `uv`:

#### CLI Version
```bash
# Default mode (Ball/Screenshot)
uv run main.py

# Air Painter mode
uv run main.py --mode paint

# Finger Count mode
uv run main.py --mode number

# Rock Paper Scissors mode
uv run main.py --mode rps

# Virtual Mouse mode
uv run main.py --mode mouse

# Camera Zoom mode
uv run main.py --mode zoom

# Optional: choose a different webcam or model location
uv run main.py --mode ball --camera-index 1 --model-path /path/to/hand_landmarker.task
```

#### Web Version (Streamlit)
```bash
uv run streamlit run streamlit_app.py
```

Press **'q'** to quit the CLI application. For the web version, use the "Stop" button or close the browser tab.

> **Note**: the web version executes on the server, not on your machine. Virtual Mouse is therefore disabled there (it would move the server's cursor), and screenshots taken in Energy Ball mode are saved to the server's filesystem.

## 📁 Project Structure

- `pouce/gestures.py` — landmark geometry and finger-state detection
- `pouce/config.py` — configuration dataclass and model-file check
- `pouce/modes/` — one module per mode, the shared `BaseMode`, and the `MODES` registry (each mode declares its own label/description)
- `pouce/app.py` — CLI entry point and the OpenCV/MediaPipe loop
- `main.py` — thin CLI wrapper (`uv run main.py`)
- `streamlit_app.py` — web version, built from the same `MODES` registry
- `tests/` — unit tests for the gesture math and mode logic (no webcam required)

Adding a new mode only requires creating a class in `pouce/modes/` and registering it in `MODES`; both the CLI and the web UI pick it up automatically.

## 🧪 Development

```bash
uv sync                 # installs dev dependencies (pytest, ruff) too
uv run pytest           # run the test suite
uv run ruff check .     # lint
uv run ruff format .    # format
```

CI (GitHub Actions) runs the linter, a format check, and the tests on every push and pull request.

## 🧠 How it Works

The detection logic evolved through three iterations to achieve robustness:

1. **Y-Coordinates**: Initially based on tip height (failed on hand rotation).
2. **Wrist Distance**: Based on distance from the wrist (failed on thumb and perspective).
3. **Angles & Palm (Current)**: Combines joint angles (MCP-PIP-TIP) and palm center proximity for the thumb, providing a stable experience regardless of hand orientation.
