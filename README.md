# AI Gesture-Based Quiz Platform

A smart classroom solution that transforms standard CCTV or webcams into an interactive assessment tool. Students answer multiple-choice questions by simply raising their hands. The system uses face recognition to identify *who* is answering and computer vision to detect *which option* they selected.

## 🚀 Features

*   **Identity-Aware Gesture Tracking:** Combines **InsightFace** (Face Recognition) and **CVZone** (Hand Tracking) to map gestures to specific students.
*   **Generative Question Engine:** Integrated **OpenAI GPT-4** to dynamically generate unique questions from raw teaching plans.
*   **Real-Time WebSocket Pipeline:** Uses Flask-SocketIO for sub-second latency video processing.
*   **Dual-Database Architecture:**
    *   **MongoDB:** Stores quiz sessions, questions, and telemetry.
    *   **PostgreSQL:** Stores structured student data (Face Embeddings, Rosters).

## 🛠️ Tech Stack

*   **Backend:** Python 3.12.4, Flask, Socket.IO
*   **AI/CV:** InsightFace, OpenCV, CVZone, OpenAI API
*   **Database:** PostgreSQL & MongoDB

## 📋 Prerequisites

*   **Python 3.12.4**
*   **MongoDB** & **PostgreSQL**
*   **InsightFace Models** (Auto-downloaded on first run)

## ⚙️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_USERNAME/ai-gesture-quiz-platform.git
    cd ai-gesture-quiz-platform
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configuration:**
    *   Create a `.env` file in the root directory:
        ```env
        OPENAI_API_KEY=your_key
        MONGO_URI=your_mongo_uri
        DB_HOST=your_postgres_host
        DB_USER=your_username
        DB_PASSWORD=your_password
        DB_NAME=your_database_name
        ```

## 🚀 Usage

1.  **Start the Server:**
    ```bash
    python app.py
    ```
    *The server runs on port 0000 by default.*

2.  **Trigger a Quiz:**
    *   Send a POST request to `/content/start_quiz` with the `process_selector_id` and `center_code`.
    *   The system will fetch the lesson plan, generate questions using GPT-4, and open a WebSocket channel.

3.  **Student Interaction:**
    *   The frontend (client) sends video frames to the `process_frame` socket event.
    *   The backend processes the frame, identifies students, detects hand raises, and emits real-time feedback.

## 🛡️ Logic Flow

1.  **Face Detection:** InsightFace locates all faces in the frame.
2.  **Recognition:** Face embeddings are matched against the PostgreSQL student database.
3.  **Hand Association:** Hand bounding boxes are spatially mapped to the nearest face.
4.  **Answer Registration:** If a hand is raised during an active question window, the answer is logged.

---
**Note:** This project is a proof-of-concept for smart classroom automation.