# FaceToFile

FaceToFile is a Flask-based web application designed to help users organize, sort, and retrieve images based on facial recognition. It leverages deep learning for face embeddings and vector search to identify and group people across a collection of photos.

## Features

-   **Image Upload**: Easily upload images to the local storage.
-   **Interactive Tagging**: Manually select or adjust face Regions of Interest (ROI) on images.
-   **Face Recognition**: Uses `facenet-pytorch` to generate embeddings for tagged faces.
-   **Vector Search**: Efficiently finds matching faces using a custom vector index.
-   **People Gallery**: Browse your photo collection organized by the people identified in them.
-   **Local Storage**: All images and data are stored locally on your machine.

## Tech Stack

-   **Backend**: Flask (Python)
-   **Database**: SQLite
-   **Computer Vision**: OpenCV, PyTorch, FaceNet
-   **Frontend**: HTML, JavaScript (with potentially Vanilla JS/CSS)

## Prerequisites

-   Python 3.8+
-   pip (Python Package Manager)

## Installation

1.  **Clone or Download** the repository to your local machine.

2.  **Navigate to the project directory**:
    ```bash
    cd FaceToFile
    ```

3.  **Create a Virtual Environment** (Recommended):
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # macOS/Linux
    source .venv/bin/activate
    ```

4.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Start the Application**:
    ```bash
    python app/app.py
    ```
    *Note: The application will automatically initialize the database (`facesort.db`) and create necessary directories (`data/blob_store`) on the first run.*

2.  **Access the Web Interface**:
    Open your web browser and go to:
    `http://127.0.0.1:5000`

3.  **How to Use**:
    -   **Upload**: Go to the main page to upload an image.
    -   **Tag**: After uploading, draw a box around a face to tag it with a name.
    -   **Browse**: Visit the Gallery to see all identified people and their associated images.

## CLI Testing

You can test face recognition via the command line using `test_face.py`. This script uses an automatic face detector (MTCNN) to find faces in an image and match them against your database.

```bash
# Interactive mode
python test_face.py

# Direct file argument
python test_face.py path/to/image.jpg
```

## Project Structure

-   `app/`: Contains the main Flask application code (`app.py`) and logic.
-   `data/`: Stores the uploaded images (`blob_store`).
-   `database/`: Holds the SQLite database (`facesort.db`) and vector index (`vector_index.pkl`).
-   `templates/`: HTML templates for the web interface.
-   `static/`: Static files (CSS, JS, images).
-   `requirements.txt`: Python dependencies.

## License

[MIT License](LICENSE)
