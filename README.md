# FaceSort

FaceSort is an intelligent photo management application that uses advanced face recognition and clustering algorithms to automatically organize and sort your personal photo collections.

## Overview

FaceSort simplifies the process of organizing photos by detecting faces, generating embeddings, and clustering similar faces together. It provides a user-friendly interface to view, label, and manage your photo library.

### Key Features
-   **Automated Face Detection**: Uses MTCNN to accurately detect faces in uploaded images.
-   **Smart Clustering**: Leverages DBSCAN and FaceNet embeddings to group similar faces, reducing manual effort.
-   **Interactive Gallery**: A modern React-based frontend to browse photos and manage person profiles.
-   **Manual Correction**: easy tools to confirm auto-generated labels or correct identification errors.
-   **Efficient Search**: Find all photos of a specific person instantly.

## Tech Stack

### Backend
-   **Language**: Python 3.x
-   **Framework**: Flask
-   **Machine Learning**:
    -   `facenet-pytorch` (InceptionResnetV1 for embeddings, MTCNN for detection)
    -   `scikit-learn` (DBSCAN for clustering)
    -   `torch` & `torchvision`
-   **Image Processing**: OpenCV (`cv2`), Pillow
-   **Database**: SQLite

### Frontend (Gallery Genius)
-   **Framework**: React (Vite)
-   **Language**: TypeScript
-   **UI Library**: Shadcn UI, Radix UI
-   **Styling**: Tailwind CSS
-   **State Management**: Tanstack Query (React Query)
-   **Routing**: React Router

## Project Structure

```
FaceSort/
├── app/                 # Backend Flask application logic
├── gallery-genius/      # Frontend React application
├── data/                # Data storage (images, blobs)
├── database/            # SQLite database files
├── static/              # Static assets for the Flask app (production build)
├── templates/           # HTML templates
├── requirements.txt     # Python dependencies
└── ...
```

## Getting Started

### Prerequisites
-   Python 3.10+
-   Node.js & npm

### Backend Setup

1.  **Create a Virtual Environment** (Recommended)
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Linux/Mac
    source .venv/bin/activate
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Server**
    ```bash
    python app/app.py
    ```
    The backend API will typically run on `http://localhost:5000`.

### Frontend Setup

1.  **Navigate to the Frontend Directory**
    ```bash
    cd gallery-genius
    ```

2.  **Install Dependencies**
    ```bash
    npm install
    ```

3.  **Start the Development Server**
    ```bash
    npm run dev
    ```
    The application will open in your browser (usually `http://localhost:8080` or similar).

## Usage

1.  **Upload Images**: Use the upload button in the web interface to add photos to your gallery.
2.  **Auto-Processing**: The system will automatically detect faces in the background.
3.  **Review Pending Faces**: Go to the "People" or "Pending" section to review recognized clusters.
4.  **Label Faces**: Assign names to clusters. The system learns from these labels to improve future recognition.
5.  **Browse**: Navigate through your organized collection by person or timeline.

## Contributing

1.  Fork the repository.
2.  Create your feature branch (`git checkout -b feature/AmazingFeature`).
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4.  Push to the branch (`git push origin feature/AmazingFeature`).
5.  Open a Pull Request.

## License

[License Name] - See the LICENSE file for details.
