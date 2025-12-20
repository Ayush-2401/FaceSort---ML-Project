import os
import sys

# Add project root to sys.path so 'from app.x' imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sqlite3
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import json
# Imports
import cv2
import numpy as np
from image_processor import apply_clahe, get_embedding
from vector_engine import VectorIndex

app = Flask(__name__, template_folder='../templates', static_folder='../static')

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
BLOB_STORE = os.path.join(PROJECT_ROOT, 'data', 'blob_store')
DB_PATH = os.path.join(PROJECT_ROOT, 'database', 'facesort.db')
INDEX_PATH = os.path.join(PROJECT_ROOT, 'database', 'vector_index.pkl')

# Initialize Engine
vector_index = VectorIndex(index_path=INDEX_PATH)

# Ensure directories exist
os.makedirs(BLOB_STORE, exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    schema_path = os.path.join(PROJECT_ROOT, 'database', 'schema.sql')
    if os.path.exists(schema_path):
        with open(schema_path, 'r') as f:
            schema = f.read()
        conn = get_db_connection()
        conn.executescript(schema)
        conn.close()
        print("Database initialized.")
    else:
        print(f"Error: Schema file not found at {schema_path}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file:
        filename = secure_filename(file.filename)
        # In a real app, handled duplicate filenames or use hashing
        save_path = os.path.join(BLOB_STORE, filename)
        file.save(save_path)
        
        # TODO: Calculate hash and insert into Images_Table
        
        return jsonify({'message': 'Image uploaded', 'filename': filename, 'path': f'/images/{filename}'})

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(BLOB_STORE, filename)

@app.route('/api/save_roi', methods=['POST'])
def save_roi():
    conn = get_db_connection()
    try:
        data = request.json
        filename = data.get('image_filename')
        rois = data.get('rois', [])
        
        image_path = os.path.join(BLOB_STORE, filename)
        if not os.path.exists(image_path):
            return jsonify({'error': 'Image not found'}), 404
            
        # Load Image once
        # Using cv2.imdecode to handle unicode paths on Windows if needed, but imread is usually fine for simple ASCII
        img = cv2.imread(image_path)
        if img is None:
            return jsonify({'error': 'Failed to load image'}), 500

        # Create Image Record if not exists (In real app, done at upload, but here just checking)
        # Assuming Image_ID 1 for now or we query by path. 
        # For this prototype, we'll blindly insert ROIs.
        
        # Check/Insert Person
        for roi in rois:
            x, y, w, h, label = int(roi['x']), int(roi['y']), int(roi['w']), int(roi['h']), roi['label']
            
            # 1. Update People_Table
            cursor = conn.cursor()
            cursor.execute("INSERT OR IGNORE INTO People_Table (Name) VALUES (?)", (label,))
            conn.commit() # Commit to get ID
            
            cursor.execute("SELECT Person_ID FROM People_Table WHERE Name = ?", (label,))
            person_row = cursor.fetchone()
            if not person_row: 
                continue # Should not happen
            person_id = person_row['Person_ID']
            
            # 2. Process Face
            # Initial architecture says: "The system ignores the rest of the image and crops strictly to this user-defined box."
            # Crop
            face_crop = img[y:y+h, x:x+w]
            if face_crop.size == 0: continue
            
            # Step B: Adaptive Balancing
            balanced_face = apply_clahe(face_crop)
            
            # Step C: Embedding
            vector = get_embedding(balanced_face)
            
            # Step D: Indexing
            if vector is not None:
                vector_index.add_vector(label, vector)
                print(f"Vector added for {label}")
            
            # 3. Link Table
            # Note: We need Image_ID. For MVP, let's fetch it or insert it if missing.
            # Assuming upload already did it? 
            # Let's insert blindly into Images_Table if needed or ignore.
            cursor.execute("INSERT OR IGNORE INTO Images_Table (Physical_Path, Hash) VALUES (?, ?)", (filename, filename)) # Hash=Filename for MVP
            
            cursor.execute("SELECT Image_ID FROM Images_Table WHERE Physical_Path = ?", (filename,))
            image_row = cursor.fetchone()
            image_id = image_row['Image_ID']
            
            roi_str = f"{x},{y},{w},{h}"
            cursor.execute("INSERT INTO Face_Link_Table (Image_ID, Person_ID, Region_Coords) VALUES (?, ?, ?)", 
                           (image_id, person_id, roi_str))
        
        conn.commit()
        return jsonify({'status': 'success', 'message': f'Processed {len(rois)} faces'})
        
    except Exception as e:
        conn.rollback()
        print(e)
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/predict_face', methods=['POST'])
def predict_face():
    try:
        data = request.json
        filename = data.get('image_filename')
        roi = data.get('roi') # {x, y, w, h}
        
        image_path = os.path.join(BLOB_STORE, filename)
        img = cv2.imread(image_path)
        if img is None: return jsonify({'name': None})
        
        x, y, w, h = int(roi['x']), int(roi['y']), int(roi['w']), int(roi['h'])
        face_crop = img[y:y+h, x:x+w]
        if face_crop.size == 0: return jsonify({'name': None})
        
        balanced = apply_clahe(face_crop)
        vector = get_embedding(balanced)
        
        if vector is not None:
            name, dist = vector_index.find_match(vector)
            return jsonify({'name': name, 'distance': dist})
        
        return jsonify({'name': None})
    except Exception as e:
        print(e)
        return jsonify({'name': None})

@app.route('/gallery')
def gallery():
    return render_template('gallery.html')

@app.route('/api/people')
def get_people():
    conn = get_db_connection()
    people = conn.execute('SELECT * FROM People_Table ORDER BY Name').fetchall()
    conn.close()
    return jsonify([dict(p) for p in people])

@app.route('/api/people/<int:person_id>/images')
def get_person_images(person_id):
    conn = get_db_connection()
    # Join queries to look up "Virtual Folder" contents
    # We want valid images for a specific person
    query = '''
        SELECT i.Physical_Path, fl.Region_Coords 
        FROM Images_Table i
        JOIN Face_Link_Table fl ON i.Image_ID = fl.Image_ID
        WHERE fl.Person_ID = ?
    '''
    rows = conn.execute(query, (person_id,)).fetchall()
    conn.close()
    
    results = []
    for row in rows:
        results.append({
            'path': f"/images/{row['Physical_Path']}",
            'coords': row['Region_Coords']
        })
        
    return jsonify(results)

if __name__ == '__main__':
    # Initialize DB on start (for dev purposes)
    init_db()
    app.run(debug=True)
