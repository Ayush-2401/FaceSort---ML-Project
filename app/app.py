import os
import sys

# Add project root to sys.path so 'from app.x' imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sqlite3
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import json
import uuid
# Imports
import cv2
import numpy as np
import numpy as np
import datetime
from facenet_pytorch import MTCNN
from image_processor import apply_clahe, get_embedding
from vector_engine import VectorIndex

from sklearn.cluster import DBSCAN

app = Flask(__name__, template_folder='../templates', static_folder='../static')

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
BLOB_STORE = os.path.join(PROJECT_ROOT, 'data', 'blob_store')
DB_PATH = os.path.join(PROJECT_ROOT, 'database', 'facesort.db')
INDEX_PATH = os.path.join(PROJECT_ROOT, 'database', 'vector_index.pkl')

# Initialize Engine
vector_index = VectorIndex(index_path=INDEX_PATH)
# Initialize MTCNN for auto-detection
mtcnn = MTCNN(keep_all=True, device='cpu') # Use 'cuda' if available, but cpu for safety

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
        
        # Check and update schema for is_processed
        check_and_update_schema()
    else:
        print(f"Error: Schema file not found at {schema_path}")

def check_and_update_schema():
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        # --- Images_Table ---
        cursor.execute("PRAGMA table_info(Images_Table)")
        img_columns = [column[1] for column in cursor.fetchall()]
        
        if 'is_processed' not in img_columns:
            print("Adding is_processed to Images_Table...")
            cursor.execute("ALTER TABLE Images_Table ADD COLUMN is_processed INTEGER DEFAULT 0")
            
        if 'is_deleted' not in img_columns:
            print("Adding is_deleted to Images_Table...")
            cursor.execute("ALTER TABLE Images_Table ADD COLUMN is_deleted INTEGER DEFAULT 0")
            
        if 'deleted_at' not in img_columns:
            print("Adding deleted_at to Images_Table...")
            cursor.execute("ALTER TABLE Images_Table ADD COLUMN deleted_at TIMESTAMP")
            
        if 'Hash' not in img_columns:
             print("Adding Hash to Images_Table...")
             cursor.execute("ALTER TABLE Images_Table ADD COLUMN Hash TEXT")

        # --- People_Table ---
        cursor.execute("PRAGMA table_info(People_Table)")
        ppl_columns = [column[1] for column in cursor.fetchall()]
        
        if 'is_deleted' not in ppl_columns:
            print("Adding is_deleted to People_Table...")
            cursor.execute("ALTER TABLE People_Table ADD COLUMN is_deleted INTEGER DEFAULT 0")
            
        if 'deleted_at' not in ppl_columns:
            print("Adding deleted_at to People_Table...")
            cursor.execute("ALTER TABLE People_Table ADD COLUMN deleted_at TIMESTAMP")

        if 'Profile_Face_Link_ID' not in ppl_columns:
             print("Adding Profile_Face_Link_ID to People_Table...")
             cursor.execute("ALTER TABLE People_Table ADD COLUMN Profile_Face_Link_ID INTEGER")
        
        # Create Pending_Faces Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS Pending_Faces (
                Face_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                Image_ID INTEGER NOT NULL,
                Region_Coords TEXT NOT NULL,
                Predicted_Label TEXT,
                Confidence REAL,
                Created_Date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                Embedding BLOB,
                Cluster_ID INTEGER,
                FOREIGN KEY (Image_ID) REFERENCES Images_Table(Image_ID)
            )
        ''')
        
        # Check for new columns in Pending_Faces if it existed
        cursor.execute("PRAGMA table_info(Pending_Faces)")
        pf_columns = [column[1] for column in cursor.fetchall()]
        
        if 'Embedding' not in pf_columns:
            print("Adding Embedding to Pending_Faces...")
            cursor.execute("ALTER TABLE Pending_Faces ADD COLUMN Embedding BLOB")
            
        if 'Cluster_ID' not in pf_columns:
            print("Adding Cluster_ID to Pending_Faces...")
            cursor.execute("ALTER TABLE Pending_Faces ADD COLUMN Cluster_ID INTEGER")

        conn.commit()
    except Exception as e:
        print(f"Schema update error: {e}")
    finally:
        conn.close()

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def index(path):
    if path.startswith('api/') or path.startswith('images/') or path.startswith('static/'):
        return "Not Found", 404
    return render_template('index.html')

@app.route('/api/images')
def get_images():
    filter_type = request.args.get('filter')
    conn = get_db_connection()
    
    if filter_type == 'unprocessed':
        images = conn.execute('SELECT * FROM Images_Table WHERE is_deleted = 0 AND is_processed = 0 ORDER BY Upload_Date DESC').fetchall()
    else:
        images = conn.execute('SELECT * FROM Images_Table WHERE is_deleted = 0 ORDER BY Upload_Date DESC').fetchall()
        
    conn.close()
    
    # Return list of dicts
    return jsonify([{
        'id': img['Image_ID'],
        'path': f"/images/{img['Physical_Path']}",
        'thumb': f"/images/thumb/{img['Physical_Path']}",
        'filename': img['Physical_Path'],
        'processed': bool(img['is_processed'])
    } for img in images])

@app.route('/images/thumb/<path:filename>')
def serve_thumbnail(filename):
    try:
        # Prevent traversal
        filename = secure_filename(filename)
        file_path = os.path.join(BLOB_STORE, filename)
        
        if not os.path.exists(file_path):
            return "File not found", 404
            
        # Read and Resize
        img = cv2.imread(file_path)
        if img is None:
            return "Invalid image", 400
            
        # Calculate resize
        h, w = img.shape[:2]
        target_w = 300
        if w > target_w:
            scale = target_w / w
            new_h = int(h * scale)
            img = cv2.resize(img, (target_w, new_h))
            
        # Encode
        _, buffer = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        
        from flask import make_response
        response = make_response(buffer.tobytes())
        response.headers['Content-Type'] = 'image/jpeg'
        # Cache for 1 hour
        response.headers['Cache-Control'] = 'public, max-age=3600'
        return response
        
    except Exception as e:
        print(f"Thumb error: {e}")
        return "Error", 500

@app.route('/images/crop/<path:filename>')
def serve_crop(filename):
    try:
        # Prevent traversal
        filename = secure_filename(filename)
        file_path = os.path.join(BLOB_STORE, filename)
        
        box_str = request.args.get('box')
        if not box_str: return "Missing box", 400
        
        # Parse box
        try:
            x, y, w, h = [int(c) for c in box_str.split(',')]
        except:
            return "Invalid box", 400
            
        if not os.path.exists(file_path):
            return "File not found", 404
            
        # Read and Crop
        img = cv2.imread(file_path)
        if img is None:
            return "Invalid image", 400
            
        # Ensure bounds
        img_h, img_w = img.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        
        if w <= 0 or h <= 0: return "Invalid crop dims", 400

        crop = img[y:y+h, x:x+w]
        
        # Resize if crop is too large (optimization)
        # For thumbnails, 200px is enough
        if w > 200 or h > 200:
             scale = 200 / max(w, h)
             new_w = int(w * scale)
             new_h = int(h * scale)
             crop = cv2.resize(crop, (new_w, new_h))
             
        # Encode
        _, buffer = cv2.imencode('.jpg', crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        
        from flask import make_response
        response = make_response(buffer.tobytes())
        response.headers['Content-Type'] = 'image/jpeg'
        # Cache aggressively
        response.headers['Cache-Control'] = 'public, max-age=86400' 
        return response
        
    except Exception as e:
        print(f"Crop error: {e}")
        return "Error", 500

@app.route('/api/mark_processed', methods=['POST'])
def mark_processed():
    try:
        data = request.json
        filename = data.get('image_filename')
        if not filename: return jsonify({'error': 'Missing filename'}), 400
        
        conn = get_db_connection()
        conn.execute("UPDATE Images_Table SET is_processed = 1 WHERE Physical_Path = ?", (filename,))
        conn.commit()
        conn.close()
        return jsonify({'status': 'success'})
    except Exception as e:
        print(f"Error marking processed: {e}")
        return jsonify({'error': str(e)}), 500

def update_clusters(conn):
    """
    Runs clustering on all Pending_Faces and updates Cluster_ID.
    This uses DBSCAN on embeddings.
    """
    try:
        # Fetch all pending faces with embeddings
        cursor = conn.cursor()
        rows = cursor.execute("SELECT Face_ID, Embedding FROM Pending_Faces WHERE Embedding IS NOT NULL").fetchall()
        
        if not rows: return
        
        ids = []
        embeddings = []
        
        for row in rows:
            ids.append(row['Face_ID'])
            # Deserialize
            emb_blob = row['Embedding']
            if emb_blob:
                emb = np.frombuffer(emb_blob, dtype=np.float32) # Assuming float32
                embeddings.append(emb)
        
        if not embeddings: return
        
        X = np.array(embeddings)
        if len(X) == 0: return

        # DBSCAN
        # eps=0.6 matches our recognition threshold
        # min_samples=1 so even single items get a cluster ID (easier for UI)
        clustering = DBSCAN(eps=0.6, min_samples=1, metric='euclidean').fit(X)
        labels = clustering.labels_
        
        # Update DB
        batch = []
        for face_id, label in zip(ids, labels):
            batch.append((int(label), face_id))
            
        cursor.executemany("UPDATE Pending_Faces SET Cluster_ID = ? WHERE Face_ID = ?", batch)
        conn.commit()
        print(f"Updated clusters for {len(ids)} faces. Found {len(set(labels))} clusters.")
        
    except Exception as e:
        print(f"Clustering error: {e}")

def process_image(filename):
    """
    Background processing task:
    1. Load Image
    2. Detect Faces
    3. Recognize (High Confidence -> Auto Label | Low Confidence -> Pending Queue)
    4. Mark Image Processed
    """
    conn = get_db_connection()
    try:
        image_path = os.path.join(BLOB_STORE, filename)
        img = cv2.imread(image_path)
        if img is None: 
            print(f"Failed to load {filename}")
            return

        cursor = conn.cursor()
        cursor.execute("SELECT Image_ID FROM Images_Table WHERE Physical_Path = ?", (filename,))
        row = cursor.fetchone()
        if not row: return # Should be there
        image_id = row['Image_ID']

        # Detect
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(img_rgb)
        
        if boxes is not None:
            for box in boxes:
                x, y, x2, y2 = [int(b) for b in box]
                w = x2 - x
                h = y2 - y
                
                # Check Overlap with Existing (if re-processing)
                current_box = [x, y, w, h]
                # ... skipping strict check for MVP, assuming clean state for new uploads
                
                face_crop = img[y:y+h, x:x+w]
                if face_crop.size == 0: continue
                
                balanced = apply_clahe(face_crop)
                vector = get_embedding(balanced)
                
                label_guess = "Unknown"
                confidence = 0.0
                
                if vector is not None:
                    name, dist = vector_index.find_match(vector)
                    if name:
                        # Distance: Lower is better. 
                        # Thresholds: < 0.6 is good match usually.
                        label_guess = name
                        confidence = 1.0 - dist # Approximate mapping
                        
                        if dist < 0.6: # High confidence threshold
                            # Auto Label
                            print(f"Auto-labeling {name} (dist {dist:.2f})")
                            
                            # Ensure Person Exists
                            cursor.execute("INSERT OR IGNORE INTO People_Table (Name) VALUES (?)", (name,))
                            cursor.execute("SELECT Person_ID FROM People_Table WHERE Name = ?", (name,))
                            person_id = cursor.fetchone()['Person_ID']
                            
                            roi_str = f"{x},{y},{w},{h}"
                            cursor.execute("INSERT INTO Face_Link_Table (Image_ID, Person_ID, Region_Coords) VALUES (?, ?, ?)", 
                                           (image_id, person_id, roi_str))
                            
                            # Add to index? It's already known, but more samples help?
                            # vector_index.add_vector(name, vector) 
                            continue # Logic Done for this face
                
                # If we are here, it's Unknown or Low Confidence
                # Add to Pending Queue
                roi_str = f"{x},{y},{w},{h}"
                
                # Serialize Embedding
                emb_blob = vector.tobytes() if vector is not None else None
                
                cursor.execute("INSERT INTO Pending_Faces (Image_ID, Region_Coords, Predicted_Label, Confidence, Embedding) VALUES (?, ?, ?, ?, ?)",
                               (image_id, roi_str, label_guess, confidence, emb_blob))

        # Mark Processed
        cursor.execute("UPDATE Images_Table SET is_processed = 1 WHERE Image_ID = ?", (image_id,))
        conn.commit()
        
        # Run Clustering after processing
        update_clusters(conn)
            
    except Exception as e:
        print(f"Processing error for {filename}: {e}")
    finally:
        conn.close()

@app.route('/api/faces/pending')
def get_pending_faces():
    conn = get_db_connection()
    # Join with Images to get path
    query = '''
        SELECT pf.Face_ID, pf.Region_Coords, pf.Predicted_Label, i.Physical_Path
        FROM Pending_Faces pf
        JOIN Images_Table i ON pf.Image_ID = i.Image_ID
        ORDER BY pf.Created_Date ASC
    '''
    rows = conn.execute(query).fetchall()
    conn.close()
    
    results = []
    for row in rows:
        coords = [int(c) for c in row['Region_Coords'].split(',')]
        results.append({
            'id': row['Face_ID'],
            'box': coords, # [x, y, w, h]
            'label': row['Predicted_Label'],
            'image': row['Physical_Path'],
            'imageUrl': f"/images/{row['Physical_Path']}"
        })
    return jsonify(results)




def process_pending_queue_for_match(target_name, conn):
    """
    Scans the Pending_Faces table for matches against the newly updated target_name.
    Optimized to use stored embeddings directly.
    """
    print(f"Scanning pending queue for {target_name}...")
    try:
        cursor = conn.cursor()
        
        # Get Person ID
        cursor.execute("SELECT Person_ID FROM People_Table WHERE Name = ?", (target_name,))
        row = cursor.fetchone()
        if not row: return
        person_id = row['Person_ID']

        # Get all pending faces that have embeddings
        pending_faces = conn.execute("SELECT Face_ID, Image_ID, Region_Coords, Embedding FROM Pending_Faces WHERE Embedding IS NOT NULL").fetchall()
        
        count = 0
        batch_delete = []
        batch_insert = []
        
        for face in pending_faces:
             face_id = face['Face_ID']
             image_id = face['Image_ID']
             roi_str = face['Region_Coords']
             emb_blob = face['Embedding']
             
             if not emb_blob: continue

             # deserialize
             vector = np.frombuffer(emb_blob, dtype=np.float32)
             
             name, dist = vector_index.find_match(vector)
             # Strict Check
             if name == target_name and dist < 0.6:
                 # Add Link
                 batch_insert.append((image_id, person_id, roi_str))
                 batch_delete.append((face_id,))
                 
                 # NEW: Reinforce the model with this vector too
                 # This helps find "Face C" that looks like "Face B" even if "Face A" was the original label
                 vector_index.add_vector(target_name, vector)
                 
                 count += 1
        
        if count > 0:
            print(f"Auto-resolving {count} faces for {target_name}")
            cursor.executemany("INSERT INTO Face_Link_Table (Image_ID, Person_ID, Region_Coords) VALUES (?, ?, ?)", batch_insert)
            cursor.executemany("DELETE FROM Pending_Faces WHERE Face_ID = ?", batch_delete)
            conn.commit()
            
            # Return list of deleted face_ids
            return [x[0] for x in batch_delete]
            
        return []
            
    except Exception as e:
        print(f"Error in auto-resolve: {e}")
        return []

@app.route('/api/faces/suggestions')
def get_face_suggestions():
    """
    Returns a list of verification pairs:
    {
        'id': pending_face_id,
        'pending_image': url_to_crop,
        'suggested_name': 'John',
        'reference_image': url_to_john_face,
        'distance': 0.7
    }
    """
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        # 1. Get all pending faces with embeddings
        # Limit to 20 for UI responsiveness
        rows = conn.execute("""
            SELECT pf.Face_ID, pf.Region_Coords, pf.Embedding, i.Physical_Path 
            FROM Pending_Faces pf
            JOIN Images_Table i ON pf.Image_ID = i.Image_ID
            WHERE pf.Embedding IS NOT NULL
            LIMIT 50
        """).fetchall()
        
        suggestions = []
        
        for row in rows:
            emb_blob = row['Embedding']
            vector = np.frombuffer(emb_blob, dtype=np.float32)
            
            # 2. Find closest match in index
            # Pass high tolerance to ensure we get a name for suggestions logic
            name, dist = vector_index.find_match(vector, tolerance=1.0)
            
            # Threshold: "Ambiguous but likely" -> 0.4 to 0.8
            # If default strict is 0.6, then <0.6 would be auto-resolved (usually).
            # But the auto-resolve loop might not have run or this is a fresh start.
            # We want to show ANYTHING that looks like a match.
            if name and dist < 1.0:
                # NEW: Check if this pair (Face_ID, Name) has been rejected before
                rejected = conn.execute(
                    "SELECT 1 FROM Rejected_Suggestions WHERE Face_ID = ? AND Suggested_Name = ?", 
                    (row['Face_ID'], name)
                ).fetchone()
                
                if rejected:
                    continue

                # 3. Get Reference Image for 'name'
                # Cache this query in production, but okay for now
                cursor.execute("""
                    SELECT i.Physical_Path, fl.Region_Coords
                    FROM Face_Link_Table fl
                    JOIN People_Table p ON fl.Person_ID = p.Person_ID
                    JOIN Images_Table i ON fl.Image_ID = i.Image_ID
                    WHERE p.Name = ?
                    LIMIT 1
                """, (name,))
                ref_row = cursor.fetchone()
                
                if ref_row:
                    pending_box = [int(c) for c in row['Region_Coords'].split(',')]
                    ref_box = [int(c) for c in ref_row['Region_Coords'].split(',')]
                    
                    suggestions.append({
                        'id': row['Face_ID'],
                        'pending_image': row['Physical_Path'], 
                        'pending_box': pending_box,
                        'suggested_name': name,
                        'reference_image': ref_row['Physical_Path'],
                        'reference_box': ref_box,
                        'distance': float(dist)
                    })
        
        return jsonify(suggestions)
        
    except Exception as e:
        print(f"Error suggestions: {e}")
        return jsonify([]), 500
    finally:
        conn.close() 

@app.route('/api/faces/reject_suggestion', methods=['POST'])
def reject_suggestion():
    data = request.json
    face_id = data.get('face_id')
    name = data.get('name')
    if not face_id or not name: return jsonify({'error': 'Missing data'}), 400

    conn = get_db_connection()
    try:
        # 1. Get Cluster ID for this face
        cursor = conn.cursor()
        cursor.execute("SELECT Cluster_ID FROM Pending_Faces WHERE Face_ID = ?", (face_id,))
        row = cursor.fetchone()
        
        faces_to_reject = [face_id]
        
        if row and row['Cluster_ID'] is not None:
            cluster_id = row['Cluster_ID']
            # Find all other faces in this cluster
            rows = cursor.execute("SELECT Face_ID FROM Pending_Faces WHERE Cluster_ID = ?", (cluster_id,)).fetchall()
            for r in rows:
                if r['Face_ID'] not in faces_to_reject:
                    faces_to_reject.append(r['Face_ID'])
        
        # 2. Bulk Insert into Rejected_Suggestions
        # We use executemany for efficiency
        batch = [(fid, name) for fid in faces_to_reject]
        conn.executemany("INSERT OR IGNORE INTO Rejected_Suggestions (Face_ID, Suggested_Name) VALUES (?, ?)", batch)
        
        conn.commit()
        print(f"Rejected '{name}' for {len(faces_to_reject)} face(s) (Cluster propagation)")
        return jsonify({'status': 'rejected', 'count': len(faces_to_reject)})
    except Exception as e:
        print(f"Rejection error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/faces/delete', methods=['POST'])
def delete_faces():
    data = request.json
    face_ids = data.get('face_ids', [])
    if not face_ids: return jsonify({'error': 'No IDs'}), 400
    
    conn = get_db_connection()
    try:
        placeholder = ','.join('?' for _ in face_ids)
        conn.execute(f"DELETE FROM Pending_Faces WHERE Face_ID IN ({placeholder})", face_ids)
        conn.commit()
        return jsonify({'status': 'deleted'})
    finally:
        conn.close()

@app.route('/api/faces/confirm', methods=['POST'])
def confirm_face():
    conn = get_db_connection()
    try:
        data = request.json
        name = data.get('name')
        
        # Can be single face_id OR cluster_id OR list of face_ids
        face_id = data.get('face_id')
        cluster_id = data.get('cluster_id')
        face_ids = data.get('face_ids')
        
        if not name: return jsonify({'error': 'Missing name'}), 400
        if not face_id and cluster_id is None and not face_ids: return jsonify({'error': 'Missing ID'}), 400
        
        cursor = conn.cursor()
        
        # 1. Update/Create Person
        cursor.execute("INSERT OR IGNORE INTO People_Table (Name) VALUES (?)", (name,))
        cursor.execute("SELECT Person_ID FROM People_Table WHERE Name = ?", (name,))
        person_id = cursor.fetchone()['Person_ID']

        faces_to_process = []
        
        # Collect Faces
        # Collect Faces
        # Case A: Specific List of Face IDs
        face_ids_list = data.get('face_ids', [])
        
        if face_ids_list:
             # Process specific IDs
             placeholder = ','.join('?' for _ in face_ids_list)
             query = f"SELECT Face_ID, Image_ID, Region_Coords, Embedding FROM Pending_Faces WHERE Face_ID IN ({placeholder})"
             rows = cursor.execute(query, face_ids_list).fetchall()
             for r in rows:
                 faces_to_process.append(r)
                 
        elif cluster_id is not None:
             # Bulk Mode (Legacy or Fallback)
             rows = cursor.execute("SELECT Face_ID, Image_ID, Region_Coords, Embedding FROM Pending_Faces WHERE Cluster_ID = ?", (cluster_id,)).fetchall()
             for r in rows:
                 faces_to_process.append(r)
                 
        elif face_id:
             # Single Mode (Legacy)
             r = cursor.execute("SELECT Face_ID, Image_ID, Region_Coords, Embedding FROM Pending_Faces WHERE Face_ID = ?", (face_id,)).fetchone()
             if r:
                 faces_to_process.append(r)
        
        if not faces_to_process:
            return jsonify({'error': 'No faces found to confirm'}), 404
            
        print(f"Confirming {len(faces_to_process)} faces for {name}")

        for face_row in faces_to_process:
            f_id = face_row['Face_ID']
            img_id = face_row['Image_ID']
            roi_str = face_row['Region_Coords']
            emb_blob = face_row['Embedding']
            
            # 2. Add Link
            cursor.execute("INSERT INTO Face_Link_Table (Image_ID, Person_ID, Region_Coords) VALUES (?, ?, ?)", 
                        (img_id, person_id, roi_str))
                        
            # 3. Remove from Pending
            cursor.execute("DELETE FROM Pending_Faces WHERE Face_ID = ?", (f_id,))
            
            # 4. Update Vector Index (Training)
            if emb_blob:
                vector = np.frombuffer(emb_blob, dtype=np.float32)
                vector_index.add_vector(name, vector)
                # print(f"Updated index for {name}")

        conn.commit()
        
        # 5. Auto-Resolve other pending faces (using new index data)
        # This will catch other clusters or unclustered faces that match
        process_pending_queue_for_match(name, conn)
        
        return jsonify({'status': 'success', 'count': len(faces_to_process)})
        
    except Exception as e:
        conn.rollback()
        print(e)
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file:
        original_filename = secure_filename(file.filename)
        _, ext = os.path.splitext(original_filename)
        # Generate unique filename
        filename = f"{uuid.uuid4().hex}{ext}"
        
        save_path = os.path.join(BLOB_STORE, filename)
        file.save(save_path)
        
        # Insert into DB
        conn = get_db_connection()
        try:
            conn.execute("INSERT OR IGNORE INTO Images_Table (Physical_Path, Hash, is_processed) VALUES (?, ?, 0)", (filename, filename))
            conn.commit()
        except Exception as e:
            print(f"Db insert error: {e}")
        finally:
            conn.close()
        
        # Trigger Background Processing
        process_image(filename)
        
        return jsonify({'message': 'Image uploaded & processed', 'filename': filename, 'path': f'/images/{filename}'})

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

            # DATA COLLECTION FOR FINE-TUNING
            # Save hard examples (manual corrections)
            try:
                training_csv = os.path.join(PROJECT_ROOT, 'data', 'training_data', 'annotations.csv')
                with open(training_csv, 'a') as f:
                    # Format: filename, x, y, w, h, label
                    f.write(f"{filename},{x},{y},{w},{h},{label}\n")
            except Exception as log_err:
                print(f"Failed to log training data: {log_err}")
        
        conn.commit()
        return jsonify({'status': 'success', 'message': f'Processed {len(rois)} faces'})
        
    except Exception as e:
        conn.rollback()
        print(e)
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

def calculate_iou(boxA, boxB):
    # box = [x, y, w, h]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

@app.route('/api/detect_faces', methods=['POST'])
def detect_faces():
    try:
        data = request.json
        filename = data.get('image_filename')
        
        image_path = os.path.join(BLOB_STORE, filename)
        img = cv2.imread(image_path)
        if img is None: return jsonify([])
        
        # Check for existing labeled faces in DB
        existing_faces = []
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT Image_ID FROM Images_Table WHERE Physical_Path = ?", (filename,))
            img_row = cursor.fetchone()
            if img_row:
                image_id = img_row['Image_ID']
                # Get linked faces
                cursor.execute("SELECT Region_Coords FROM Face_Link_Table WHERE Image_ID = ?", (image_id,))
                rows = cursor.fetchall()
                for r in rows:
                    if r['Region_Coords']:
                        coords = [int(c) for c in r['Region_Coords'].split(',')]
                        existing_faces.append(coords)
        except Exception as db_e:
            print(f"DB Check error: {db_e}")
        finally:
            conn.close()

        # Convert to RGB for MTCNN
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect
        boxes, _ = mtcnn.detect(img_rgb)
        
        results = []
        if boxes is not None:
            for box in boxes:
                x, y, x2, y2 = [int(b) for b in box]
                w = x2 - x
                h = y2 - y
                current_box = [x, y, w, h]
                
                # Check overlap with existing
                is_labeled = False
                for ex_box in existing_faces:
                    if calculate_iou(current_box, ex_box) > 0.5:
                        is_labeled = True
                        break
                
                # Recognition
                # Crop face
                face_crop = img[y:y+h, x:x+w]
                
                label = "Unknown"
                if face_crop.size > 0:
                     balanced = apply_clahe(face_crop)
                     vector = get_embedding(balanced)
                     if vector is not None:
                         name, dist = vector_index.find_match(vector)
                         if name:
                             label = name
                
                results.append({
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'label': label,
                    'is_labeled': is_labeled
                })
        
        return jsonify(results)
    except Exception as e:
        print(f"Error in detect_faces: {e}")
        return jsonify([]), 500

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

@app.route('/')
def index_fallback():
    # New React UI
    return render_template('index.html')

@app.route('/v1/')
def index_v1():
    return render_template('index_v1.html')

@app.route('/gallery')
def gallery_view_react():
    return render_template('index.html')

@app.route('/annotate')
def annotate_view_react():
    return render_template('index.html')

@app.route('/v1/gallery')
def gallery_view_v1():
    return render_template('gallery_v1.html')

@app.route('/api/people')
def get_people():
    conn = get_db_connection()
    # Get people with image counts and a representative face
    query = '''
        SELECT 
            p.Person_ID, 
            p.Name, 
            COUNT(DISTINCT i.Image_ID) as imageCount,
            -- Thumbnail Logic: Prefer Manual Link, else Latest Link
            COALESCE(
                 (SELECT i2.Physical_Path FROM Face_Link_Table fl3 JOIN Images_Table i2 ON fl3.Image_ID = i2.Image_ID WHERE fl3.Link_ID = p.Profile_Face_Link_ID),
                 (SELECT i.Physical_Path 
                  FROM Face_Link_Table fl2 
                  JOIN Images_Table i ON fl2.Image_ID = i.Image_ID 
                  WHERE fl2.Person_ID = p.Person_ID AND i.is_deleted = 0
                  ORDER BY fl2.Link_ID DESC LIMIT 1)
            ) as thumbnail_path,
            COALESCE(
                 (SELECT fl3.Region_Coords FROM Face_Link_Table fl3 WHERE fl3.Link_ID = p.Profile_Face_Link_ID),
                 (SELECT fl2.Region_Coords 
                  FROM Face_Link_Table fl2 
                  JOIN Images_Table i ON fl2.Image_ID = i.Image_ID 
                  WHERE fl2.Person_ID = p.Person_ID AND i.is_deleted = 0
                  ORDER BY fl2.Link_ID DESC LIMIT 1)
            ) as thumbnail_coords
        FROM People_Table p
        LEFT JOIN Face_Link_Table fl ON p.Person_ID = fl.Person_ID
        LEFT JOIN Images_Table i ON fl.Image_ID = i.Image_ID AND i.is_deleted = 0
        WHERE p.is_deleted = 0
        GROUP BY p.Person_ID
        ORDER BY p.Name
    '''
    people = conn.execute(query).fetchall()
    conn.close()
    
    results = []
    for p in people:
        coords = None
        if p['thumbnail_coords']:
             coords = [int(c) for c in p['thumbnail_coords'].split(',')]
             
        results.append({
            'Person_ID': p['Person_ID'],
            'Name': p['Name'],
            'imageCount': p['imageCount'],
            'thumbnail': {
                'path': f"/images/{p['thumbnail_path']}" if p['thumbnail_path'] else None,
                'box': coords
            }
        })
    return jsonify(results)

@app.route('/api/people/<int:person_id>/images')
def get_person_images(person_id):
    conn = get_db_connection()
    # Get the current profile link ID
    profile_link_id = conn.execute("SELECT Profile_Face_Link_ID FROM People_Table WHERE Person_ID = ?", (person_id,)).fetchone()
    current_profile_id = profile_link_id['Profile_Face_Link_ID'] if profile_link_id else None

    # Join queries to look up "Virtual Folder" contents
    # We want valid images for a specific person
    query = '''
        SELECT i.Physical_Path, fl.Region_Coords, fl.Link_ID 
        FROM Images_Table i
        JOIN Face_Link_Table fl ON i.Image_ID = fl.Image_ID
        WHERE fl.Person_ID = ? AND i.is_deleted = 0
    '''
    rows = conn.execute(query, (person_id,)).fetchall()
    conn.close()
    
    results = []
    for row in rows:
        results.append({
            'path': f"/images/{row['Physical_Path']}",
            'coords': row['Region_Coords'],
            'link_id': row['Link_ID'],
            'is_profile': (row['Link_ID'] == current_profile_id)
        })
        
    return jsonify(results)

@app.route('/api/images')
def get_all_images():
    conn = get_db_connection()
    images = conn.execute('SELECT Physical_Path FROM Images_Table WHERE is_deleted = 0').fetchall()
    conn.close()
    
    results = []
    for row in images:
        results.append({'path': f"/images/{row['Physical_Path']}"})
    return jsonify(results)



# --- Delete & Bin Endpoints ---

@app.route('/api/delete_images', methods=['POST'])
def delete_images():
    conn = get_db_connection()
    try:
        data = request.json
        image_paths = data.get('paths', []) # Use paths to identify for now as frontend has paths
        if not image_paths: return jsonify({'error': 'No images selected'}), 400
        
        placeholders = ','.join('?' for _ in image_paths)
        # Assuming path formatting matches simple filename for MVP, or we parse. 
        # Frontend sends /images/filename.jpg. We need filename.jpg.
        filenames = [p.split('/')[-1] for p in image_paths]
        
        sql = f"UPDATE Images_Table SET is_deleted = 1, deleted_at = ? WHERE Physical_Path IN ({placeholders})"
        conn.execute(sql, [datetime.datetime.now()] + filenames)
        conn.commit()
        return jsonify({'status': 'success'})
    except Exception as e:
        print(f"Error in delete_images: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/people/set_profile_image', methods=['POST'])
def set_profile_image():
    conn = get_db_connection()
    try:
        data = request.json
        person_id = data.get('person_id')
        link_id = data.get('link_id')
        
        if not person_id or not link_id: return jsonify({'error': 'Missing id'}), 400
        
        cursor = conn.cursor()
        cursor.execute("UPDATE People_Table SET Profile_Face_Link_ID = ? WHERE Person_ID = ?", (link_id, person_id))
        conn.commit()
        return jsonify({'status': 'success'})
        
    except Exception as e:
        print(f"Set profile error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/delete_profile', methods=['POST'])
def delete_profile():
    conn = get_db_connection()
    try:
        data = request.json
        person_id = data.get('person_id')
        mode = data.get('mode') # 'all' or 'exclusive'
        
        if not person_id: return jsonify({'error': 'Missing ID'}), 400
        
        cursor = conn.cursor()
        
        # 1. Soft Delete Person
        cursor.execute("UPDATE People_Table SET is_deleted = 1, deleted_at = ? WHERE Person_ID = ?", 
                       (datetime.datetime.now(), person_id))
                       
        # 2. Handle Images
        if mode == 'all':
            # Delete ALL images linked to this person
            # Find images linked to this person
            sub_query = "SELECT Image_ID FROM Face_Link_Table WHERE Person_ID = ?"
            cursor.execute(f"UPDATE Images_Table SET is_deleted = 1, deleted_at = ? WHERE Image_ID IN ({sub_query})", 
                           (datetime.datetime.now(), person_id))
                           
        elif mode == 'exclusive':
            # Delete images ONLY if this person is the ONLY one in them
            # Find images where count of linked people is 1 AND that person is this person
            # OR logic: For each image linked to person, check if other links exist.
            
            # Get images linked to person
            rows = cursor.execute("SELECT Image_ID FROM Face_Link_Table WHERE Person_ID = ?", (person_id,)).fetchall()
            ids_to_delete = []
            for row in rows:
                img_id = row['Image_ID']
                count = cursor.execute("SELECT Count(*) FROM Face_Link_Table WHERE Image_ID = ?", (img_id,)).fetchone()[0]
                if count == 1:
                    ids_to_delete.append(img_id)
            
            if ids_to_delete:
                placeholders = ','.join('?' for _ in ids_to_delete)
                cursor.execute(f"UPDATE Images_Table SET is_deleted = 1, deleted_at = ? WHERE Image_ID IN ({placeholders})",
                               [datetime.datetime.now()] + ids_to_delete)

        conn.commit()
        return jsonify({'status': 'success'})
    except Exception as e:
        conn.rollback()
        print(f"Profile delete error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/bin')
def get_bin():
    conn = get_db_connection()
    # Get deleted images
    images = conn.execute('SELECT Physical_Path, deleted_at FROM Images_Table WHERE is_deleted = 1').fetchall()
    conn.close()
    
    results = []
    for row in images:
        results.append({
            'path': f"/images/{row['Physical_Path']}",
            'deleted_at': row['deleted_at']
        })
    return jsonify(results)

@app.route('/api/restore', methods=['POST'])
def restore_items():
    conn = get_db_connection()
    try:
        data = request.json
        paths = data.get('paths', [])
        filenames = [p.split('/')[-1] for p in paths]
        
        if filenames:
            placeholders = ','.join('?' for _ in filenames)
            
            # 1. Restore Images
            conn.execute(f"UPDATE Images_Table SET is_deleted = 0, deleted_at = NULL WHERE Physical_Path IN ({placeholders})", filenames)
            
            # 2. Restore Linked Profiles (Auto-Heal)
            # If an image is restored, we must ensure the person it belongs to is also visible (not deleted)
            # Find all persons linked to these images
            # We need Image_IDs first.
            
            # Get Image IDs
            rows = conn.execute(f"SELECT Image_ID FROM Images_Table WHERE Physical_Path IN ({placeholders})", filenames).fetchall()
            image_ids = [row['Image_ID'] for row in rows]
            
            if image_ids:
                img_placeholders = ','.join('?' for _ in image_ids)
                
                # Find Person IDs
                link_rows = conn.execute(f"SELECT DISTINCT Person_ID FROM Face_Link_Table WHERE Image_ID IN ({img_placeholders})", image_ids).fetchall()
                person_ids = [row['Person_ID'] for row in link_rows]
                
                if person_ids:
                    p_placeholders = ','.join('?' for _ in person_ids)
                    conn.execute(f"UPDATE People_Table SET is_deleted = 0, deleted_at = NULL WHERE Person_ID IN ({p_placeholders})", person_ids)

            conn.commit()
            
        return jsonify({'status': 'success'})
    except Exception as e:
        print(f"Restore error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/permanent_delete', methods=['POST'])
def permanent_delete():
    conn = get_db_connection()
    try:
        data = request.json
        image_paths = data.get('paths', [])
        if not image_paths: return jsonify({'error': 'No images selected'}), 400
        
        filenames = [p.split('/')[-1] for p in image_paths]
        placeholders = ','.join('?' for _ in filenames)
        
        # 1. Delete from Disk
        # Get paths first just to be sure
        rows = conn.execute(f"SELECT Physical_Path FROM Images_Table WHERE Physical_Path IN ({placeholders})", filenames).fetchall()
        for row in rows:
            try:
                os.remove(os.path.join(BLOB_STORE, row['Physical_Path']))
            except OSError:
                pass # File might be gone properly

        # 2. Delete from DB
        conn.execute(f"DELETE FROM Images_Table WHERE Physical_Path IN ({placeholders})", filenames)
        conn.commit()
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/empty_bin', methods=['POST'])
def empty_bin():
    conn = get_db_connection()
    try:
        # Get files to delete from disk
        rows = conn.execute("SELECT Physical_Path FROM Images_Table WHERE is_deleted = 1").fetchall()
        for row in rows:
            try:
                os.remove(os.path.join(BLOB_STORE, row['Physical_Path']))
            except OSError:
                pass

        conn.execute("DELETE FROM Images_Table WHERE is_deleted = 1")
        conn.commit()
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/people/merge', methods=['POST'])
def merge_people():
    data = request.json
    target_id = data.get('target_id')
    source_ids = data.get('source_ids', [])
    
    if not target_id or not source_ids: return jsonify({'error': 'Missing ids'}), 400
    
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        # 1. Update Face Links
        placeholder = ','.join('?' for _ in source_ids)
        
        # Move faces to target
        cursor.execute(f"UPDATE Face_Link_Table SET Person_ID = ? WHERE Person_ID IN ({placeholder})", 
                      (target_id, *source_ids))
                      
        # 2. Delete Source People
        cursor.execute(f"DELETE FROM People_Table WHERE Person_ID IN ({placeholder})", 
                      (*source_ids,))
                      
        conn.commit()
        
        print(f"Merged {len(source_ids)} profiles into {target_id}")
        return jsonify({'status': 'merged'})
        
    except Exception as e:
        conn.rollback()
        print(f"Merge error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

if __name__ == '__main__':
    # Initialize DB on start (for dev purposes)
    init_db()
    app.run(debug=True)
