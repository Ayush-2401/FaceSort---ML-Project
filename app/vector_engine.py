import pickle
import os
import numpy as np
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors

class VectorIndex:
    def __init__(self, index_path='database/vector_index.pkl'):
        # Determine absolute path relative to this file location or project root logic
        # Assuming run from project root or path is absolute
        self.index_path = index_path
        self.index_data = defaultdict(list) # { 'Person_Name': [vector1, vector2] }
        self.flat_vectors = []
        self.flat_names = []
        self.knn_model = None
        
        self.load_index()

    def load_index(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, 'rb') as f:
                self.index_data = pickle.load(f)
            print(f"Index loaded with {len(self.index_data)} people.")
            self.rebuild_knn()
        else:
            print("No existing index found. Starting fresh.")
            self.index_data = defaultdict(list)

    def save_index(self):
        # Create dir if not exists
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, 'wb') as f:
            pickle.dump(self.index_data, f)
        print("Index saved.")

    def add_vector(self, name, vector):
        if vector is None:
            return
        self.index_data[name].append(vector)
        self.rebuild_knn() # Rebuilds on every add for Phase 1 simplicity. Optimized in production.
        self.save_index()

    def rebuild_knn(self):
        self.flat_vectors = []
        self.flat_names = []
        
        for name, vectors in self.index_data.items():
            for v in vectors:
                self.flat_vectors.append(v)
                self.flat_names.append(name)
        
        if len(self.flat_vectors) > 0:
            self.knn_model = NearestNeighbors(n_neighbors=1, algorithm='brute', metric='euclidean')
            self.knn_model.fit(self.flat_vectors)
        else:
            self.knn_model = None

    def find_match(self, vector, tolerance=0.6):
        # Returns (Name, Distance) or (None, Distance)
        if self.knn_model is None or len(self.flat_vectors) == 0:
            return None, 999.0
            
        # Reshape for query
        query = np.array([vector])
        distances, indices = self.knn_model.kneighbors(query)
        
        best_dist = distances[0][0]
        best_idx = indices[0][0]
        
        if best_dist < tolerance:
            return self.flat_names[best_idx], best_dist
        else:
            return None, best_dist

# Singleton instance or helper can be used by app
