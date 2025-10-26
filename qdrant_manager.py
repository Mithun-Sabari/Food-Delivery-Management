import streamlit as st
import hashlib
import uuid
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PointStruct, Filter, FieldCondition, MatchValue
from typing import Dict, List, Optional, Any

# Qdrant Configuration for local setup
QDRANT_URL = "localhost"
QDRANT_PORT = 6333

class QdrantManager:
    """Manages all Qdrant database operations"""
    
    def __init__(self):
        try:
            # Connect to local Qdrant instance
            self.client = QdrantClient(host=QDRANT_URL, port=QDRANT_PORT)
            # Test connection
            collections = self.client.get_collections()
            st.sidebar.success("✅ Connected to local Qdrant")
            self.init_collections()
        except Exception as e:
            st.sidebar.warning(f"⚠️ Qdrant connection failed: {str(e)}")
            st.sidebar.info("💡 Using fallback in-memory storage")
            self.client = None
            self.init_fallback_storage()
    
    def init_collections(self):
        """Initialize all required collections"""
        collections = [
            "users", "restaurants", "delivery_agents", "menu_items", 
            "orders", "reviews", "notifications", "admin_logs"
        ]
        
        for collection_name in collections:
            try:
                collections_list = self.client.get_collections().collections
                if not any(col.name == collection_name for col in collections_list):
                    self.client.create_collection(
                        collection_name=collection_name,
                        vectors_config=models.VectorParams(
                            size=384,
                            distance=models.Distance.COSINE
                        ),
                    )
            except Exception as e:
                st.error(f"Error creating collection {collection_name}: {str(e)}")
    
    def init_fallback_storage(self):
        """Initialize fallback in-memory storage if Qdrant is unavailable"""
        if 'fallback_data' not in st.session_state:
            st.session_state.fallback_data = {
                'users': {},
                'restaurants': {},
                'delivery_agents': {},
                'menu_items': {},
                'orders': {},
                'reviews': {},
                'notifications': [],
                'admin_logs': []
            }
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate a simple embedding for text"""
        hash_obj = hashlib.md5(text.encode())
        hash_hex = hash_obj.hexdigest()
        
        embedding = []
        for i in range(0, len(hash_hex), 8):
            chunk = hash_hex[i:i+8]
            val = int(chunk, 16) / (16**8)
            embedding.append(val)
        
        while len(embedding) < 384:
            embedding.extend(embedding[:384-len(embedding)])
        
        return embedding[:384]
    
    def insert_data(self, collection_name: str, data: Dict[str, Any], doc_id: str = None) -> str:
        """Insert data into Qdrant collection"""
        if self.client is None:
            doc_id = doc_id or str(uuid.uuid4())
            st.session_state.fallback_data[collection_name][doc_id] = data
            return doc_id
        
        try:
            doc_id = doc_id or str(uuid.uuid4())
            
            searchable_text = " ".join([
                str(v) for k, v in data.items() 
                if k in ['name', 'email', 'description', 'cuisine', 'category']
            ])
            
            vector = self.generate_embedding(searchable_text)
            
            point = PointStruct(
                id=doc_id,
                vector=vector,
                payload=data
            )
            
            self.client.upsert(
                collection_name=collection_name,
                points=[point]
            )
            
            return doc_id
        except Exception as e:
            st.error(f"Error inserting data: {str(e)}")
            return None
    
    def get_data_by_filter(self, collection_name: str, filter_conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get data using filters"""
        if self.client is None:
            results = []
            for doc_id, data in st.session_state.fallback_data.get(collection_name, {}).items():
                match = True
                for key, value in filter_conditions.items():
                    if key not in data or data[key] != value:
                        match = False
                        break
                if match:
                    results.append({**data, 'id': doc_id})
            return results
        
        try:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            
            if conditions:
                filter_obj = Filter(must=conditions)
            else:
                filter_obj = None
            
            search_result = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=filter_obj,
                limit=1000,
                with_payload=True
            )
            
            return [{**point.payload, 'id': point.id} for point in search_result[0]]
        except Exception as e:
            st.error(f"Error getting data: {str(e)}")
            return []
    
    def get_data_by_id(self, collection_name: str, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get single document by ID"""
        if self.client is None:
            data = st.session_state.fallback_data.get(collection_name, {}).get(doc_id)
            return {**data, 'id': doc_id} if data else None
        
        try:
            result = self.client.retrieve(
                collection_name=collection_name,
                ids=[doc_id],
                with_payload=True
            )
            
            if result:
                return {**result[0].payload, 'id': result[0].id}
            return None
        except Exception as e:
            st.error(f"Error getting data by ID: {str(e)}")
            return None
    
    def update_data(self, collection_name: str, doc_id: str, updates: Dict[str, Any]) -> bool:
        """Update existing data"""
        if self.client is None:
            if doc_id in st.session_state.fallback_data.get(collection_name, {}):
                st.session_state.fallback_data[collection_name][doc_id].update(updates)
                return True
            return False
        
        try:
            existing = self.get_data_by_id(collection_name, doc_id)
            if not existing:
                return False
            
            existing.update(updates)
            existing.pop('id', None)
            
            self.insert_data(collection_name, existing, doc_id)
            return True
        except Exception as e:
            st.error(f"Error updating data: {str(e)}")
            return False
    
    def delete_data(self, collection_name: str, doc_id: str) -> bool:
        """Delete data by ID"""
        if self.client is None:
            if doc_id in st.session_state.fallback_data.get(collection_name, {}):
                del st.session_state.fallback_data[collection_name][doc_id]
                return True
            return False
        
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=models.PointIdsList(points=[doc_id])
            )
            return True
        except Exception as e:
            st.error(f"Error deleting data: {str(e)}")
            return False

# Create a cached instance of QdrantManager
def get_qdrant_manager():
    """Get a cached instance of QdrantManager"""
    if 'qdrant_manager' not in st.session_state:
        st.session_state.qdrant_manager = QdrantManager()
    return st.session_state.qdrant_manager