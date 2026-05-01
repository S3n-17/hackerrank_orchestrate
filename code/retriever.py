import os
import glob
from typing import List, Dict, Tuple
import pandas as pd
import numpy as np
import openai
from dotenv import load_dotenv

load_dotenv()

class CorpusRetriever:
    def __init__(self, data_dir: str = "../data"):
        self.data_dir = data_dir
        self.documents = []
        self.embeddings = None
        
        # Use OpenAI embeddings if API key available
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.embedding_client = openai.OpenAI(api_key=api_key)
        else:
            self.embedding_client = None
        
        self.load_corpus()
        if self.embedding_client:
            self.build_index()
    
    def load_corpus(self):
        """Load all markdown files from the data directory"""
        for company in ['hackerrank', 'claude', 'visa']:
            company_dir = os.path.join(self.data_dir, company)
            if os.path.exists(company_dir):
                for md_file in glob.glob(os.path.join(company_dir, '**/*.md'), recursive=True):
                    try:
                        with open(md_file, 'r', encoding='utf-8') as f:
                            content = f.read()
                            # Extract title from frontmatter or first line
                            lines = content.split('\n')
                            title = ""
                            for line in lines[:10]:
                                if line.startswith('# '):
                                    title = line[2:].strip()
                                    break
                                elif line.startswith('title:'):
                                    title = line[7:].strip().strip('"')
                                    break
                            
                            self.documents.append({
                                'company': company,
                                'file': md_file,
                                'title': title,
                                'content': content,
                                'path': md_file
                            })
                    except Exception as e:
                        print(f"Error loading {md_file}: {e}")
    
    def build_index(self):
        """Build embeddings index"""
        if not self.documents:
            return
            
        texts = [f"{doc['title']}\n{doc['content'][:1000]}" for doc in self.documents]
        
        # Use OpenAI embeddings
        try:
            response = self.embedding_client.embeddings.create(
                input=texts,
                model="text-embedding-3-small"
            )
            self.embeddings = np.array([emb.embedding for emb in response.data])
        except Exception as e:
            print(f"Error building embeddings: {e}")
            self.embeddings = None
    
    def retrieve(self, query: str, company: str = None, top_k: int = 5) -> List[Dict]:
        """Retrieve relevant documents for a query"""
        if not self.embeddings:
            # Fallback: return documents containing query terms
            results = []
            query_lower = query.lower()
            for doc in self.documents:
                if company and company.lower() != 'none' and doc['company'].lower() != company.lower():
                    continue
                content_lower = doc['content'].lower()
                if any(word in content_lower for word in query_lower.split()):
                    results.append({
                        'document': doc,
                        'similarity': 0.5,  # Dummy similarity
                        'content': doc['content'][:2000]
                    })
                    if len(results) >= top_k:
                        break
            return results
            
        # Filter by company if specified
        indices = range(len(self.documents))
        if company and company.lower() != 'none':
            indices = [i for i, doc in enumerate(self.documents) 
                      if doc['company'].lower() == company.lower()]
        
        if not indices:
            # If no company match, search all
            indices = range(len(self.documents))
        
        # Encode query
        try:
            response = self.embedding_client.embeddings.create(
                input=[query],
                model="text-embedding-3-small"
            )
            query_emb = np.array(response.data[0].embedding)
        except:
            # Fallback to keyword search
            return self.retrieve(query, company, top_k)
        
        # Calculate similarities
        doc_embeddings = self.embeddings[indices]
        similarities = np.dot(doc_embeddings, query_emb) / (
            np.linalg.norm(doc_embeddings, axis=1) * np.linalg.norm(query_emb)
        )
        
        # Get top results
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:  # Threshold
                doc_idx = indices[idx]
                doc = self.documents[doc_idx]
                results.append({
                    'document': doc,
                    'similarity': similarities[idx],
                    'content': doc['content'][:2000]
                })
        
        return results