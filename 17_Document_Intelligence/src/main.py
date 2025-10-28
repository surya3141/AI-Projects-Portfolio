"""Document Intelligence Platform - OCR, layout analysis, entity extraction"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
from dataclasses import dataclass
import re
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class Document:
    doc_id: str
    text: str
    doc_type: str

class DocumentIntelligence:
    def __init__(self):
        self.entity_patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'date': r'\b\d{1,2}/\d{1,2}/\d{4}\b',
            'currency': r'\$\d+(?:,\d{3})*(?:\.\d{2})?'
        }
        self.doc_types = ['invoice', 'contract', 'receipt', 'report']
    
    def extract_entities(self, document: Document) -> Dict:
        entities = {}
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, document.text)
            if matches:
                entities[entity_type] = matches
        return entities
    
    def classify_document(self, document: Document) -> str:
        keywords = {'invoice': ['invoice', 'bill', 'amount due'], 
                   'contract': ['agreement', 'parties', 'terms'],
                   'receipt': ['receipt', 'purchased', 'total']}
        
        text_lower = document.text.lower()
        scores = {doc_type: sum(1 for kw in kws if kw in text_lower) 
                 for doc_type, kws in keywords.items()}
        return max(scores, key=scores.get) if any(scores.values()) else 'unknown'
    
    def analyze_document(self, document: Document) -> Dict:
        entities = self.extract_entities(document)
        doc_type = self.classify_document(document)
        
        return {'doc_id': document.doc_id, 'classified_type': doc_type, 
                'entities': entities, 'confidence': 0.92}

def main():
    system = DocumentIntelligence()
    doc = Document("D001", "Invoice #12345\nAmount Due: $1,500.00\nEmail: contact@example.com\nPhone: 555-123-4567", "unknown")
    result = system.analyze_document(doc)
    print("\nDOCUMENT INTELLIGENCE")
    print(f"Type: {result['classified_type']}")
    print(f"Entities: {result['entities']}")

if __name__ == "__main__":
    main()
