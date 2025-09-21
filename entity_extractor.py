"""
Entity extraction module using spaCy for natural language processing.
Extracts entities and their relationships from text input.
"""

import spacy
import re
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict, Counter

@dataclass
class Entity:
    """Represents an extracted entity with its properties."""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0

@dataclass
class Relationship:
    """Represents a relationship between two entities."""
    source: str
    target: str
    relation_type: str
    confidence: float = 1.0
    context: str = ""

class EntityExtractor:
    """Extracts entities and relationships from text using spaCy."""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize the entity extractor with a spaCy model."""
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Model {model_name} not found. Please install it with:")
            print(f"python -m spacy download {model_name}")
            raise
        
        # Define entity types we're interested in
        self.target_entities = {
            'PERSON', 'ORG', 'GPE', 'NORP', 'FAC', 'LOC', 'PRODUCT', 
            'EVENT', 'WORK_OF_ART', 'LAW', 'LANGUAGE', 'DATE', 'TIME'
        }
        
        # Common relationship patterns
        self.relationship_patterns = [
            r'(\w+)\s+(?:is|was|are|were)\s+(?:a|an|the)?\s*(\w+)',
            r'(\w+)\s+(?:founded|created|built|established)\s+(\w+)',
            r'(\w+)\s+(?:works?|worked)\s+(?:at|for)\s+(\w+)',
            r'(\w+)\s+(?:located|situated)\s+(?:in|at)\s+(\w+)',
            r'(\w+)\s+(?:developed|invented|designed)\s+(\w+)',
        ]
    
    def extract_entities(self, text: str) -> List[Entity]:
        """Extract entities from the given text."""
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in self.target_entities:
                entity = Entity(
                    text=ent.text.strip(),
                    label=ent.label_,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=1.0  # spaCy doesn't provide confidence scores
                )
                entities.append(entity)
        
        return entities
    
    def extract_relationships(self, text: str, entities: List[Entity]) -> List[Relationship]:
        """Extract relationships between entities."""
        relationships = []
        entity_texts = {entity.text.lower() for entity in entities}
        
        # Extract relationships using patterns
        for pattern in self.relationship_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                source, target = match.groups()
                source = source.strip()
                target = target.strip()
                
                # Check if both entities exist in our entity list
                if (source.lower() in entity_texts and 
                    target.lower() in entity_texts and 
                    source.lower() != target.lower()):
                    
                    relationship = Relationship(
                        source=source,
                        target=target,
                        relation_type=self._get_relation_type(pattern),
                        confidence=0.8,
                        context=match.group(0)
                    )
                    relationships.append(relationship)
        
        # Extract co-occurrence relationships (entities appearing in same sentence)
        doc = self.nlp(text)
        for sent in doc.sents:
            sent_entities = [e for e in entities if sent.start <= e.start < sent.end]
            
            for i, entity1 in enumerate(sent_entities):
                for entity2 in sent_entities[i+1:]:
                    if entity1.text != entity2.text:
                        relationship = Relationship(
                            source=entity1.text,
                            target=entity2.text,
                            relation_type="co_occurs_with",
                            confidence=0.6,
                            context=sent.text.strip()
                        )
                        relationships.append(relationship)
        
        return relationships
    
    def _get_relation_type(self, pattern: str) -> str:
        """Map pattern to relation type."""
        if 'is' in pattern or 'was' in pattern:
            return 'is_a'
        elif 'founded' in pattern or 'created' in pattern:
            return 'founded_by'
        elif 'works' in pattern or 'worked' in pattern:
            return 'works_for'
        elif 'located' in pattern or 'situated' in pattern:
            return 'located_in'
        elif 'developed' in pattern or 'invented' in pattern:
            return 'created_by'
        else:
            return 'related_to'
    
    def get_entity_statistics(self, entities: List[Entity]) -> Dict:
        """Get statistics about extracted entities."""
        stats = {
            'total_entities': len(entities),
            'entity_types': Counter(entity.label for entity in entities),
            'most_common_entities': Counter(entity.text for entity in entities).most_common(10)
        }
        return stats
    
    def clean_entities(self, entities: List[Entity]) -> List[Entity]:
        """Clean and deduplicate entities."""
        seen = set()
        cleaned = []
        
        for entity in entities:
            # Normalize entity text
            normalized_text = entity.text.lower().strip()
            
            if normalized_text not in seen and len(normalized_text) > 1:
                seen.add(normalized_text)
                cleaned.append(entity)
        
        return cleaned
