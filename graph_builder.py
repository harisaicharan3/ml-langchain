"""
Knowledge graph construction and analysis using NetworkX.
Builds and analyzes graphs from extracted entities and relationships.
"""

import networkx as nx
import pandas as pd
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict, Counter
from entity_extractor import Entity, Relationship

class KnowledgeGraphBuilder:
    """Builds and analyzes knowledge graphs from entities and relationships."""
    
    def __init__(self):
        """Initialize the graph builder."""
        self.graph = nx.MultiDiGraph()
        self.entity_stats = {}
        self.relationship_stats = {}
    
    def build_graph(self, entities: List[Entity], relationships: List[Relationship]) -> nx.MultiDiGraph:
        """Build a knowledge graph from entities and relationships."""
        self.graph.clear()
        
        # Add entities as nodes
        for entity in entities:
            self.graph.add_node(
                entity.text,
                label=entity.label,
                confidence=entity.confidence,
                start=entity.start,
                end=entity.end
            )
        
        # Add relationships as edges
        for rel in relationships:
            if self.graph.has_node(rel.source) and self.graph.has_node(rel.target):
                self.graph.add_edge(
                    rel.source,
                    rel.target,
                    relation_type=rel.relation_type,
                    confidence=rel.confidence,
                    context=rel.context
                )
        
        # Calculate statistics
        self._calculate_statistics(entities, relationships)
        
        return self.graph
    
    def _calculate_statistics(self, entities: List[Entity], relationships: List[Relationship]):
        """Calculate graph statistics."""
        self.entity_stats = {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'node_types': Counter(data['label'] for _, data in self.graph.nodes(data=True)),
            'edge_types': Counter(data['relation_type'] for _, _, data in self.graph.edges(data=True)),
            'density': nx.density(self.graph),
            'is_connected': nx.is_weakly_connected(self.graph)
        }
        
        if self.graph.number_of_nodes() > 0:
            self.entity_stats.update({
                'avg_degree': sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes(),
                'max_degree': max(dict(self.graph.degree()).values()) if self.graph.number_of_nodes() > 0 else 0
            })
    
    def get_centrality_measures(self) -> Dict:
        """Calculate various centrality measures for the graph."""
        if self.graph.number_of_nodes() == 0:
            return {}
        
        centrality_measures = {}
        
        try:
            # Degree centrality
            centrality_measures['degree'] = nx.degree_centrality(self.graph)
            
            # Betweenness centrality (for connected components)
            if self.entity_stats.get('is_connected', False):
                centrality_measures['betweenness'] = nx.betweenness_centrality(self.graph)
                centrality_measures['closeness'] = nx.closeness_centrality(self.graph)
            
            # PageRank
            centrality_measures['pagerank'] = nx.pagerank(self.graph, max_iter=100)
            
        except Exception as e:
            print(f"Warning: Could not calculate some centrality measures: {e}")
        
        return centrality_measures
    
    def get_most_important_nodes(self, n: int = 10) -> List[Tuple[str, float]]:
        """Get the most important nodes based on degree centrality."""
        centrality = self.get_centrality_measures()
        
        if 'degree' not in centrality:
            return []
        
        # Sort by degree centrality
        sorted_nodes = sorted(
            centrality['degree'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_nodes[:n]
    
    def find_shortest_paths(self, source: str, target: str) -> List[List[str]]:
        """Find shortest paths between two nodes."""
        try:
            if not self.graph.has_node(source) or not self.graph.has_node(target):
                return []
            
            # Convert to undirected for path finding
            undirected_graph = self.graph.to_undirected()
            
            if nx.has_path(undirected_graph, source, target):
                return list(nx.all_shortest_paths(undirected_graph, source, target))
            else:
                return []
        except Exception as e:
            print(f"Error finding paths: {e}")
            return []
    
    def get_connected_components(self) -> List[Set[str]]:
        """Get all connected components in the graph."""
        undirected_graph = self.graph.to_undirected()
        return list(nx.connected_components(undirected_graph))
    
    def get_neighbors(self, node: str, depth: int = 1) -> Dict[str, List[str]]:
        """Get neighbors of a node up to specified depth."""
        if not self.graph.has_node(node):
            return {}
        
        neighbors = {'incoming': [], 'outgoing': []}
        
        # Get immediate neighbors
        for neighbor in self.graph.predecessors(node):
            neighbors['incoming'].append(neighbor)
        
        for neighbor in self.graph.successors(node):
            neighbors['outgoing'].append(neighbor)
        
        return neighbors
    
    def get_subgraph(self, nodes: List[str]) -> nx.MultiDiGraph:
        """Extract a subgraph containing only the specified nodes."""
        return self.graph.subgraph(nodes)
    
    def export_to_dataframe(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Export the graph to pandas DataFrames."""
        # Nodes DataFrame
        nodes_data = []
        for node, data in self.graph.nodes(data=True):
            nodes_data.append({
                'node': node,
                'label': data.get('label', ''),
                'confidence': data.get('confidence', 0),
                'degree': self.graph.degree(node)
            })
        
        nodes_df = pd.DataFrame(nodes_data)
        
        # Edges DataFrame
        edges_data = []
        for source, target, data in self.graph.edges(data=True):
            edges_data.append({
                'source': source,
                'target': target,
                'relation_type': data.get('relation_type', ''),
                'confidence': data.get('confidence', 0),
                'context': data.get('context', '')
            })
        
        edges_df = pd.DataFrame(edges_data)
        
        return nodes_df, edges_df
    
    def get_graph_summary(self) -> Dict:
        """Get a comprehensive summary of the graph."""
        summary = {
            'basic_stats': self.entity_stats,
            'centrality': self.get_centrality_measures(),
            'most_important': self.get_most_important_nodes(5),
            'connected_components': len(self.get_connected_components()),
            'largest_component_size': max(
                len(comp) for comp in self.get_connected_components()
            ) if self.get_connected_components() else 0
        }
        
        return summary
    
    def find_cycles(self) -> List[List[str]]:
        """Find cycles in the graph."""
        try:
            return list(nx.simple_cycles(self.graph))
        except Exception as e:
            print(f"Error finding cycles: {e}")
            return []
    
    def get_community_structure(self) -> Dict:
        """Detect community structure in the graph."""
        if self.graph.number_of_nodes() < 2:
            return {}
        
        try:
            # Convert to undirected for community detection
            undirected_graph = self.graph.to_undirected()
            
            # Use greedy modularity optimization
            communities = nx.community.greedy_modularity_communities(undirected_graph)
            
            return {
                'num_communities': len(communities),
                'communities': [list(community) for community in communities],
                'modularity': nx.community.modularity(undirected_graph, communities)
            }
        except Exception as e:
            print(f"Error detecting communities: {e}")
            return {}
