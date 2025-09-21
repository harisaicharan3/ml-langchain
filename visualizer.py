"""
Interactive graph visualization using Plotly and NetworkX.
Creates beautiful, interactive visualizations of knowledge graphs.
"""

import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from graph_builder import KnowledgeGraphBuilder

class GraphVisualizer:
    """Creates interactive visualizations of knowledge graphs."""
    
    def __init__(self):
        """Initialize the visualizer."""
        self.color_map = {
            'PERSON': '#FF6B6B',      # Red
            'ORG': '#4ECDC4',         # Teal
            'GPE': '#45B7D1',         # Blue
            'LOC': '#96CEB4',         # Green
            'PRODUCT': '#FFEAA7',     # Yellow
            'EVENT': '#DDA0DD',       # Plum
            'WORK_OF_ART': '#98D8C8', # Mint
            'DATE': '#F7DC6F',        # Light Yellow
            'TIME': '#BB8FCE',        # Light Purple
            'default': '#95A5A6'      # Gray
        }
        
        self.relation_colors = {
            'is_a': '#E74C3C',
            'founded_by': '#3498DB',
            'works_for': '#2ECC71',
            'located_in': '#F39C12',
            'created_by': '#9B59B6',
            'co_occurs_with': '#1ABC9C',
            'related_to': '#34495E',
            'default': '#7F8C8D'
        }
    
    def create_interactive_graph(self, graph: nx.MultiDiGraph, 
                               layout: str = 'spring', 
                               title: str = "Knowledge Graph") -> go.Figure:
        """Create an interactive Plotly graph visualization."""
        
        if graph.number_of_nodes() == 0:
            return self._create_empty_graph(title)
        
        # Choose layout algorithm
        if layout == 'spring':
            pos = nx.spring_layout(graph, k=1, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(graph)
        elif layout == 'hierarchical':
            pos = nx.nx_agraph.graphviz_layout(graph, prog='dot')
        else:
            pos = nx.spring_layout(graph)
        
        # Prepare node data
        node_x, node_y = [], []
        node_text, node_info = [], []
        node_colors, node_sizes = [], []
        
        for node, data in graph.nodes(data=True):
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            # Node text and info
            label = data.get('label', 'Unknown')
            degree = graph.degree(node)
            node_text.append(f"{node}<br>Type: {label}<br>Connections: {degree}")
            node_info.append(f"Node: {node}\nType: {label}\nDegree: {degree}")
            
            # Node color based on entity type
            node_colors.append(self.color_map.get(label, self.color_map['default']))
            
            # Node size based on degree (with minimum size)
            node_sizes.append(max(10, min(30, degree * 2 + 10)))
        
        # Prepare edge data
        edge_x, edge_y = [], []
        edge_info = []
        
        for edge in graph.edges(data=True):
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            relation_type = edge[2].get('relation_type', 'related_to')
            confidence = edge[2].get('confidence', 0)
            context = edge[2].get('context', '')
            
            edge_info.append(f"Relation: {relation_type}\nConfidence: {confidence:.2f}\nContext: {context}")
        
        # Create the plot
        fig = go.Figure()
        
        # Add edges
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#888'),
            hoverinfo='none',
            mode='lines',
            name='Relations'
        ))
        
        # Add nodes
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            hovertext=node_text,
            text=[node for node in graph.nodes()],
            textposition="middle center",
            textfont=dict(size=10, color="white"),
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=2, color='white'),
                opacity=0.8
            ),
            name='Entities'
        ))
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=title,
                x=0.5,
                font=dict(size=20, color='#2C3E50')
            ),
            showlegend=True,
            hovermode='closest',
            margin=dict(b=20,l=5,r=5,t=40),
            annotations=[
                dict(
                    text="Interactive Knowledge Graph - Hover over nodes for details",
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0.005, y=-0.002,
                    xanchor="left", yanchor="bottom",
                    font=dict(color="#7F8C8D", size=12)
                )
            ],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        return fig
    
    def create_entity_type_chart(self, graph: nx.MultiDiGraph) -> go.Figure:
        """Create a bar chart showing entity type distribution."""
        entity_types = [data.get('label', 'Unknown') for _, data in graph.nodes(data=True)]
        type_counts = pd.Series(entity_types).value_counts()
        
        colors = [self.color_map.get(etype, self.color_map['default']) for etype in type_counts.index]
        
        fig = go.Figure(data=[
            go.Bar(
                x=type_counts.index,
                y=type_counts.values,
                marker_color=colors,
                text=type_counts.values,
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Entity Type Distribution",
            xaxis_title="Entity Type",
            yaxis_title="Count",
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        return fig
    
    def create_centrality_chart(self, centrality_data: Dict[str, Dict[str, float]], 
                              top_n: int = 10) -> go.Figure:
        """Create a chart showing top nodes by centrality measures."""
        if not centrality_data:
            return self._create_empty_graph("No Centrality Data")
        
        # Get top nodes by degree centrality
        degree_centrality = centrality_data.get('degree', {})
        if not degree_centrality:
            return self._create_empty_graph("No Degree Centrality Data")
        
        top_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        nodes, values = zip(*top_nodes)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(nodes),
                y=list(values),
                marker_color='#3498DB',
                text=[f"{v:.3f}" for v in values],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title=f"Top {top_n} Most Connected Entities",
            xaxis_title="Entity",
            yaxis_title="Degree Centrality",
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis_tickangle=-45
        )
        
        return fig
    
    def create_relationship_chart(self, graph: nx.MultiDiGraph) -> go.Figure:
        """Create a chart showing relationship type distribution."""
        relation_types = [data.get('relation_type', 'unknown') for _, _, data in graph.edges(data=True)]
        relation_counts = pd.Series(relation_types).value_counts()
        
        colors = [self.relation_colors.get(rtype, self.relation_colors['default']) 
                 for rtype in relation_counts.index]
        
        fig = go.Figure(data=[
            go.Bar(
                x=relation_counts.index,
                y=relation_counts.values,
                marker_color=colors,
                text=relation_counts.values,
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Relationship Type Distribution",
            xaxis_title="Relationship Type",
            yaxis_title="Count",
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis_tickangle=-45
        )
        
        return fig
    
    def create_network_metrics_dashboard(self, graph: nx.MultiDiGraph, 
                                       centrality_data: Dict) -> go.Figure:
        """Create a dashboard showing various network metrics."""
        from graph_builder import KnowledgeGraphBuilder
        
        builder = KnowledgeGraphBuilder()
        builder.graph = graph
        summary = builder.get_graph_summary()
        
        # Create subplots
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Entity Types', 'Relationships', 'Top Entities', 'Graph Stats'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "table"}]]
        )
        
        # Entity types
        entity_types = [data.get('label', 'Unknown') for _, data in graph.nodes(data=True)]
        type_counts = pd.Series(entity_types).value_counts()
        colors1 = [self.color_map.get(etype, self.color_map['default']) for etype in type_counts.index]
        
        fig.add_trace(
            go.Bar(x=type_counts.index, y=type_counts.values, marker_color=colors1, name="Entity Types"),
            row=1, col=1
        )
        
        # Relationships
        relation_types = [data.get('relation_type', 'unknown') for _, _, data in graph.edges(data=True)]
        relation_counts = pd.Series(relation_types).value_counts()
        colors2 = [self.relation_colors.get(rtype, self.relation_colors['default']) 
                  for rtype in relation_counts.index]
        
        fig.add_trace(
            go.Bar(x=relation_counts.index, y=relation_counts.values, marker_color=colors2, name="Relationships"),
            row=1, col=2
        )
        
        # Top entities
        degree_centrality = centrality_data.get('degree', {})
        if degree_centrality:
            top_entities = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:5]
            entities, values = zip(*top_entities)
            fig.add_trace(
                go.Bar(x=list(entities), y=list(values), marker_color='#E74C3C', name="Top Entities"),
                row=2, col=1
            )
        
        # Graph stats table
        stats_data = [
            ['Total Nodes', str(summary['basic_stats']['total_nodes'])],
            ['Total Edges', str(summary['basic_stats']['total_edges'])],
            ['Density', f"{summary['basic_stats']['density']:.3f}"],
            ['Connected Components', str(summary['connected_components'])],
            ['Largest Component', str(summary['largest_component_size'])]
        ]
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Metric', 'Value'], fill_color='#34495E', font=dict(color='white')),
                cells=dict(values=list(zip(*stats_data)), fill_color='#ECF0F1')
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Knowledge Graph Analytics Dashboard",
            showlegend=False,
            height=600,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        return fig
    
    def _create_empty_graph(self, title: str) -> go.Figure:
        """Create an empty graph with a message."""
        fig = go.Figure()
        fig.add_annotation(
            text="No data to visualize",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#7F8C8D")
        )
        fig.update_layout(
            title=title,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        return fig
    
    def save_graph(self, fig: go.Figure, filename: str, format: str = 'html'):
        """Save the graph to a file."""
        if format == 'html':
            fig.write_html(filename)
        elif format == 'png':
            fig.write_image(filename, width=1200, height=800)
        elif format == 'pdf':
            fig.write_image(filename, format='pdf', width=1200, height=800)
        else:
            raise ValueError(f"Unsupported format: {format}")
