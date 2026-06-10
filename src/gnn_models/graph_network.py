import networkx as nx
import numpy as np
import logging
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
try:
    import torch
    from torch_geometric.data import Data
except ImportError:
    torch, Data = None, None

logger = logging.getLogger("GraphNetwork")


class FraudGraphBuilder:
    """Orchestrates NetworkX and PyG graph construction, PageRank, centrality, and fraud ring detection."""
    
    def __init__(self):
        self.G = nx.Graph()
        self.pagerank_scores: Dict[str, float] = {}
        self.centrality_scores: Dict[str, float] = {}
        self.communities: List[set] = []
        self.nodes_data: Dict[str, Dict[str, Any]] = {}

    def build_networkx_graph(self, df: pd.DataFrame) -> nx.Graph:
        """Constructs a multi-node NetworkX graph linking Users, Merchants, and Devices."""
        logger.info("Building NetworkX transaction graph...")
        self.G.clear()
        self.nodes_data.clear()
        
        for idx, row in df.iterrows():
            tx_id = f"TX_{row['transaction_id']}"
            u_node = f"USR_{row['user_id']}"
            m_node = f"MER_{row['merchant_id']}"
            is_fraud = int(row.get("is_fraud", 0))
            
            # Nodes setup
            self.G.add_node(u_node, type="user", is_fraud=is_fraud)
            self.G.add_node(m_node, type="merchant", is_fraud=is_fraud)
            
            # Edges representing transactions (User <--> Merchant)
            self.G.add_edge(u_node, m_node, transaction_id=tx_id, weight=row["amount"], is_fraud=is_fraud)
            
            # Device ID (if exists and not UNKNOWN)
            dev_val = row.get("device_id")
            if pd.notna(dev_val) and str(dev_val).strip() != "" and str(dev_val).upper() != "UNKNOWN":
                d_node = f"DEV_{dev_val}"
                self.G.add_node(d_node, type="device", is_fraud=is_fraud)
                self.G.add_edge(u_node, d_node, is_fraud=is_fraud)
                
        logger.info(f"Graph initialized with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} links.")
        return self.G

    def compute_network_metrics(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Calculates PageRank centrality, degree centrality, and detects communities."""
        logger.info("Computing degree centrality and PageRank metrics...")
        if self.G.number_of_nodes() == 0:
            return {}, {}
            
        self.pagerank_scores = nx.pagerank(self.G, weight="weight")
        self.centrality_scores = nx.degree_centrality(self.G)
        
        # Louvain Community Detection
        try:
            from networkx.algorithms.community import louvain_communities
            self.communities = list(louvain_communities(self.G))
            logger.info(f"Identified {len(self.communities)} network communities.")
        except Exception as e:
            # Fallback to greedy modularity
            from networkx.algorithms.community import greedy_modularity_communities
            self.communities = [set(c) for c in list(greedy_modularity_communities(self.G))]
            logger.info(f"Fallback community detection identified {len(self.communities)} clusters.")
            
        return self.pagerank_scores, self.centrality_scores

    def build_pyg_graph(self) -> Optional[Any]:
        """Converts the NetworkX structure into a PyTorch Geometric standard Data graph."""
        if Data is None or torch is None:
            logger.warning("PyTorch Geometric or PyTorch is not installed, skipping PyG structure generation.")
            return None
            
        logger.info("Converting topology to PyG Data formats...")
        nodes = list(self.G.nodes())
        node_map = {node: i for i, node in enumerate(nodes)}
        
        # Features: encode one-hot of types: [user, merchant, device] + metrics
        x_list = []
        for n in nodes:
            ntype = self.G.nodes[n].get("type", "user")
            pr = self.pagerank_scores.get(n, 0.0)
            dc = self.centrality_scores.get(n, 0.0)
            
            # Simple 5-dimensional feature vectors
            vec = [
                1.0 if ntype == "user" else 0.0,
                1.0 if ntype == "merchant" else 0.0,
                1.0 if ntype == "device" else 0.0,
                pr,
                dc
            ]
            x_list.append(vec)
            
        x = torch.tensor(x_list, dtype=torch.float)
        
        # Label vector y (is_fraud status)
        y_list = [self.G.nodes[n].get("is_fraud", 0) for n in nodes]
        y = torch.tensor(y_list, dtype=torch.long)
        
        # Edge index tensor
        edges_list = []
        for u, v in self.G.edges():
            edges_list.append([node_map[u], node_map[v]])
            edges_list.append([node_map[v], node_map[u]]) # bidirectional
            
        edge_index = torch.tensor(edges_list, dtype=torch.long).t().contiguous()
        
        pyg_data = Data(x=x, edge_index=edge_index, y=y)
        logger.info(f"PyG Data created: x.shape={pyg_data.x.shape}, edge_index.shape={pyg_data.edge_index.shape}")
        return pyg_data

    def detect_fraud_rings(self) -> List[Dict[str, Any]]:
        """Scans for shared device nodes connected to multiple different user IDs."""
        fraud_rings = []
        
        # Scan all device nodes
        for node in self.G.nodes():
            ntype = self.G.nodes[node].get("type")
            if ntype == "device":
                # Find connected users
                neighbors = list(self.G.neighbors(node))
                users = [n for n in neighbors if self.G.nodes[n].get("type") == "user"]
                
                # Check for shared resources (connected to multiple users)
                if len(users) >= 2:
                    # Count how many of these connections are linked to fraud cases
                    fraud_user_count = sum(1 for u in users if self.G.nodes[u].get("is_fraud") == 1)
                    if fraud_user_count > 0:
                        fraud_rings.append({
                            "resource_id": node,
                            "resource_type": ntype.upper(),
                            "connected_users_count": len(users),
                            "fraud_users_count": fraud_user_count,
                            "risk_level": "HIGH" if fraud_user_count >= 2 else "MEDIUM"
                        })
                        
        logger.info(f"Identified {len(fraud_rings)} shared resource fraud rings.")
        return fraud_rings

    def evaluate_merchant_risk(self, merchant_id: int) -> Dict[str, Any]:
        """Analyzes a specific merchant's neighborhood to calculate its risk coefficient."""
        m_node = f"MER_{merchant_id}"
        if m_node not in self.G:
            return {
                "merchant_risk": "LOW",
                "reason": "Merchant node not found in active transaction graph."
            }
            
        # Analyze neighbors (users)
        neighbors = list(self.G.neighbors(m_node))
        users = [n for n in neighbors if self.G.nodes[n].get("type") == "user"]
        
        # Count fraudulent neighbors
        fraud_users = [u for u in users if self.G.nodes[u].get("is_fraud") == 1]
        fraud_count = len(fraud_users)
        
        if fraud_count >= 3:
            risk = "HIGH"
            reason = f"Merchant connected to {fraud_count} distinct fraudulent customer accounts."
        elif fraud_count >= 1:
            risk = "MEDIUM"
            reason = f"Merchant connected to {fraud_count} suspected fraudulent customer account."
        else:
            risk = "LOW"
            reason = "No transactional connections to known fraudulent accounts."
            
        return {
            "merchant_risk": risk,
            "connected_fraud_cases": fraud_count,
            "reason": reason
        }

