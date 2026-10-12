import torch
import numpy as np
from torch_geometric.datasets import Planetoid, WikipediaNetwork, WebKB, Actor
from torch_geometric.utils import to_undirected, remove_self_loops, coalesce
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# ============== Graph Signature Class ==============
class NodeC_Graph_Signature:
    def __init__(self, data_x, data_y, data_edge_index, num_nodes=None):
        self.graph_data_x = data_x
        self.graph_data_y = data_y
        self.num_nodes = num_nodes if num_nodes is not None else len(data_y)
        
        # Preprocess edge_index: remove_self_loops -> to_undirected -> coalesce
        self.graph_edge_index = self._preprocess_edges(data_edge_index)
        
        max_label = np.unique(data_y)
        self.label_dim = len(max_label)
        self.label = max_label
        library_list = list(np.unique(data_y))
        self.library = torch.tensor(library_list)

    def _preprocess_edges(self, edge_index):
        """
        Preprocess edge_index:
        1. remove_self_loops
        2. to_undirected
        3. coalesce (remove duplicates and sort)
        """
        processed_edge_index = edge_index.clone()
        
        # Step 1: Remove self-loops
        processed_edge_index, _ = remove_self_loops(processed_edge_index)
        
        # Step 2: Make undirected
        processed_edge_index = to_undirected(processed_edge_index, num_nodes=self.num_nodes)
        
        # Step 3: Coalesce (remove duplicates and sort)
        processed_edge_index = coalesce(processed_edge_index, num_nodes=self.num_nodes)
        
        return processed_edge_index

    def get_edge_source_target(self):
        """Get source and target nodes from preprocessed edge_index"""
        return self.graph_edge_index[0], self.graph_edge_index[1]

    def graph_node_dict_preprocess(self):
        graph_node = self.graph_data_y
        graph_node_dict = [0] * (self.label_dim)
        i = 0
        for j in self.label:
            local_label = (graph_node == j).nonzero(as_tuple=True)[0]
            graph_node_dict[i] += len(local_label)
            i += 1
        return graph_node_dict

    def graph_edge_dict_preprocess(self, graph_edge_source, graph_edge_target):
        graph_node = self.graph_data_y
        graph_edge_dict = [[float(0)] * self.label_dim for _ in range(self.label_dim)]
        graph_edge_dict = torch.tensor(graph_edge_dict)
        for j in self.label:
            for k in self.label:
                loc_s_label = (graph_node[graph_edge_source] == int(j)).nonzero(as_tuple=True)[0]
                loc_t_label = (graph_node[graph_edge_target] == int(k)).nonzero(as_tuple=True)[0]
                new_st_label = np.intersect1d(loc_s_label.numpy(), loc_t_label.numpy())
                graph_edge_dict[j, k] += len(new_st_label)
        return graph_edge_dict

    def graph_signature(self, graph_edge_source, graph_edge_target):
        graph_node_dict = self.graph_node_dict_preprocess()
        graph_edge_dict = self.graph_edge_dict_preprocess(graph_edge_source, graph_edge_target)
        graph_sig_mat = graph_edge_dict.clone().float()
        for j in range(0, self.label_dim):
            for k in range(0, self.label_dim):
                entry = float(graph_sig_mat[j][k])
                if entry > 0:
                    normalize = float((graph_node_dict[j]) * (graph_node_dict[k]))
                    graph_sig_mat[j][k] = entry / normalize
        graph_sig_mat = 1 / 2 * (graph_sig_mat + torch.transpose(graph_sig_mat, 0, 1))
        return graph_sig_mat

    def compute_signature_eigenvalues(self):
        graph_edge_source, graph_edge_target = self.get_edge_source_target()
        graph_sig_mat = self.graph_signature(graph_edge_source, graph_edge_target)
        eigenvalues, eigenvectors = torch.linalg.eig(graph_sig_mat)
        eigenvalues = eigenvalues.real.numpy()
        eigenvalues = np.sort(eigenvalues)[::-1]
        return graph_sig_mat.numpy(), eigenvalues
    
    def edge_homophily(self):
        """Compute edge homophily from preprocessed edges"""
        graph_edge_source, graph_edge_target = self.get_edge_source_target()
        
        if len(graph_edge_source) == 0:
            return 0.0
        
        same_class = (self.graph_data_y[graph_edge_source] == self.graph_data_y[graph_edge_target])
        return same_class.float().mean().item()

# ============== Data Loading ==============
def get_data(name):
    path = './data/' + name
    if name in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root=path, name=name)
    elif name in ['chameleon', 'squirrel']:
        dataset = WikipediaNetwork(root=path, name=name)
    elif name in ['cornell', 'texas', 'wisconsin']:
        dataset = WebKB(root=path, name=name)
    elif name == 'film':
        dataset = Actor(root=path)
    return dataset[0]

