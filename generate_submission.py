
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data, Dataset, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINEConv, global_max_pool
from torch_geometric.utils import to_dense_batch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
import numpy as np
import pickle
import csv
import sys

# Suppress RDKit warnings
lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)

# ----------------- Configuration -----------------
student_id = 20258300
model_path = f"./best_{student_id}.pt"
data_file = "./aichem_final_data.pkl"
batch_size = 64
num_workers = 0
device = 'cuda' if torch.cuda.is_available() else 'cpu'

INTERACTION = ['SBA','SBC','HBD','HBA','HI','PP']
ATOM_LIST = ['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'H']

# ----------------- Dataset Definition -----------------
class MyDataset(Dataset):
    def __init__(self, raw_data: list[dict]):
        super().__init__()
        self.raw_data = raw_data
        self.permitted_atoms = ATOM_LIST

    def len(self) -> int:
        return len(self.raw_data)

    def get(self, idx: int):
        data_dict = self.raw_data[idx]
        try:
            label = float(data_dict['label'])
        except:
            label = 0.0

        mol: Chem.Mol = data_dict['mol']
        interaction: dict = data_dict['interaction_info']

        x, pos = self._get_node_features(mol, interaction)
        edge_index, edge_attr = self._get_edge_features(mol)
        y = torch.tensor([label], dtype=torch.float)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos, y=y)
        return data

    def _get_node_features(self, mol, interaction_info):
        num_atoms = mol.GetNumAtoms()
        conformer = mol.GetConformer() if mol.GetNumConformers() > 0 else None

        interaction_vector = np.zeros((num_atoms, len(INTERACTION)))
        for j, key in enumerate(INTERACTION):
            indices = interaction_info.get(key, [])
            for atom_idx in indices:
                if atom_idx < num_atoms:
                    interaction_vector[atom_idx, j] = 1.0

        features = []
        atom_positions = []

        for atom in mol.GetAtoms():
            idx = atom.GetIdx()
            atom_feat = []
            symbol = atom.GetSymbol()
            atom_feat += [int(symbol == s) for s in self.permitted_atoms]
            atom_feat.append(int(symbol not in self.permitted_atoms))
            atom_feat.append(atom.GetDegree())
            atom_feat.append(atom.GetTotalNumHs())
            atom_feat.append(atom.GetImplicitValence())
            atom_feat.append(int(atom.GetIsAromatic()))
            atom_feat.append(atom.GetFormalCharge())
            atom_feat.append(int(atom.IsInRing()))
            hyb = atom.GetHybridization()
            atom_feat.append(int(hyb == Chem.rdchem.HybridizationType.SP))
            atom_feat.append(int(hyb == Chem.rdchem.HybridizationType.SP2))
            atom_feat.append(int(hyb == Chem.rdchem.HybridizationType.SP3))
            atom_feat += interaction_vector[idx].tolist()
            features.append(atom_feat)

            if conformer:
                p = conformer.GetAtomPosition(idx)
                atom_positions.append([p.x, p.y, p.z])
            else:
                atom_positions.append([0.0, 0.0, 0.0])

        x = torch.tensor(features, dtype=torch.float)
        pos = torch.tensor(atom_positions, dtype=torch.float)
        return x, pos

    def _get_edge_features(self, mol):
        row, col = [], []
        edge_attrs = []
        for bond in mol.GetBonds():
            start = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            row += [start, end]
            col += [end, start]

            bt = bond.GetBondType()
            is_conj = int(bond.GetIsConjugated())
            in_ring = int(bond.IsInRing())
            feat = [
                int(bt == Chem.rdchem.BondType.SINGLE),
                int(bt == Chem.rdchem.BondType.DOUBLE),
                int(bt == Chem.rdchem.BondType.TRIPLE),
                int(bt == Chem.rdchem.BondType.AROMATIC),
                is_conj,
                in_ring
            ]
            edge_attrs.append(feat)
            edge_attrs.append(feat)

        if len(row) == 0:
             return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 6), dtype=torch.float)

        edge_index = torch.tensor([row, col], dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        return edge_index, edge_attr

def my_collate_fn(batch):
    return Batch.from_data_list(batch)

# ----------------- Model Definition -----------------
class SpatialAttention(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, spatial_bias=None):
        batch_size, seq_len, _ = x.size()
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if spatial_bias is not None:
            scores = scores + spatial_bias
        if mask is not None:
            expanded_mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~expanded_mask, float('-1e9'))
        attn_probs = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        return self.o_proj(context)

class HybridBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, edge_dim=6, n_layer=4, dropout=0.2):
        super().__init__()
        self.gnn_layers = nn.ModuleList()
        self.gnn_bns = nn.ModuleList()
        self.node_encoder = nn.Linear(input_dim, hidden_dim)
        for _ in range(n_layer):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim)
            )
            self.gnn_layers.append(GINEConv(mlp, edge_dim=edge_dim))
            self.gnn_bns.append(nn.BatchNorm1d(hidden_dim))

        self.transformer_layer = SpatialAttention(hidden_dim, n_heads=4, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.centrality_emb = nn.Embedding(21, hidden_dim)
        self.spatial_linear = nn.Linear(1, 1)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch, pos=None):
        h = self.node_encoder(x)
        for conv, bn in zip(self.gnn_layers, self.gnn_bns):
            h_in = h
            h = conv(h, edge_index, edge_attr=edge_attr)
            h = bn(h)
            h = F.relu(h)
            h = self.dropout_layer(h)
            h = h + h_in
        gnn_out = h

        h_dense, mask = to_dense_batch(gnn_out, batch)
        row, col = edge_index
        deg = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        deg.scatter_add_(0, col, torch.ones_like(col))
        deg_dense, _ = to_dense_batch(deg, batch)
        deg_dense = deg_dense.clamp(max=20)
        h_dense = h_dense + self.centrality_emb(deg_dense)

        spatial_bias = None
        if pos is not None:
            pos_dense, _ = to_dense_batch(pos, batch)
            dist_mat = torch.cdist(pos_dense, pos_dense)
            spatial_bias = self.spatial_linear(dist_mat.unsqueeze(-1)).permute(0, 3, 1, 2)

        attn_out = self.transformer_layer(h_dense, mask, spatial_bias)
        h_trans = self.norm1(h_dense + attn_out)
        ffn_out = self.ffn(h_trans)
        h_trans = self.norm2(h_trans + ffn_out)

        mask_expanded = mask.unsqueeze(-1).float()
        sum_trans = (h_trans * mask_expanded).sum(dim=1)
        count_trans = mask_expanded.sum(dim=1).clamp(min=1e-9)
        global_trans = sum_trans / count_trans
        global_gnn = global_max_pool(gnn_out, batch)
        final_vec = torch.cat([global_gnn, global_trans], dim=1)
        return self.regressor(final_vec).squeeze(1)

class MyModel(nn.Module):
    def __init__(self, input_dim: int, hid_dim: int, n_layer: int, dropout: float):
        super().__init__()
        self.model = HybridBlock(input_dim=input_dim, hidden_dim=hid_dim, n_layer=n_layer, dropout=dropout)

    @torch.no_grad()
    def inference_batch(self, batch) -> torch.Tensor:
        batch = batch.to(self.device)
        return self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.pos)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

def create_model():
    input_dim = len(ATOM_LIST) + 1 + 4 + 1 + 1 + 3 + len(INTERACTION)
    return MyModel(input_dim=input_dim, hid_dim=128, n_layer=4, dropout=0.1)

# ----------------- Execution -----------------
def generate_submission():
    print("Loading data...")
    with open(data_file, 'rb') as f:
        raw_data = pickle.load(f)

    print("Preparing test set...")
    inputs = raw_data['test1'] + raw_data['test2']
    test_set = MyDataset(inputs)
    test_loader = DataLoader(test_set, batch_size, collate_fn=my_collate_fn, num_workers=num_workers)

    print("Loading model...")
    model = create_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    print("Running inference...")
    y_list = []
    with torch.no_grad():
        for batch in test_loader:
            y_pred = model.inference_batch(batch)
            y_list.extend(y_pred.tolist())

    print(f"Generated {len(y_list)} predictions.")
    assert len(y_list) == 1000

    filename = f'submission_{student_id}.csv'
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['index', 'pkbhx'])
        for i in range(len(y_list)):
            writer.writerow([i, float(y_list[i])])
    print(f"Submission file saved to {filename}")

if __name__ == "__main__":
    generate_submission()
