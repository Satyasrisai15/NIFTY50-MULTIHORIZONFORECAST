"""
CNN-BiLSTM-Transformer Hybrid Model
======================================
Core hybrid architecture for multi-horizon stock return prediction.
Architecture:
    Input (batch, T=180, F=14)
      → Conv1D (64 filters, kernel=3) + ReLU + BatchNorm + MaxPool1D
      → BiLSTM (hidden=128, layers=2, dropout=0.2)
      → Transformer Encoder (layers=2, heads=4, d_model=256, ff=512)
      → Global Average Pooling
      → Dense(256→128) + ReLU + Dropout
      → 3 Output Heads: Dense(128→1) × 3 [3M, 6M, 1Y]
Supports ablation variants:
    - CNN only
    - BiLSTM only
    - Transformer only
    - CNN + BiLSTM
    - Full Hybrid (CNN + BiLSTM + Transformer)
"""
import math
import torch
import torch.nn as nn
class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for the Transformer encoder.
    Adds position information to the input sequence.
    """
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  
        self.register_buffer("pe", pe)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)
class CNNBlock(nn.Module):
    """
    1D Convolutional block for local pattern extraction.
    Conv1D → ReLU → BatchNorm → MaxPool1D
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 64,
        kernel_size: int = 3,
        pool_size: int = 2,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,  
            stride=1,
        )
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(kernel_size=pool_size)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, features)
        Returns
        -------
        torch.Tensor, shape (batch, seq_len//pool_size, out_channels)
        """
        x = x.permute(0, 2, 1)  
        x = self.conv(x)         
        x = self.relu(x)
        x = self.bn(x)
        x = self.pool(x)         
        x = x.permute(0, 2, 1)  
        return x
class BiLSTMBlock(nn.Module):
    """
    Bidirectional LSTM block for temporal dynamics.
    """
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, input_size)
        Returns
        -------
        torch.Tensor, shape (batch, seq_len, hidden_size * 2)
        """
        output, _ = self.lstm(x)
        return output  
class TransformerBlock(nn.Module):
    """
    Transformer Encoder block for global attention over long-range dependencies.
    """
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 500,
    ):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, d_model)
        Returns
        -------
        torch.Tensor, shape (batch, seq_len, d_model)
        """
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        return x
class HybridForecaster(nn.Module):
    """
    CNN → BiLSTM → Transformer → Multi-Horizon Regression Model.
    Supports ablation via the `architecture` parameter:
        - 'full':          CNN + BiLSTM + Transformer (proposed model)
        - 'cnn_only':      CNN only
        - 'bilstm_only':   BiLSTM only
        - 'transformer_only': Transformer only
        - 'cnn_bilstm':    CNN + BiLSTM (without Transformer)
    Parameters
    ----------
    num_features : int
        Number of input features (F). Default: 14.
    window_size : int
        Input sequence length (T). Default: 180.
    cnn_filters : int
        Number of CNN filters. Default: 64.
    cnn_kernel : int
        CNN kernel size. Default: 3.
    lstm_hidden : int
        BiLSTM hidden size. Default: 128.
    lstm_layers : int
        Number of BiLSTM layers. Default: 2.
    lstm_dropout : float
        BiLSTM dropout. Default: 0.2.
    transformer_heads : int
        Number of attention heads. Default: 4.
    transformer_layers : int
        Number of Transformer encoder layers. Default: 2.
    transformer_ff_dim : int
        Transformer feedforward dimension. Default: 512.
    transformer_dropout : float
        Transformer dropout. Default: 0.1.
    fc_hidden : int
        Fully connected hidden dimension. Default: 128.
    fc_dropout : float
        FC layer dropout. Default: 0.3.
    architecture : str
        Which architecture to use. Default: 'full'.
    """
    VALID_ARCHITECTURES = {
        "full",
        "cnn_only",
        "bilstm_only",
        "transformer_only",
        "cnn_bilstm",
    }
    def __init__(
        self,
        num_features: int = 14,
        window_size: int = 180,
        cnn_filters: int = 64,
        cnn_kernel: int = 3,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.2,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        transformer_ff_dim: int = 512,
        transformer_dropout: float = 0.1,
        fc_hidden: int = 128,
        fc_dropout: float = 0.3,
        architecture: str = "full",
    ):
        super().__init__()
        if architecture not in self.VALID_ARCHITECTURES:
            raise ValueError(
                f"Invalid architecture: {architecture}. "
                f"Must be one of {self.VALID_ARCHITECTURES}"
            )
        self.architecture = architecture
        self.num_features = num_features
        self.window_size = window_size
        use_cnn = architecture in ("full", "cnn_only", "cnn_bilstm")
        use_bilstm = architecture in ("full", "bilstm_only", "cnn_bilstm")
        use_transformer = architecture in ("full", "transformer_only")
        self.use_cnn = use_cnn
        self.use_bilstm = use_bilstm
        self.use_transformer = use_transformer
        if use_cnn:
            self.cnn = CNNBlock(
                in_channels=num_features,
                out_channels=cnn_filters,
                kernel_size=cnn_kernel,
            )
            cnn_out_dim = cnn_filters
            seq_len_after_cnn = window_size // 2  
        else:
            cnn_out_dim = num_features
            seq_len_after_cnn = window_size
        if use_bilstm:
            bilstm_input = cnn_out_dim if use_cnn else num_features
            self.bilstm = BiLSTMBlock(
                input_size=bilstm_input,
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                dropout=lstm_dropout,
            )
            bilstm_out_dim = lstm_hidden * 2  
        else:
            bilstm_out_dim = cnn_out_dim
        if use_transformer:
            d_model = lstm_hidden * 2 if use_bilstm else (cnn_out_dim if use_cnn else num_features)
            transformer_d_model = lstm_hidden * 2  
            if d_model != transformer_d_model:
                self.projection = nn.Linear(d_model, transformer_d_model)
            else:
                self.projection = nn.Identity()
            self.transformer = TransformerBlock(
                d_model=transformer_d_model,
                nhead=transformer_heads,
                num_layers=transformer_layers,
                dim_feedforward=transformer_ff_dim,
                dropout=transformer_dropout,
                max_len=seq_len_after_cnn + 1,
            )
            pool_input_dim = transformer_d_model
        else:
            pool_input_dim = bilstm_out_dim
        self.fc = nn.Sequential(
            nn.Linear(pool_input_dim, fc_hidden),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
        )
        self.head_3m = nn.Linear(fc_hidden, 1)   
        self.head_6m = nn.Linear(fc_hidden, 1)   
        self.head_1y = nn.Linear(fc_hidden, 1)   
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Parameters
        ----------
        x : torch.Tensor, shape (batch, T, F)
            Input feature window.
        Returns
        -------
        torch.Tensor, shape (batch, 3)
            Predictions: [pred_3m, pred_6m, pred_1y]
        """
        if self.use_cnn:
            x = self.cnn(x)  
        if self.use_bilstm:
            x = self.bilstm(x)  
        if self.use_transformer:
            x = self.projection(x)  
            x = self.transformer(x)  
        x = x.mean(dim=1)  
        x = self.fc(x)  
        pred_3m = self.head_3m(x)  
        pred_6m = self.head_6m(x)  
        pred_1y = self.head_1y(x)  
        return torch.cat([pred_3m, pred_6m, pred_1y], dim=1)  
def validate_model(
    num_features: int = 14,
    window_size: int = 180,
    batch_size: int = 32,
    architecture: str = "full",
):
    """
    Task 15: Validate forward pass with dummy tensor.
    Creates a model and runs a dummy batch through it to verify
    the output shape is correct: (batch_size, 3).
    """
    print(f"\n  Validating architecture: '{architecture}'")
    print(f"  Input shape: ({batch_size}, {window_size}, {num_features})")
    model = HybridForecaster(
        num_features=num_features,
        window_size=window_size,
        architecture=architecture,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    dummy_input = torch.randn(batch_size, window_size, num_features)
    output = model(dummy_input)
    expected_shape = (batch_size, 3)
    assert output.shape == expected_shape, (
        f"Output shape mismatch: got {output.shape}, expected {expected_shape}"
    )
    print(f"  Output shape: {output.shape} ✅")
    print(f"  Sample output: {output[0].detach().numpy()}")
    return model
if __name__ == "__main__":
    print("=" * 60)
    print("  Model Architecture Validation")
    print("=" * 60)
    for arch in ["full", "cnn_only", "bilstm_only", "transformer_only", "cnn_bilstm"]:
        validate_model(architecture=arch)
    print(f"\n{'='*60}")
    print("  ✅ All architectures validated successfully!")
    print(f"{'='*60}\n")
