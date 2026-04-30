from .ecapa_tdnn       import ECAPA_TDNN
from .resnet34_se      import ResNet34_SE
from .tdnn_xvector     import TDNN_Xvector
from .cnn_bilstm_attn  import CNN_BiLSTM_Attention
from .conformer        import Conformer
from .thin_resnet34    import ThinResNet34

import torch.nn as nn


def get_model(name: str, n_classes: int, cfg) -> nn.Module:
    name = name.lower()
    E, M = cfg.EMBEDDING_DIM, cfg.N_MELS

    if name == "ecapa_tdnn":
        return ECAPA_TDNN(n_mels=M, channels=512, emb_dim=E, n_classes=n_classes)
    if name == "resnet34_se":
        return ResNet34_SE(n_mels=M, emb_dim=E, n_classes=n_classes)
    if name == "tdnn_xvector":
        return TDNN_Xvector(n_mels=M, emb_dim=E, n_classes=n_classes)
    if name == "cnn_bilstm_attn":
        return CNN_BiLSTM_Attention(n_mels=M, emb_dim=E, n_classes=n_classes)
    if name == "conformer":
        return Conformer(n_mels=M, d_model=256, n_heads=4, n_layers=4,
                         emb_dim=E, n_classes=n_classes)
    if name == "thin_resnet34":
        return ThinResNet34(n_mels=M, emb_dim=E, n_classes=n_classes)

    raise ValueError(
        f"Unknown model '{name}'. Choose from: "
        "ecapa_tdnn, resnet34_se, tdnn_xvector, cnn_bilstm_attn, conformer, thin_resnet34"
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
