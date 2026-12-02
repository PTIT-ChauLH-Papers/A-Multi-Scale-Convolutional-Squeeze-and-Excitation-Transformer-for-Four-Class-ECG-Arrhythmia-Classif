"""
Các biến thể mô hình cho ablation, dùng lại MultiScaleCNN.py và ResidualN.py gốc.

Mặc định (variant="full") cho ra đúng kiến trúc trong main.py (Main), chỉ khác:
  - không giữ bản sao TransformerEncoderLayer thừa (self.encoder_layer trong main.py
    không được dùng trong forward nhưng vẫn cộng thêm 3,152,384 tham số vào tổng).

Các biến thể:
  full          : y hệt Main (trung bình 3 nhánh trước BN, không positional encoding)
  no_transformer: bỏ Transformer encoder (SE-ResNet -> GAP -> FC)
  no_se         : SE-ResNet thành ResNet thường (bỏ khối SE)
  single_conv15 : thay 3 nhánh bằng 1 Conv1d kernel 15 (kiểm chứng tính tương đương)
  branch_bn     : mỗi nhánh có BN + ReLU riêng rồi mới lấy trung bình (đa tỉ lệ thật)
  concat        : nối 3 nhánh (96 kênh) -> BN -> ReLU -> Conv 1x1 về 32 kênh
  pos_enc       : full + positional encoding hình sin trước Transformer
"""
import math

import torch
from torch import nn

from MultiScaleCNN import MultiScaleCNN
from ResidualN import ResidualBasicBlock

VARIANTS = ["full", "no_transformer", "no_se", "single_conv15",
            "branch_bn", "concat", "pos_enc"]


class MultiScaleFront(MultiScaleCNN):
    """MultiScaleCNN với các cách hợp nhất nhánh khác nhau (mode)."""

    def __init__(self, mode, kernel_sizes, upcoming_kernel_size, output_dim, dropout_rate):
        super().__init__(kernel_sizes, upcoming_kernel_size, output_dim, dropout_rate)
        self.mode = mode
        if mode == "single_conv15":
            del self.conv1_1, self.conv2_1, self.conv3_1
            self.conv_single = nn.Conv1d(1, 32, kernel_size=max(kernel_sizes),
                                         padding="same", bias=False)
        elif mode == "branch_bn":
            del self.batch_norm
            self.bns = nn.ModuleList([nn.BatchNorm1d(32) for _ in range(3)])
        elif mode == "concat":
            del self.batch_norm
            self.bn_cat = nn.BatchNorm1d(96)
            self.fuse = nn.Conv1d(96, 32, kernel_size=1, bias=False)
            self.bn_fuse = nn.BatchNorm1d(32)

    def forward(self, x):
        if self.mode == "mean":
            return super().forward(x)

        if self.mode == "single_conv15":
            x = self.relu(self.batch_norm(self.conv_single(x)))
        elif self.mode == "branch_bn":
            outs = [self.relu(bn(conv(x))) for bn, conv in
                    zip(self.bns, [self.conv1_1, self.conv2_1, self.conv3_1])]
            x = (outs[0] + outs[1] + outs[2]) / 3
        elif self.mode == "concat":
            x = torch.cat([self.conv1_1(x), self.conv2_1(x), self.conv3_1(x)], dim=1)
            x = self.relu(self.bn_cat(x))
            x = self.relu(self.bn_fuse(self.fuse(x)))

        x = self.dropout(self.max_pool_1D(x))
        for dim, name in [(64, "conv_block_2"), (128, "conv_block_3"),
                          (256, "conv_block_4"), (512, "conv_block_5"),
                          (1024, "conv_block_6")]:
            if self.output_dim >= dim:
                x = getattr(self, name)(x)
        return x


class ResidualNoSE(ResidualBasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.squeeze_excite = nn.Identity()


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x: (B, T, D)
        return x + self.pe[:, : x.size(1)]


class AblationModel(nn.Module):
    def __init__(self, params: dict, variant: str = "full", num_classes: int = 4):
        super().__init__()
        assert variant in VARIANTS, f"variant phải thuộc {VARIANTS}"
        self.variant = variant
        kernel_sizes = list(map(int, str(params["kernel_sizes"]).split("_")))
        C = params["out_channels"]

        front_mode = variant if variant in ("single_conv15", "branch_bn", "concat") else "mean"
        self.multi_scale_cnn = MultiScaleFront(front_mode, kernel_sizes,
                                               params["upcoming_kernel_size"], C,
                                               params["dropout_rate"])

        block = ResidualNoSE if variant == "no_se" else ResidualBasicBlock
        self.crm = nn.Sequential(*[block(C, C, reduction=params["reduction"])
                                   for _ in range(params["num_se_res_blocks"])])

        self.pos_enc = SinusoidalPE(C) if variant == "pos_enc" else nn.Identity()
        if variant == "no_transformer":
            self.transformer_encoder = None
        else:
            layer = nn.TransformerEncoderLayer(d_model=C, nhead=params["n_heads"],
                                               batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(
                layer, num_layers=params["attention_num_layers"],
                enable_nested_tensor=False)

        self.aap = nn.AdaptiveAvgPool1d(1)
        self.clf = nn.Linear(C, num_classes)

    def forward(self, x):
        x = self.multi_scale_cnn(x)
        x = self.crm(x)
        if self.transformer_encoder is not None:
            x = x.permute(0, 2, 1)
            x = self.transformer_encoder(self.pos_enc(x))
            x = x.permute(0, 2, 1)
        x = self.aap(x).flatten(1)
        return self.clf(x)
