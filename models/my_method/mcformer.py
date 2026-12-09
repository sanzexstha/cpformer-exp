import torch
from torch import nn
from models.my_method.mscale_enc import MultiScalePatchEncoder
from models.REVIN import RevIN


class Model(nn.Module):
    """

    cross-patch transformer
    Multi-scale patching + cross-patch full-attention forecasting model.
    """

    def __init__(self, configs):
        super().__init__()
        self.mode = configs.mode
        assert self.mode in ["pretrain", "finetune", "forecasting"], \
            f"Unsupported mode: {self.mode}"
        self.pred_len   = configs.pred_len
        self.in_channel = configs.data_dim
        configs.activation = 'gelu'
        self.epoch = 0          # used by training loop

        self.revin_layer = RevIN(self.in_channel, affine=True, subtract_last=False)
        self.encoder     = MultiScalePatchEncoder(configs)

    def forward(
        self,
        x_enc,
        x_dec=None,
        enc_self_mask=None,
        dec_self_mask=None,
        dec_enc_mask=None,
    ) -> torch.Tensor:
        # Instance normalisation
        x_enc = self.revin_layer(x_enc, 'norm')

        # Multi-scale cross-patch encode + predict
        out = self.encoder(x_enc)          # [B, pred_len, C]

        # Reverse normalisation
        out = self.revin_layer(out, 'denorm')
        return out
