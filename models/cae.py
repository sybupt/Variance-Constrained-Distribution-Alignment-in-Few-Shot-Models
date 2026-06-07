"""
This file defines the core research contribution
https://github.com/BERYLSHEEP/AdvStyle/blob/master/models/stylegan_generator_network.py
"""

from audioop import bias
import math
import geoopt.manifolds.stereographic.math as gmath

import torch
from torch import nn
import torch.nn.functional as F
from collections import OrderedDict
import numpy as np
from models.encoders import psp_encoders
from models.stylegan2.model import Generator, Discriminator
# from models.hyper_nets import MobiusLinear, HyperbolicMLR
from configs.paths_config import model_paths

import matplotlib

matplotlib.use('Agg')


def get_keys(d, name):
    if 'state_dict' in d:
        d = d['state_dict']
    d_filt = {
        k[len(name) + 1 :]: v for k, v in d.items() if k[: len(name)] == name
    }
    return d_filt


class EqualLinear_encoder_low(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear_encoder_low, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim * 3, in_dim * 2)
        self.fc2 = nn.Linear(in_dim * 2, in_dim * 2)
        self.fc3 = nn.Linear(in_dim * 2, in_dim)
        self.fc4 = nn.Linear(in_dim, in_dim)
        self.fc5 = nn.Linear(in_dim, out_dim * 2)
        self.fc6 = nn.Linear(out_dim * 2, out_dim)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        out = self.nonlinearity(out)
        out = self.fc6(out)
        return out


class EqualLinear_encoder_mid(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear_encoder_mid, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim * 4, in_dim * 3)
        self.fc2 = nn.Linear(in_dim * 3, in_dim * 2)
        self.fc3 = nn.Linear(in_dim * 2, in_dim)
        self.fc4 = nn.Linear(in_dim, in_dim)
        self.fc5 = nn.Linear(in_dim, out_dim * 2)
        self.fc6 = nn.Linear(out_dim * 2, out_dim)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        out = self.nonlinearity(out)
        out = self.fc6(out)
        return out


class EqualLinear_encoder_high(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear_encoder_high, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim * 11, in_dim * 8)
        self.fc2 = nn.Linear(in_dim * 8, in_dim * 6)
        self.fc3 = nn.Linear(in_dim * 6, in_dim * 4)
        self.fc4 = nn.Linear(in_dim * 4, in_dim * 2)
        self.fc5 = nn.Linear(in_dim * 2, in_dim)
        self.fc6 = nn.Linear(in_dim, in_dim)
        self.fc7 = nn.Linear(in_dim, out_dim * 2)
        self.fc8 = nn.Linear(out_dim * 2, out_dim)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        out = self.nonlinearity(out)
        out = self.fc6(out)
        out = self.nonlinearity(out)
        out = self.fc7(out)
        out = self.nonlinearity(out)
        out = self.fc8(out)
        return out


class EqualLinear_decoder_low(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear_decoder_low, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim, in_dim * 2)
        self.fc2 = nn.Linear(in_dim * 2, out_dim)
        self.fc3 = nn.Linear(out_dim, out_dim)
        self.fc4 = nn.Linear(out_dim, out_dim * 2)
        self.fc5 = nn.Linear(out_dim * 2, out_dim * 2)
        self.fc6 = nn.Linear(out_dim * 2, out_dim * 3)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        out = self.nonlinearity(out)
        out = self.fc6(out)
        return out


class EqualLinear_decoder_mid(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear_decoder_mid, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim, in_dim * 2)
        self.fc2 = nn.Linear(in_dim * 2, out_dim)
        self.fc3 = nn.Linear(out_dim, out_dim)
        self.fc4 = nn.Linear(out_dim, out_dim * 2)
        self.fc5 = nn.Linear(out_dim * 2, out_dim * 3)
        self.fc6 = nn.Linear(out_dim * 3, out_dim * 4)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        out = self.nonlinearity(out)
        out = self.fc6(out)
        return out


class EqualLinear_decoder_high(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear_decoder_high, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim, in_dim * 2)
        self.fc2 = nn.Linear(in_dim * 2, out_dim)
        self.fc3 = nn.Linear(out_dim, out_dim)
        self.fc4 = nn.Linear(out_dim, out_dim * 2)
        self.fc5 = nn.Linear(out_dim * 2, out_dim * 4)
        self.fc6 = nn.Linear(out_dim * 4, out_dim * 6)
        self.fc7 = nn.Linear(out_dim * 6, out_dim * 8)
        self.fc8 = nn.Linear(out_dim * 8, out_dim * 11)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        out = self.nonlinearity(out)
        out = self.fc6(out)
        out = self.nonlinearity(out)
        out = self.fc7(out)
        out = self.nonlinearity(out)
        out = self.fc8(out)
        return out


class MLP_encoder(nn.Module):
    '''4*18*512-->4*512'''

    def __init__(self, dim):
        super(MLP_encoder, self).__init__()
        self.encoder_low = EqualLinear_encoder_low(512, dim)
        self.encoder_mid = EqualLinear_encoder_mid(512, dim)
        self.encoder_high = EqualLinear_encoder_high(512, dim * 2)

    def forward(self, dw):
        x0 = self.encoder_low(dw[:, :3])
        x1 = self.encoder_mid(dw[:, 3:7])
        x2 = self.encoder_high(dw[:, 7:])
        output_dw = torch.cat((x0, x1, x2), dim=1)
        return output_dw


class MLP_decoder(nn.Module):
    def __init__(self, dim):
        super(MLP_decoder, self).__init__()
        self.dim = dim
        self.decoder_low = EqualLinear_decoder_low(dim, 512)
        self.decoder_mid = EqualLinear_decoder_mid(dim, 512)
        self.decoder_high = EqualLinear_decoder_high(dim * 2, 512)

    def forward(self, dw):
        shape = dw[:, : self.dim].shape
        x0 = self.decoder_low(dw[:, : self.dim])
        x1 = self.decoder_mid(dw[:, self.dim : self.dim * 2])
        x2 = self.decoder_high(dw[:, self.dim * 2 :])
        dw0 = x0.reshape((shape[0], 3, 512))
        dw1 = x1.reshape((shape[0], 4, 512))
        dw2 = x2.reshape((shape[0], 11, 512))
        output_dw = torch.cat((dw0, dw1, dw2), dim=1)
        return output_dw


class EqualLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim * 3, in_dim * 2)
        self.fc2 = nn.Linear(in_dim * 2, in_dim * 2)
        self.fc3 = nn.Linear(in_dim * 2, out_dim * 3)
        self.fc4 = nn.Linear(out_dim * 3, out_dim * 3)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        return out


class MLP4_encoder(nn.Module):
    def __init__(self, dim):
        super(MLP4_encoder, self).__init__()
        self.dim = dim
        self.encoder0 = EqualLinear(512, dim)
        self.encoder1 = EqualLinear(512, dim)

    def forward(self, input):
        shape = input.shape
        x0 = self.encoder0(input[:, :3])
        x1 = self.encoder1(input[:, 3:6])
        x0 = x0.reshape(shape[0], 3, self.dim)
        x1 = x1.reshape(shape[0], 3, self.dim)

        output = torch.cat((x0, x1), dim=1)
        return output


class PixelNormLayer(nn.Module):
    """Implements pixel-wise feature vector normalization layer."""

    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.eps = epsilon

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + self.eps)


class WScaleLayer(nn.Module):
    """Implements the layer to scale weight variable and add bias.

    NOTE: The weight variable is trained in `nn.Conv2d` layer (or `nn.Linear`
    layer), and only scaled with a constant number, which is not trainable in
    this layer. However, the bias variable is trainable in this layer.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        gain=np.sqrt(2.0),
        lr_multiplier=1.0,
    ):
        super().__init__()
        fan_in = in_channels * kernel_size * kernel_size
        self.scale = gain / np.sqrt(fan_in) * lr_multiplier
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.lr_multiplier = lr_multiplier

    def forward(self, x):
        if len(x.shape) == 4:
            return (
                x * self.scale
                + self.bias.view(1, -1, 1, 1) * self.lr_multiplier
            )
        if len(x.shape) == 2:
            return x * self.scale + self.bias.view(1, -1) * self.lr_multiplier
        raise ValueError(
            f'The input tensor should be with shape [batch_size, '
            f'channel, height, width], or [batch_size, channel]!\n'
            f'But {x.shape} received!'
        )


class DenseBlock(nn.Module):
    """Implements the dense block.

    Basically, this block executes fully-connected layer, weight-scale layer,
    and activation layer in sequence.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        add_bias=False,
        wscale_gain=np.sqrt(2.0),
        wscale_lr_multiplier=0.01,
        activation_type='lrelu',
    ):
        """Initializes the class with block settings.

        Args:
          in_channels: Number of channels of the input tensor fed into this block.
          out_channels: Number of channels of the output tensor.
          add_bias: Whether to add bias onto the fully-connected result.
          wscale_gain: The gain factor for `wscale` layer.
          wscale_lr_multiplier: The learning rate multiplier factor for `wscale`
            layer.
          activation_type: Type of activation function. Support `linear` and
            `lrelu`.

        Raises:
          NotImplementedError: If the input `activation_type` is not supported.
        """
        super().__init__()
        self.fc = nn.Linear(
            in_features=in_channels, out_features=out_channels, bias=add_bias
        )
        self.wscale = WScaleLayer(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            gain=wscale_gain,
            lr_multiplier=wscale_lr_multiplier,
        )
        if activation_type == 'linear':
            self.activate = nn.Identity()
        elif activation_type == 'lrelu':
            self.activate = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise NotImplementedError(
                f'Not implemented activation function: ' f'{activation_type}!'
            )

    def forward(self, x):
        # print(f"DenseBlock x{x.shape}")
        if len(x.shape) != 2:
            x = x.view(x.shape[0], -1)
        x0 = x
        x = self.fc(x)
        x = self.wscale(x)
        x = self.activate(x)
        return x + x0


class MappingModule(nn.Sequential):
    """Implements the latent space mapping module.

    Basically, this module executes several dense layers in sequence.
    """

    def __init__(
        self,
        input_space_dim=512 * 6,
        hidden_space_dim=512 * 6,
        final_space_dim=512 * 6,
        num_layers=4,  # 8
        normalize_input=True,
    ):
        self.input_space_dim = input_space_dim
        sequence = OrderedDict()

        if normalize_input:
            sequence['normalize'] = PixelNormLayer()

        self.pth_to_tf_var_mapping = {}
        for i in range(num_layers):
            in_dim = input_space_dim if i == 0 else hidden_space_dim
            out_dim = (
                final_space_dim if i == (num_layers - 1) else hidden_space_dim
            )
            sequence[f'dense{i}'] = DenseBlock(in_dim, out_dim)
            self.pth_to_tf_var_mapping[f'dense{i}.fc.weight'] = (
                f'Dense{i}/weight'
            )
            self.pth_to_tf_var_mapping[f'dense{i}.wscale.bias'] = (
                f'Dense{i}/bias'
            )

        super().__init__(sequence)

    def forward(self, z):
        if not (len(z.shape) == 2 and z.shape[1] == self.input_space_dim):
            raise ValueError(
                f'The input tensor should be with shape [batch_size, '
                f'input_dim], where `input_dim` equals to '
                f'{self.input_space_dim}!\n'
                f'But {z.shape} received!'
            )
        # print(f"########### MappingModule z={z.shape}")
        return super().forward(z)


class WSpaceModule(nn.Module):
    def __init__(self, in_dim=512 * 6, out_dim=512 * 6):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(out_dim, out_dim),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))  # 初始权重较小
        self.alpha.register_hook(lambda grad: grad.clamp_(-0.1, 0.1))

    def forward(self, w):
        residual = self.fc(w)
        return w + self.alpha * residual  # 渐进式融合


class ZEditEncoder(nn.Module):
    def __init__(self, input_dims=512, sequence_len=18, z_dim=256):
        super(ZEditEncoder, self).__init__()
        self.sequence_len = sequence_len
        self.z_dim = z_dim

        # MLP-based attention encoder (alternatively you can plug in a Transformer)
        self.encoder = nn.Sequential(
            nn.Flatten(),  # [B, 18, 512] → [B, 18×512]
            nn.Linear(input_dims * sequence_len, 1024),
            nn.ReLU(),
            nn.Linear(1024, z_dim),
        )

    def forward(self, w_plus):
        z_edit = self.encoder(w_plus)  # [B, z_dim]
        return z_edit


class ZEditMapper(nn.Module):
    def __init__(self, z_dim=256, output_dims=512, sequence_len=18):
        super(ZEditMapper, self).__init__()
        self.sequence_len = sequence_len
        self.output_dims = output_dims

        self.mapper = nn.Sequential(
            nn.Linear(z_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dims * sequence_len),
        )

    def forward(self, z_edit):
        out = self.mapper(z_edit)  # [B, 18*512]
        out = out.view(-1, self.sequence_len, self.output_dims)  # [B, 18, 512]
        return out


# class ZEditModule(nn.Module):
#     def __init__(self, z_dim=256):
#         super(ZEditModule, self).__init__()
#         self.encoder = ZEditEncoder(z_dim=z_dim)
#         self.mapper = ZEditMapper(z_dim=z_dim)

#     def forward(self, w_plus):
#         z_edit = self.encoder(w_plus)         # [B, z_dim]
#         modified_w_plus = self.mapper(z_edit) # [B, 18, 512]
#         return modified_w_plus, z_edit

# # Residula ZEdit Module
# class ZEditModule(nn.Module):
#     def __init__(self, in_channels=18, w_dim=512, z_dim=512):
#         super().__init__()
#         self.encoder = nn.Sequential(
#             nn.Linear(in_channels * w_dim, z_dim),
#             nn.ReLU(),
#             nn.LayerNorm(z_dim),
#         )
#         self.mapper = nn.Sequential(
#             nn.Linear(z_dim, z_dim),
#             nn.ReLU(),
#             nn.Linear(z_dim, in_channels * w_dim),
#             nn.Tanh()  # 输出限制在 [-1, 1]
#         )

#         # 初始化 mapper 输出为近似 0：初始时 w_mod ≈ w
#         for m in self.mapper:
#             if isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, mean=0.0, std=0.01)
#                 nn.init.zeros_(m.bias)

#     def forward(self, w):  # w: [B, 18, 512]
#         B, N, C = w.shape
#         w_flat = w.view(B, -1)          # [B, 9216]
#         z = self.encoder(w_flat)        # [B, z_dim]
#         delta_flat = self.mapper(z) * 0.3  # 限制扰动幅度
#         delta_w = delta_flat.view(B, N, C)
#         w_mod = w + delta_w
#         return w_mod, z


class ZEditModule(nn.Module):
    def __init__(self, w_dim=512, n_layers=18, scale=0.3):
        super().__init__()
        self.n_layers = n_layers
        self.w_dim = w_dim
        self.scale = scale

        # 共享映射器：对每个 w_i ∈ ℝ⁵¹² 做变换
        self.mapper = nn.Sequential(
            nn.Linear(w_dim, w_dim),
            nn.ReLU(inplace=True),
            nn.Linear(w_dim, w_dim),
            nn.LayerNorm(w_dim),
        )

    def forward(self, w):  # w: [B, 18, 512]
        delta = self.mapper(w) * self.scale
        return w + delta, delta  # residual mapping


class cae(nn.Module):
    def __init__(self, opts):
        super(cae, self).__init__()
        self.set_opts(opts)
        self.global_step = 0
        # compute number of style inputs based on the output resolution
        self.opts.n_styles = int(math.log(self.opts.output_size, 2)) * 2 - 2
        # Define architecture
        self.encoder = self.set_encoder()
        self.feature_shape = self.opts.feature_size
        if (
            self.opts.dataset_type == 'flowers_encode'
            or self.opts.dataset_type == 'flowers_encode_eva'
        ):
            self.num_classes = 102  # animal_faces 151, flowers 102
        elif (
            self.opts.dataset_type == 'animalfaces_encode'
            or self.opts.dataset_type == 'animalfaces_encode_eva'
        ):
            self.num_classes = 151
        elif (
            self.opts.dataset_type == 'vggfaces_encode'
            or self.opts.dataset_type == 'vggfaces_encode_eva'
        ):
            self.num_classes = 1802
        else:
            Exception(f'{self.opts.dataset_type} is not a valid dataset_type')
        self.mlp_encoder = MLP_encoder(128)
        self.mlp_decoder = MLP_decoder(128)
        # self.mapping_net = WSpaceModule()  # MappingModule()
        self.mapping_net = ZEditModule()
        # #self.mlp = MLP(512)
        # self.hyperbolic_linear = MobiusLinear(self.feature_shape,
        #                                       self.feature_shape,
        #                                       # This computes an exmap0
        #                                       # after the operation, where
        #                                       # the linear
        #                                       # operation operates in the
        #                                       # Euclidean space.
        #                                       hyperbolic_input=False,
        #                                       hyperbolic_bias=True,
        #                                       nonlin=None,  # For now
        #                                     )
        # self.mlr = HyperbolicMLR(ball_dim=self.feature_shape,
        # n_classes=self.num_classes, c=1)
        self.decoder = Generator(self.opts.output_size, 512, 8)
        # self.discriminator = Discriminator(self.opts.output_size)
        self.discriminator = Discriminator(self.opts.d_output_size)
        self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))
        # Load weights if needed
        self.load_weights()

    def set_encoder(self):
        if self.opts.encoder_type == 'GradualStyleEncoder':
            encoder = psp_encoders.GradualStyleEncoder(50, 'ir_se', self.opts)
        elif self.opts.encoder_type == 'BackboneEncoderUsingLastLayerIntoW':
            encoder = psp_encoders.BackboneEncoderUsingLastLayerIntoW(
                50, 'ir_se', self.opts
            )
        elif (
            self.opts.encoder_type == 'BackboneEncoderUsingLastLayerIntoWPlus'
        ):
            encoder = psp_encoders.BackboneEncoderUsingLastLayerIntoWPlus(
                50, 'ir_se', self.opts
            )
        else:
            raise Exception(
                '{} is not a valid encoders'.format(self.opts.encoder_type)
            )
        return encoder

    def load_weights(self):
        if self.opts.checkpoint_path is not None:
            print(
                'Loading CAE from checkpoint: {}'.format(
                    self.opts.checkpoint_path
                )
            )
            ckpt = torch.load(
                self.opts.checkpoint_path, map_location=torch.device('cpu')
            )
            from collections import OrderedDict

            new_state_dict = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                name = k.replace('module.', '')
                new_state_dict[name] = v
            ckpt['state_dict'] = new_state_dict
            # self.hyperbolic_linear.load_state_dict(get_keys(ckpt,
            # 'hyperbolic_linear'), strict=True)
            # self.mlr.load_state_dict(get_keys(ckpt, 'mlr'), strict=True)
            # self.mlp_encoder.load_state_dict(get_keys(ckpt, 'mlp_encoder'),
            #                                  strict=True)
            # self.mlp_decoder.load_state_dict(get_keys(ckpt, 'mlp_decoder'),
            #                                  strict=True)
            self.encoder.load_state_dict(
                get_keys(ckpt, 'encoder'), strict=True
            )
            self.decoder.load_state_dict(
                get_keys(ckpt, 'decoder'), strict=True
            )
            self.mapping_net.load_state_dict(
                get_keys(ckpt, 'mapping_net'), strict=True
            )
            self.discriminator.load_state_dict(
                get_keys(ckpt, 'discriminator'), strict=True
            )

            self.__load_latent_avg(ckpt)
            if 'step' in ckpt.keys():
                self.global_step = ckpt['step']
        else:
            print(
                'Loading pSp from checkpoint: {}'.format(
                    self.opts.psp_checkpoint_path
                )
            )
            ckpt = torch.load(
                self.opts.psp_checkpoint_path, map_location=torch.device('cpu')
            )
            print(
                'Loading stylegan from checkpoint: {}'.format(
                    self.opts.gan_checkpoint_path
                )
            )
            ckpt_gan = torch.load(
                self.opts.gan_checkpoint_path, map_location=torch.device('cpu')
            )

            from collections import OrderedDict

            new_state_dict = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                name = k.replace('.module', '')
                new_state_dict[name] = v
            ckpt['state_dict'] = new_state_dict
            self.encoder.load_state_dict(
                get_keys(ckpt, 'encoder'), strict=True
            )
            self.decoder.load_state_dict(
                get_keys(ckpt, 'decoder'), strict=True
            )
            self.discriminator.load_state_dict(ckpt_gan['d'], strict=True)

            self.__load_latent_avg(ckpt)

    def forward_encoder(
        self,
        x,
        y=None,
        batch_size=4,
        resize=True,
        latent_mask=None,
        input_code=False,
        randomize_noise=True,
        inject_latent=None,
        return_latents=False,
        alpha=None,
        input_feature=False,
    ):
        if not input_feature:
            if input_code:
                codes = x
            else:
                ocodes = self.encoder(x)  # (,,512)
                # ocodes_p = self.mapping_net(ocodes[:,:6].view(ocodes.shape[0], -1))
                # ocodes_p = ocodes_p.view(ocodes[:,:6].shape)
                # # print(f"shape1={shape1}")
                # # print(f"ocodes_p={ocodes_p.shape}")
                # codes = torch.cat((ocodes_p, ocodes[:, 6:]), dim=1)
                codes, _ = self.mapping_net(ocodes)

                ocodes_r = ocodes
                codes_r = codes

                # normalize with respect to the center of an average face
                if self.opts.start_from_latent_avg:
                    if self.opts.learn_in_w:
                        codes = codes + self.latent_avg.repeat(
                            codes.shape[0], 1
                        )
                        ocodes = ocodes + self.latent_avg.repeat(
                            ocodes.shape[0], 1
                        )
                    else:
                        codes = codes + self.latent_avg.repeat(
                            codes.shape[0], 1, 1
                        )
                        ocodes = ocodes + self.latent_avg.repeat(
                            ocodes.shape[0], 1, 1
                        )
        else:
            feature_dist = x
            # codes = self.encoder(y)
            # normalize with respect to the center of an average face
            if self.opts.start_from_latent_avg:
                if self.opts.learn_in_w:
                    codes = codes + self.latent_avg.repeat(codes.shape[0], 1)
                    ocodes = ocodes + self.latent_avg.repeat(
                        ocodes.shape[0], 1
                    )

                else:
                    codes = codes + self.latent_avg.repeat(
                        codes.shape[0], 1, 1
                    )
                    ocodes = ocodes + self.latent_avg.repeat(
                        ocodes.shape[0], 1, 1
                    )

        if latent_mask is not None:
            for i in latent_mask:
                if inject_latent is not None:
                    if alpha is not None:
                        codes[:, i] = (
                            alpha * inject_latent[:, i]
                            + (1 - alpha) * codes[:, i]
                        )
                        ocodes[:, i] = (
                            alpha * inject_latent[:, i]
                            + (1 - alpha) * ocodes[:, i]
                        )
                    else:
                        codes[:, i] = inject_latent[:, i]
                        ocodes[:, i] = inject_latent[:, i]

                else:
                    codes[:, i] = 0
                    ocodes[:, i] = 0

        # image generation
        input_is_latent = not input_code
        images, result_latent = self.decoder(
            [codes],
            input_is_latent=input_is_latent,
            randomize_noise=randomize_noise,
            return_latents=return_latents,
        )

        images_o, result_latent_o = self.decoder(
            [ocodes],
            input_is_latent=input_is_latent,
            randomize_noise=randomize_noise,
            return_latents=return_latents,
        )

        if resize:
            # images: [B,C,256,256]
            images = self.face_pool(images)
            images_o = self.face_pool(images_o)

        if return_latents:
            return images, result_latent, codes_r, ocodes_r, images_o
        else:
            return images, codes_r, ocodes_r, images_o

    def forward_discriminator(
        self,
        x,
        y=None,
        batch_size=4,
        resize=True,
        latent_mask=None,
        input_code=False,
        randomize_noise=True,
        inject_latent=None,
        return_latents=False,
        alpha=None,
        input_feature=False,
    ):
        if return_latents:
            fake_images, result_latent, codes_r, ocodes_r, fake_images_o = (
                self.forward_encoder(
                    x,
                    y=y,
                    batch_size=batch_size,
                    resize=resize,
                    latent_mask=latent_mask,
                    input_code=input_code,
                    randomize_noise=randomize_noise,
                    inject_latent=inject_latent,
                    return_latents=return_latents,
                    alpha=alpha,
                    input_feature=input_feature,
                )
            )
        else:
            fake_images, fcodes_r, ocodes_r, fake_images_o = (
                self.forward_encoder(
                    x,
                    y=y,
                    batch_size=batch_size,
                    resize=resize,
                    latent_mask=latent_mask,
                    input_code=input_code,
                    randomize_noise=randomize_noise,
                    inject_latent=inject_latent,
                    return_latents=return_latents,
                    alpha=alpha,
                    input_feature=input_feature,
                )
            )

        fake_images_r = F.interpolate(fake_images, size=1024)
        x_r = F.interpolate(x, size=1024)
        fake_pred = self.discriminator(fake_images)
        real_pred = self.discriminator(x)

        return fake_pred, real_pred, fake_images, fake_images_o

    def forward(
        self,
        x,
        y=None,
        train_E=True,
        batch_size=4,
        resize=True,
        latent_mask=None,
        input_code=False,
        randomize_noise=True,
        inject_latent=None,
        return_latents=False,
        alpha=None,
        input_feature=False,
    ):
        if train_E:
            return self.forward_encoder(
                x,
                y=y,
                batch_size=batch_size,
                resize=resize,
                latent_mask=latent_mask,
                input_code=input_code,
                randomize_noise=randomize_noise,
                inject_latent=inject_latent,
                return_latents=return_latents,
                alpha=alpha,
                input_feature=input_feature,
            )
        else:
            return self.forward_discriminator(
                x,
                y=y,
                batch_size=batch_size,
                resize=resize,
                latent_mask=latent_mask,
                input_code=input_code,
                randomize_noise=randomize_noise,
                inject_latent=inject_latent,
                return_latents=return_latents,
                alpha=alpha,
                input_feature=input_feature,
            )

    def set_opts(self, opts):
        self.opts = opts

    def __load_latent_avg(self, ckpt, repeat=None):
        if 'latent_avg' in ckpt:
            self.latent_avg = ckpt['latent_avg'].to(self.opts.device)
            if repeat is not None:
                self.latent_avg = self.latent_avg.repeat(repeat, 1)
        else:
            self.latent_avg = None


# class cae(nn.Module):

#     def __init__(self, opts):
#         super(cae, self).__init__()
#         self.set_opts(opts)
#         self.global_step = 0
#         # compute number of style inputs based on the output resolution
#         self.opts.n_styles = int(math.log(self.opts.output_size, 2)) * 2 - 2
#         # Define architecture
#         self.encoder = self.set_encoder()
#         self.feature_shape = self.opts.feature_size
#         if self.opts.dataset_type == 'flowers_encode' or \
#            self.opts.dataset_type == 'flowers_encode_eva':
#             self.num_classes = 102  # animal_faces 151, flowers 102
#         elif (self.opts.dataset_type == 'animalfaces_encode' or
#               self.opts.dataset_type == 'animalfaces_encode_eva'):
#             self.num_classes = 151
#         elif (self.opts.dataset_type == 'vggfaces_encode' or
#               self.opts.dataset_type == 'vggfaces_encode_eva'):
#             self.num_classes = 1802
#         else:
#             Exception(f'{self.opts.dataset_type} is not a valid dataset_type')
#         self.mlp_encoder = MLP_encoder(128)
#         self.mlp_decoder = MLP_decoder(128)
#         # #self.mlp = MLP(512)
#         # self.hyperbolic_linear = MobiusLinear(self.feature_shape,
#         #                                       self.feature_shape,
#         #                                       # This computes an exmap0
#         #                                       # after the operation, where
#         #                                       # the linear
#         #                                       # operation operates in the
#         #                                       # Euclidean space.
#         #                                       hyperbolic_input=False,
#         #                                       hyperbolic_bias=True,
#         #                                       nonlin=None,  # For now
#         #                                     )
#         # self.mlr = HyperbolicMLR(ball_dim=self.feature_shape,
#         # n_classes=self.num_classes, c=1)
#         self.decoder = Generator(self.opts.output_size, 512, 8)
#         # self.discriminator = Discriminator(self.opts.output_size)
#         self.discriminator = Discriminator(self.opts.d_output_size)
#         self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))
#         # Load weights if needed
#         self.load_weights()

#     def set_encoder(self):
#         if self.opts.encoder_type == 'GradualStyleEncoder':
#             encoder = psp_encoders.GradualStyleEncoder(50, 'ir_se', self.opts)
#         elif self.opts.encoder_type == 'BackboneEncoderUsingLastLayerIntoW':
#             encoder = psp_encoders.BackboneEncoderUsingLastLayerIntoW(
#                         50,
#                         'ir_se',
#                         self.opts
#                         )
#         elif (self.opts.encoder_type ==
#               'BackboneEncoderUsingLastLayerIntoWPlus'):
#             encoder = psp_encoders.BackboneEncoderUsingLastLayerIntoWPlus(
#                         50,
#                         'ir_se',
#                         self.opts
#                         )
#         else:
#             raise Exception('{} is not a valid encoders'.format(
#                 self.opts.encoder_type))
#         return encoder

#     def load_weights(self):
#         if self.opts.checkpoint_path is not None:
#             print('Loading HAE from checkpoint: {}'.format(
#                 self.opts.checkpoint_path))
#             ckpt = torch.load(self.opts.checkpoint_path,
#                               map_location=torch.device('cpu'))
#             from collections import OrderedDict
#             new_state_dict = OrderedDict()
#             for k, v in ckpt['state_dict'].items():
#                 name = k.replace('module.', '')
#                 new_state_dict[name] = v
#             ckpt['state_dict'] = new_state_dict
#             # self.hyperbolic_linear.load_state_dict(get_keys(ckpt,
#             # 'hyperbolic_linear'), strict=True)
#             # self.mlr.load_state_dict(get_keys(ckpt, 'mlr'), strict=True)
#             self.mlp_encoder.load_state_dict(get_keys(ckpt, 'mlp_encoder'),
#                                              strict=True)
#             self.mlp_decoder.load_state_dict(get_keys(ckpt, 'mlp_decoder'),
#                                              strict=True)
#             self.encoder.load_state_dict(get_keys(ckpt, 'encoder'),
#                                          strict=True)
#             self.decoder.load_state_dict(get_keys(ckpt, 'decoder'),
#                                          strict=True)
#             self.discriminator.load_state_dict(
#                 get_keys(ckpt, 'discriminator'),
#                 strict=True
#                 )

#             self.__load_latent_avg(ckpt)
#             if 'step' in ckpt.keys():
#                 self.global_step = ckpt['step']
#         else:
#             print('Loading pSp from checkpoint: {}'.format(
#                 self.opts.psp_checkpoint_path))
#             ckpt = torch.load(self.opts.psp_checkpoint_path,
#                               map_location=torch.device('cpu'))
#             print('Loading stylegan from checkpoint: {}'.format(
#                 self.opts.gan_checkpoint_path))
#             ckpt_gan = torch.load(self.opts.gan_checkpoint_path,
#                                   map_location=torch.device('cpu'))

#             from collections import OrderedDict
#             new_state_dict = OrderedDict()
#             for k, v in ckpt['state_dict'].items():
#                 name = k.replace('.module', '')
#                 new_state_dict[name] = v
#             ckpt['state_dict'] = new_state_dict
#             self.encoder.load_state_dict(get_keys(ckpt, 'encoder'),
#                                          strict=True)
#             self.decoder.load_state_dict(get_keys(ckpt, 'decoder'),
#                                          strict=True)
#             self.discriminator.load_state_dict(ckpt_gan['d'], strict=True)

#             self.__load_latent_avg(ckpt)

#     def forward_encoder(self, x, y=None, batch_size=4, resize=True,
#                         latent_mask=None, input_code=False,
#                         randomize_noise=True, inject_latent=None,
#                         return_latents=False, alpha=None,
#                         input_feature=False):
#         if not input_feature:
#             if input_code:
#                 codes = x
#             else:
#                 codes = self.encoder(x)  # (,,512)
#                 # normalize with respect to the center of an average face
#                 if self.opts.start_from_latent_avg:
#                     if self.opts.learn_in_w:
#                         codes = codes + self.latent_avg.repeat(
#                             codes.shape[0], 1
#                             )
#                     else:
#                         codes = codes + self.latent_avg.repeat(
#                             codes.shape[0], 1, 1
#                             )

#             ocodes = codes
#             # codes = self.mlp_encoder(ocodes)

#             feature = self.mlp_encoder(ocodes)  # (,512)
#             feature_reshape = torch.flatten(feature, start_dim=1)
#             feature_dist = feature_reshape
#             # feature_dist = self.hyperbolic_linear(feature_reshape)

#         else:
#             feature_dist = x
#             # codes = self.encoder(y)
#             # normalize with respect to the center of an average face
#             if self.opts.start_from_latent_avg:
#                 if self.opts.learn_in_w:
#                     codes = codes + self.latent_avg.repeat(codes.shape[0], 1)
#                 else:
#                     codes = codes + self.latent_avg.repeat(codes.shape[0],
#                                                            1,
#                                                            1)

#         # logits = F.log_softmax(self.mlr(feature_dist, self.mlr.c), dim=-1)
#         feature_euc = gmath.logmap0(feature_dist, k=torch.tensor(-1.))
#         feature_euc = self.mlp_decoder(feature_euc)
#         codes = feature_euc
#         # codes = torch.cat((feature_euc, codes[:, 6:]), dim=1)

#         if latent_mask is not None:
#             for i in latent_mask:
#                 if inject_latent is not None:
#                     if alpha is not None:
#                         codes[:, i] = alpha * inject_latent[:, i] \
#                                         + (1 - alpha) * codes[:, i]
#                     else:
#                         codes[:, i] = inject_latent[:, i]
#                 else:
#                     codes[:, i] = 0

#         input_is_latent = not input_code
#         # the size of images:[B,C,self.opts.output_size,self.opts.output_size]
#         # print(f"######################codes={codes.shape}")
#         images, result_latent = self.decoder([codes],
#                                              input_is_latent=input_is_latent,
#                                              randomize_noise=randomize_noise,
#                                              return_latents=return_latents)

#         if resize:
#         # images: [B,C,256,256]
#             images = self.face_pool(images)

#         if return_latents:
#             # return images, result_latent, logits, feature_dist,
#             # ocodes, feature_euc
#             # return images, result_latent, feature_dist, ocodes, feature_euc
#             return images, result_latent, codes, ocodes, ocodes


#         else:
#             # return images, logits, feature_dist, ocodes, feature_euc
#             # return images, feature_dist, ocodes, feature_euc
#             return images, codes, ocodes, ocodes

#     def forward_discriminator(self, x, y=None, batch_size=4, resize=True,
#                               latent_mask=None, input_code=False,
#                               randomize_noise=True, inject_latent=None,
#                               return_latents=False, alpha=None,
#                               input_feature=False):
#         if return_latents:
#             fake_images, result_latent, feature_dist, ocodes, feature_euc \
#                  = self.forward_encoder(x,
#                                         y=y,
#                                         batch_size=batch_size,
#                                         resize=resize,
#                                         latent_mask=latent_mask,
#                                         input_code=input_code,
#                                         randomize_noise=randomize_noise,
#                                         inject_latent=inject_latent,
#                                         return_latents=return_latents,
#                                         alpha=alpha,
#                                         input_feature=input_feature)
#         else:
#             fake_images, feature_dist, ocodes, feature_euc \
#                 = self.forward_encoder(x, y=y, batch_size=batch_size,
#                                        resize=resize,
#                                        latent_mask=latent_mask,
#                                        input_code=input_code,
#                                        randomize_noise=randomize_noise,
#                                        inject_latent=inject_latent,
#                                        return_latents=return_latents,
#                                        alpha=alpha,
#                                        input_feature=input_feature)

#         fake_images_r = F.interpolate(fake_images, size=1024)
#         x_r = F.interpolate(x, size=1024)
#         fake_pred = self.discriminator(fake_images)
#         real_pred = self.discriminator(x)

#         return fake_pred, real_pred, fake_images

#     def forward(self, x, y=None, train_E=True, batch_size=4,
#                 resize=True, latent_mask=None, input_code=False,
#                 randomize_noise=True, inject_latent=None,
#                 return_latents=False, alpha=None, input_feature=False):
#         if train_E:
#             return self.forward_encoder(x, y=y, batch_size=batch_size, resize=resize,
#                                         latent_mask=latent_mask,
#                                         input_code=input_code,
#                                         randomize_noise=randomize_noise,
#                                         inject_latent=inject_latent,
#                                         return_latents=return_latents,
#                                         alpha=alpha, input_feature=input_feature)
#         else:
#             return self.forward_discriminator(x, y=y, batch_size=batch_size,
#                                               resize=resize, latent_mask=latent_mask,
#                                               input_code=input_code,
#                                               randomize_noise=randomize_noise,
#                                               inject_latent=inject_latent,
#                                               return_latents=return_latents,
#                                               alpha=alpha,
#                                               input_feature=input_feature)

#     def set_opts(self, opts):
#         self.opts = opts

#     def __load_latent_avg(self, ckpt, repeat=None):
#         if 'latent_avg' in ckpt:
#             self.latent_avg = ckpt['latent_avg'].to(self.opts.device)
#             if repeat is not None:
#                 self.latent_avg = self.latent_avg.repeat(repeat, 1)
#         else:
#             self.latent_avg = None
