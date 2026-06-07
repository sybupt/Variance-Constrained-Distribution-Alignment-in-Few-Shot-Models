# python 3.7
"""
Utility functions to invert a given image back to a latent code.
https://github.com/genforce/idinvert_pytorch/blob/master/utils/inverter.py
"""

from tqdm import tqdm
import cv2
import numpy as np
import math

import torch

from models.encoders import psp_encoders
from models.cae import ZEditModule, get_keys
from models.stylegan2.model import Generator, Discriminator
from models.perception_net import VGGPerceptualLoss

from datasets.datamgr import TransformLoader
from utils import common

import torch.nn.functional as F

from lpips import LPIPS

# from basicsr.archs.rrdbnet_arch import RRDBNet
# from realesrgan import RealESRGANer
from skimage.exposure import match_histograms

__all__ = ['StyleGANInverter']


def _softplus(x):
    """Implements the softplus function."""
    return torch.nn.functional.softplus(x, beta=1, threshold=10000)


def _get_tensor_value(tensor):
    """Gets the value of a torch Tensor."""
    return tensor.cpu().detach().numpy()


class StyleGANInverter(object):
    """Defines the class for StyleGAN inversion.

    Even having the encoder, the output latent code is not good enough to recover
    the target image satisfyingly. To this end, this class optimize the latent
    code based on gradient descent algorithm. In the optimization process,
    following loss functions will be considered:

    (1) Pixel-wise reconstruction loss. (required)
    (2) Perceptual loss. (optional, but recommended)
    (3) Regularization loss from encoder. (optional, but recommended for in-domain
        inversion)

    NOTE: The encoder can be missing for inversion, in which case the latent code
    will be randomly initialized and the regularization loss will be ignored.
    """

    def __init__(
        self,
        opts,
        learning_rate=0,
        iteration=300,  # 100
        reconstruction_loss_weight=0.01,  # 1.0,#*10,
        local_reconstruction_loss_weight=0.05,
        hf_reconstruction_loss_weight=1.0,
        perceptual_loss_weight=5e-5,
        regularization_loss_weight=2,  # 2.0*50,
        logger=None,
    ):
        """Initializes the inverter.

        NOTE: Only Adam optimizer is supported in the optimization process.

        Args:
            logger: Logger to record the log message.
            learning_rate: Learning rate for optimization. (default: 1e-2)
            iteration: Number of iterations for optimization. (default: 100)
            reconstruction_loss_weight: Weight for reconstruction loss. Should always
            be a positive number. (default: 1.0)
            perceptual_loss_weight: Weight for perceptual loss. 0 disables perceptual
            loss. (default: 5e-5)
            regularization_loss_weight: Weight for regularization loss from encoder.
            This is essential for in-domain inversion. However, this loss will
            automatically ignored if the generative model does not include a valid
            encoder. 0 disables regularization loss. (default: 2.0)
        """
        self.set_opts(opts)
        self.logger = logger

        self.opts.n_styles = int(math.log(self.opts.output_size, 2)) * 2 - 2
        self.device = 'cuda:0'
        self.opts.device = self.device

        self.G = Generator(self.opts.output_size, 512, 8)
        self.E = self.set_encoder()
        self.mapping_net = ZEditModule()
        self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))

        self.load_weights()

        self.F = LPIPS(net='vgg')  # VGGPerceptualLoss()

        self.image_size = 256  # Resize the image to fit the generator

        self.G = self.G.to(self.device)
        self.E = self.E.to(self.device)
        self.mapping_net = self.mapping_net.to(self.device)
        self.face_pool = self.face_pool.to(self.device)
        self.F = self.F.to(self.device)

        self.learning_rate = learning_rate
        self.iteration = iteration
        self.loss_pix_weight = reconstruction_loss_weight
        self.loss_feat_weight = perceptual_loss_weight
        self.loss_reg_weight = regularization_loss_weight
        self.loss_pix_local = local_reconstruction_loss_weight
        self.loss_hf_weight = hf_reconstruction_loss_weight
        assert self.loss_pix_weight > 0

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

            # self.mapping_net.load_state_dict(get_keys(ckpt, 'mapping_net'),
            #                                  strict=True)

            self.E.load_state_dict(get_keys(ckpt, 'encoder'), strict=True)
            self.G.load_state_dict(get_keys(ckpt, 'decoder'), strict=True)

            self.__load_latent_avg(ckpt)
            if 'step' in ckpt.keys():
                self.global_step = ckpt['step']
        else:
            raise ValueError('No model file')

    def preprocess(self, image):
        """Preprocesses a single image.
        This function use the same transformation as training.
        """
        trans_loader = TransformLoader(self.image_size)
        transform = trans_loader.get_composed_transform()
        img = transform(image)  # shape with [3, 256, 256]
        return img

    def get_init_code(
        self,
        image,
        resize=True,
        latent_mask=None,
        input_code=False,
        randomize_noise=True,
        inject_latent=None,
        return_latents=False,
        alpha=None,
        input_feature=False,
    ):
        """Gets initial latent codes as the start point for optimization.
        The input image is assumed to have already been preprocessed.
        """
        if image.dim() == 3:  # (3,256,256)
            x = image.unsqueeze(0)  # (1,3,256,256)
        assert x.shape == (1, *image.shape)

        x = x.to(self.device).float()

        # if not input_feature:
        #     if input_code:
        #         codes = x
        #     else:
        #         ocodes = self.E(x)  # (,,512)
        #         codes, _ = self.mapping_net(ocodes)
        #         # normalize with respect to the center of an average face
        #         if self.opts.start_from_latent_avg:
        #             if self.opts.learn_in_w:
        #                 codes = codes + self.latent_avg.repeat(
        #                     codes.shape[0], 1
        #                     )
        #             else:
        #                 codes = codes + self.latent_avg.repeat(
        #                     codes.shape[0], 1, 1
        #                     )

        # else:
        #     # feature_dist = x
        #     # codes = self.encoder(y)
        #     # normalize with respect to the center of an average face
        #     if self.opts.start_from_latent_avg:
        #         if self.opts.learn_in_w:
        #             codes = codes + self.latent_avg.repeat(codes.shape[0], 1)
        #         else:
        #             codes = codes + self.latent_avg.repeat(codes.shape[0],
        #                                                    1,
        #                                                    1)

        # if latent_mask is not None:
        #     for i in latent_mask:
        #         if inject_latent is not None:
        #             if alpha is not None:
        #                 codes[:, i] = alpha * inject_latent[:, i] \
        #                                 + (1 - alpha) * codes[:, i]
        #             else:
        #                 codes[:, i] = inject_latent[:, i]
        #         else:
        #             codes[:, i] = 0

        if not input_feature:  # True
            if input_code:  # False
                codes = x
            else:
                ocodes = self.E(x)  # (1,18,512)
                # ocodes_p = self.mapping_net(ocodes[:,:6].view(ocodes.shape[0], -1))
                # ocodes_p = ocodes_p.view(ocodes[:,:6].shape)
                # # print(f"shape1={shape1}")
                # # print(f"ocodes_p={ocodes_p.shape}")
                # codes = torch.cat((ocodes_p, ocodes[:, 6:]), dim=1)
                codes, _ = self.mapping_net(ocodes)  # (1,18,512)
                # codes = ocodes

                # # normalize with respect to the center of an average face
                # if self.opts.start_from_latent_avg:  # True
                #     if self.opts.learn_in_w:  # False
                #         codes = codes + self.latent_avg.repeat(
                #             codes.shape[0], 1
                #             )

                #     else:  # self.latent_avg:512
                #         codes = codes + self.latent_avg.repeat(
                #             codes.shape[0], 1, 1
                #             )
                # (1,18,512)
        # else:
        #     feature_dist = x
        #     # codes = self.encoder(y)
        #     # normalize with respect to the center of an average face
        #     if self.opts.start_from_latent_avg:
        #         if self.opts.learn_in_w:
        #             codes = codes + self.latent_avg.repeat(codes.shape[0], 1)

        #         else:
        #             codes = codes + self.latent_avg.repeat(codes.shape[0],
        #                                                    1,
        #                                                    1)

        # if latent_mask is not None:
        #     for i in latent_mask:
        #         if inject_latent is not None:
        #             if alpha is not None:
        #                 codes[:, i] = alpha * inject_latent[:, i] \
        #                                 + (1 - alpha) * codes[:, i]
        #             else:
        #                 codes[:, i] = inject_latent[:, i]

        #         else:
        #             codes[:, i] = 0

        z = _get_tensor_value(codes)

        # if image.dim() == 3:
        #     x = image.unsqueeze(0)
        # assert x.shape == (1, *image.shape)

        # x = x.to(self.device).float()

        # ocodes = self.E(x)
        # z = _get_tensor_value(self.mlp_encoder(ocodes))

        return z.astype(np.float32)

    def diffuse(
        self, target, context, center_x, center_y, crop_x, crop_y, num_viz=0
    ):
        """Diffuses the target image to a context image.

        Basically, this function is a motified version of `self.invert()`. More
        concretely, the encoder regularizer is removed from the objectives and the
        reconstruction loss is computed from the masked region.

        Args:
            target: Target image (foreground).
            context: Context image (background).
            center_x: The x-coordinate of the crop center.
            center_y: The y-coordinate of the crop center.
            crop_x: The crop size along the x-axis.
            crop_y: The crop size along the y-axis.
            num_viz: Number of intermediate outputs to visualize. (default: 0)

        Returns:
            A two-element tuple. First one is the inverted code. Second one is a list
            of intermediate results, where first image is the direct copy-paste
            image, second one is the reconstructed result from the initial latent
            code, remainings are from the optimization process every
            `self.iteration // num_viz` steps.
        """
        image_shape = (
            self.G.image_channels,
            self.G.resolution,
            self.G.resolution,
        )
        mask = np.zeros((1, *image_shape), dtype=np.float32)
        xx = center_x - crop_x // 2
        yy = center_y - crop_y // 2
        mask[:, :, yy : yy + crop_y, xx : xx + crop_x] = 1.0

        target = target[np.newaxis]
        if context.ndim == 3:
            context = self.preprocess(context)[np.newaxis]
        else:
            contexts = []
            for i in range(context.shape[0]):
                contexts.append(self.preprocess(context[i]))
            context = np.asarray(contexts)
        x = target * mask + context * (1 - mask)
        x = self.G.to_tensor(x.astype(np.float32))
        x.requires_grad = False
        mask = self.G.to_tensor(mask.astype(np.float32))
        mask.requires_grad = False

        init_z = _get_tensor_value(self.E.net(x).view(-1, *self.encode_dim))
        init_z = init_z.astype(np.float32)
        z = torch.Tensor(init_z).to(self.run_device)
        z.requires_grad = True

        optimizer = torch.optim.Adam([z], lr=self.learning_rate)

        copy_and_paste = self.G.postprocess(_get_tensor_value(x))
        x_init_inv = self.G.net.synthesis(z)
        encoder_out = self.G.postprocess(_get_tensor_value(x_init_inv))
        viz_results = {}
        for it in range(context.shape[0]):
            viz_results[it] = []
            viz_results[it].append(copy_and_paste[it])
            viz_results[it].append(encoder_out[it])

        pbar = tqdm(range(1, self.iteration + 1), leave=True)
        for step in pbar:
            loss = 0.0

            # Reconstruction loss.
            x_rec = self.G.net.synthesis(z)
            loss_pix = torch.mean(((x - x_rec) * mask) ** 2, dim=[1, 2, 3])
            loss = loss + loss_pix * self.loss_pix_weight
            log_message = (
                f'loss_pix: {np.mean(_get_tensor_value(loss_pix)):.3f}'
            )

            # Perceptual loss.
            if self.loss_feat_weight:
                x_feat = self.F.net(x * mask)
                x_rec_feat = self.F.net(x_rec * mask)
                loss_feat = torch.mean(
                    (x_feat - x_rec_feat) ** 2, dim=[1, 2, 3]
                )
                loss = loss + loss_feat * self.loss_feat_weight
                log_message += (
                    f', loss_feat: {np.mean(_get_tensor_value(loss_feat)):.3f}'
                )

            log_message += f', loss: {np.mean(_get_tensor_value(loss)):.3f}'
            pbar.set_description_str(log_message)
            if self.logger:
                self.logger.debug(
                    f'Step: {step:05d}, '
                    f'lr: {self.learning_rate:.2e}, '
                    f'{log_message}'
                )

            # Do optimization.
            optimizer.zero_grad()
            loss.backward(torch.ones_like(loss))
            optimizer.step()

            if num_viz > 0 and step % (self.iteration // num_viz) == 0:
                rec_res = self.G.postprocess(_get_tensor_value(x_rec))
            for it in range(rec_res.shape[0]):
                viz_results[it].append(rec_res[it])

        return _get_tensor_value(z), viz_results

    def easy_diffuse(self, target, context, *args, **kwargs):
        """Wraps functions `preprocess()` and `diffuse()` together."""
        return self.diffuse(self.preprocess(target), context, *args, **kwargs)

    def set_opts(self, opts):
        self.opts = opts

    def __load_latent_avg(self, ckpt, repeat=None):
        if 'latent_avg' in ckpt:
            self.latent_avg = ckpt['latent_avg'].to(self.opts.device)
            if repeat is not None:
                self.latent_avg = self.latent_avg.repeat(repeat, 1)
        else:
            self.latent_avg = None


def sharpen(img):
    kernel = (
        torch.tensor(
            [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
            dtype=torch.float32,
            device=img.device,
        )
        .unsqueeze(0)
        .unsqueeze(0)
    )
    kernel = kernel.repeat(3, 1, 1, 1)
    return F.conv2d(img, kernel, padding=1, groups=3)


def laplacian_edge_loss(img1, img2):
    def laplacian(x):
        lap_filter = (
            torch.tensor(
                [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
                dtype=torch.float32,
                device=x.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )
        x_gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        return F.conv2d(x_gray, lap_filter, padding=1)

    return F.l1_loss(laplacian(img1), laplacian(img2))


# @torch.no_grad()
# def apply_esrgan(img_tensor, color_correction=True, alpha=0.7, use_histogram_match=True):
#     device = img_tensor.device
#     model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
#     upsampler = RealESRGANer(
#         scale=4,
#         model_path='pretrained_models/RealESRGAN_x4plus.pth', #'RealESRGAN_x4plus.pth',
#         model=model,
#         tile=0,
#         tile_pad=10,
#         pre_pad=0,
#         half=False
#     )

#     img_np = img_tensor.squeeze(0).cpu().numpy()
#     img_np = (img_np * 255).astype(np.uint8).transpose(1, 2, 0)[:, :, ::-1]  # RGB to BGR

#     output, _ = upsampler.enhance(img_np, outscale=1)
#     output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

#     if use_histogram_match:
#         ref_img = F.interpolate(img_tensor, size=output.shape[:2], mode='bilinear', align_corners=False)
#         ref_np = ref_img.squeeze(0).cpu().numpy().transpose(1, 2, 0)
#         output = match_histograms(output, ref_np, channel_axis=-1)

#     output_tensor = torch.from_numpy(output.transpose(2, 0, 1)).unsqueeze(0).to(device)
#     if color_correction:
#         original_up = F.interpolate(img_tensor, size=output_tensor.shape[-2:], mode='bilinear', align_corners=False)
#         output_tensor = alpha * output_tensor + (1 - alpha) * original_up

#     return output_tensor


# Utility: extract intermediate style features from StyleGAN2
class StyleFeatureHook:
    def __init__(self, module):
        self.hook = module.register_forward_hook(self.hook_fn)
        self.features = None

    def hook_fn(self, module, input, output):
        # store the modulation (style) vector or activation
        self.features = output

    def close(self):
        self.hook.remove()
