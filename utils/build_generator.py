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

__all__ = ['StyleGANManipulater']


def _softplus(x):
    """Implements the softplus function."""
    return torch.nn.functional.softplus(x, beta=1, threshold=10000)

def get_tensor_value(tensor):
    """Gets the value of a torch Tensor."""
    return tensor.cpu().detach().numpy()


class StyleGANGenerator(object):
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

    def __init__(self,
                 opts,
                #  learning_rate=1e-2,
                #  iteration=100,
                #  reconstruction_loss_weight=1.0*10,
                #  perceptual_loss_weight=1, #5e-5,
                #  regularization_loss_weight=2.0*50,
                 logger=None):
        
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
        # self.E = self.set_encoder()
        # self.mapping_net = ZEditModule()
        self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))

        self.load_weights()

        # self.F = VGGPerceptualLoss()

        self.image_size = 256  # Resize the image to fit the generator

        self.G = self.G.to(self.device)
        # self.E = self.E.to(self.device)
        # self.mapping_net = self.mapping_net.to(self.device)
        self.face_pool = self.face_pool.to(self.device)
        # self.F = self.F.to(self.device)

        self.randomize_noise = False #True
        self.return_latents = False
        self.input_code = False
        self.input_is_latent = not self.input_code
        self.resize = True

        # self.learning_rate = learning_rate
        # self.iteration = iteration
        # self.loss_pix_weight = reconstruction_loss_weight
        # self.loss_feat_weight = perceptual_loss_weight
        # self.loss_reg_weight = regularization_loss_weight
        # assert self.loss_pix_weight > 0

    def load_weights(self):
        if self.opts.checkpoint_path is not None:
            print('Loading CAE from checkpoint: {}'.format(
                self.opts.checkpoint_path))
            ckpt = torch.load(self.opts.checkpoint_path,
                              map_location=torch.device('cpu'))

            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                name = k.replace('module.', '')
                new_state_dict[name] = v
            ckpt['state_dict'] = new_state_dict

            # self.mapping_net.load_state_dict(get_keys(ckpt, 'mapping_net'),
            #                                  strict=True)

            # self.E.load_state_dict(get_keys(ckpt, 'encoder'),
            #                              strict=True)
            print('Loading generator from CAE checkpoint...')
            self.G.load_state_dict(get_keys(ckpt, 'decoder'),
                                         strict=True)
            print('Finish loading generator.')
            self.__load_latent_avg(ckpt)
            # if 'step' in ckpt.keys():
            #     self.global_step = ckpt['step']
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

    def get_init_code(self, image, resize=True,
                        latent_mask=None, input_code=False,
                        randomize_noise=True, inject_latent=None,
                        return_latents=False, alpha=None,
                        input_feature=False):
        """Gets initial latent codes as the start point for optimization.
        The input image is assumed to have already been preprocessed.
        """
        if image.dim() == 3:
            x = image.unsqueeze(0)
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

        if not input_feature:
            if input_code:
                codes = x
            else:
                ocodes = self.E(x)  # (,,512)
                # ocodes_p = self.mapping_net(ocodes[:,:6].view(ocodes.shape[0], -1))
                # ocodes_p = ocodes_p.view(ocodes[:,:6].shape)
                # # print(f"shape1={shape1}")
                # # print(f"ocodes_p={ocodes_p.shape}")
                # codes = torch.cat((ocodes_p, ocodes[:, 6:]), dim=1)
                codes, _ = self.mapping_net(ocodes) 
                
                # normalize with respect to the center of an average face
                if self.opts.start_from_latent_avg:
                    if self.opts.learn_in_w:
                        codes = codes + self.latent_avg.repeat(
                            codes.shape[0], 1
                            )
                   
                    else:
                        codes = codes + self.latent_avg.repeat(
                            codes.shape[0], 1, 1
                            )
                   
        else:
            feature_dist = x
            # codes = self.encoder(y)
            # normalize with respect to the center of an average face
            if self.opts.start_from_latent_avg:
                if self.opts.learn_in_w:
                    codes = codes + self.latent_avg.repeat(codes.shape[0], 1)
                   
                else:
                    codes = codes + self.latent_avg.repeat(codes.shape[0],
                                                           1,
                                                           1)

        if latent_mask is not None:
            for i in latent_mask:
                if inject_latent is not None:
                    if alpha is not None:
                        codes[:, i] = alpha * inject_latent[:, i] \
                                        + (1 - alpha) * codes[:, i]
                    else:
                        codes[:, i] = inject_latent[:, i]

                else:
                    codes[:, i] = 0

        z = get_tensor_value(codes)
        
        # if image.dim() == 3:
        #     x = image.unsqueeze(0)
        # assert x.shape == (1, *image.shape)

        # x = x.to(self.device).float()

        # ocodes = self.E(x)
        # z = _get_tensor_value(self.mlp_encoder(ocodes))

        return z.astype(np.float32)

    def easy_synthesize(self, z, image, num_viz=0, resize=True,
                        latent_mask=None, input_code=False,
                        randomize_noise=True, inject_latent=None,
                        return_latents=False, alpha=None,
                        input_feature=False):
        """Inverts the given image to a latent code.

        Basically, this function is based on gradient descent algorithm.

        Args:
            image: Target image to invert, which is assumed to have already been
            preprocessed.
            num_viz: Number of intermediate outputs to visualize. (default: 0)

        Returns:
            A two-element tuple. First one is the inverted code. Second one is a list
            of intermediate results, where first image is the input image, second
            one is the reconstructed result from the initial latent code, remainings
            are from the optimization process every `self.iteration // num_viz`
            steps.
        """
        # x = image.unsqueeze(0)  # [3, 256, 256] to [1, 3, 256, 256]
        # x = x.to(self.device).float()
        # x.requires_grad = False

        # init_z = self.get_init_code(image)
        z = torch.Tensor(z).to(self.device)  # [1, 512]

        input_is_latent = not input_code
        x_init_inv, _ = self.G([torch.Tensor(z).to(self.device)],
                               input_is_latent=input_is_latent,
                               randomize_noise=randomize_noise,
                               return_latents=return_latents)
        if resize:
            x_init_inv = self.face_pool(x_init_inv)

        return x_init_inv

    def set_opts(self, opts):
        self.opts = opts

    def __load_latent_avg(self, ckpt, repeat=None):
        if 'latent_avg' in ckpt:
            self.latent_avg = ckpt['latent_avg'].to(self.opts.device)
            if repeat is not None:
                self.latent_avg = self.latent_avg.repeat(repeat, 1)
        else:
            self.latent_avg = None

