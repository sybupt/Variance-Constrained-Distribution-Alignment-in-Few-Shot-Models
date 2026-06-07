import os
from collections import defaultdict
from datetime import datetime

import clip
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
from torch import autograd, nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from CAE.models.methods import backbone
from configs import data_configs
from criteria.lpips.lpips import LPIPS
from datasets.datamgr import SetDataManager
from models.cae import cae
from models.methods.maml import MAML
from models.methods.matchingnet import MatchingNet
from models.methods.protonet import ProtoNet
from models.methods.protonet_PSM import ProtoNet_PSM
from models.methods.relationnet import RelationNet
from models.methods.relationnet_PSM import RelationNet_PSM
from models.perception_net import VGGPerceptualLoss
from op import conv2d_gradfix
from options.train_options import model_dict
from scripts.semantic_directions import (
    flower_classes,
    semantic_directions_flowers,
)
from training.ranger import Ranger
from utils import common, train_utils
from utils.common import linear_interpolate_with_mask
from utils.inverter import StyleGANInverter
from utils.logger import setup_logger
from utils.visualizer import load_image, save_image

matplotlib.use('Agg')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


class Coach:
    def __init__(self, opts):
        self.opts = opts
        self.global_step = 0
        torch.cuda.set_device(0)
        self.device = 'cuda:0'
        # TODO: Allow multiple GPU? currently using CUDA_VISIBLE_DEVICES
        self.opts.device = self.device
        # self.n_query = max(1, int(16*
        # self.opts.test_n_way/self.opts.train_n_way))
        # if test_n_way is smaller
        # than train_n_way, reduce n_query to keep batch size small generated
        # images as the query image
        self.n_query = max(
            1, int(1 * self.opts.test_n_way / self.opts.train_n_way)
        )

        # loss weights
        self.feature_scale = self.opts.vgg_lambda
        self.adv_scale = self.opts.adv_lambda
        self.metric_scale = self.opts.metric_lambda

        if self.opts.use_wandb:
            from utils.wandb_utils import WBLogger

            self.wb_logger = WBLogger(self.opts)

        # Initialize network
        self.net = cae(self.opts).to(self.device)

        self.global_step = self.net.global_step
        # Estimate latent_avg via dense sampling if latent_avg is not available
        if self.net.latent_avg is None:
            self.net.latent_avg = self.net.decoder.mean_latent(int(1e5))[
                0
            ].detach()

        # # Initialize loss
        # if self.opts.id_lambda > 0 and self.opts.moco_lambda > 0:
        #     raise ValueError(
        #         'Both ID and MoCo loss have lambdas > 0! Please select only one to have non-zero lambda!'
        #     )
        self.mse_loss = nn.MSELoss().to(self.device).eval()
        if self.opts.lpips_lambda > 0:
            self.lpips_loss = (
                LPIPS(net_type='vgg', device=self.device)
                .to(self.device)
                .eval()
            )
        # if self.opts.id_lambda > 0:
        #     self.id_loss = id_loss.IDLoss().to(self.device).eval()
        # if self.opts.w_norm_lambda > 0:
        #     self.w_norm_loss = w_norm.WNormLoss(
        #         start_from_latent_avg=self.opts.start_from_latent_avg
        #     )
        # if self.opts.moco_lambda > 0:
        #     self.moco_loss = moco_loss.MocoLoss().to(self.device).eval()
        # if self.opts.contrastive_lambda > 0:
        #     self.contrastive_loss = (
        #         contrastive_loss.SupConLoss().to(self.device).eval()
        #     )

        # Initialize optimizer for Encoder and Discriminator
        self.optimizer_E = self.configure_optimizers(train_E=True)
        self.optimizer_D = self.configure_optimizers(train_E=False)

        # Initialize dataset for metric based learning
        self.image_size = 256  # Resize the image to fit the generator

        self.train_file, self.test_file = self.configure_datasets_4metric()
        self.train_few_shot_params = dict(
            n_way=self.opts.train_n_way, n_support=self.opts.n_shot
        )
        self.train_datamgr = SetDataManager(
            self.image_size,
            n_query=self.n_query,
            n_eposide=self.opts.n_eposide,
            **self.train_few_shot_params,
        )
        self.train_loader = self.train_datamgr.get_data_loader(
            self.train_file, aug=self.opts.train_aug
        )
        self.test_few_shot_params = dict(
            n_way=self.opts.test_n_way, n_support=self.opts.n_shot
        )
        self.test_datamgr = SetDataManager(
            self.image_size,
            n_query=self.n_query,
            n_eposide=self.opts.n_eposide,
            **self.test_few_shot_params,
        )
        self.test_loader = self.test_datamgr.get_data_loader(
            self.test_file, aug=False
        )

        if 'Conv' in self.opts.model:
            if self.opts.dataset_type in ['omniglot', 'cross_char']:
                self.metric_size = 28
            else:
                self.metric_size = 84

        else:
            self.metric_size = 224

        # Initialize metric model
        if self.opts.method == 'protonet':
            self.metric_model = ProtoNet(
                model_dict[self.opts.model], **self.train_few_shot_params
            )
        if self.opts.method == 'protonet_PSM':
            self.metric_model = ProtoNet_PSM(
                model_dict[self.opts.model], **self.train_few_shot_params
            )
        elif self.opts.method == 'matchingnet':
            self.metric_model = MatchingNet(
                model_dict[self.opts.model], **self.train_few_shot_params
            )
        elif self.opts.method in ['relationnet', 'relationnet_softmax']:
            if self.opts.model == 'Conv4':
                self.feature_model = backbone.Conv4NP
            elif self.opts.model == 'Conv6':
                self.feature_model = backbone.Conv6NP
            elif self.opts.model == 'Conv4S':
                self.feature_model = backbone.Conv4SNP
            else:
                self.feature_model = lambda: model_dict[self.opts.model](
                    flatten=False
                )
            loss_type = (
                'mse' if self.opts.method == 'relationnet' else 'softmax'
            )

            self.metric_model = RelationNet(
                self.feature_model,
                loss_type=loss_type,
                **self.train_few_shot_params,
            )
        elif self.opts.method in ['relationnet_PSM']:
            if self.opts.model == 'Conv4':
                self.feature_model = backbone.Conv4NP
            elif self.opts.model == 'Conv6':
                self.feature_model = backbone.Conv6NP
            elif self.opts.model == 'Conv4S':
                self.feature_model = backbone.Conv4SNP
            else:
                self.feature_model = lambda: model_dict[self.opts.model](
                    flatten=False
                )
            loss_type = 'mse'

            self.metric_model = RelationNet_PSM(
                self.feature_model,
                loss_type=loss_type,
                **self.train_few_shot_params,
            )
        elif self.opts.method in ['maml', 'maml_approx']:
            backbone.ConvBlock.maml = True
            backbone.SimpleBlock.maml = True
            backbone.BottleneckBlock.maml = True
            backbone.ResNet.maml = True
            self.metric_model = MAML(
                model_dict[self.opts.model],
                approx=(self.opts.method == 'maml_approx'),
                **self.train_few_shot_params,
            )
            if self.opts.dataset_type in [
                'omniglot',
                'cross_char',
            ]:  # maml use different parameter in omniglot
                self.metric_model.n_task = 32
                self.metric_model.task_update_num = 1
                self.metric_model.train_lr = 0.1
        else:
            raise ValueError('Unknown method')

        self.metric_model = self.metric_model.to(self.device)
        if self.opts.metric_file is not None:
            tmp = torch.load(self.opts.metric_file)
            state = tmp['state']
            # state_keys = list(state.keys())
            # for i, key in enumerate(state_keys):
            # 	if "feature." in key:
            # 		newkey = key.replace("feature.","")  # an architecture model has attribute 'feature', load architecture feature to backbone by casting name from 'feature.trunk.xx' to 'trunk.xx'
            # 		state[newkey] = state.pop(key)
            # 	else:
            # 		state.pop(key)
            self.metric_model.load_state_dict(state)
        else:
            raise ValueError('No metric model file')

        # Initialize perception model
        self.vgg_model = VGGPerceptualLoss()
        self.vgg_model = self.vgg_model.to(self.device)

        # Initialize logger
        log_dir = os.path.join(opts.exp_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        self.logger = SummaryWriter(log_dir=log_dir)

        # Initialize checkpoint dir
        self.checkpoint_dir = os.path.join(opts.exp_dir, 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.best_val_loss = None
        if self.opts.save_interval is None:
            self.opts.save_interval = self.opts.max_steps

    def train_encoder_with_metric(self):
        self.net.train()
        r1_loss = torch.tensor(0.0, device=self.device)

        while self.global_step < self.opts.max_steps:
            data_size = 0
            for batch_idx, batch in enumerate(self.train_loader):
                # training discriminator
                self.optimizer_D.zero_grad()
                x, label = batch  # x:[4,1,3,256,256]; label:[4,1]
                x, label = x.to(self.device).float(), label.to(self.device)
                # images = torch.cat([x, z], dim=0)
                images = x
                bsz = label.shape[0] * label.shape[1]
                data_size += bsz

                image_net = images.reshape(-1, *images.shape[2:])

                # y_hat, latent, logits, feature_dist, ocodes, feature_euc = self.net.forward(images, batch_size=bsz, return_latents=True)
                # loss, loss_dict, id_logs = self.calc_loss(x, y, y_hat, latent, logits, label, ocodes, feature_euc)
                # pred = logits.argmax(dim=1, keepdim=True)
                # correct += pred.eq(label.view_as(pred)).sum().item()

                image_net.requires_grad = True

                fake_pred, real_pred, fake_images, fake_images_o = (
                    self.net.forward(
                        image_net,
                        batch_size=bsz,
                        train_E=False,
                        return_latents=True,
                    )
                )
                d_loss_fr, loss_dict, id_logs = self.d_logistic_loss(
                    real_pred, fake_pred
                )

                r1_loss = self.d_r1_loss(real_pred, image_net)
                d_loss_gp = self.opts.r1 / 2 * r1_loss

                d_loss = d_loss_fr + d_loss_gp

                loss_dict["d_fr"] = d_loss_fr
                loss_dict["d_r1_gp"] = d_loss_gp
                loss_dict["d"] = d_loss

                d_loss.backward()
                self.optimizer_D.step()

                # training encoder
                self.optimizer_E.zero_grad()

                fake_imgs, result_latent, codes, ocodes, fake_images_o = (
                    self.net.forward(
                        image_net,
                        batch_size=bsz,
                        train_E=True,
                        return_latents=True,
                    )
                )
                fake_imgs_r = F.interpolate(fake_imgs, size=1024)

                # category-aware loss
                fake_images_cat = fake_images.reshape(
                    images.shape[0], images.shape[1], *images.shape[2:]
                )
                all_imgs = torch.cat(
                    [images, fake_images_cat], dim=1
                )  # [4,2,3,256,256]
                assert all_imgs.shape[1] == (images.shape[1] * 2)

                all_imgs_4d = all_imgs.reshape(
                    all_imgs.shape[0] * all_imgs.shape[1], *all_imgs.shape[2:]
                )  # [8,3,256,256]

                all_imgs_metric_4d = F.interpolate(
                    all_imgs_4d,
                    size=(self.metric_size, self.metric_size),
                    mode='bilinear',
                    align_corners=False,
                )  # [8,3,84,84]
                all_imgs_metric = all_imgs_metric_4d.reshape(
                    all_imgs.shape[0],
                    all_imgs.shape[1],
                    all_imgs.shape[2],
                    self.metric_size,
                    self.metric_size,
                )  # [4,2,3,84,84]
                with torch.no_grad():
                    self.metric_model.n_query = 1
                    feat_real, feat_fake = self.metric_model.parse_feature(
                        all_imgs_metric
                    )

                feat_real = feat_real.view(feat_real.shape[0], -1)
                feat_fake = feat_fake.view(feat_fake.shape[0], -1)
                e_cat_loss = 30.0 * self.l_metric_loss(
                    feat_real, feat_fake
                )  # 20->30
                # e_cat_loss = self.metric_scale * self.metric_model.train_loss(all_imgs_metric)
                loss_dict["e_cat"] = e_cat_loss

                # psp code with zeit code
                e_loss_code = F.mse_loss(codes, ocodes)
                loss_dict["e_rec_2"] = e_loss_code.item()

                # reconstruct loss
                e_loss_l1 = F.l1_loss(image_net, fake_imgs)
                loss_dict["e_rec_l1"] = e_loss_l1

                e_lpips_loss = 1.2 * self.lpips_loss(
                    image_net, fake_imgs
                )  # 1->1.2
                loss_dict["e_rec_lpips"] = e_lpips_loss

                # adverarial loss fake_imgs_r
                fake_pred = self.net.discriminator(fake_imgs)
                # fake_pred = self.net.discriminator(fake_imgs_r)
                e_adv_loss = (
                    2.0 * self.adv_scale * self.g_nonsaturating_loss(fake_pred)
                )  # 1->2
                loss_dict["e_adv"] = e_adv_loss

                e_loss = (
                    e_cat_loss
                    + e_loss_code
                    + e_loss_l1
                    + e_lpips_loss
                    + e_adv_loss
                )

                loss_dict["e"] = e_loss
                e_loss.backward()

                # gradient check
                for name, param in self.net.mapping_net.named_parameters():
                    if param.grad is not None:
                        print(
                            f"{self.global_step} {name} gradient mean: {param.grad.mean()}, max: {param.grad.max()}, \
                                weight mean:{param.mean().item():.8f}, weight std:{param.std().item():.8f}"
                        )

                # weight check
                print(
                    f"PSP feature at {self.global_step}:min={ocodes[:,:6].min():.8f}, max={ocodes[:,:6].max():.8f}"
                )
                print(
                    f"PSP feature at {self.global_step}:min={ocodes.min():.8f}, max={ocodes.max():.8f}"
                )
                # print(f"linear feature at {self.global_step}:min={fake_images_o.min():.8f}, max={fake_images_o.max():.8f}")
                print(
                    f"output feature at {self.global_step}:min={codes.min():.8f}, max={codes.max():.8f}"
                )

                self.optimizer_E.step()

                # Logging related
                if self.global_step % self.opts.image_interval == 0 or (
                    self.global_step < 1000 and self.global_step % 25 == 0
                ):
                    self.parse_and_log_images(
                        id_logs,
                        image_net,
                        image_net,
                        fake_imgs,
                        fake_images_o,
                        title='images/train/faces',
                    )
                if self.global_step % self.opts.board_interval == 0:
                    self.print_metrics(loss_dict, prefix='train')
                    self.log_metrics(loss_dict, prefix='train')
                    # if self.global_step != 0 and data_size != 0:
                    # 	print("Test set: Accuracy: {}/{} ({:.0f}%)\n".format(correct, data_size, 100.0*correct/data_size))
                    # 	correct = 0
                    # 	data_size = 0

                # Log images of first batch to wandb
                if self.opts.use_wandb and batch_idx == 0:
                    self.wb_logger.log_images_to_wandb(
                        image_net,
                        image_net,
                        fake_imgs,
                        fake_images_o,
                        id_logs,
                        prefix="train",
                        step=self.global_step,
                        opts=self.opts,
                    )

                # Validation related
                val_loss_dict = None
                if (
                    self.global_step % self.opts.val_interval == 0
                    or self.global_step == self.opts.max_steps
                ):
                    val_loss_dict = self.validate_metric()
                    # if val_loss_dict and (self.best_val_loss is None or val_loss_dict['loss'] < self.best_val_loss):
                    # 	self.best_val_loss = val_loss_dict['loss']
                    # 	self.checkpoint_me(val_loss_dict, is_best=True)

                if (
                    self.global_step % self.opts.save_interval == 0
                    or self.global_step == self.opts.max_steps
                ):
                    if val_loss_dict is not None:
                        self.checkpoint_me(val_loss_dict, is_best=False)
                    else:
                        self.checkpoint_me(loss_dict, is_best=False)

                if self.global_step == self.opts.max_steps:
                    print('OMG, finished training!')
                    break

                self.global_step += 1

    def train_encoder_with_identity(self):
        self.net.train()
        alpha = 3.0
        beta = 1.0
        gamma = 1.0

        while self.global_step < self.opts.max_steps:
            # correct = 0
            # data_size = 0
            for batch_idx, batch in enumerate(self.train_loader):
                x, label = batch  # x:[4,1,3,256,256]; label:[4,1]
                x, label = x.to(self.device).float(), label.to(self.device)
                images = x
                bsz = label.shape[0] * label.shape[1]
                # data_size += bsz

                image_net = images.reshape(-1, *images.shape[2:])

                loss_dict = {}
                id_logs = None

                # training encoder
                self.optimizer_E.zero_grad()

                fake_imgs, result_latent, codes, ocodes, fake_imgs_o = (
                    self.net.forward(
                        image_net,
                        batch_size=bsz,
                        train_E=True,
                        return_latents=True,
                    )
                )

                # Step 1 e_rec_2 < 1e-5
                # psp code with zeit code
                e_loss_code = F.mse_loss(codes, ocodes)
                loss_dict["e_rec_2"] = e_loss_code.item()

                if self.global_step < 10000:
                    e_loss = e_loss_code

                # Step 2   e_rec_1 < 0.08，e_rec < 0.2
                # reconstruct X
                else:
                    e_loss_l2 = F.l1_loss(fake_imgs_o, fake_imgs)
                    loss_dict["e_rec_1"] = e_loss_l2.item()

                    # reconstruct loss
                    e_rec_loss = self.lpips_loss(fake_imgs_o, fake_imgs)
                    loss_dict["e_rec"] = e_rec_loss.item()

                    w1 = e_loss_code.detach() + 1e-6
                    w2 = e_loss_l2.detach() + 1e-6
                    w3 = e_rec_loss.detach() + 1e-6

                    e_loss = (
                        alpha * (e_loss_code / w1)
                        + beta * (e_loss_l2 / w2)
                        + gamma * (e_rec_loss / w3)
                    )

                delta_norm = (codes - ocodes).norm(p=2, dim=-1).mean()
                loss_dict["e_norm"] = e_loss.item()  # < 0.01
                loss_dict['delta_norm'] = delta_norm.item()
                torch.nn.utils.clip_grad_norm_(
                    self.net.mapping_net.parameters(), 1.0
                )

                e_loss.backward()
                # # gradient check
                # for name, param in self.net.mapping_net.named_parameters():
                # 	if param.grad is not None:
                # 		print(f"{self.global_step} {name} gradient mean: {param.grad.mean()}, max: {param.grad.max()}, \
                # 				weight mean:{param.mean().item():.8f}, weight std:{param.std().item():.8f}")

                # # weight check
                # print(f"PSP feature at {self.global_step}:min={ocodes[:,:6].min():.8f}, max={ocodes[:,:6].max():.8f}")
                # print(f"PSP feature at {self.global_step}:min={ocodes.min():.8f}, max={ocodes.max():.8f}")
                # print(f"linear feature at {self.global_step}:min={ocodes_p.min():.8f}, max={ocodes_p.max():.8f}")
                # print(f"output feature at {self.global_step}:min={codes.min():.8f}, max={codes.max():.8f}")

                self.optimizer_E.step()

                # Logging related
                if self.global_step % self.opts.image_interval == 0 or (
                    self.global_step < 1000 and self.global_step % 25 == 0
                ):
                    self.parse_and_log_images(
                        id_logs,
                        image_net,
                        image_net,
                        fake_imgs,
                        fake_imgs_o,
                        title='images/train/faces',
                    )
                if self.global_step % self.opts.board_interval == 0:
                    self.print_metrics(loss_dict, prefix='train')
                    self.log_metrics(loss_dict, prefix='train')

                # Log images of first batch to wandb
                if self.opts.use_wandb and batch_idx == 0:
                    self.wb_logger.log_images_to_wandb(
                        image_net,
                        image_net,
                        fake_imgs,
                        fake_imgs_o,
                        id_logs,
                        prefix="train",
                        step=self.global_step,
                        opts=self.opts,
                    )

                # Validation related
                val_loss_dict = None
                if (
                    self.global_step % self.opts.val_interval == 0
                    or self.global_step == self.opts.max_steps
                ):
                    val_loss_dict = self.validate_metric()

                if (
                    self.global_step % self.opts.save_interval == 0
                    or self.global_step == self.opts.max_steps
                ):
                    if val_loss_dict is not None:
                        self.checkpoint_me(val_loss_dict, is_best=False)
                    else:
                        self.checkpoint_me(loss_dict, is_best=False)

                if self.global_step == self.opts.max_steps:
                    print('OMG, finished training!')
                    break

                self.global_step += 1

    def validate_metric(self):
        self.net.eval()
        agg_loss_dict = []
        for batch_idx, batch in enumerate(self.test_loader):
            x, label = batch

            with torch.no_grad():
                x, label = x.to(self.device).float(), label.to(self.device)
                # images = torch.cat([x, z], dim=0)
                images = x
                bsz = label.shape[0] * label.shape[1]
                # data_size += bsz
                image_net = images.reshape(-1, *images.shape[2:])

                fake_pred, real_pred, fake_images, fake_images_o = (
                    self.net.forward(
                        image_net,
                        batch_size=bsz,
                        train_E=False,
                        return_latents=True,
                    )
                )

                d_loss, cur_loss_dict, id_logs = self.d_logistic_loss(
                    real_pred, fake_pred
                )

            agg_loss_dict.append(cur_loss_dict)

            # Logging related
            self.parse_and_log_images(
                id_logs,
                image_net,
                image_net,
                fake_images,
                fake_images_o,
                title='images/test/faces',
                subscript='{:04d}'.format(batch_idx),
            )

            # Log images of first batch to wandb
            if self.opts.use_wandb and batch_idx == 0:
                self.wb_logger.log_images_to_wandb(
                    image_net,
                    image_net,
                    fake_images,
                    fake_images_o,
                    id_logs,
                    prefix="test",
                    step=self.global_step,
                    opts=self.opts,
                )

            # For first step just do sanity test on small amount of data
            if self.global_step == 0 and batch_idx >= 4:
                self.net.train()
                return None  # Do not log, inaccurate in first batch

        loss_dict = train_utils.aggregate_loss_dict(agg_loss_dict)
        self.log_metrics(loss_dict, prefix='test')
        self.print_metrics(loss_dict, prefix='test')

        self.net.train()
        return loss_dict

    def invert_clip(self):
        # the function for Inversion
        assert os.path.exists(self.opts.image_list)
        # self.opts.job_inversion = 'Inversion'
        image_list_name = os.path.splitext(
            os.path.basename(self.opts.image_list)
        )[0]
        output_dir = (
            self.opts.save_dir
            or f"./work_dirs/{self.opts.job}/{image_list_name}"
            f"/{datetime.now().strftime('%Y%m%d_%H%M')}"
        )
        logger = setup_logger(output_dir, 'inversion.log', 'inversion_logger')

        self.net.eval()
        agg_loss_dict = []

        # Load image list.
        logger.info(f'Loading image list.')
        image_list = []
        label_list = []
        with open(self.opts.image_list, 'r') as f:
            for line in f:
                image_list.append(line.strip())
                label_list.append(image_list[-1].split('/')[-2])

        # the number of images per class to calculate FID
        if self.opts.data_name == '102flower':
            num = 10
        elif self.opts.data_name == 'animal':
            num = 10
        elif self.opts.data_name == 'vggface':
            num = 10

        class_to_paths = defaultdict(list)

        for path in image_list:
            class_name = os.path.basename(os.path.dirname(path))
            class_to_paths[class_name].append(path)

        gen_image_list = []
        gen_label_list = []
        fid_image_list = []
        fid_label_list = []
        for class_name, paths in class_to_paths.items():
            gen_image_list.extend(paths[:num])
            gen_label_list.extend([class_name] * num)
            fid_image_list.extend(paths[num:])
            fid_label_list.extend([class_name] * len(paths[num:]))

        # image dir
        img_dir = os.path.join(output_dir, 'images')
        if not os.path.exists(img_dir):
            os.makedirs(img_dir, exist_ok=True)
        real_dir = os.path.join(img_dir, 'for_fid')
        if not os.path.exists(real_dir):
            os.makedirs(real_dir, exist_ok=True)
        fake_dir = os.path.join(img_dir, 'test_for_fid')
        if not os.path.exists(fake_dir):
            os.makedirs(fake_dir, exist_ok=True)
        fake_dir_o = os.path.join(img_dir, 'test_for_fid_o')
        if not os.path.exists(fake_dir_o):
            os.makedirs(fake_dir_o, exist_ok=True)
        fake_dir_ = os.path.join(img_dir, 'test_for_fid_')
        if not os.path.exists(fake_dir_):
            os.makedirs(fake_dir_, exist_ok=True)
        # code dir
        code_dir = os.path.join(output_dir, "code")
        if not os.path.exists(code_dir):
            os.makedirs(code_dir, exist_ok=True)

        inverter = StyleGANInverter(
            self.opts,
            learning_rate=self.opts.p_learning_rate,
            iteration=self.opts.num_iterations,
            reconstruction_loss_weight=self.opts.loss_weight_pix,
            local_reconstruction_loss_weight=self.opts.loss_pix_local,
            hf_reconstruction_loss_weight=self.opts.loss_hf_weight,
            perceptual_loss_weight=self.opts.loss_weight_feat,
            regularization_loss_weight=self.opts.loss_weight_enc,
            logger=logger,
        )

        unique_labels_gen = np.unique(np.array(gen_label_list, dtype=int))
        unique_labels_fid = np.unique(np.array(fid_label_list, dtype=int))

        assert len(unique_labels_gen) == len(unique_labels_fid)

        # in case real images are less than 128
        if os.path.exists(real_dir):
            for cls in tqdm(
                range(len(unique_labels_fid)), desc='preparing real images'
            ):
                for i in range(128):
                    indices = [
                        idx
                        for idx, label in enumerate(fid_label_list)
                        if label == str(unique_labels_fid[cls])
                    ]
                    selected_index = np.random.choice(indices)
                    img_path = fid_image_list[selected_index]
                    real_img = load_image(img_path)
                    real_img = inverter.preprocess(real_img)
                    save_image(
                        f'{real_dir}/{str(cls)}_{str(i).zfill(3)}.png',
                        common.tensor2im(real_img),
                    )

        if os.path.exists(fake_dir):
            latent_codes = []
            latent_ocodes = []
            latent_labels = []
            for cls in tqdm(
                range(len(unique_labels_gen)), desc='generating fake images'
            ):
                for i in range(128):
                    indices = [
                        idx
                        for idx, label in enumerate(gen_label_list)
                        if label == str(unique_labels_gen[cls])
                    ]
                    selected_index = np.random.choice(indices)
                    img_path = gen_image_list[selected_index]
                    image = load_image(img_path)
                    image = inverter.preprocess(image)
                    if image.dim() == 3:  # (3,256,256)
                        x = image.unsqueeze(0)  # (1,3,256,256)
                    assert x.shape == (1, *image.shape)
                    with torch.no_grad():
                        x = x.to(self.device).float()
                        image_net = x

                        # fake_pred, real_pred, fake_images, fake_images_o \
                        # 	= self.net.forward(image_net, batch_size=image_net.shape[0],
                        # 					   train_E=False, return_latents=True)
                        fake_images, fcodes_r, ocodes_r, fake_images_o = (
                            self.net.forward_encoder(
                                image_net, batch_size=image_net.shape[0]
                            )
                        )
                        v_fcodes_r = _get_tensor_value(fcodes_r)
                        v_ocodes_r = _get_tensor_value(ocodes_r)

                        latent_codes.append(v_fcodes_r)
                        latent_ocodes.append(v_ocodes_r)
                        latent_labels.append(unique_labels_gen[cls])

                        save_image(
                            f'{fake_dir}/{str(cls)}_{str(i).zfill(3)}.png',
                            common.tensor2im(fake_images[0]),
                        )
                        save_image(
                            f'{fake_dir_}/{str(cls)}_{str(i).zfill(3)}.png',
                            common.tensor2im(image),
                        )
                        # images = self.code2image(v_fcodes_r)
                        images_o = self.code2image(v_ocodes_r)

                        save_image(
                            f'{fake_dir_o}/{str(cls)}_{str(i).zfill(3)}.png',
                            common.tensor2im(images_o[0]),
                        )
            try:
                np.save(
                    f'{code_dir}/inverted_codes.npy',  # (1312, 18, 512)
                    np.concatenate(latent_codes, axis=0),
                )
                np.save(
                    f'{code_dir}/inverted_ocodes.npy',  # (1312, 18, 512)
                    np.concatenate(latent_ocodes, axis=0),
                )
                np.save(
                    f'{code_dir}/code_labels.npy',
                    np.array(latent_labels, dtype=int),
                )
                print(f"File has saved successfully to: {code_dir}")
            except Exception as e:
                print(f"File saved filed: {e}")

        self.net.train()

    def invert_clip_one(self):
        # the function for Inversion to compare
        assert os.path.exists(self.opts.image_list)
        # self.opts.job_inversion = 'Inversion'
        image_list_name = os.path.splitext(
            os.path.basename(self.opts.image_list)
        )[0]
        output_dir = (
            self.opts.save_dir
            or f"./work_dirs/{self.opts.job}/{image_list_name}"
            f"/{datetime.now().strftime('%Y%m%d_%H%M')}"
        )
        logger = setup_logger(output_dir, 'inversion.log', 'inversion_logger')

        self.net.eval()
        agg_loss_dict = []

        # Load image list.
        logger.info(f'Loading image list.')
        image_list = []
        # label_list = []
        with open(self.opts.image_list, 'r') as f:
            for line in f:
                image_list.append(line.strip())
                # label_list.append(image_list[-1].split('/')[-2])

        # image dir
        img_dir = os.path.join(output_dir, 'images')
        if not os.path.exists(img_dir):
            os.makedirs(img_dir, exist_ok=True)
        real_dir = os.path.join(img_dir, 'for_fid')
        if not os.path.exists(real_dir):
            os.makedirs(real_dir, exist_ok=True)
        fake_dir = os.path.join(img_dir, 'test_for_fid')
        if not os.path.exists(fake_dir):
            os.makedirs(fake_dir, exist_ok=True)
        fake_dir_o = os.path.join(img_dir, 'test_for_fid_o')
        if not os.path.exists(fake_dir_o):
            os.makedirs(fake_dir_o, exist_ok=True)
        fake_dir_ = os.path.join(img_dir, 'test_for_fid_')
        if not os.path.exists(fake_dir_):
            os.makedirs(fake_dir_, exist_ok=True)
        # code dir
        code_dir = os.path.join(output_dir, "code")
        if not os.path.exists(code_dir):
            os.makedirs(code_dir, exist_ok=True)

        inverter = StyleGANInverter(
            self.opts,
            learning_rate=self.opts.p_learning_rate,
            iteration=self.opts.num_iterations,
            reconstruction_loss_weight=self.opts.loss_weight_pix,
            local_reconstruction_loss_weight=self.opts.loss_pix_local,
            hf_reconstruction_loss_weight=self.opts.loss_hf_weight,
            perceptual_loss_weight=self.opts.loss_weight_feat,
            regularization_loss_weight=self.opts.loss_weight_enc,
            logger=logger,
        )

        # in case real images
        if os.path.exists(real_dir):
            for cls in tqdm(
                range(len(image_list)), desc='preparing real images'
            ):
                img_path = image_list[cls]
                real_img = load_image(img_path)
                real_img = inverter.preprocess(real_img)
                save_image(
                    f'{real_dir}/{str(cls)}.png',
                    common.tensor2im(real_img),
                )

        if os.path.exists(fake_dir):
            latent_codes = []
            latent_ocodes = []
            latent_labels = []
            for cls in tqdm(
                range(len(image_list)), desc='generating fake images'
            ):
                img_path = image_list[cls]
                image = load_image(img_path)
                image = inverter.preprocess(image)
                if image.dim() == 3:  # (3,256,256)
                    x = image.unsqueeze(0)  # (1,3,256,256)
                assert x.shape == (1, *image.shape)
                with torch.no_grad():
                    x = x.to(self.device).float()
                    image_net = x

                    fake_images, fcodes_r, ocodes_r, fake_images_o = (
                        self.net.forward_encoder(
                            image_net, batch_size=image_net.shape[0]
                        )
                    )
                    v_fcodes_r = _get_tensor_value(fcodes_r)
                    v_ocodes_r = _get_tensor_value(ocodes_r)

                    latent_codes.append(v_fcodes_r)
                    latent_ocodes.append(v_ocodes_r)

                    save_image(
                        f'{fake_dir}/{str(cls)}.png',
                        common.tensor2im(fake_images[0]),
                    )
                    save_image(
                        f'{fake_dir_}/{str(cls)}.png',
                        common.tensor2im(image),
                    )
                    # images = self.code2image(v_fcodes_r)
                    images_o = self.code2image(v_ocodes_r)

                    save_image(
                        f'{fake_dir_o}/{str(cls)}.png',
                        common.tensor2im(images_o[0]),
                    )
            try:
                np.save(
                    f'{code_dir}/inverted_codes.npy',  # (1312, 18, 512)
                    np.concatenate(latent_codes, axis=0),
                )
                np.save(
                    f'{code_dir}/inverted_ocodes.npy',  # (1312, 18, 512)
                    np.concatenate(latent_ocodes, axis=0),
                )
                print(f"File has saved successfully to: {code_dir}")
            except Exception as e:
                print(f"File saved filed: {e}")

        self.net.train()

    def umap_visualization(self):
        # the function for Inversion
        assert os.path.exists(self.opts.image_list)
        # self.opts.job_inversion = 'Inversion'
        image_list_name = os.path.splitext(
            os.path.basename(self.opts.image_list)
        )[0]
        output_dir = (
            self.opts.save_dir
            or f"./work_dirs/{self.opts.job}/{image_list_name}"
            f"/{datetime.now().strftime('%Y%m%d_%H%M')}"
        )
        logger = setup_logger(output_dir, 'visualization.log', 'vis_logger')

        self.net.eval()
        agg_loss_dict = []

        # Load image list.
        logger.info(f'Loading image list.')
        image_list = []
        label_list = []
        with open(self.opts.image_list, 'r') as f:
            for line in f:
                image_list.append(line.strip())
                label_list.append(image_list[-1].split('/')[-2])

        # the number of images per class to visualization
        if self.opts.data_name == '102flower':
            num = 17
        elif self.opts.data_name == 'animal':
            num = 30
        elif self.opts.data_name == 'vggface':
            num = 500

        class_to_paths = defaultdict(list)

        for path in image_list:
            class_name = os.path.basename(os.path.dirname(path))
            class_to_paths[class_name].append(path)

        image_list = []
        label_list = []
        # fid_image_list = []
        # fid_label_list = []
        for class_name, paths in class_to_paths.items():
            image_list.extend(paths[:num])
            label_list.extend([class_name] * len(paths[:num]))
            # fid_image_list.extend(paths[num:])
            # fid_label_list.extend([class_name] * len(paths[num:]))

        # image dir
        img_dir = os.path.join(output_dir, 'images')
        if not os.path.exists(img_dir):
            os.makedirs(img_dir, exist_ok=True)
        real_dir = os.path.join(img_dir, 'for_fid')
        if not os.path.exists(real_dir):
            os.makedirs(real_dir, exist_ok=True)
        fake_dir = os.path.join(img_dir, 'test_for_fid')
        if not os.path.exists(fake_dir):
            os.makedirs(fake_dir, exist_ok=True)
        fake_dir_o = os.path.join(img_dir, 'test_for_fid_o')
        if not os.path.exists(fake_dir_o):
            os.makedirs(fake_dir_o, exist_ok=True)
        fake_dir_ = os.path.join(img_dir, 'test_for_fid_')
        if not os.path.exists(fake_dir_):
            os.makedirs(fake_dir_, exist_ok=True)
        # code dir
        code_dir = os.path.join(output_dir, "code")
        if not os.path.exists(code_dir):
            os.makedirs(code_dir, exist_ok=True)

        inverter = StyleGANInverter(
            self.opts,
            learning_rate=self.opts.p_learning_rate,
            iteration=self.opts.num_iterations,
            reconstruction_loss_weight=self.opts.loss_weight_pix,
            local_reconstruction_loss_weight=self.opts.loss_pix_local,
            hf_reconstruction_loss_weight=self.opts.loss_hf_weight,
            perceptual_loss_weight=self.opts.loss_weight_feat,
            regularization_loss_weight=self.opts.loss_weight_enc,
            logger=logger,
        )

        # # 102flower
        unique_labels = np.unique(np.array(label_list, dtype=int))
        # unique_labels_fid = np.unique(np.array(fid_label_list, dtype=int))
        # animal
        # unique_labels = list(dict.fromkeys(label_list))
        # unique_labels_fid = list(dict.fromkeys(fid_label_list))

        # assert len(unique_labels_gen) == len(unique_labels_fid)

        if os.path.exists(fake_dir):
            latent_codes = []
            latent_ocodes = []
            latent_labels = []
            img_path_vis = []
            for cls in tqdm(
                range(len(unique_labels)), desc='generating for visualization'
            ):
                for i in range(50):
                    indices = [
                        idx
                        for idx, label in enumerate(label_list)
                        if label == str(unique_labels[cls])
                    ]
                    selected_index = np.random.choice(indices)
                    img_path = image_list[selected_index]
                    image = load_image(img_path)
                    image = inverter.preprocess(image)
                    if image.dim() == 3:  # (3,256,256)
                        x = image.unsqueeze(0)  # (1,3,256,256)
                    assert x.shape == (1, *image.shape)
                    with torch.no_grad():
                        x = x.to(self.device).float()
                        image_net = x

                        # fake_pred, real_pred, fake_images, fake_images_o \
                        # 	= self.net.forward(image_net, batch_size=image_net.shape[0],
                        # 					   train_E=False, return_latents=True)
                        fake_images, fcodes_r, ocodes_r, fake_images_o = (
                            self.net.forward_encoder(
                                image_net, batch_size=image_net.shape[0]
                            )
                        )

                        v_fcodes_r = _get_tensor_value(fcodes_r)
                        v_ocodes_r = _get_tensor_value(ocodes_r)

                        latent_codes.append(v_fcodes_r)
                        latent_ocodes.append(v_ocodes_r)
                        latent_labels.append(unique_labels[cls])
                        # print(f"img_path={img_path}")
                        img_path_vis.append(img_path)

                        save_image(
                            f'{fake_dir}/{str(cls)}_{str(i).zfill(3)}.png',
                            common.tensor2im(fake_images[0]),
                        )
                        save_image(
                            f'{fake_dir_}/{str(cls)}_{str(i).zfill(3)}.png',
                            common.tensor2im(image),
                        )
                        # images = self.code2image(v_fcodes_r)
                        images_o = self.code2image(v_ocodes_r)

                        save_image(
                            f'{fake_dir_o}/{str(cls)}_{str(i).zfill(3)}.png',
                            common.tensor2im(images_o[0]),
                        )
            try:
                np.save(
                    f'{code_dir}/inverted_codes.npy',  # (1312, 18, 512)
                    np.concatenate(latent_codes, axis=0),
                )
                np.save(
                    f'{code_dir}/inverted_ocodes.npy',  # (1312, 18, 512)
                    np.concatenate(latent_ocodes, axis=0),
                )
                # # 102flower
                np.save(
                    f'{code_dir}/code_labels.npy',
                    np.array(latent_labels, dtype=int),
                )
                # animal
                # np.save(
                #     f'{code_dir}/code_labels.npy',
                #     np.array(latent_labels, dtype='U10'),
                # )
                np.save(
                    f'{code_dir}/image_path.npy',
                    np.array(img_path_vis),
                )
                print(f"File has saved successfully to: {code_dir}")
            except Exception as e:
                print(f"File saved filed: {e}")

        self.net.train()

    def code2image(
        self,
        fcodes_r,
        latent_mask=None,
        inject_latent=None,
        alpha=None,
        input_code=False,
        randomize_noise=True,
        return_latents=False,
        input_feature=False,
        resize=True,
        model_dtype=torch.float32,
    ):
        """
        the general latent code, support the input type of numpy and tensor.
        ocoders_r: the code of the image_net from pSp.
        fcoders_r: the code of the image_net from pSp+mappingNet.
        """
        # 输入格式统一为 torch.float32 tensor，支持 numpy 和 tensor
        if isinstance(fcodes_r, np.ndarray):
            fcodes_r = torch.from_numpy(fcodes_r.astype(np.float32)).to(
                self.opts.device
            )
        elif isinstance(fcodes_r, torch.Tensor):
            fcodes_r = fcodes_r.to(
                dtype=torch.float32, device=self.opts.device
            )
        else:
            raise ValueError(
                'Input latent code must be numpy array or torch tensor'
            )

        # (18, 512)->torch.Size([1, 18, 512])

        if len(fcodes_r.shape) == 2:
            fcodes_r = fcodes_r.unsqueeze(0)
        elif len(fcodes_r.shape) == 3:
            pass
        else:
            raise ValueError(
                'the code shape is not 2 or 3, please check again!'
            )
        # fcodes_r = fcodes_r.to(dtype=model_dtype)
        # code to image
        if not input_feature:
            if input_code:
                codes = fcodes_r
            else:
                codes = fcodes_r

                # normalize with respect to the center of an average face
                if self.opts.start_from_latent_avg:  # dtype=model_dtype,
                    latent_avg = self.net.latent_avg.to(
                        device=self.opts.device
                    )

                    if self.opts.learn_in_w:
                        codes = codes + latent_avg.repeat(codes.shape[0], 1)

                    else:
                        codes = codes + latent_avg.repeat(codes.shape[0], 1, 1)

        else:
            feature_dist = fcodes_r
            # codes = self.encoder(y)
            # normalize with respect to the center of an average face
            if self.opts.start_from_latent_avg:
                if self.opts.learn_in_w:
                    codes = codes + self.net.latent_avg.repeat(
                        codes.shape[0], 1
                    )

                else:
                    codes = codes + self.net.latent_avg.repeat(
                        codes.shape[0], 1, 1
                    )

        if latent_mask is not None:
            for i in latent_mask:
                if inject_latent is not None:
                    if alpha is not None:
                        codes[:, i] = (
                            alpha * inject_latent[:, i]
                            + (1 - alpha) * codes[:, i]
                        )

                    else:
                        codes[:, i] = inject_latent[:, i]

                else:
                    codes[:, i] = 0

        # image generation
        input_is_latent = not input_code
        images, result_latent = self.net.decoder(
            [codes],
            input_is_latent=input_is_latent,
            randomize_noise=randomize_noise,
            return_latents=return_latents,
        )

        if resize:
            # images: [B,C,256,256]
            images = self.net.face_pool(images)

        return images.to(dtype=model_dtype)

    def manipulate_clip(
        self, classes=flower_classes, prompt_pairs=semantic_directions_flowers
    ):
        """Manipulate function."""
        job_disc = ''
        job_disc += 'stylegan2'
        # self.opts.job_manipulate = 'Manipulate'
        save_dir = (
            self.opts.save_dir
            or f"./work_dirs/{self.opts.job}/{self.opts.data_name}"
            f"/{datetime.now().strftime('%Y%m%d_%H%M')}"
        )

        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        job_name = f'seed_{self.opts.seed}_num_{self.opts.nums}_{job_disc}'
        job_dir = os.path.join(save_dir, job_name)
        if not os.path.exists(job_dir):
            os.makedirs(job_dir, exist_ok=True)

        if self.opts.save_jpg:
            image_dir = os.path.join(save_dir, 'images')
            if not os.path.exists(image_dir):
                os.makedirs(image_dir, exist_ok=True)

        # load CLIP model
        clip_checkpoint = "/root/c_1206/CAE/ViT-B-32.pt"
        clip_model, preprocess = clip.load(clip_checkpoint, self.opts.device)

        # load latent .npy
        if os.path.exists(self.opts.latent_path):
            print(f'Load latent codes from {self.opts.latent_path}')
            latent_zs = np.load(self.opts.latent_path)  # (1312, 18, 512)
        else:
            raise ValueError('No latent_path file')

        # load latent label .npy
        if os.path.exists(self.opts.latent_label_path):
            print(f'Load latent codes from {self.opts.latent_label_path}')
            latent_labels = np.load(self.opts.latent_label_path)  # (1312,)
        else:
            raise ValueError('No latent_label_path file')

        unique_labels = np.unique(latent_labels)  # (17,)
        # choose the latent_zs depend on latent_labels == cls
        for cls in unique_labels:
            cls_latents = latent_zs[latent_labels == cls]
            class_name = classes[cls]

            if not os.path.exists(os.path.join(image_dir, class_name)):
                os.makedirs(os.path.join(image_dir, class_name), exist_ok=True)

            for k, (prompt_pos, prompt_neg) in prompt_pairs.items():
                prompt_pos_ = prompt_pos.replace("[CLASS]", class_name)
                prompt_neg_ = prompt_neg.replace("[CLASS]", class_name)

                pos_img = self.generate_with_optimized_direction(
                    cls_latents,
                    prompt_pos_,
                    self.opts,
                    clip_model,
                    preprocess,
                    save_dir,
                    cls_name=class_name,
                    semantic=k,
                    mark=True,
                )

                neg_img = self.generate_with_optimized_direction(
                    cls_latents,
                    prompt_neg_,
                    self.opts,
                    clip_model,
                    preprocess,
                    save_dir,
                    cls_name=class_name,
                    semantic=k,
                    mark=False,
                )

        np.save(f'{save_dir}/{job_name}/latent_codes.npy', latent_zs)

    def manipulate_clip_one(
        self, classes=flower_classes, prompt_pairs=semantic_directions_flowers
    ):
        """Manipulate function."""
        job_disc = ''
        job_disc += 'stylegan2'
        # self.opts.job_manipulate = 'Manipulate'
        save_dir = (
            self.opts.save_dir
            or f"./work_dirs/{self.opts.job}/{self.opts.data_name}"
            f"/{datetime.now().strftime('%Y%m%d_%H%M')}"
        )

        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        job_name = f'seed_{self.opts.seed}_num_{self.opts.nums}_{job_disc}'
        job_dir = os.path.join(save_dir, job_name)
        if not os.path.exists(job_dir):
            os.makedirs(job_dir, exist_ok=True)

        if self.opts.save_jpg:
            image_dir = os.path.join(save_dir, 'images')
            if not os.path.exists(image_dir):
                os.makedirs(image_dir, exist_ok=True)

        # load CLIP model
        clip_checkpoint = "/root/c_1206/CAE/ViT-B-32.pt"
        clip_model, preprocess = clip.load(clip_checkpoint, self.opts.device)

        # load latent .npy
        if os.path.exists(self.opts.latent_path):
            print(f'Load latent codes from {self.opts.latent_path}')
            latent_zs = np.load(self.opts.latent_path)  # (1312, 18, 512)
        else:
            raise ValueError('No latent_path file')

        # # load latent label .npy
        # if os.path.exists(self.opts.latent_label_path):
        #     print(f'Load latent codes from {self.opts.latent_label_path}')
        #     latent_labels = np.load(self.opts.latent_label_path)  # (1312,)
        # else:
        #     raise ValueError('No latent_label_path file')

        # unique_labels = np.unique(latent_labels)  # (17,)
        # choose the latent_zs depend on latent_labels == cls
        for img in tqdm(range(latent_zs.shape[0])):
            cls_latents = latent_zs[img]
            cls_latents = np.expand_dims(cls_latents, axis=0)
            class_name = str(img)

            # if not os.path.exists(os.path.join(image_dir, class_name)):
            # os.makedirs(os.path.join(image_dir, class_name), exist_ok=True)

            for k, (prompt_pos, prompt_neg) in prompt_pairs.items():
                prompt_pos_ = prompt_pos
                prompt_neg_ = prompt_neg

                pos_img = self.generate_with_optimized_direction(
                    cls_latents,
                    prompt_pos_,
                    self.opts,
                    clip_model,
                    preprocess,
                    save_dir,
                    cls_name=class_name,
                    semantic=k,
                    mark=True,
                )

                neg_img = self.generate_with_optimized_direction(
                    cls_latents,
                    prompt_neg_,
                    self.opts,
                    clip_model,
                    preprocess,
                    save_dir,
                    cls_name=class_name,
                    semantic=k,
                    mark=False,
                )

        np.save(f'{save_dir}/{job_name}/latent_codes.npy', latent_zs)

    def generate_with_optimized_direction(
        self,
        latent_zs,
        target_text,
        opts,
        clip_model,
        preprocess,
        save_dir,
        cls_name=None,
        semantic='',
        mark=True,
    ):
        # Step 2: 获取优化方向（StyleCLIP 思路）
        direction, layer_mask = self.discover_direction(
            latent_zs,
            target_text,
            opts,
            clip_model,
            save_dir,
            cls_name=cls_name,
            semantic=semantic,
            mark=mark,
        )
        image_idx = 0
        for latent_z in latent_zs:
            # Step 1: 归一化 latent_z（按 generator 的设定）
            img_init = self.code2image(latent_z)

            # Step 3: 应用方向生成图像（可调节 alpha 控制程度）
            # alpha = 5.0
            # latent_modified = latent_az + alpha * direction
            mani_codes = linear_interpolate_with_mask(
                latent_code=np.expand_dims(latent_z, axis=0),  # latent_z
                boundary=direction,
                layer_mask=layer_mask,
                start_distance=opts.start_distance,
                end_distance=opts.end_distance,
                steps=opts.step,
            )

            for idx in range(0, mani_codes.shape[0], opts.batch_size):
                codes = mani_codes[idx : idx + opts.batch_size]
                syn_img = self.code2image(codes)

                for i in range(syn_img.shape[0]):
                    img_np = common.tensor2im(syn_img[i])
                    if mark:
                        save_image(
                            f'{save_dir}/images/{cls_name}'
                            f'/{cls_name}_{semantic}_pos_img_'
                            f'{image_idx:03d}_{idx+i:06d}.png',
                            img_np,
                        )
                    else:
                        save_image(
                            f'{save_dir}/images/{cls_name}'
                            f'/{cls_name}_{semantic}_neg_img_'
                            f'{image_idx:03d}_{idx+i:06d}.png',
                            img_np,
                        )

            image_idx += 1

        return img_np

    def discover_direction(
        self,
        latent_zs,
        target_text,
        opts,
        clip_model,
        save_dir,
        num=1,  # 10
        cls_name=None,
        semantic='',
        mark=True,
    ):
        """
        num: The number of samples used to discover the direction
        """
        direction_list = []
        for count, latent_z in enumerate(latent_zs):
            # latent_z=(18, 512)-> img_init=torch.Size([1, 3, 256, 256])
            print(f"count={count}")
            if count >= num:
                print(f"if_count={count}")
                break

            img_init = self.code2image(latent_z)

            img_pil = common.tensor2im(img_init[0])
            image_rgb = np.array(img_pil)

            sam_checkpoint = "/root/c_1206/CAE/sam_vit_b.pth"  #

            region_mask_ = self.get_mask_with_auto_box(
                image_rgb,
                save_dir,
                opts,
                sam_checkpoint,
                cls_name=cls_name,
                order=count,
            )

            region_mask = torch.tensor(region_mask_, dtype=torch.float32)
            # Step 2: 获取优化方向
            print("🔍 Optimizing direction with CLIP...")
            direction, layer_mask = self.optimize_direction_with_clip_masked(
                latent_z,  #
                target_text,
                clip_model,
                opts,
                save_dir,
                region_mask,
                cls_name=cls_name,
                semantic=semantic,
                mark=mark,
                order=count,
            )

            direction_list.append(direction.detach().cpu().numpy())

        direction_avg = np.mean(np.stack(direction_list), axis=0)
        if not os.path.exists(os.path.join(save_dir, 'directions', cls_name)):
            os.makedirs(
                os.path.join(save_dir, 'directions', cls_name),
                exist_ok=True,
            )

        if mark:
            np.save(
                f'{save_dir}/directions/{cls_name}'
                f'/{cls_name}_{semantic}_pos_direction.npy',
                direction_avg,
            )
        else:
            np.save(
                f'{save_dir}/directions/{cls_name}'
                f'/{cls_name}_{semantic}_neg_direction.npy',
                direction_avg,
            )

        return direction_avg, np.array(layer_mask)

    def get_mask_with_auto_box(
        self,
        image_rgb,
        save_dir,
        opts,
        sam_checkpoint,
        cls_name='',
        order=0,
        model_type="vit_b",
    ):
        # 加载 SAM 模型
        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint).to(
            opts.device
        )
        predictor = SamPredictor(sam)

        # 设置图像
        predictor.set_image(image_rgb)

        # 利用 ResizeLongestSide 和分辨率限制做自动 box 提示（更准确地获取花）
        transform = ResizeLongestSide(predictor.model.image_encoder.img_size)
        image_tensor = torch.as_tensor(image_rgb.transpose(2, 0, 1)).to(
            opts.device
        )
        image_tensor = image_tensor.unsqueeze(0)  # [1, 3, H, W]
        image_tensor = image_tensor.float() / 255.0
        image_tensor = transform.apply_image_torch(image_tensor)

        # 使用自动 mask 生成器
        from segment_anything import SamAutomaticMaskGenerator

        mask_generator = SamAutomaticMaskGenerator(sam)
        masks = mask_generator.generate(image_rgb)

        if len(masks) == 0:
            print(
                f"[WARNING] No masks detected for class '{cls_name}',"
                f" image {order}. Using full image mask."
            )

            # 保存失败样本供调试
            fail_dir = os.path.join(save_dir, 'mask_failed', cls_name)
            os.makedirs(fail_dir, exist_ok=True)
            Image.fromarray(image_rgb).save(
                os.path.join(fail_dir, f'fail_{order}.png')
            )

            h, w = image_rgb.shape[:2]
            return np.ones((h, w), dtype=bool)

        # 按 mask 面积排序，取最大者（假设为整朵花）
        masks_sorted = sorted(masks, key=lambda x: x['area'], reverse=True)
        best_mask = masks_sorted[0]['segmentation']  # bool ndarray

        # 可视化保存
        mask_vis = best_mask.astype(np.uint8) * 255
        m_dir = os.path.join(save_dir, 'mask', cls_name)
        if not os.path.exists(m_dir):
            os.makedirs(m_dir, exist_ok=True)

        mask_path = os.path.join(m_dir, f'mask_{order}.png')
        plt.imsave(mask_path, mask_vis, cmap='gray')

        return best_mask

    def optimize_direction_with_clip_masked(
        self,
        latent_code,
        target_text,
        clip_model,
        opts,
        save_dir,
        region_mask,
        steps=300,
        lr=0.001,
        num=10,
        cls_name=None,
        semantic='',
        mark=True,
        order=0,
    ):
        """
        区域引导的CLIP方向优化函数, 仅优化mask区域的方向
        """
        assert latent_code.shape == (18, 512), "Expecting W+ latent code"

        model_dtype = next(clip_model.visual.conv1.parameters()).dtype
        # model_dtype = next(clip_model.visual.parameters()).dtype

        with torch.no_grad():
            img_init = self.code2image(latent_code)
            img_init = img_init.detach()

        latent_code_t = (
            torch.from_numpy(latent_code.astype(np.float32))
            .unsqueeze(0)
            .to(opts.device)
            # .to(opts.device, dtype=model_dtype)
        ).requires_grad_(False)

        direction = torch.randn_like(latent_code_t) * 0.05
        direction = direction.to(opts.device)
        direction.requires_grad_(True)
        latent_code = (
            torch.from_numpy(latent_code.astype(np.float32))
            .unsqueeze(0)
            .to(opts.device)
            .clone()
            .detach()
            .requires_grad_(True)
        )
        # print(
        #     torch.isnan(latent_code_t).sum(), torch.isinf(latent_code_t).sum()
        # )
        # print(torch.isnan(direction).sum(), torch.isinf(direction).sum())

        # 构造层级屏蔽：只允许后 10 层变化
        # layer_mask = torch.zeros_like(latent_code_t).to(opts.device)
        layer_mask = torch.zeros_like(latent_code).to(opts.device)

        # layer_mask[:, 8:, :] = 1.0
        layer_mask[:, 8:, :] = 1.0  # 允许中层(4-7) + 细层(8-17)

        assert torch.isnan(layer_mask).sum() == 0, "layer_mask contains NaN"
        assert layer_mask.sum() > 0, "layer_mask is all zeros"

        region_mask = (
            region_mask.to(opts.device).unsqueeze(0).unsqueeze(0)
        )  # [1, 1, H, W]

        # optimizer = torch.optim.Adam([direction], lr=lr)
        optimizer = torch.optim.Adam([latent_code], lr=lr)
        latent_code_init = latent_code

        text_tokens = clip.tokenize([target_text]).to(opts.device)
        text_features = clip_model.encode_text(text_tokens).detach()

        # 直接用 Tensor-based CLIP 输入预处理（减少 PIL）
        transform = T.Compose(
            [
                T.Resize(224),
                # T.CenterCrop(224),
                T.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )

        mask224 = F.interpolate(region_mask, size=(224, 224), mode='nearest')
        # 2. 生成 patch_mask 并膨胀
        opt_dir = os.path.join(
            save_dir,
            'images',
            cls_name,
            'optim_direction',
            semantic,
            'pos' if mark else 'neg',
        )
        os.makedirs(opt_dir, exist_ok=True)

        # result_direction_gpu = []
        for step in range(steps):
            # 只保留细节层方向
            # dir_filt = direction * layer_mask  # [1,18,512]

            if (
                torch.isnan(direction).sum() > 0
                or torch.isinf(direction).sum() > 0
            ):
                print(
                    f"[Step {step}] ❌ Direction contains NaN or Inf, terminating."
                )
                break

            # print(
            #     f"dir_filt norm: {dir_filt.norm()}, "
            #     f"contains NaN? {torch.isnan(dir_filt).any()}"
            # )

            # latent_modified = latent_code + direction
            # latent_modified = latent_code_t + dir_filt
            # print(
            #     f"[Debug] latent_modified NaN? {torch.isnan(latent_modified).any()}"
            # )
            # print(f"[Debug] dir_filt norm: {dir_filt.norm()}")
            # img_gen = self.code2image(_get_tensor_value(latent_modified[0]))
            latent_masked = (
                latent_code * layer_mask
                + latent_code_init.detach() * (1 - layer_mask)
            )

            img_gen = self.code2image(
                latent_masked,
                resize=True,
                model_dtype=model_dtype,
            )

            img_clip = transform(T.functional.resize(img_gen, [224, 224])).to(
                dtype=model_dtype
            )

            # loss = self.clip_region_loss_vit(
            #     clip_model, img_clip, mask224, text_features
            # )  # mask224->mask_patch
            image_feat = clip_model.encode_image(img_clip).float()
            image_feat = F.normalize(image_feat, dim=-1, eps=1e-6)

            text_feat = F.normalize(text_features, dim=-1, eps=1e-6)

            similarity = torch.cosine_similarity(image_feat, text_feat).mean()
            loss = -similarity

            # --- Perceptual Loss --- #
            # img_gen_clamped = img_gen.clamp(-1, 1)
            # img_gen_vgg = (img_gen_clamped + 1) / 2  # 归一化到 [0,1]
            # # img_init = ()
            # img_init_clamped = img_init.clamp(-1, 1)
            # img_init_vgg = (img_init_clamped + 1) / 2
            # # print(img_gen.min().item(), img_gen.max().item())
            # # print(img_init.min().item(), img_init.max().item())

            # loss_perc = 0.05 * self.vgg_model(img_gen_vgg, img_init_vgg)

            # loss += loss_perc

            if torch.isnan(loss):
                print(f"[Step {step}] ⚠️ Loss is NaN, terminating early.")
                break

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # # check
            # print(
            #     f"[Check] direction.grad at STEP:{step} NaN? {torch.isnan(direction.grad).any()}"
            # )
            # print(
            #     f"[Check] direction.grad at STEP:{step} Inf? {torch.isinf(direction.grad).any()}"
            # )

            if step % 10 == 0 or (step + 1) == steps:
                print(f"Step {step}/{steps}, Loss: {loss.item():.4f}")
                # print(
                #     f"Step {step}/{steps}, Loss_perc: {loss_perc.item():.4f}"
                # )

                # print(
                #     f"Direction norm at step {step}: {direction.norm().item()}"
                # )

                # result_direction_gpu.append(direction)
                save_image(
                    f'{opt_dir}/optim_direction_{order}_{step:06d}.jpg',
                    common.tensor2im(img_gen[0]),
                )

        # result_direction_cpu = torch.stack(result_direction_gpu).cpu().detach()
        direction_final = direction.detach().cpu().numpy()
        save_n = os.path.join(save_dir, 'directions', 'history', cls_name)

        os.makedirs(save_n, exist_ok=True)

        filename = (
            f"{cls_name}_{semantic}_{'pos' if mark else 'neg'}_direction.npy"
        )
        np.save(os.path.join(save_n, filename), direction_final)

        return direction.detach(), layer_mask.cpu().detach().numpy()

    def clip_region_loss(self, clip_model, image_clip, region_mask, text_feat):
        # cast 输入到模型相同 dtype
        model_dtype = next(clip_model.visual.conv1.parameters()).dtype
        if image_clip.dtype != model_dtype:
            image_clip = image_clip.to(dtype=model_dtype)

        # 1. 走 CLIP 可视化网络的前几步，拿到 patch tokens 特征
        #    （代码源自 CLIP official）
        x = clip_model.visual.conv1(image_clip)  # [1,768,56,56]  （768=width）
        x = x.reshape(1, x.shape[1], -1)  # [1,768,56*56]
        x = x.permute(0, 2, 1)  # [1,3136,768]
        # prepend class token
        cls = (
            clip_model.visual.class_embedding.to(x.dtype)
            .unsqueeze(0)
            .unsqueeze(0)
        )  # [1,1,768]
        x = torch.cat([cls.expand(1, -1, -1), x], dim=1)  # [1,1+3136,768]
        x = x + clip_model.visual.positional_embedding.to(
            x.dtype
        )  # 加位置嵌入
        x = clip_model.visual.ln_pre(x)  # LayerNorm
        x = x.permute(1, 0, 2)  # 转为序列(first dim=token)
        x = clip_model.visual.transformer(x)  # 经过 Transformer
        x = x.permute(1, 0, 2)  # [1,1+3136,768]
        # 投影到最终特征
        x = clip_model.visual.ln_post(x)  # LN
        image_feats = x @ clip_model.visual.proj  # [1,1+3136,512]

        # 2. 分离 patch tokens（去掉第0个 CLS token）
        patch_feats = image_feats[:, 1:, :]  # [1,3136,512]
        B, N, C = patch_feats.shape
        size = int(N**0.5)  # =56
        patch_feats = patch_feats.view(B, size, size, C)  # [1,56,56,512]

        # 3. 用 region_mask 对应 downsample (already 224→224)
        #    如果 region_mask 是[1,1,224,224]，可直接插值到[1,1,56,56]
        mask_patch = F.interpolate(
            region_mask,
            size=(size, size),
            mode='bilinear',
            align_corners=False,
        )  # [1,1,56,56]
        mask_patch = mask_patch.clamp(0, 1)

        # 4. 计算花瓣区域平均特征
        #    把 patch_feats 与 mask_patch 相乘，再求和 / mask_sum
        mask_sum = mask_patch.sum(dim=[2, 3], keepdim=True).clamp(
            min=1e-6
        )  # [1,1,1,1]
        region_feats = (patch_feats * mask_patch.unsqueeze(-1)).sum(
            dim=[1, 2]
        ) / mask_sum.view(
            B, 1
        )  # [1,512]

        # 5. 与 text_feat 做 cosine 相似度，取负为 loss
        loss = -F.cosine_similarity(region_feats, text_feat, dim=-1).mean()
        return loss

    def clip_region_loss_vit(
        self, clip_model, image_clip, region_mask, text_feat
    ):
        """
        ViT Patch版 区域引导 Loss
        """
        model_dtype = next(clip_model.visual.conv1.parameters()).dtype
        if image_clip.dtype != model_dtype:
            image_clip = image_clip.to(dtype=model_dtype)
        if region_mask.dtype != model_dtype:
            region_mask = region_mask.to(dtype=model_dtype)

        B = image_clip.shape[0]
        x = clip_model.visual.conv1(image_clip)  # [B, width, grid, grid]
        grid = x.shape[-1]

        x = x.reshape(B, x.shape[1], grid * grid).permute(
            0, 2, 1
        )  # [B, N, width]
        cls_token = (
            clip_model.visual.class_embedding.to(x.dtype)
            .unsqueeze(0)
            .expand(B, -1, -1)
        )
        x = torch.cat([cls_token, x], dim=1)  # [B, 1+N, width]

        x = x + clip_model.visual.positional_embedding.to(x.dtype)
        x = clip_model.visual.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = clip_model.visual.transformer(x)
        x = x.permute(1, 0, 2)
        x = (
            clip_model.visual.ln_post(x) @ clip_model.visual.proj
        )  # [B, 1+N, 512]

        patch_feats = x[:, 1:, :].view(
            B, grid, grid, -1
        )  # [B, grid, grid, 512]

        mask_patch = F.interpolate(
            region_mask,
            size=(grid, grid),
            mode='bilinear',
            align_corners=False,
        ).clamp(0, 1)
        mask_sum = mask_patch.sum(dim=[2, 3], keepdim=True).clamp(min=1e-4)
        region_feats = (patch_feats * mask_patch.permute(0, 2, 3, 1)).sum(
            dim=[1, 2]
        ) / mask_sum.view(B, 1)

        region_feats = F.normalize(region_feats, dim=-1, eps=1e-6)
        text_feat = F.normalize(text_feat, dim=-1, eps=1e-6)

        loss = -F.cosine_similarity(region_feats, text_feat, dim=-1).mean()
        return loss

    def checkpoint_me(self, loss_dict, is_best):
        save_name = (
            'best_model.pt' if is_best else f'iteration_{self.global_step}.pt'
        )
        save_dict = self.__get_save_dict()
        checkpoint_path = os.path.join(self.checkpoint_dir, save_name)
        torch.save(save_dict, checkpoint_path)
        with open(
            os.path.join(self.checkpoint_dir, 'timestamp.txt'), 'a'
        ) as f:
            if is_best:
                f.write(
                    f'**Best**: Step - {self.global_step}, Loss - {self.best_val_loss} \n{loss_dict}\n'
                )
                if self.opts.use_wandb:
                    self.wb_logger.log_best_model()
            else:
                f.write(f'Step - {self.global_step}, \n{loss_dict}\n')

    def configure_optimizers(self, train_E=True):
        if train_E:
            # params = list(self.net.encoder.parameters())
            params = list(self.net.mapping_net.parameters())
            # params += list(self.net.mlp_decoder.parameters())
            # params += list(self.net.hyperbolic_linear.parameters())
            # params += list(self.net.mlr.parameters())
            if self.opts.optim_name == 'adam':
                optimizer = torch.optim.Adam(
                    params, lr=self.opts.learning_rate
                )
            else:
                optimizer = Ranger(params, lr=self.opts.learning_rate)
            return optimizer
        else:
            params = list(self.net.discriminator.parameters())

            if self.opts.optim_name == 'adam':
                optimizer = torch.optim.Adam(
                    params, lr=self.opts.learning_rate_d
                )
            else:
                optimizer = Ranger(params, lr=self.opts.learning_rate_d)
            return optimizer

    def configure_datasets_4metric(self):
        if self.opts.dataset_type not in data_configs.DATASETS.keys():
            Exception(f'{self.opts.dataset_type} is not a valid dataset_type')
        print(f'Loading dataset for {self.opts.dataset_type}')
        dataset_args = data_configs.DATASETS[self.opts.dataset_type]
        train_file = dataset_args['train_source_root']
        test_file = dataset_args['test_source_root']
        return train_file, test_file

    def l_metric_loss(
        self, feat_real, feat_fake, loss_type='cosine', normalize=True
    ):
        """
        Args:
                feat_real: Tensor of shape [B, D]
                feat_recon: Tensor of shape [B, D]
        Returns:
                scalar loss
        """
        assert loss_type in ['cosine', 'mse'], "Unsupported loss type"

        if normalize:
            feat_real = F.normalize(feat_real, dim=-1)
            feat_fake = F.normalize(feat_fake, dim=-1)

        if loss_type == 'cosine':
            # Cosine similarity loss (1 - cosine)
            loss = 1 - F.cosine_similarity(feat_real, feat_fake, dim=-1).mean()
        elif loss_type == 'mse':
            # Mean squared error
            loss = F.mse_loss(feat_fake, feat_real)

        return loss

    def d_logistic_loss(self, real_pred, fake_pred):
        loss_dict = {}
        id_logs = None
        real_loss = F.softplus(-real_pred)
        fake_loss = F.softplus(fake_pred)

        loss_dict["real_score"] = real_pred.mean()
        loss_dict["fake_score"] = fake_pred.mean()

        return real_loss.mean() + fake_loss.mean(), loss_dict, id_logs

    def d_r1_loss(self, real_pred, real_img):
        with conv2d_gradfix.no_weight_gradients():
            (grad_real,) = autograd.grad(
                outputs=real_pred.sum(), inputs=real_img, create_graph=True
            )
        grad_penalty = (
            grad_real.pow(2).reshape(grad_real.shape[0], -1).sum(1).mean()
        )

        return grad_penalty

    def g_nonsaturating_loss(self, fake_pred):
        loss = F.softplus(-fake_pred).mean()

        return loss

    def log_metrics(self, metrics_dict, prefix):
        for key, value in metrics_dict.items():
            self.logger.add_scalar(f'{prefix}/{key}', value, self.global_step)
        if self.opts.use_wandb:
            self.wb_logger.log(prefix, metrics_dict, self.global_step)

    def print_metrics(self, metrics_dict, prefix):
        print(f'Metrics for {prefix}, step {self.global_step}')
        for key, value in metrics_dict.items():
            print(f'\t{key} = ', value)

    # def parse_and_log_images(self, id_logs, x, y_hat, title, subscript=None, display_count=2):
    def parse_and_log_images(
        self,
        id_logs,
        x,
        y,
        y_hat,
        y_hat_o,
        title,
        subscript=None,
        display_count=2,
    ):
        im_data = []
        for i in range(display_count):
            cur_im_data = {
                'input_face': common.log_input_image(x[i], self.opts),
                'target_face': common.tensor2im(y[i]),
                'output_face_r': common.tensor2im(y_hat_o[i]),
                'output_face': common.tensor2im(y_hat[i]),
            }
            if id_logs is not None:
                for key in id_logs[i]:
                    cur_im_data[key] = id_logs[i][key]
            im_data.append(cur_im_data)

        self.log_images(title, im_data=im_data, subscript=subscript)

    def log_images(self, name, im_data, subscript=None, log_latest=False):
        fig = common.vis_faces(im_data)
        step = self.global_step
        if log_latest:
            step = 0
        if subscript:
            path = os.path.join(
                self.logger.log_dir, name, f'{subscript}_{step:04d}.jpg'
            )
        else:
            path = os.path.join(self.logger.log_dir, name, f'{step:04d}.jpg')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path)
        plt.close(fig)

    def __get_save_dict(self):
        save_dict = {
            'state_dict': self.net.state_dict(),
            'opts': vars(self.opts),
            'step': self.global_step,
        }
        # save the latent avg in state_dict for inference if truncation of w was used during training
        if self.opts.start_from_latent_avg:
            save_dict['latent_avg'] = self.net.latent_avg
        return save_dict


def _get_tensor_value(tensor):
    """Gets the value of a torch Tensor."""
    return tensor.cpu().detach().numpy()
