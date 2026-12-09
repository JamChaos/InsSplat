import torch
from torch import nn, Tensor
from torch.nn import functional as F
from typing import List, Optional, Tuple
from .utils import create_uv_grid, position_grid_to_embed
from detectron2.layers import ShapeSpec
import math
# from src.model.encoder.sam2.modeling.position_encoding import PositionEmbeddingSine

class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention Is All You Need paper, generalized to work on images.
    """

    def __init__(
        self,
        num_pos_feats,
        temperature: int = 10000,
        normalize: bool = True,
        scale: Optional[float] = None,
        # Following settings only relevant
        # for warmping up cache for compilation
        warmup_cache: bool = True,
        image_size: int = 1024,
        strides: Tuple[int] = (4, 8, 16, 32),
    ):
        super().__init__()
        assert num_pos_feats % 2 == 0, "Expecting even model width"
        self.num_pos_feats = num_pos_feats // 2
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

        self.cache = {}
        if warmup_cache and torch.cuda.is_available():
            # Warmup cache for cuda, to help with compilation
            device = torch.device("cuda")
            for stride in strides:
                cache_key = (image_size // stride, image_size // stride)
                self._pe(1, device, *cache_key)

    def _encode_xy(self, x, y):
        # The positions are expected to be normalized
        assert len(x) == len(y) and x.ndim == y.ndim == 1
        x_embed = x * self.scale
        y_embed = y * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, None] / dim_t
        pos_y = y_embed[:, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2
        ).flatten(1)
        pos_y = torch.stack(
            (pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2
        ).flatten(1)
        return pos_x, pos_y

    @torch.no_grad()
    def encode_boxes(self, x, y, w, h):
        pos_x, pos_y = self._encode_xy(x, y)
        pos = torch.cat((pos_y, pos_x, h[:, None], w[:, None]), dim=1)
        return pos

    encode = encode_boxes  # Backwards compatibility

    @torch.no_grad()
    def encode_points(self, x, y, labels):
        (bx, nx), (by, ny), (bl, nl) = x.shape, y.shape, labels.shape
        assert bx == by and nx == ny and bx == bl and nx == nl
        pos_x, pos_y = self._encode_xy(x.flatten(), y.flatten())
        pos_x, pos_y = pos_x.reshape(bx, nx, -1), pos_y.reshape(by, ny, -1)
        pos = torch.cat((pos_y, pos_x, labels[:, :, None]), dim=2)
        return pos

    @torch.no_grad()
    def _pe(self, B, device, *cache_key):
        H, W = cache_key
        if cache_key in self.cache:
            return self.cache[cache_key].to(device)[None].repeat(B, 1, 1, 1)

        y_embed = (
            torch.arange(1, H + 1, dtype=torch.float32, device=device)
            .view(1, -1, 1)
            .repeat(B, 1, W)
        )
        x_embed = (
            torch.arange(1, W + 1, dtype=torch.float32, device=device)
            .view(1, 1, -1)
            .repeat(B, H, 1)
        )

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        self.cache[cache_key] = pos[0]
        return pos

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        cache_key = (x.shape[-2], x.shape[-1])
        return self._pe(B, x.device, *cache_key)

class Projects(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True)
        )

        self.residual_conv = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dim_out)
        )

        self.output_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1)

    def forward(self, x):
        # x: [B, C, H, W]
        x = self.input_proj(x)  # -> [B, dim_out, H, W]
        residual = x
        x = self.residual_conv(x)  # -> [B, dim_out, H, W]
        x += residual  # Add residual connection
        x = self.output_proj(x)  # Final projection
        return x


class GeoProjector(nn.Module):

    def __init__(self, 
        dim_in: int,
        patch_size: int = 14,
        pos_embed: bool = False,
        intermediate_layer_idx: List[int] = [4, 11, 17, 23],
        out_channels: List[int] = [256, 256, 256, 256],
    ):
        super().__init__()

        self.out_channels = out_channels
        self.intermediate_layer_idx = intermediate_layer_idx
        self.patch_size = patch_size
        self.pos_embed = pos_embed

        self.norm = nn.LayerNorm(dim_in)

        # Projection layers for each output channel from tokens.
        self.projects = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=dim_in,
                    out_channels=oc,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
                for oc in out_channels
            ]
        )        

        # Resize layers for upsampling feature maps.
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                nn.ConvTranspose2d(
                    in_channels=out_channels[1], out_channels=out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                nn.Identity(),
                nn.Conv2d(
                    in_channels=out_channels[3], out_channels=out_channels[3], kernel_size=3, stride=2, padding=1
                ),
            ]
        )

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """
        Apply positional embedding to tensor x.
        """
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed
    
    def forward(
            self,
            aggregated_tokens_list: List[torch.Tensor],
            images: torch.Tensor,
            patch_start_idx: int,
            frames_start_idx: int = None,
            frames_end_idx: int = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape

        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = {}
        dpt_idx = 0
        keys = ["res2", "res3", "res4", "res5"]

        for layer_idx, key in zip(self.intermediate_layer_idx, keys):
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            # Select frames if processing a chunk
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]

            x = x.view(B * S, -1, x.shape[-1])

            x = self.norm(x)

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))

            x = self.projects[dpt_idx](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)

            out[key] = x
            dpt_idx += 1

        return out

class SamProjector(GeoProjector):

    def __init__(self, 
        dim_in: int,
        patch_size: int = 14,
        pos_embed: bool = False,
        intermediate_layer_idx: List[int] = [4, 11, 17, 23],
        out_channels: List[int] = [256, 256, 256, 256],
    ):
        super().__init__(dim_in, patch_size, pos_embed, intermediate_layer_idx, out_channels)

        # Resize layers for upsampling feature maps.
        self.resize_layers = nn.ModuleList(
            [
            nn.Sequential(
                nn.ConvTranspose2d(in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=2, padding=1),
                Projects(dim_in=out_channels[0], dim_out=out_channels[0]),
                nn.ConvTranspose2d(in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=2, padding=1),
                Projects(dim_in=out_channels[0], dim_out=out_channels[0]),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(in_channels=out_channels[1], out_channels=out_channels[1], kernel_size=2, stride=2, padding=0),
                Projects(dim_in=out_channels[1], dim_out=out_channels[1])
            ),
            nn.Sequential(
                nn.Identity(),
                Projects(dim_in=out_channels[2], dim_out=out_channels[2])
            ),
            nn.Sequential(
                nn.Conv2d(
                    in_channels=out_channels[3], out_channels=out_channels[3], kernel_size=3, stride=2, padding=1
                ),
                Projects(dim_in=out_channels[3], dim_out=out_channels[3])
            )
            ]
        )
        self.pes = PositionEmbeddingSine(num_pos_feats=256)


    def output_shape(self):
        return {
            "res1": ShapeSpec(channels=self.out_channels[0], stride=2),
            "res2": ShapeSpec(channels=self.out_channels[1], stride=4),
            "res3": ShapeSpec(channels=self.out_channels[2], stride=8),
            "res4": ShapeSpec(channels=self.out_channels[3], stride=16),
        }

    def forward(
            self,
            aggregated_tokens_list: List[torch.Tensor],
            images: torch.Tensor,
            patch_start_idx: int,
            frames_start_idx: int = None,
            frames_end_idx: int = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape

        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out, pos = {}, {}
        dpt_idx = 0
        keys = ["res1", "res2", "res3", "res4"]

        for layer_idx, key in zip(self.intermediate_layer_idx, keys):
            # x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
            if len(aggregated_tokens_list) > 10:
                x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
            else:
                list_idx = self.intermediate_layer_idx.index(layer_idx)
                x = aggregated_tokens_list[list_idx][:, :, patch_start_idx:]

            # Select frames if processing a chunk
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]

            x = x.view(B * S, -1, x.shape[-1])

            x = self.norm(x)

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))

            x = self.projects[dpt_idx](x)
            x = self.resize_layers[dpt_idx](x)
            x = x.view(B,S,*x.shape[1:])
            out[key] = x
            pos[key] = self.pes(x) # no need should be OK 
            dpt_idx += 1

        return out, pos

# 2 256 116 128. *4
# 2 256 58 64. *2
# 2 256 29 32. *1
# 2 256 15 16. /2