from typing import *

import click
import torch


class MGEBaselineInterface:
    """
    Abstract class for model wrapper to uniformize the interface of loading and inference across different models.
    """
    device: torch.device

    @click.command()
    @staticmethod
    def load(*args, **kwargs) -> "MGEBaselineInterface":
        """
        Customized static method to create an instance of the model wrapper from command line arguments. Decorated by `click.command()`
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented the load method.")       

    def infer(self, image: torch.FloatTensor, intrinsics: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        ### Parameters
            `image`: [B, 3, H, W] or [3, H, W],  RGB values in range [0, 1]
            `intrinsics`: [B, 3, 3] or [3, 3], camera intrinsics. Optional.
        
        ### Returns
            A dictionary containing:
            - `points_*`. point map output in OpenCV identity camera space.
                Supported suffixes: `metric`, `scale_invariant`, `affine_invariant`.
            - `depth_*`. depth map output
                Supported suffixes: `metric` (in meters), `scale_invariant`, `affine_invariant`.
            - `disparity_affine_invariant`. affine disparity map output
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented the infer method.")
    
    def infer_for_evaluation(self, image: torch.FloatTensor, intrinsics: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        If the model has a special evaluation mode, override this method to provide the evaluation mode inference.

        By default, this method simply calls `infer()`.
        """
        return self.infer(image, intrinsics)

    def infer_fov_tta_video(
        self,
        images: torch.FloatTensor,
        intrinsics: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Video-level FoV TTA inference.

        ### Parameters
            `images`:     (N, 3, H, W) – all frames from a single video clip.
            `intrinsics`: (3, 3)       – shared camera intrinsics for the clip.

        ### Returns
            A list of N result dicts (same format as infer_for_evaluation).
        """
        raise NotImplementedError(
            f"{type(self).__name__} has not implemented infer_fov_tta_video."
        )

    def save_lora(self, path: str) -> None:
        """
        Save LoRA delta weights to `path` (a .pt file).

        Should be called after a TTA adaptation phase while LoRA layers are
        still injected into the model.  Only the `lora_` parameters are saved
        (no base-model weights), so the file is small.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has not implemented save_lora."
        )

    def load_lora(
        self,
        path: str,
        rank: int = 16,
        alpha: int = 32,
        target_modules: Optional[List[str]] = None,
    ) -> None:
        """
        Inject LoRA into the current (reset) model and load saved delta weights.

        The caller must have called `reset()` first to obtain a clean base model.
        After this method returns the model is ready for inference with the
        adapted LoRA weights applied.

        ### Parameters
            `path`:            Path to a .pt file previously written by save_lora().
            `rank`:            LoRA rank (must match the saved checkpoint).
            `alpha`:           LoRA alpha (must match the saved checkpoint).
            `target_modules`:  Which submodule names received LoRA (default: ["qkv"]).
        """
        raise NotImplementedError(
            f"{type(self).__name__} has not implemented load_lora."
        )