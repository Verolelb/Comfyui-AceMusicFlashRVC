"""Comfyui-AceMusicFlashRVC.

Voice post-production and RVC conversion nodes for ACE Music Flash / YuE2 songs:
- Separate Voice and Instrumental (BS-Roformer HyperACE v2)
- Remix Voice + Instrumental (HyperACE v2 separation + remix)
- Vocal Polish (light EQ, de-esser, compressor, reverb for a converted voice)
- RVC nodes: Load RVC Hubert, Load RVC Pitch (RMVPE/FCPE), Load RVC Voice,
  Load RVC Index, RVC Convert (from Aero-Ex/ComfyUI-RVC, MIT license)
- RVC Train (local): trains an RVC model from a dataset folder inside the pack;
  the RVC Training panel (web/rvc_train_panel.js) shows the live log and Stop/Resume/New buttons
"""

import os

import folder_paths

folder_paths.add_model_folder_path("rvc", os.path.join(folder_paths.models_dir, "rvc"))

from . import nodes as remix_nodes
from . import rvc_nodes
from . import rvc_train_nodes
from . import rvc_train_service
from . import vocal_polish_nodes

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _module in (remix_nodes, rvc_nodes, rvc_train_nodes, vocal_polish_nodes):
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
