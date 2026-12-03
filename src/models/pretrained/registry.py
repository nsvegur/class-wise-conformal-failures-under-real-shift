


# Hugging Face models are pinned to the commit used for the paper (revision).
# name -> (family, builder kwargs, published Cityscapes val mIoU (single scale), source)
PRETRAINED = {
    "deeplabv3plus_r101": ("cnn", {}, 80.97, "mmsegmentation deeplabv3plus_r101-d8_512x1024_80k_cityscapes"),
    "ocrnet_hr48": ("cnn", {}, 81.35, "mmsegmentation ocrnet_hr48_512x1024_160k_cityscapes"),
    "setr_pup_vit_l": ("transformer", {}, 79.21, "mmsegmentation setr_pup_vit-large_8x1_768x768_80k_cityscapes"),
    "segformer_b2": ("transformer", {"repo": "nvidia/segformer-b2-finetuned-cityscapes-1024-1024", "revision": "d633b2072669ca68d8f8e309de9b52bfdbf6bf72"}, 81.0, "Xie et al. 2021, HF nvidia"),
    "segformer_b5": ("transformer", {"repo": "nvidia/segformer-b5-finetuned-cityscapes-1024-1024", "revision": "2c6f153e4c23c229e2fa2b188eb250607e030cd8"}, 82.4, "Xie et al. 2021, HF nvidia"),
    "mask2former_swin_t": ("mask", {"repo": "facebook/mask2former-swin-tiny-cityscapes-semantic", "revision": "01a04783d1e2981b13cf5aace8cd87774012de27"}, 82.1, "Cheng et al. 2022, HF facebook"),
    "mask2former_swin_l": ("mask", {"repo": "facebook/mask2former-swin-large-cityscapes-semantic", "revision": "062c2c0cf95dd6080a50b56ffc1fe2ad2d63513e"}, 83.3, "Cheng et al. 2022, HF facebook"),
    "oneformer_swin_l": ("mask", {"repo": "shi-labs/oneformer_cityscapes_swin_large", "revision": "8ed649db2cc1756b8bc36f0cad00b0812e333027"}, 83.0, "Jain et al. 2023, HF shi-labs"),
    "mask2former_r50": ("mask", {}, 80.44, "mmsegmentation mask2former_r50_8xb2-90k_cityscapes-512x1024"),
    "rein_dinov2_l": ("foundation", {}, 84.07, "Wei et al. 2024, official Cityscapes checkpoint (citys2acdc_40k); mIoU from its training log"),
    "eomt_l": ("foundation", {"repo": "tue-mps/cityscapes_semantic_eomt_large_1024", "revision": "8d6b6d1a3f7b50d441afd7d247c2ed10db186e8f"}, 84.2, "Kerssies et al. 2025, HF tue-mps"),
}
PRETRAINED_PREFIX = "pretrained:"


def build_pretrained(name):
    if name not in PRETRAINED:
        raise ValueError(f"unknown pretrained model {name!r} -- expected one of {list(PRETRAINED)}")
    family, kw, _, _ = PRETRAINED[name]
    if name.startswith("deeplabv3plus"):
        from src.models.pretrained.deeplabv3plus import DeepLabV3Plus
        return DeepLabV3Plus(**kw)
    if name.startswith("ocrnet"):
        from src.models.pretrained.ocrnet_hrnet import OCRNetHRNet
        return OCRNetHRNet(**kw)
    if name == "mask2former_r50":
        from src.models.pretrained.mask2former_mm import Mask2FormerR50
        return Mask2FormerR50(**kw)
    if name.startswith("rein"):
        from src.models.pretrained.mask2former_mm import Rein
        return Rein(**kw)
    if name.startswith("setr"):
        from src.models.pretrained.setr import SETRPUP
        return SETRPUP(**kw)
    from src.models.pretrained import hf_models
    cls = {"segformer": hf_models.HFSegFormer, "mask2former": hf_models.HFMask2Former, "eomt": hf_models.HFEoMT,
           "oneformer": hf_models.HFOneFormer}[name.split("_")[0]]
    return cls(**kw)
