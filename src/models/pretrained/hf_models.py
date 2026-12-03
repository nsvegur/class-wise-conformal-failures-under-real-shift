

from src.models.pretrained.base import PretrainedSegmenter, mask_semantic_scores


class HFSegFormer(PretrainedSegmenter):

    def __init__(self, repo, revision=None):
        super().__init__(infer_size=(1024, 2048), window=(1024, 1024), stride=768)
        from transformers import SegformerForSemanticSegmentation
        self.net = SegformerForSemanticSegmentation.from_pretrained(repo, revision=revision)
        self._pen = None
        self.net.decode_head.classifier.register_forward_pre_hook(lambda m, inp: setattr(self, "_pen", inp[0]))

    def forward_native(self, x):
        out = self.net(pixel_values=x, output_hidden_states=True)
        # hidden_states: the 4 encoder stages (strides 4, 8, 16, 32); "mid" = stage 3
        feats = {"pen": self._pen, "mid": out.hidden_states[2]}
        if self.lae:
            feats.update(d1=out.hidden_states[0], d2=out.hidden_states[1], d3=out.hidden_states[3])
        return out.logits, feats


class HFMask2Former(PretrainedSegmenter):
    output_kind = "mask_scores"

    def __init__(self, repo, revision=None):
        super().__init__(infer_size=(1024, 2048))
        from transformers import Mask2FormerForUniversalSegmentation
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(repo, revision=revision)

    def forward_native(self, x):
        out = self.net(pixel_values=x, output_hidden_states=True)
        scores = mask_semantic_scores(out.class_queries_logits, out.masks_queries_logits)
        # pen = per-pixel mask embedding the queries are dotted with; mid = backbone stage 3 (stride 16)
        feats = {"pen": out.pixel_decoder_last_hidden_state, "mid": out.encoder_hidden_states[2]}
        if self.lae:  # Swin stages 1, 2, 4 (strides 4, 8, 32)
            feats.update(d1=out.encoder_hidden_states[0], d2=out.encoder_hidden_states[1], d3=out.encoder_hidden_states[3])
        return scores, feats


class HFEoMT(PretrainedSegmenter):
    output_kind = "mask_scores"

    def __init__(self, repo, revision=None):
        super().__init__(infer_size=(1024, 2048), window=(1024, 1024), stride=1024)
        from transformers import EomtForUniversalSegmentation #type: ignore
        self.net = EomtForUniversalSegmentation.from_pretrained(repo, revision=revision)
        self._pen, self._mid = None, None
        # pen = upscaled patch tokens the mask head is dotted with (last call = final prediction)
        self.net.upscale_block.register_forward_hook(lambda m, inp, out: setattr(self, "_pen", out))
        mid_layer = self.net.layers[len(self.net.layers) // 2]
        mid_layer.register_forward_hook(lambda m, inp, out: setattr(self, "_mid", out[0] if isinstance(out, tuple) else out))
        # feature depths: block L/4, L/2 (= mid) and the last block before the queries join (L - num_blocks - 1)
        L, nb = len(self.net.layers), self.net.config.num_blocks
        self._depth_idx = {"d1": L // 4, "d2": L // 2, "d3": L - nb - 1}
        self._depth = {}
        for k, i in self._depth_idx.items():
            self.net.layers[i].register_forward_hook(
                lambda m, inp, out, k=k: self._depth.__setitem__(k, out[0] if isinstance(out, tuple) else out) if self.lae else None)

    def forward_native(self, x):
        out = self.net(pixel_values=x)
        scores = mask_semantic_scores(out.class_queries_logits, out.masks_queries_logits)
        # mid = patch tokens after the middle ViT block (queries are only added in the last blocks), as a grid
        g = self.net.config.image_size // self.net.config.patch_size
        p = self.net.config.patch_size
        grid = lambda t: t[:, self.net.embeddings.num_prefix_tokens:, :].transpose(1, 2).reshape(x.shape[0], -1, x.shape[2] // p, x.shape[3] // p)
        mid = grid(self._mid)
        assert mid.shape[2] == g, "EoMT mid features: unexpected token grid"
        feats = {"pen": self._pen, "mid": mid}
        if self.lae:
            feats.update({k: grid(self._depth[k]) for k in ("d1", "d2", "d3")})
        return scores, feats


class HFOneFormer(PretrainedSegmenter):
    """OneFormer: one model for all three tasks, conditioned on a task token; we always ask for 'semantic'.
    Semantic inference is the same mask-classification product as Mask2Former."""
    output_kind = "mask_scores"

    def __init__(self, repo, revision=None):
        super().__init__(infer_size=(1024, 2048))
        import torch
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
        self.net = OneFormerForUniversalSegmentation.from_pretrained(repo, revision=revision).float()  # a few float64 buffers; MPS has no float64
        proc = OneFormerProcessor.from_pretrained(repo, revision=revision)
        task = proc(images=[torch.zeros(3, 32, 64)], task_inputs=["semantic"], return_tensors="pt")["task_inputs"]
        self.register_buffer("task_inputs", task, persistent=False)

    def forward_native(self, x):
        out = self.net(pixel_values=x, task_inputs=self.task_inputs.expand(x.shape[0], -1), output_hidden_states=True) #type: ignore
        scores = mask_semantic_scores(out.class_queries_logits, out.masks_queries_logits)
        # pen = per-pixel mask features (pixel decoder output at stride 4, dotted with the queries); mid = Swin stage 3
        feats = {"pen": out.pixel_decoder_hidden_states[0], "mid": out.encoder_hidden_states[2]}
        if self.lae:  # Swin stages 1, 2, 4 (strides 4, 8, 32), as for Mask2Former
            feats.update(d1=out.encoder_hidden_states[0], d2=out.encoder_hidden_states[1], d3=out.encoder_hidden_states[3])
        return scores, feats
