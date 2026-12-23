"""Loads a D-FINE L checkpoint trained with the D-FINE repo into the D-FINE model from transformers.

The repo isn't an installable package, and transformers has the same model under other layer names.
"""

import re
from pathlib import Path

DECODER_POINTS = [3, 6, 3]

UNUSED = re.compile(r"^decoder\.(anchors|valid_mask|up|reg_scale)$")

RENAMES = [
    (r"^backbone\.stem\.", "backbone.model.embedder."),
    (r"^backbone\.stages\.", "backbone.model.encoder.stages."),
    (r"^(backbone\..*)\.conv\.", r"\1.convolution."),
    (r"^(backbone\..*)\.bn\.", r"\1.normalization."),
    (r"^encoder\.input_proj\.(\d)\.conv\.", r"encoder_input_proj.\1.0."),
    (r"^encoder\.input_proj\.(\d)\.norm\.", r"encoder_input_proj.\1.1."),
    (r"^encoder\.encoder\.", "encoder.aifi."),
    (r"_blocks\.(\d)\.cv1\.", r"_blocks.\1.conv1."),
    (r"_blocks\.(\d)\.cv2\.0\.", r"_blocks.\1.csp_rep1."),
    (r"_blocks\.(\d)\.cv2\.1\.", r"_blocks.\1.conv2."),
    (r"_blocks\.(\d)\.cv3\.0\.", r"_blocks.\1.csp_rep2."),
    (r"_blocks\.(\d)\.cv3\.1\.", r"_blocks.\1.conv3."),
    (r"_blocks\.(\d)\.cv4\.", r"_blocks.\1.conv4."),
    (r"^encoder\.downsample_convs\.(\d)\.0\.cv", r"encoder.downsample_convs.\1.conv"),
    (r"^decoder\.enc_output\.proj\.", "enc_output.0."),
    (r"^decoder\.enc_output\.norm\.", "enc_output.1."),
    (r"^decoder\.(enc_score_head|enc_bbox_head|denoising_class_embed)\.", r"\1."),
    (r"^decoder\.dec_score_head\.", "decoder.class_embed."),
    (r"^decoder\.dec_bbox_head\.", "decoder.bbox_embed."),
    (r"^decoder\.decoder\.", "decoder."),
    (r"\.cross_attn\.", ".encoder_attn."),
    (r"\.self_attn\.out_proj\.", ".self_attn.o_proj."),
    (r"\.norm1\.", ".self_attn_layer_norm."),
    (r"\.norm[23]\.", ".final_layer_norm."),
    (r"\.linear1\.", ".mlp.layers.0."),
    (r"\.linear2\.", ".mlp.layers.1."),
]


def load_dfine(model_path: Path, class_count: int):
    """Returns the model with the checkpoint's weights, on the CPU and ready to run."""
    import torch
    from transformers import DFineConfig, DFineForObjectDetection

    weights = to_transformers(torch.load(model_path, map_location="cpu", weights_only=True)["model"])
    trained_classes = len(weights["enc_score_head.bias"])
    if trained_classes != class_count:
        raise ValueError(f"{model_path} was trained on {trained_classes} classes, but {class_count} labels were given")
    model = DFineForObjectDetection(DFineConfig(num_labels=class_count, decoder_n_points=DECODER_POINTS))
    model.model.load_state_dict(weights)
    return model.eval()


def to_transformers(weights: dict) -> dict:
    """Returns the D-FINE repo's weights under the names transformers uses."""
    renamed = {}
    for name, value in weights.items():
        if UNUSED.search(name):
            continue
        for pattern, replacement in RENAMES:
            name = re.sub(pattern, replacement, name)
        if ".self_attn.in_proj_" in name:
            for part, piece in zip("qkv", value.chunk(3)):
                renamed[name.replace("in_proj_", f"{part}_proj.")] = piece
        else:
            renamed[name] = value
    return renamed
