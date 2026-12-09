SEQUENCE_PADDING_INDICATOR = -1

OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
INPUT_IMAGE_LATENT_INDICATOR = 5

DEFAULT_IDEOGRAM_FLAVOUR = "4.6"
IDEOGRAM_46_REPOS = {
    "4.6": "ideogram-ai/Ideogram-4.6-dev",
    "4.6-fp8": "ideogram-ai/Ideogram-4.6-dev-fp8",
    "4.6-nf4": "ideogram-ai/Ideogram-4.6-dev-nf4",
}
IDEOGRAM_40_REPOS = {
    "fp8": "ideogram-ai/ideogram-4-fp8",
    "nf4": "ideogram-ai/ideogram-4-nf4",
}
IDEOGRAM_REPOS = IDEOGRAM_46_REPOS | IDEOGRAM_40_REPOS
REFERENCE_PATCH_SIZE = 4
MAX_REFERENCE_TOKENS = 20480

# Image grid coordinates start at this offset so they never collide with text token indices
# (text positions start at 0 and never exceed max_text_tokens, which is well below this).
IMAGE_POSITION_OFFSET = 65536

# Layers of Qwen3-VL whose hidden states are concatenated and fed to the transformer.
QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
