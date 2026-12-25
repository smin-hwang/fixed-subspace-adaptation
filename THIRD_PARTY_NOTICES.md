# Third-party dependencies and terms

This release contains the project's adaptation code and wrappers. It does not redistribute datasets, pretrained weights, DINOv3 implementation files, or NVIDIA remote model implementation files.

- **DINOv3:** obtain the official code and weights from [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3). The [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) governs those materials. Its terms must be reviewed before redistribution of model materials or derivatives.
- **C-RADIOv3-B:** the [official model card](https://huggingface.co/nvidia/C-RADIOv3-B) identifies the [NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf) for the weights. The pinned snapshot's `hf_model.py` has an Apache-2.0 header; other downloaded files retain their own notices. The separate [RADIO code repository license](https://github.com/NVlabs/RADIO/blob/main/LICENSE) must not be assumed to cover every model asset.
- **PACS and OfficeHome:** acquire images from their official providers under the applicable dataset and image rights. Neither images nor dataset split membership files are bundled.
- **PyTorch, torchvision, NumPy, Pillow, PyYAML, Hugging Face Datasets/Transformers/Hub, timm, einops and safetensors:** installed separately, subject to their upstream licenses.
- **LoRA and PiCa:** method names acknowledge the corresponding research.
