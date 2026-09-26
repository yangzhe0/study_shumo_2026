# 项目环境依赖

这是唯一当前环境依赖文件。Q1、Q2、Q3共用Conda环境MS；激活后直接运行各题入口，具体命令见根目录AGENTS.md。无需额外的sh、requirements.txt或environment目录。

## 当前服务器：激活并检查

现有环境已经安装；日常只复制这一段，不运行下面的新机安装段。

```bash
# 在项目根目录的 Bash 终端执行
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate MS
export MODELING_WEIGHTS="$PWD/weights"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python --version
python -m pip check
```

## 新服务器：完整安装

以下保留当前Linux Conda构建及Python包版本。Conda默认安装位置为`/opt/miniconda3`，其他位置需调整该路径。安装需要联网；模型文件另从工程同级`weights/`读取，不在此下载。CUDA驱动需支持PyTorch的CUDA 12.8构建。

```bash
# 仅用于新的 Linux x86_64 服务器；先将终端切换到项目根目录。
# 前提：已安装 Conda、NVIDIA 驱动，且 Q1/tools/mmsa_fet_q1.zip 随工程保留。
# 在子shell中执行；已有MS时直接退出本代码块，不改动现有环境。
(
set -e
source /opt/miniconda3/etc/profile.d/conda.sh
if conda env list --json | /opt/miniconda3/bin/python -c 'import json,sys; from pathlib import Path; sys.exit(0 if any(Path(p).name == "MS" for p in json.load(sys.stdin)["envs"]) else 1)'; then
    echo 'MS 已存在。请使用上方激活代码，不重复安装。'
    exit 0
fi
test -f Q1/tools/mmsa_fet_q1.zip
conda create --yes --prefix "$HOME/.conda/envs/MS" --file <(cat <<'CONDA_PACKAGES'
# This file may be used to create an environment using:
# $ conda create --name <env> --file <this file>
# platform: linux-64
# created-by: conda 25.11.1
@EXPLICIT
https://conda.anaconda.org/conda-forge/noarch/ca-certificates-2026.7.22-hbd8a1cb_0.conda
https://conda.anaconda.org/conda-forge/noarch/font-ttf-dejavu-sans-mono-2.37-hab24e00_0.tar.bz2
https://conda.anaconda.org/conda-forge/noarch/font-ttf-inconsolata-3.000-h77eed37_0.tar.bz2
https://conda.anaconda.org/conda-forge/noarch/font-ttf-source-code-pro-2.038-h77eed37_0.tar.bz2
https://conda.anaconda.org/conda-forge/noarch/font-ttf-ubuntu-0.83-h77eed37_3.conda
https://conda.anaconda.org/conda-forge/linux-64/libglvnd-1.7.0-ha4b6fd6_5.conda
https://conda.anaconda.org/conda-forge/linux-64/libgomp-16.2.0-he0feb66_7.conda
https://conda.anaconda.org/conda-forge/linux-64/libzlib-1.3.2-h25fd6f3_3.conda
https://conda.anaconda.org/conda-forge/noarch/tzdata-2026c-h151e31d_0.conda
https://conda.anaconda.org/conda-forge/noarch/wayland-protocols-1.49-hd8ed1ab_0.conda
https://conda.anaconda.org/conda-forge/linux-64/_openmp_mutex-4.5-20_gnu.conda
https://conda.anaconda.org/conda-forge/noarch/fonts-conda-forge-1-hc364b38_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libegl-1.7.0-ha4b6fd6_5.conda
https://conda.anaconda.org/conda-forge/linux-64/zstd-1.5.7-hb78ec9c_7.conda
https://conda.anaconda.org/conda-forge/noarch/fonts-conda-ecosystem-1-0.tar.bz2
https://conda.anaconda.org/conda-forge/linux-64/ld_impl_linux-64-2.46.1-default_hbd61a6d_102.conda
https://conda.anaconda.org/conda-forge/linux-64/libgcc-16.2.0-ha9f2e26_7.conda
https://conda.anaconda.org/conda-forge/linux-64/alsa-lib-1.2.16.1-h7cc23a3_1.conda
https://conda.anaconda.org/conda-forge/linux-64/bzip2-1.0.8-hda65f42_10.conda
https://conda.anaconda.org/conda-forge/linux-64/fribidi-1.0.17-h7cc23a3_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libbrotlicommon-1.2.0-h39a168f_4.conda
https://conda.anaconda.org/conda-forge/linux-64/libcap-2.78-h084b8d7_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libdav1d7-1.5.4-hebe6cf0_4.conda
https://conda.anaconda.org/conda-forge/linux-64/libdeflate-1.25-hd45a770_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libdovi-3.4.0-h39d0f39_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libexpat-2.8.5-hd2095e1_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libffi-3.7.0-h81df57d_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libiconv-1.18-h0cb94f2_3.conda
https://conda.anaconda.org/conda-forge/linux-64/libjpeg-turbo-3.2.0-hb03c661_1.conda
https://conda.anaconda.org/conda-forge/linux-64/liblzma-5.8.3-hb03c661_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libnsl-2.0.1-hb9d3cd8_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libogg-1.3.5-hd0c01bc_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libopus-1.6.1-hebe6cf0_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libpciaccess-0.19-hb03c661_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libpng-1.6.58-h922cc85_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libstdcxx-16.2.0-h934c35e_7.conda
https://conda.anaconda.org/conda-forge/linux-64/libuuid-2.42.4-hcfc3c73_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libwebp-base-1.6.0-hd42ef1d_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libxcrypt-4.4.38-h280c20c_0.conda
https://conda.anaconda.org/conda-forge/linux-64/ncurses-6.6-hdb14827_1.conda
https://conda.anaconda.org/conda-forge/linux-64/openssl-3.6.4-h781a0a9_0.conda
https://conda.anaconda.org/conda-forge/linux-64/pthread-stubs-0.4-h7cc23a3_1004.conda
https://conda.anaconda.org/conda-forge/linux-64/tk-8.6.13-noxft_h1df4ec4_4.conda
https://conda.anaconda.org/conda-forge/linux-64/x264-1!164.3095-h7cc23a3_3.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libice-1.1.2-h280c20c_0.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxau-1.0.12-h7cc23a3_2.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxdmcp-1.1.5-h7cc23a3_2.conda
https://conda.anaconda.org/conda-forge/linux-64/aom-3.14.1-pl5321h57e6904_2.conda
https://conda.anaconda.org/conda-forge/linux-64/gmp-6.3.0-hfd2156b_3.conda
https://conda.anaconda.org/conda-forge/linux-64/graphite2-1.3.15-h54a6638_1.conda
https://conda.anaconda.org/conda-forge/linux-64/icu-78.3-py310h44b86e0_2.conda
https://conda.anaconda.org/conda-forge/linux-64/intel-gmmlib-22.10.2-h7148c6a_0.conda
https://conda.anaconda.org/conda-forge/linux-64/lerc-4.2.0-hdb68285_0.conda
https://conda.anaconda.org/conda-forge/linux-64/level-zero-1.33.1-h7148c6a_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libabseil-20260526.0-cxx17_h0dc7533_2.conda
https://conda.anaconda.org/conda-forge/linux-64/libbrotlidec-1.2.0-ha411449_4.conda
https://conda.anaconda.org/conda-forge/linux-64/libbrotlienc-1.2.0-h018ffa1_4.conda
https://conda.anaconda.org/conda-forge/linux-64/libdrm-2.4.129-h7cc23a3_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libflac-1.5.0-he200343_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libfreetype6-2.14.3-h5e6c136_2.conda
https://conda.anaconda.org/conda-forge/linux-64/libhwy-1.4.0-h57c4cff_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libpython-3.11.16-h0c77377_2_cpython.conda
https://conda.anaconda.org/conda-forge/linux-64/libsystemd0-262-h26e0ef7_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libudev1-262-h26e0ef7_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libunwind-1.8.3-h65a8314_0.conda
https://conda.anaconda.org/conda-forge/linux-64/liburing-2.14-hb700be7_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libvorbis-1.3.7-h54a6638_2.conda
https://conda.anaconda.org/conda-forge/linux-64/libvpx-1.17.0-hd2095e1_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libxcb-1.17.0-hb83e432_2.conda
https://conda.anaconda.org/conda-forge/linux-64/mpg123-1.33.7-h877a99e_1.conda
https://conda.anaconda.org/conda-forge/linux-64/opencl-headers-2025.06.13-hecca717_0.conda
https://conda.anaconda.org/conda-forge/linux-64/openh264-2.6.0-h8c49934_2.conda
https://conda.anaconda.org/conda-forge/linux-64/pcre2-10.47-h8b3dc9c_1.conda
https://conda.anaconda.org/conda-forge/linux-64/pixman-0.46.4-h54a6638_3.conda
https://conda.anaconda.org/conda-forge/linux-64/pugixml-1.15-h3f63f65_0.conda
https://conda.anaconda.org/conda-forge/linux-64/readline-8.3-hd6e31c0_1.conda
https://conda.anaconda.org/conda-forge/linux-64/snappy-1.2.2-h34e00bb_2.conda
https://conda.anaconda.org/conda-forge/linux-64/spirv-tools-2026.3-h7148c6a_1.conda
https://conda.anaconda.org/conda-forge/linux-64/svt-av1-4.2.0-hd2095e1_1.conda
https://conda.anaconda.org/conda-forge/linux-64/wayland-1.26.0-hc1c935e_2.conda
https://conda.anaconda.org/conda-forge/linux-64/x265-3.5-h73f68a7_4.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libsm-1.2.6-h0d788c3_1.conda
https://conda.anaconda.org/conda-forge/linux-64/glslang-16.6.0-h980caa0_0.conda
https://conda.anaconda.org/conda-forge/linux-64/lame-4.0-h770b6ad_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libfreetype-2.14.3-ha770c72_2.conda
https://conda.anaconda.org/conda-forge/linux-64/libglib-2.90.0-h569388d_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libjxl-0.12.0-heb2dce7_2.conda
https://conda.anaconda.org/conda-forge/linux-64/libprotobuf-7.35.1-h622638d_3.conda
https://conda.anaconda.org/conda-forge/linux-64/libsqlite-3.53.4-h13e7031_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libtiff-4.7.2-hcc2c06a_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libusb-1.0.29-h73b1eb8_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libxml2-16-2.15.4-hf3af7cc_0.conda
https://conda.anaconda.org/conda-forge/linux-64/ocl-icd-2.3.4-hb03c661_1.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libx11-1.8.13-he1eb515_1.conda
https://conda.anaconda.org/conda-forge/linux-64/dbus-1.16.2-he8c428d_2.conda
https://conda.anaconda.org/conda-forge/linux-64/fontconfig-2.18.3-h4db4eae_1.conda
https://conda.anaconda.org/conda-forge/linux-64/gdk-pixbuf-2.44.8-h68053f1_2.conda
https://conda.anaconda.org/conda-forge/linux-64/lcms2-2.19.1-h9073bf1_3.conda
https://conda.anaconda.org/conda-forge/linux-64/libglx-1.7.0-ha4b6fd6_5.conda
https://conda.anaconda.org/conda-forge/linux-64/libsndfile-1.2.2-hbc6d301_3.conda
https://conda.anaconda.org/conda-forge/linux-64/libxml2-2.15.4-h7df9aa5_0.conda
https://conda.anaconda.org/conda-forge/linux-64/python-3.11.16-h5f976f7_2_cpython.conda
https://conda.anaconda.org/conda-forge/linux-64/shaderc-2026.3-hcebf71c_1.conda
https://conda.anaconda.org/conda-forge/linux-64/xkeyboard-config-2.48-h280c20c_0.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxext-1.3.7-h7cc23a3_1.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxfixes-6.0.2-h7cc23a3_1.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxrender-0.9.12-hb03c661_1.conda
https://conda.anaconda.org/conda-forge/linux-64/cairo-1.18.6-h3c89d7e_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libgl-1.7.0-ha4b6fd6_5.conda
https://conda.anaconda.org/conda-forge/linux-64/libhwloc-2.13.0-default_he001693_1000.conda
https://conda.anaconda.org/conda-forge/linux-64/libxkbcommon-1.13.2-h51789e4_1.conda
https://conda.anaconda.org/conda-forge/noarch/packaging-26.3-pyhc364b38_0.conda
https://conda.anaconda.org/conda-forge/linux-64/pulseaudio-client-17.0-h9a6aba3_3.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxcursor-1.2.3-hb9d3cd8_0.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxi-1.8.3-h7cc23a3_1.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxrandr-1.5.5-h7cc23a3_1.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxscrnsaver-1.2.4-hb9d3cd8_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libharfbuzz-14.5.0-h23af247_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libva-2.24.1-hb83e432_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libvulkan-loader-1.4.357.0-h0e34353_2.conda
https://conda.anaconda.org/conda-forge/linux-64/tbb-2023.1.0-hfd44327_0.conda
https://conda.anaconda.org/conda-forge/noarch/wheel-0.48.0-pyhd8ed1ab_0.conda
https://conda.anaconda.org/conda-forge/linux-64/xorg-libxtst-1.2.5-h7cc23a3_4.conda
https://conda.anaconda.org/conda-forge/linux-64/intel-media-driver-26.1.6-hecca717_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libass-0.17.5-h3b6f6bf_1.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-2026.4.0-h42b6e13_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libplacebo-7.360.1-hc50b9dd_1.conda
https://conda.anaconda.org/conda-forge/linux-64/pango-1.58.2-h7bb47b9_1.conda
https://conda.anaconda.org/conda-forge/noarch/pip-26.2.1-pyh8b19718_0.conda
https://conda.anaconda.org/conda-forge/linux-64/sdl3-3.4.16-h5330f5c_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-auto-batch-plugin-2026.4.0-h6fc9bfa_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-auto-plugin-2026.4.0-h6fc9bfa_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-gguf-frontend-2026.4.0-h6fc9bfa_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-hetero-plugin-2026.4.0-h2e82fc3_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-intel-cpu-plugin-2026.4.0-h42b6e13_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-intel-gpu-plugin-2026.4.0-h42b6e13_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-intel-npu-plugin-2026.4.0-h42b6e13_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-ir-frontend-2026.4.0-h2e82fc3_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-onnx-frontend-2026.4.0-h987e7da_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-paddle-frontend-2026.4.0-h987e7da_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-pytorch-frontend-2026.4.0-h1fa0262_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-tensorflow-frontend-2026.4.0-hd2fc346_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libopenvino-tensorflow-lite-frontend-2026.4.0-h1fa0262_0.conda
https://conda.anaconda.org/conda-forge/linux-64/librsvg-2.62.4-ha427ee3_0.conda
https://conda.anaconda.org/conda-forge/linux-64/libvpl-2.16.0-h54a6638_0.conda
https://conda.anaconda.org/conda-forge/linux-64/sdl2-2.32.56-h54a6638_0.conda
https://conda.anaconda.org/conda-forge/linux-64/ffmpeg-9.0.2-gpl_h853261a_901.conda
CONDA_PACKAGES
)
conda activate "$HOME/.conda/envs/MS"
python -m pip install -r /dev/stdin <<'PYTHON_PACKAGES'
# Linux / Python 3.11: generated from the actual MS environment
--extra-index-url https://download.pytorch.org/whl/cu128
absl-py==2.5.0
asttokens==3.0.2
attrs==26.1.0
audeer==2.6.0
audformat==1.4.2
audinterface==1.4.0
audiofile==1.6.1
audioread==3.1.0
audmath==1.4.4
audobject==0.7.13
audresample==1.3.6
av==14.2.0
beautifulsoup4==4.15.0
boto3==1.43.103
botocore==1.43.103
certifi==2026.7.22
cffi==2.1.1
charset-normalizer==3.5.1
click==8.5.0
cloudpickle==3.1.2
coloredlogs==15.0.1
contourpy==1.3.3
ctranslate2==4.6.0
cycler==0.12.1
decorator==5.3.1
easydict==1.13
einops==0.8.1
et_xmlfile==2.0.0
faster-whisper==1.1.1
filelock==4.0.3
flatbuffers==25.12.19
fonttools==4.66.0
fsspec==2026.9.0
gdown==5.2.0
greenlet==3.5.6
hf-xet==1.6.0
huggingface_hub==0.36.2
humanfriendly==10.0
idna==3.20
iso3166==3.0.0
iso639-lang==2.6.3
jax==0.7.1
jaxlib==0.7.1
Jinja2==3.1.6
jmespath==1.1.0
joblib==1.6.0
kiwisolver==1.5.1
lazy-loader==0.6
librosa==0.10.2.post1
llvmlite==0.49.0
MarkupSafe==3.0.3
matplotlib==3.10.1
mediapipe==0.10.21
ml_dtypes==0.5.4
mpmath==1.3.0
msgpack==1.2.2
networkx==3.6.1
numba==0.67.0
numpy==1.26.4
nvidia-cublas-cu12==12.8.3.14
nvidia-cuda-cupti-cu12==12.8.57
nvidia-cuda-nvrtc-cu12==12.8.61
nvidia-cuda-runtime-cu12==12.8.57
nvidia-cudnn-cu12==9.7.1.26
nvidia-cufft-cu12==11.3.3.41
nvidia-cufile-cu12==1.13.0.11
nvidia-curand-cu12==10.3.9.55
nvidia-cusolver-cu12==11.7.2.55
nvidia-cusparse-cu12==12.5.7.53
nvidia-cusparselt-cu12==0.6.3
nvidia-ml-py3==7.352.0
nvidia-nccl-cu12==2.26.2
nvidia-nvjitlink-cu12==12.8.61
nvidia-nvtx-cu12==12.8.55
onnxruntime==1.20.1
opencv-contrib-python==4.11.0.86
openpyxl==3.1.5
opensmile==2.6.0
opt_einsum==3.4.0
oyaml==1.0
packaging==26.3
pandas==2.2.3
pillow==12.3.0
pip==26.2.1
platformdirs==4.11.15
playwright==1.63.0
pooch==1.9.0
protobuf==4.25.9
pyarrow==25.0.1
pycparser==3.0
pyee==13.0.1
pypandoc_binary==1.16.2
pyparsing==3.3.3
pypdf==6.9.1
PyMuPDF==1.26.7
PySocks==1.7.1
python-dateutil==2.9.0.post0
pytorch-transformers==1.2.0
pytz==2026.4
PyYAML==6.0.3
regex==2026.9.10
requests==2.34.2
s3transfer==0.19.2
sacremoses==0.2.0
safetensors==0.8.0
scikit-learn==1.6.1
scipy==1.14.1
sentencepiece==0.2.0
setuptools==75.8.0
six==1.17.0
sounddevice==0.5.6
soundfile==0.13.1
soupsieve==2.10
soxr==1.1.0
sympy==1.14.0
threadpoolctl==3.7.0
tokenizers==0.21.4
torch==2.7.1+cu128
torchaudio==2.7.1+cu128
tqdm==4.67.1
transformers==4.48.3
triton==3.3.1
typing_extensions==4.16.0
tzdata==2026.4
urllib3==2.8.0
wheel==0.48.0
adjustText==1.4.0
captum==0.9.0
formulaic==1.2.2
graphviz==0.21
interface_meta==2.0.1
narwhals==2.26.0
patsy==1.0.3
plotly==7.1.0
SciencePlots==2.2.2
seaborn==0.13.2
shap==0.49.1
slicer==0.0.8
statsmodels==0.15.0
tslearn==0.9.0
wrapt==2.4.1
./Q1/tools/mmsa_fet_q1.zip
PYTHON_PACKAGES
python -m playwright install chromium
python -m pip check
python -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())'
ffmpeg -version
ffprobe -version
)
```

## 新服务器：论文与图件系统依赖

```bash
# 仅新Ubuntu/Debian服务器缺少论文编译、中文字体或浏览器系统库时执行。
# 需要管理员权限；当前服务器已安装，无需重复运行。
sudo apt-get update
sudo apt-get install -y texlive-xetex texlive-lang-chinese texlive-latex-extra texlive-fonts-recommended poppler-utils fonts-noto-cjk graphviz
python -m playwright install-deps chromium
```

当前实测Python 3.11.16、PyTorch 2.7.1+cu128、FFmpeg/ffprobe 9.0.2；服务器论文工具为TeX Live 2022及Poppler 22.02.0。上述apt命令安装发行版提供的工具，不能保证与当前构建逐字节相同。字体、渲染和模型输出仍需按各问验收；安装命令的Bash语法已检查，未在空白机器重装验证。

维护依赖时直接修改本文件内的版本清单，不另建说明或清单副本。历史环境文件已移入temp，位置见根目录temp.md。

## 配图工具补充（2026-09-26）

已补装Seaborn、Graphviz Python接口、SciencePlots、adjustText、tslearn、SHAP、Captum、Plotly及其新增依赖，精确版本已并入上方安装清单。原有包版本保持不变。OpenCV使用现有opencv-contrib-python，不额外安装opencv-python-headless；系统Graphviz使用dot。配图规范位于根目录`E题科研配图统一规范.md`。安装记录与功能检查见根目录AGENTS.md。

## Q3正式结果复验与重建

在项目根目录按上方配置激活MS后执行。重建共用现有公共权重和官方附件4原视频，无新增模型或依赖。完整重建输出目录必须不存在。

```bash
python -B Q3/run.py verify
python -B Q3/run.py verify-delivery
python -B Q3/run.py token-map
# 需要从原视频重新生成并发布正式结果时执行：
python -B Q3/run.py deliver --rebuild-media --output Q3/runs/new_delivery
```

deliver完成预测、窗口复算、语音定位、真实PTS帧提取及证据校验后更新submission、config/current_delivery.json与工程MANIFEST；verify-delivery核验当前发布结果及其计算证据。`Q3_MEDIA_ROOT`可指定外部原视频目录；默认使用同级题目中的官方附件4目录。原视频和公共大权重无需复制进Q3。


## Linux 下编译共享 LaTeX（2026 模板）

使用系统 XeLaTeX、BibTeX、latexmk 和 TeX Live 自带 Fandol 字体；当前服务器已实测可用。仅编译主入口，不逐个编译 sections。以下命令等价替代模板 BAT 的编译步骤，构建缓存保留在 temp，不执行模板自带清理脚本。

```bash
cd /home/yz/数学建模比赛/latex
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=/home/yz/temp/latex_2026_template_build E26108560180.tex
cp /home/yz/temp/latex_2026_template_build/E26108560180.pdf E26108560180.pdf
```

上述主入口直接生成含身份封面、摘要、目录和正文的完整 PDF；不再单独编译封面。


2026模板的“题目／摘要／关键词”标签使用中文隶书LiSu（18pt）。当前服务器字体位于`/usr/local/share/fonts/chinese/LiSu.ttf`，项目另保留`latex/LiSu.ttf`；新机器编译前需要安装此字体并刷新字体缓存。可用 `fc-match LiSu` 确认命中真正的LiSu。

## 本轮待接入论文的配图

交付为 600 dpi PNG，图片不附说明性图注。绘图沿用 MS，中文使用服务器现有 Droid Sans Fallback，拉丁字符使用 DejaVu Sans；Q1 方法图沿用原浏览器字体与渲染链。PyMuPDF 1.26.7 已纳入上方固定版本，仅用于内部 QA。以下命令只写交接目录，不修改正式论文图片；内部 QA PDF 不属于交付图片。

```bash
python /home/yz/temp/figure_finalization_pre_q3_20260926/source/draw_final_figures.py N01 N02 N03 N04 N05 R01 R02 R03 R05 R06 R07
python /home/yz/temp/figure_finalization_pre_q3_20260926/source/draw_method_browser.py
python /home/yz/temp/figure_finalization_pre_q3_20260926/source/finalize_drawings.py
python /home/yz/temp/figure_finalization_pre_q3_20260926/source/check_pack.py
```

## 共享论文 PNG 排版修订图复绘

沿用已激活的 MS；以下两条命令将 PNG、源数据核对和内部 QA 写入 temp。正式图片只从输出根目录选取同名 PNG 接入 `latex/figures/`，QA 子目录及媒体缓存不接入论文。

```bash
cd /home/yz/数学建模比赛
python latex/figures/Q3/draw_layout_fixes.py --output /home/yz/temp/png_layout_fix_20260926/rendered
python latex/figures/Q1/draw_case_without_notes.py --output /home/yz/temp/png_layout_fix_20260926/q1_rendered
```

公共图出口 `latex/figures/common/draw_overview.py` 已改为仅输出 PNG；共享模板也只引用 PNG。冻结 Q1/Q3 的历史绘图入口保留原状，论文排版修订图采用上述共享图源。

## 图1.1与2.2机制化审核稿复绘

沿用MS和已有字体，不安装新依赖。命令仅更新temp内候选图及核查产物，PNG位于该目录的figures，内部QA PDF不属于图片交付；不会替换正式论文图片。

```bash
/home/yz/.conda/envs/MS/bin/python /home/yz/temp/overview_pair_review_20260926/source/draw_pair_v3.py
for figure_name in task_overview_review data_roles_review; do
  /home/yz/.conda/envs/MS/bin/python .agents/skills/nature-figure/scripts/audit_figure_collisions.py "/home/yz/temp/overview_pair_review_20260926/qa/${figure_name}.pdf" --json-out "/home/yz/temp/overview_pair_review_20260926/qa/${figure_name}.collision.json"
  /home/yz/.conda/envs/MS/bin/python .agents/skills/nature-figure/scripts/audit_pdf_text.py "/home/yz/temp/overview_pair_review_20260926/qa/${figure_name}.pdf" --min-pt 5 --json > "/home/yz/temp/overview_pair_review_20260926/qa/${figure_name}.font.json"
done
/home/yz/.conda/envs/MS/bin/python /home/yz/temp/overview_pair_review_20260926/source/check_pair_v3.py
```


## 匿名附件封包工具（2026-09-27）

本次使用Ubuntu仓库RAR 6.23，仅解包到临时工具目录，无系统安装或MS依赖变更。最终包的运行环境说明随包保留。以下为本轮封包命令（暂存目录仅用于构建，最终上传文件在final_release）。

```bash
# 使用本轮已准备的RAR工具与匿名暂存副本；重建时使用新的归档文件名。
cd /home/yz/temp/anonymous_attachment_20260927
./tooling/rar-root/usr/bin/rar a -r -m5 -idq -ma5 -ts- rebuilt_attachment.rar attachment
./tooling/rar-root/usr/bin/rar t rebuilt_attachment.rar
# 安装工具来源：Ubuntu rar=2:6.23-1~22.04.1，apt-get download下载后dpkg-deb -x解包。
```

## 已接受公共图的仓库内复绘入口

公共图1.1/2.2现由仓库内源码生成；显式指定输出目录，产物在figures子目录，qa仅供内部检查。沿用MS及服务器项目nature-figure检查工具。旧temp审核源码保留作历史依据。

```bash
python latex/figures/common/draw_overview.py --output /home/yz/temp/accepted_common_redraw
```
