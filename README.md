# CNC-Net_PyTorch

This repository contains the official code to reproduce the results from the paper:

**CNC-Net: Self-Supervised Learning for CNC Machining Operations**

\[[CVF Open Access](https://openaccess.thecvf.com/content/CVPR2024/html/Yavartanoo_CNC-Net_Self-Supervised_Learning_for_CNC_Machining_Operations_CVPR_2024_paper.html)\]\[[arXiv](https://arxiv.org/abs/2312.09925)\] \[[YouTube](https://www.youtube.com/watch?v=0wg5aV-q7XU&t=1s)\]


<p align="center">
<img src="source/Framework.png" width="100%"/>
</p>

## TPU v4-32 Distributed Training

This codebase is configured for distributed training on a **Google Cloud TPU v4-32** pod slice (16 chips / 32 TensorCores, topology `2x2x4`). Training is parallelized across all 16 XLA devices using PyTorch/XLA.

### Prerequisites

- A Google Cloud project with the [Cloud TPU API](https://cloud.google.com/tpu/docs/quick-starts) enabled
- TPU quota approved for `us-central2-b` (v4 TPUs require manual approval)
- `gcloud` CLI installed and authenticated

### Step 1: Create the TPU VM

```bash
# Set your variables
export PROJECT_ID=your-project-id
export TPU_NAME=cncnet-v4-32
export ZONE=us-central2-b

# Create the TPU service agent (one-time per project)
gcloud beta services identity create \
  --service tpu.googleapis.com \
  --project $PROJECT_ID

# Create a v4-32 TPU VM
gcloud compute tpus tpu-vm create $TPU_NAME \
  --zone=$ZONE \
  --accelerator-type=v4-32 \
  --version=tpu-ubuntu2204-base \
  --project=$PROJECT_ID
```

> **Note:** TPU v4-32 is a multi-host pod slice with **4 worker hosts**, each with 4 TPU chips. All setup and training commands must target all workers using `--worker=all`.

### Step 2: Clone the Repository (on all workers)

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=all \
  --command="
    git clone https://github.com/myavartanoo/CNC-Net_PyTorch.git
    cd CNC-Net_PyTorch
  "
```

### Step 3: Install Dependencies

There are two options for installing dependencies.

#### Option A: Using pip (recommended for TPU VMs)

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=all \
  --command="
    cd CNC-Net_PyTorch

    # Install PyTorch and torch_xla with TPU support
    pip install torch==2.6.0 'torch_xla[tpu]==2.6.0' \
      -f https://storage.googleapis.com/libtpu-releases/index.html \
      -f https://storage.googleapis.com/libtpu-wheels/index.html

    # Install remaining dependencies
    pip install 'numpy>=1.24.0,<2.0.0' open3d trimesh pymesh2 plyfile \
      pysdf PyMCubes h5py tqdm
  "
```

#### Option B: Using Conda

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=all \
  --command="
    cd CNC-Net_PyTorch

    # Install Miniconda if not present
    if ! command -v conda &> /dev/null; then
      wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
      bash miniconda.sh -b -p \\\$HOME/miniconda
      eval \\\"\\\$(\\\$HOME/miniconda/bin/conda shell.bash hook)\\\"
      conda init
    fi

    conda env create -f environment.yml
    conda activate cncnet-tpu

    # torch_xla[tpu] requires find-links flags; install separately via pip:
    pip install torch==2.6.0 'torch_xla[tpu]==2.6.0' \
      -f https://storage.googleapis.com/libtpu-releases/index.html \
      -f https://storage.googleapis.com/libtpu-wheels/index.html
  "
```

### Step 4: Upload Your Data

Copy your mesh files to the `samples/` directory on all workers:

```bash
# From your local machine
gcloud compute tpus tpu-vm scp samples/*.off $TPU_NAME:~/CNC-Net_PyTorch/samples/ \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=all
```

### Step 5: Run Distributed Training

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=all \
  --command="
    cd CNC-Net_PyTorch
    export PJRT_DEVICE=TPU
    python run.py --input_object '0.off' --experiment exp_tpu
  "
```

The training script automatically:
- Spawns one process per TPU chip (16 total across 4 hosts)
- Distributes data across devices using `DistributedSampler`
- Synchronizes gradients via `xm.optimizer_step`
- Saves checkpoints and mesh outputs from the master process only

#### CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--input_object`, `-i` | Mesh filename in `samples/` (e.g., `'0.off'`) | Required |
| `--experiment`, `-e` | Experiment name for checkpoints/output dirs | Required |
| `--continue`, `-c` | Resume from epoch checkpoint | `None` |
| `--num_devices`, `-n` | Number of TPU devices per host | `16` |

#### Configuration

Training hyperparameters are in `configs/specs.json`:

```json
{
    "NumEpochs" : 100,
    "BatchSize" : 1,
    "SnapshotFrequency" : 100,
    "AdditionalSnapshots" : [100, 500],
    "LearningRateSchedule" : [{
        "Type" : "Step",
        "Initial" : 0.0001,
        "Interval" : 10,
        "Factor" : 0.8
    }]
}
```

### Step 6: Retrieve Results

```bash
# Copy checkpoints and output meshes from worker 0
gcloud compute tpus tpu-vm scp --recurse \
  $TPU_NAME:~/CNC-Net_PyTorch/checkpoints/ ./checkpoints/ \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=0

gcloud compute tpus tpu-vm scp --recurse \
  $TPU_NAME:~/CNC-Net_PyTorch/output/ ./output/ \
  --zone=$ZONE \
  --project=$PROJECT_ID \
  --worker=0
```

### Step 7: Clean Up

```bash
# Stop the TPU VM (preserves config, stops billing for TPU cores)
gcloud compute tpus tpu-vm stop $TPU_NAME \
  --zone=$ZONE --project=$PROJECT_ID

# Or delete it entirely
gcloud compute tpus tpu-vm delete $TPU_NAME \
  --zone=$ZONE --project=$PROJECT_ID --quiet
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.10 | Runtime |
| PyTorch | 2.6.0 | Deep learning framework |
| torch_xla[tpu] | 2.6.0 | PyTorch/XLA TPU backend |
| numpy | >=1.24, <2.0 | Numerical computing |
| open3d | >=0.17 | 3D data processing |
| trimesh | >=3.21 | Mesh utilities |
| pymesh2 | >=0.3 | Mesh boolean operations |
| plyfile | >=0.9 | PLY file I/O |
| pysdf | >=0.1.9 | Signed distance functions |
| PyMCubes | >=0.1.4 | Marching cubes |
| h5py | >=3.8 | HDF5 file support |
| tqdm | >=4.65 | Progress bars |

## Project Structure

```
CNCTORCH/
├── run.py                  # Main TPU distributed training script
├── tpu_utils.py            # Pure PyTorch replacements for pytorch3d (TPU-compatible)
├── networks/
│   ├── model.py            # CNC-Net model (milling + drilling operations)
│   ├── capri.py            # 3D voxel encoder
│   └── primitives.py       # CSG operations (cylinder carving)
├── utils/
│   ├── dataloader.py       # Dataset loader (mesh -> voxel grid + SDF)
│   ├── workspace.py        # Checkpoint I/O and experiment config
│   ├── eval_metric.py      # IOU evaluation
│   ├── cad_meshing.py      # Marching cubes mesh generation
│   ├── visualizer.py       # CNC operation visualization
│   ├── denoise_points.py   # Point cloud filtering
│   ├── rotation.py         # Rotation utilities
│   ├── Logger.py           # Logging
│   └── utils.py            # File I/O helpers
├── configs/
│   └── specs.json          # Training hyperparameters
├── samples/                # Input mesh files (.off, .obj, .stl)
├── requirements.txt        # pip dependencies
└── environment.yml         # Conda environment
```

### Citation
If you find our code or paper useful, please consider citing:
```
@inproceedings{CNC-Net,
  title={CNC-Net: Self-Supervised Learning for CNC Machining Operations},
  author={Mohsen Yavatanoo and Sangmin Hong and Reyhaneh Neshatavar and Kyoung Mu Lee},
  booktitle={The IEEE / CVF Computer Vision and Pattern Recognition Conference (CVPR)},
  year={2024}
}
```
