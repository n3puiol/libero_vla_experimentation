# libero_vla_experimentation

Easily run VLA models on the LIBERO benchmark environment. Use these VLA models to generate new LeRobot datasets with optional perturbations for failure cases. Useful for fine-tuning World Models.

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd libero_vla_experimentation

# Install dependencies with uv
uv sync
```

## Usage

All workflows can be run via `main.py` subcommands or directly from the scripts in `src/`.

### 1. Construct a perturbed LIBERO dataset

The main batch workflow. Generates many episodes with random perturbation parameters (probability and scale of Gaussian action noise), preprocesses observations, and stores everything as a [LeRobot](https://github.com/huggingface/lerobot) dataset.

```bash
python main.py dataset \
    --repo_id user/libero_perturbed \
    --policy_path lerobot/xvla-libero \
    --n_episodes 100 \
    --suites libero_10,libero_spatial,libero_object,libero_goal \
    --device cuda
```

Key flags:
- `--repo_id` (required): LeRobot dataset repository ID
- `--n_episodes`: Total number of episodes to generate (default: 100)
- `--suites`: Comma-separated list of LIBERO suites (default: all four)
- `--push_to_hub`: Upload the dataset to HuggingFace Hub after construction

### 2. Run VLA inference on a single episode

For testing and debugging. Runs one episode and saves observations, actions, and metadata to a `.pt` file.

```bash
python main.py generate \
    --suite libero_10 \
    --task_id 0 \
    --output_path samples/episode_data.pt \
    --device cuda
```

Key flags:
- `--suite`: LIBERO suite name (default: `libero_10`)
- `--task_id`: Task ID within the suite (default: 0)
- `--perturb_prob`: Probability of perturbing each action step (default: 0.0)
- `--perturb_scale`: Gaussian noise scale for perturbations (default: 0.2)
- `--control_mode`: `absolute` or `relative` (default: `absolute`)

### 3. Generate episode videos

Visualize a saved episode as an MP4 video with optional text overlay.

```bash
python main.py video \
    --input_path samples/episode_data.pt \
    --output_path samples/episode_video.mp4 \
    --fps 30
```

Key flags:
- `--input_path`: Path to saved episode `.pt` file
- `--output_path`: Path for output `.mp4` video
- `--no_overlay`: Disable text overlay (step count, task description)
- `--no_flip`: Disable image flipping (LIBERO images are upside-down by default)

## Project structure

```
├── main.py                                    # CLI router (generate | dataset | video)
├── src/
│   ├── episode_utils.py                       # Shared utilities (preprocessing, episode loop)
│   ├── generate_episode.py                    # Single-episode VLA inference
│   ├── construct_perturbed_lerobot_dataset.py # Batch dataset construction
│   └── episode_to_video.py                    # Episode-to-video conversion
├── pyproject.toml
└── README.md
```
