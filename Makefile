# Swish5e setup and common commands. Requires uv (https://docs.astral.sh/uv/).
#
# Dependencies are not resolved here: the environment is installed from the
# lockfile of external/mujoco_playground, then swish5e is added on top. Run
# things with $(VENV)/bin/python rather than `uv run`.

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PLAYGROUND := external/mujoco_playground
SYNC := UV_PROJECT_ENVIRONMENT=$(abspath $(VENV)) uv sync --project $(PLAYGROUND) \
	--frozen --extra rl --no-default-groups

.PHONY: submodules
submodules:
	git submodule update --init --depth 1
	# Menagerie is ~2 GB checked out; only the UR5e is needed.
	git -C external/mujoco_menagerie sparse-checkout set universal_robots_ur5e

$(VENV):
	uv venv --python 3.12 $(VENV)

# CPU only: macOS, or Linux without a GPU.
.PHONY: setup
setup: submodules $(VENV)
	$(SYNC) --group cpu
	$(MAKE) install

# Linux with CUDA 12 drivers (NVIDIA driver < 580). Not yet tested.
.PHONY: setup-cu12
setup-cu12: submodules $(VENV)
	$(SYNC) --group cu12
	uv pip install --python $(VENV) \
		--find-links https://github.com/NVIDIA/warp/releases/expanded_assets/v1.19.0 \
		"warp-lang==1.19.0+cu12"
	$(MAKE) install

# Linux with CUDA 13 drivers. Not yet tested.
.PHONY: setup-cu13
setup-cu13: submodules $(VENV)
	$(SYNC)
	$(MAKE) install

.PHONY: install
install:
	uv pip install --python $(VENV) --no-deps -e .
	uv pip install --python $(VENV) pytest

.PHONY: test
test:
	$(PYTHON) -m pytest

# One baseline shot on plain MuJoCo. Add more worlds with NWORLD=64.
NWORLD ?= 1
.PHONY: baseline
baseline:
	$(PYTHON) scripts/eval_baseline.py --nworld=$(NWORLD)
