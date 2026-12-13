# Setup for dbscout. Each recipe is one command, so you can run it without `just`.
# Data goes to $DBSCOUT_DATA (default ~/data/sql); the model to the Hugging Face cache.

# huggingface-hub is needed only to download, so it is not a project dependency.
hub := "uv run --with huggingface-hub==2.7.0"

# List the recipes
default:
    @just --list

# Install, download and prepare everything, then check it matches the baseline
setup: deps disk data bird-dev model check

# Install the project's dependencies
deps:
    uv sync

# Fail early if the disk cannot hold what still has to be downloaded and unzipped
disk:
    uv run python -m dbscout.setup disk

# Download SkyRL's questions and OmniSQL's databases (data.zip, 22.2 GB)
data:
    {{hub}} python -m dbscout.setup data

# Unzip BIRD dev from data.zip and prepare its read-only database root for SkyRL
bird-dev:
    uv run python -m dbscout.setup bird-dev

# Download Qwen3-4B (8.1 GB) into the Hugging Face cache
model:
    {{hub}} python -m dbscout.setup model

# Run the tests
test:
    uv run pytest

# Run the tests, then score BIRD dev's correct SQL against itself
check: test
    uv run python -m dbscout.setup check
