#!/bin/sh
set -eu

docker_dir=.gitlab/docker
dockerfile="$docker_dir/dockerfile"
build_script="$docker_dir/build-image.sh"
platform=linux/amd64
crane=/usr/local/bin/crane
registry_error=/kaniko/manifest-error

printf '%s\n' "$CI_REGISTRY_PASSWORD" |
    "$crane" auth login "$CI_REGISTRY" --username "$CI_REGISTRY_USER" --password-stdin

# Use the same pinned Python base to compute the tag and to build the image.
base_tag="python:${PYTHON_VERSION}-slim-trixie"
base_digest=$("$crane" digest --platform "$platform" "$base_tag")
base_image="$base_tag@$base_digest"
builder_digest=${CI_KANIKO_BUILDER_IMAGE##*@}

# Hash the build recipe and its inputs so lookup-only refactors can reuse the image.
file_hashes=$(sha256sum poetry.lock pyproject.toml "$dockerfile" "$build_script")
input_hash=$(printf '%s\n' "$file_hashes" "$base_image" "$platform" \
    "$POETRY_VERSION" "$CI_IMAGE_REFRESH" "$builder_digest" |
    sha256sum)
image_tag="py${PYTHON_VERSION}-poetry${POETRY_VERSION}-${input_hash%% *}"
image="$CI_IMAGE_REPOSITORY:$image_tag"

# A missing tag needs a build. Every other registry error must be reported.
if "$crane" manifest "$image" >/dev/null 2>"$registry_error"; then
    echo "Reusing $image"
elif grep -Eq 'MANIFEST_UNKNOWN|NAME_UNKNOWN' "$registry_error"; then
    echo "Building missing image $image"
    sh "$build_script" "$image" "$base_image" "$platform" "$dockerfile"
else
    cat "$registry_error" >&2
    exit 1
fi

# Give later GitLab jobs the selected image, for example CI_DEPENDENCY_IMAGE_PY311.
python_suffix=$(printf '%s' "$PYTHON_VERSION" | tr -d '.')
printf 'CI_DEPENDENCY_IMAGE_PY%s=%s\n' "$python_suffix" "$image" > ci-image.env
