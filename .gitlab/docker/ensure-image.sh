#!/bin/sh
set -eu

docker_dir=.gitlab/docker
dockerfile="$docker_dir/dockerfile"
build_script="$docker_dir/build-image.sh"
platform=linux/amd64
crane=/kaniko/crane
registry_error=/kaniko/manifest-error

install_registry_client() {
    archive=/kaniko/go-containerregistry.tar.gz
    release=https://github.com/google/go-containerregistry/releases/download/v0.22.1
    checksum=0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0

    wget -q -O "$archive" "$release/go-containerregistry_Linux_x86_64.tar.gz"
    printf '%s  %s\n' "$checksum" "$archive" | sha256sum -c
    tar -xzf "$archive" -C /kaniko crane
    rm "$archive"
}

install_registry_client
printf '%s\n' "$CI_REGISTRY_PASSWORD" |
    "$crane" auth login "$CI_REGISTRY" --username "$CI_REGISTRY_USER" --password-stdin

# Use the same pinned Python base to compute the tag and to build the image.
base_tag="python:${PYTHON_VERSION}-slim-bookworm"
base_digest=$("$crane" digest --platform "$platform" "$base_tag")
base_image="$base_tag@$base_digest"

# Hash the build recipe and its inputs so lookup-only refactors can reuse the image.
file_hashes=$(sha256sum poetry.lock pyproject.toml "$dockerfile" "$build_script")
input_hash=$(printf '%s\n' "$file_hashes" "$base_image" "$platform" "$POETRY_VERSION" "$CI_IMAGE_REFRESH" |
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
