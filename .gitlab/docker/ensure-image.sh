#!/bin/sh
set -eu

platform=linux/amd64
dockerfile=.gitlab/docker/dockerfile
crane=/kaniko/crane
archive=/kaniko/go-containerregistry.tar.gz
wget -q -O "$archive" \
    https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_x86_64.tar.gz
printf '%s  %s\n' 0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0 "$archive" |
    sha256sum -c
tar -xzf "$archive" -C /kaniko crane
rm "$archive"

printf '%s\n' "$CI_REGISTRY_PASSWORD" |
    "$crane" auth login "$CI_REGISTRY" --username "$CI_REGISTRY_USER" --password-stdin

base_tag="python:${PYTHON_VERSION}-slim-bookworm"
base_digest=$("$crane" digest --platform "$platform" "$base_tag")
base_image="$base_tag@$base_digest"
inputs=$(sha256sum poetry.lock pyproject.toml "$dockerfile" "$0")
key=$(printf '%s\n' "$inputs" "$base_image" "$platform" "$POETRY_VERSION" "$CI_IMAGE_REFRESH" | sha256sum)
image="${CI_IMAGE_REPOSITORY}:py${PYTHON_VERSION}-poetry${POETRY_VERSION}-${key%% *}"

if "$crane" manifest "$image" >/dev/null 2>/kaniko/manifest-error; then
    echo "Reusing $image"
elif grep -Eq 'MANIFEST_UNKNOWN|NAME_UNKNOWN' /kaniko/manifest-error; then
    echo "Building missing image $image"
    /kaniko/executor \
        --context "$CI_PROJECT_DIR" \
        --dockerfile "$CI_PROJECT_DIR/$dockerfile" \
        --destination "$image" \
        --custom-platform "$platform" \
        --build-arg "PYTHON_BASE_IMAGE=$base_image" \
        --build-arg "POETRY_VERSION=$POETRY_VERSION" \
        --build-arg "CI_IMAGE_REFRESH=$CI_IMAGE_REFRESH" \
        --cache=true \
        --cache-repo "${CI_IMAGE_REPOSITORY}/cache" \
        --cleanup
else
    cat /kaniko/manifest-error >&2
    exit 1
fi

printf 'CI_DEPENDENCY_IMAGE_PY%s%s=%s\n' "${PYTHON_VERSION%.*}" "${PYTHON_VERSION#*.}" "$image" > ci-image.env
