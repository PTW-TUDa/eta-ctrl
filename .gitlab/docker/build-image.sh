#!/bin/sh
set -eu

image=$1
base_image=$2
platform=$3
dockerfile=$4

exec /kaniko/executor \
    --context "$CI_PROJECT_DIR" \
    --dockerfile "$CI_PROJECT_DIR/$dockerfile" \
    --destination "$image" \
    --custom-platform "$platform" \
    --build-arg "PYTHON_BASE_IMAGE=$base_image" \
    --build-arg "POETRY_VERSION=$POETRY_VERSION" \
    --build-arg "CI_IMAGE_REFRESH=$CI_IMAGE_REFRESH" \
    --cache=true \
    --cache-repo "${CI_IMAGE_REPOSITORY}/cache-osscontainertools" \
    --cleanup
