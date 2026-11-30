#!/bin/sh
set -eu

export DOCKER_CONFIG=/kaniko/.docker
printf '%s\n' "$CI_REGISTRY_PASSWORD" |
    /usr/local/bin/crane auth login "$CI_REGISTRY" --username "$CI_REGISTRY_USER" --password-stdin

if [ "${CI_RETAIN_CURRENT_BUILDER:-0}" = 1 ]; then
    /usr/local/bin/crane tag "$CI_KANIKO_BUILDER_IMAGE" latest
    printf 'Retained %s as latest\n' "$CI_KANIKO_BUILDER_IMAGE"
    exit 0
fi

builder_repo="$CI_REGISTRY_IMAGE/ci-builder"
build_tag="kaniko-with-crane-$CI_COMMIT_SHORT_SHA-$CI_JOB_ID"
/kaniko/executor \
    --context "$CI_PROJECT_DIR/.gitlab/docker" \
    --dockerfile "$CI_PROJECT_DIR/.gitlab/docker/builder.Dockerfile" \
    --custom-platform linux/amd64 \
    --build-arg "KANIKO_SOURCE_IMAGE=$KANIKO_SOURCE_IMAGE" \
    --destination "$builder_repo:$build_tag" \
    --image-name-with-digest-file /kaniko/builder-image

printf 'Builder image for ensure-dependency-image\n'
cat /kaniko/builder-image
printf '\n'
