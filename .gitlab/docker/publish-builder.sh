#!/bin/sh
set -eu

export DOCKER_CONFIG=/kaniko/.docker
mkdir -p "$DOCKER_CONFIG"
auth=$(printf '%s:%s' "$CI_REGISTRY_USER" "$CI_REGISTRY_PASSWORD" | base64 | tr -d '\n')
printf '{"auths":{"%s":{"auth":"%s"}}}\n' "$CI_REGISTRY" "$auth" > "$DOCKER_CONFIG/config.json"

builder_repo="$CI_REGISTRY_IMAGE/ci-builder"
# The versioned tag is eligible for cleanup. Keep the active digest reachable via latest.
build_tag="kaniko-v1.24.0-crane-v0.22.1-$CI_JOB_ID"
/kaniko/executor \
    --context "$CI_PROJECT_DIR/.gitlab/docker" \
    --dockerfile "$CI_PROJECT_DIR/.gitlab/docker/builder.Dockerfile" \
    --custom-platform linux/amd64 \
    --build-arg "KANIKO_SOURCE_IMAGE=$KANIKO_SOURCE_IMAGE" \
    --destination "$builder_repo:$build_tag" \
    --destination "$builder_repo:latest" \
    --image-name-with-digest-file /kaniko/builder-image

printf 'Builder image for ensure-dependency-image\n'
cat /kaniko/builder-image
printf '\n'
