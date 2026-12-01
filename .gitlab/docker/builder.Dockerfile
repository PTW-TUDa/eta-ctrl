ARG KANIKO_SOURCE_IMAGE

FROM gcr.io/go-containerregistry/crane/debug:v0.22.1@sha256:dfb14543fc9d2b6231e50af38bb6631f60b21e5f93489c18b1f92f1f23e712b1 AS crane
FROM ${KANIKO_SOURCE_IMAGE}

COPY --from=crane /ko-app/crane /usr/local/bin/crane
