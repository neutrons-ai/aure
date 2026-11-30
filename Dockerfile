FROM python:3.11-slim

# The package version comes from git tags (setuptools-scm), and the build
# context copied below has no .git, so the version is passed in instead:
#   docker build --build-arg AURE_VERSION="$(pipx run setuptools-scm)" -t aure .
# Required rather than defaulted: an image that reports a made-up version
# records it into every run_info.json it writes.
ARG AURE_VERSION

COPY pyproject.toml ./
COPY src/ ./src/

# Install the package, then remove git (only needed to fetch nr-isaac-format from GitHub)
RUN test -n "$AURE_VERSION" \
        || { echo "AURE_VERSION is not set; see the comment at the top of the Dockerfile" >&2; exit 1; } \
    && apt-get update && apt-get install -y --no-install-recommends git \
    && SETUPTOOLS_SCM_PRETEND_VERSION_FOR_AURE="$AURE_VERSION" \
        pip install --no-cache-dir ".[export]" \
    && apt-get purge -y git && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Working directory inside the container – users mount their data here
WORKDIR /work

ENTRYPOINT ["aure"]
CMD ["--help"]
