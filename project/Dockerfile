# Example Dockerfile - Template for running tests in Conductor
#
# This Dockerfile should:
# 1. Set up the environment for your application
# 2. Install dependencies
# 3. Copy your project files
# 4. Run test.sh as the default command

# For Python projects
FROM python:3.9-slim          


# Install basic tools (customize based on your needs)
RUN apt-get update && apt-get install -y \
    bash \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy all project files
# You can be more selective about what to copy
COPY . .

# Python example:
RUN pip install -r requirements.txt

# Make the test driver executable (for PATH invocation)
RUN chmod +x test.sh \
    && mv test.sh /usr/local/bin/test-entrypoint

# Default to running tests (with proper exit codes, signals, etc.)
ENTRYPOINT ["bash", "-l", "-c", "test-entrypoint"]