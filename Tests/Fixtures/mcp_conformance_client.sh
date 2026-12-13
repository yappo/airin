#!/bin/sh
# The MCP runner appends the URL of its local, temporary test server.
set -eu
cd "$(dirname "$0")/../.."
AGENT_MCP_TEST_URL="$1" exec swift test --skip-build --filter mcpConformanceFixture
