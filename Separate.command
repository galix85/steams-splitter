#!/bin/bash
# Double-click this file on a Mac: it installs what is missing and opens the interface.

cd "$(dirname "$0")" || exit 1
unset VIRTUAL_ENV

fail() {
    echo
    echo "$1"
    read -r -p "Press Return to close this window."
    exit 1
}

uv="$(command -v uv)"
[ -z "$uv" ] && [ -x "$HOME/.local/bin/uv" ] && uv="$HOME/.local/bin/uv"
[ -z "$uv" ] && uv="$PWD/.tools/uv"

if [ ! -x "$uv" ]; then
    echo "Installing uv (the tool that sets up Python) inside this folder..."
    # kept in .tools/, without changing your shell configuration
    curl -LsSf https://astral.sh/uv/0.14.0/install.sh |
        env UV_UNMANAGED_INSTALL="$PWD/.tools" sh ||
        fail "Could not install uv. Check your internet connection and try again."
fi

echo "Preparing the program. This takes a few minutes the first time."
"$uv" sync --frozen --no-dev || fail "The installation failed. The reason is above."
"$uv" run --frozen --no-dev separate-ui || fail "The program stopped. The reason is above."
