#!/usr/bin/env bash
# Builds GMP, MPFR and FLINT into PREFIX for the wheels. TARBALLS names a folder that holds the sources already.
set -euo pipefail

prefix=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

urls=(
    https://ftp.gnu.org/gnu/gmp/gmp-6.3.0.tar.xz
    https://ftp.gnu.org/gnu/mpfr/mpfr-4.2.2.tar.xz
    https://github.com/flintlib/flint/releases/download/v3.6.0/flint-3.6.0.tar.gz
)
for url in "${urls[@]}"; do
    name=${url##*/}
    if [[ -n ${TARBALLS:-} && -f $TARBALLS/$name ]]; then
        cp "$TARBALLS/$name" .
    else
        curl -fsSL -o "$name" "$url"
    fi
done

sha256sum -c <<'EOF'
a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898  gmp-6.3.0.tar.xz
b67ba0383ef7e8a8563734e2e889ef5ec3c3b898a01d00fa0a6869ad81c6ce01  mpfr-4.2.2.tar.xz
b95e2c7792f5eea4a1c8d2d42c4098434756832e57a094b295eb5dfdc9b4c36b  flint-3.6.0.tar.gz
EOF

build() {
    local dir=$1
    shift
    tar -xf "$dir".tar.*
    (cd "$dir" && ./configure --prefix="$prefix" --disable-static "$@" && make -j"$(nproc)" && make install)
}

build gmp-6.3.0
build mpfr-4.2.2 --with-gmp="$prefix"
build flint-3.6.0 --with-gmp="$prefix" --with-mpfr="$prefix"
