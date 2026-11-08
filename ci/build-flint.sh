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

# A generic host keeps -march and ADX assembly of the build machine out of the x86_64 wheels; fat GMP picks its code at run time.
generic=(--build=x86_64-pc-linux-gnu --host=x86_64-pc-linux-gnu)
build gmp-6.3.0 "${generic[@]}" --enable-fat
build mpfr-4.2.2 "${generic[@]}" --with-gmp="$prefix"
build flint-3.6.0 "${generic[@]}" --with-gmp="$prefix" --with-mpfr="$prefix"

# Checks that the libraries run on any x86_64 CPU.
if grep -q -- -march "$prefix/include/gmp.h" \
    || grep -Eq 'FLINT_HAVE_(ASSEMBLY_x86_64_adx|FFT_SMALL) 1' "$prefix/include/flint/flint-config.h"; then
    echo "build-flint.sh: the libraries in $prefix are built for this CPU, not for any x86_64" >&2
    exit 1
fi
