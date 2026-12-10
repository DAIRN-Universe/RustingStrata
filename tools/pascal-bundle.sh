#!/usr/bin/env bash
# Package verified prebuilt Linux Pascal tests. No compilation or Git history export.
set -euo pipefail
export LC_ALL=C

usage() {
  cat <<'HELP'
Usage: tools/pascal-bundle.sh --from BUILD_DIR --revision SHA --out NEW_DIR [options]
  --select L2:GROUP|L3:GROUP|L4:GROUP  Repeat to constrain the package plan.
                                     Default: L2:all L2:module L3:all L4:all
  --with-cli                         Include the original CLI test executable.
  --archive                          Create NEW_DIR.tar.gz (fast gzip).
  --archive-zstd                     Create NEW_DIR.tar.zst (fast Zstandard).
  --deploy USER@HOST                  Copy the verified package to the SSH home.
The build directory contains revision, tracked-status, build.txt, binaries.sha256,
and the test executable(s). Run from the tools' Git checkout. The committed runner
at HEAD supplies the package runner and must select the same tests as the build.
HELP
}
die() { printf '%s\n' "$*" >&2; exit 2; }

source= requested= out= destination= codec= with_cli=0
selections=()
while (($#)); do
  case $1 in
    --help|-h) usage; exit 0 ;;
    --archive) codec=gzip; shift; continue ;;
    --archive-zstd) codec=zstd; shift; continue ;;
    --with-cli) with_cli=1; shift; continue ;;
  esac
  (($# >= 2)) || die "Missing value for $1"
  case $1 in
    --from) source=$2 ;;
    --revision) requested=$2 ;;
    --out) out=$2 ;;
    --select) selections+=("$2") ;;
    --deploy) destination=$2 ;;
    *) die "Unknown option: $1" ;;
  esac
  shift 2
done

[[ -n $source && -n $out && $requested =~ ^[0-9a-f]{40}$ ]] || { usage >&2; exit 2; }
[[ ! -e $out && ! -L $out ]] || die "Package output already exists: $out"
case $codec in
  gzip) suffix=tar.gz ;;
  zstd) suffix=tar.zst ;;
esac
if [[ -n $codec ]]; then
  [[ ! -e $out.$suffix && ! -L $out.$suffix ]] || die "Archive output already exists: $out.$suffix"
  command -v "$codec" >/dev/null || die "$codec is required for the selected archive format"
fi
if [[ -n $destination ]]; then
  [[ $destination =~ ^[[:alnum:]_][[:alnum:]_.@-]*$ ]] || die "Specify an SSH host alias or user@host"
  command -v scp >/dev/null || die "scp is required for --deploy"
fi
source=$(realpath -e -- "$source")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=$(realpath -m -- "$out")
revision=$(git -C "$repo" rev-parse --verify "$requested^{commit}")
runner_revision=$(git -C "$repo" rev-parse --verify HEAD)
for file in revision tracked-status build.txt binaries.sha256; do
  [[ -f $source/$file ]] || die "Missing build provenance: $file"
done
[[ $revision == "$requested" && $(<"$source/revision") == "$revision" ]] || die "Build revision does not match --revision"
[[ ! -s $source/tracked-status ]] || die "Build has tracked source changes"
grep -Fxq 'RUSTFLAGS=-C target-cpu=x86-64-v3' "$source/build.txt" &&
  grep -Fxq "Source exported via git archive from revision $revision" "$source/build.txt" ||
  die "Build metadata lacks the expected portable flags or source revision"

stage=$(mktemp -d "$(dirname -- "$out")/.pascal-bundle.XXXXXXXX")
trap 'if [[ -n $stage ]]; then rm -rf -- "$stage"; fi' EXIT
mkdir -- "$stage/tools"
git -C "$repo" show "$runner_revision:tools/pascal-test.sh" > "$stage/tools/pascal-test.sh"
git -C "$repo" show "$revision:tools/pascal-test.sh" > "$stage/source-runner"
chmod +x "$stage/tools/pascal-test.sh"

if (("${#selections[@]}" == 0)); then selections=(L2:all L2:module L3:all L4:all); fi
for selected in "${selections[@]}"; do
  [[ $selected =~ ^(L[234]):([a-z0-9-]+)$ ]] || die "Invalid selection: $selected"
  level=${BASH_REMATCH[1]} group=${BASH_REMATCH[2]}
  bash "$stage/source-runner" "$level" --group "$group" --list > "$stage/source-plan"
  "$stage/tools/pascal-test.sh" "$level" --group "$group" --list > "$stage/runner-plan"
  cmp -s "$stage/source-plan" "$stage/runner-plan" || die "Runner collection differs from the source revision for $selected"
  awk -v level="$level" 'NR > 1 { print level "\t" $0 }' "$stage/runner-plan"
done | sort -u > "$stage/selected-plan"
mv -- "$stage/selected-plan" "$stage/plan.tsv"
rm -- "$stage/"{source-runner,source-plan,runner-plan}

binaries=(lib-tests)
if ((with_cli)); then binaries+=(cli-tests); fi
for binary in "${binaries[@]}"; do
  [[ -f $source/$binary && -x $source/$binary ]] || die "Missing prebuilt executable: $binary"
  cp --reflink=auto -- "$source/$binary" "$stage/$binary"
done
(cd "$stage" && sha256sum -- "${binaries[@]}") > "$stage/build-binaries.sha256"
while IFS= read -r hash; do
  grep -Fxq -- "$hash" "$source/binaries.sha256" || die "Binary does not match the recorded build checksum: $hash"
done < "$stage/build-binaries.sha256"
timeout 30s "$stage/lib-tests" --list --ignored > "$stage/discovered"
while IFS=$'\t' read -r level target group tool name; do
  grep -Fxq -- "$name: test" "$stage/discovered" || die "Missing exact hardware test: $name"
done < "$stage/plan.tsv"
rm -- "$stage/discovered"

cp -- "$source/revision" "$source/build.txt" "$stage/"
printf '%s\n' "$runner_revision" > "$stage/runner-revision"
cat > "$stage/README.txt" <<'HELP'
Pascal portable hardware tests for Linux x86-64-v3
Verify files against the manifest with sha256sum -c SHA256SUMS.
Use local NVIDIA driver, compatible shared libraries, NVRTC and GNU time.
Set STRATA_NVRTC and XDG_CACHE_HOME to absolute local paths.
L3 also requires Compute Sanitizer. L4 uses the existing RS05_B_GGUF.
plan.tsv lists the permitted level, target, group, tool and exact test.
Use tools/pascal-test.sh LEVEL --package --group GROUP --list to preview.
Remove --list to execute. Supply --sanitizer TOOL for one L3 tool.
An optional cli-tests is for explicitly selected CLI fixtures. The standalone
runner supports L2–L4. L1 and full L5 require their separate build workflow.
HELP

files=(README.txt build.txt build-binaries.sha256 lib-tests plan.tsv revision runner-revision tools/pascal-test.sh)
if ((with_cli)); then files+=(cli-tests); fi
(
  cd "$stage"
  sha256sum -- "${files[@]}" > SHA256SUMS
  sha256sum --check --strict SHA256SUMS
  printf 'Component sizes (bytes)\n'
  stat -c '%s  %n' -- "${files[@]}" SHA256SUMS | awk '{ print; total += $1 } END { printf "%.0f  total\n", total }'
)
mv -T -n -- "$stage" "$out"
[[ ! -e $stage ]] || die "Package output already exists: $out"
stage=
printf 'Package %s\n' "$out"
payload=$out
if [[ -n $codec ]]; then
  stage=$(mktemp -d "$(dirname -- "$out")/.pascal-archive.XXXXXXXX")
  tar -C "$out" -cf - -- "${files[@]}" SHA256SUMS | "$codec" -1 -c > "$stage/archive"
  "$codec" -t "$stage/archive"
  payload=$out.$suffix
  mv -T -n -- "$stage/archive" "$payload"
  [[ ! -e $stage/archive ]] || die "Archive output already exists: $payload"
  stat -c 'Archive %s bytes  %n' -- "$payload"
  sha256sum -- "$payload"
fi
if [[ -n $destination ]]; then scp -r -- "$payload" "$destination:"; fi
