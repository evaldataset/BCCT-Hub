#!/usr/bin/env bash
# Prepare BCCT-Hub submission packages for NeurIPS 2026 E&D Track.
#
# Produces two tiers in ./build/:
#   1. submission_supplementary.zip
#        Lightweight (~10 MB): code + atlas JSONs + experiments + paper + Croissant.
#        Suitable for the OpenReview supplementary upload.
#   2. submission_full.zip
#        Full release (~1.2 GB): supplementary + pre-extracted feature tensors.
#        Suitable for the anonymous code/data hosting URL referenced from the paper.
#
# Both ZIPs:
#   - exclude source datasets (CIFAR-100/STL-10/LibriSpeech/ImageNet raw bytes)
#   - exclude internal review docs (AUDIT/PLAN/CHECK/REVISION/REVIEW*/SUBMISSION_GUIDE)
#   - exclude logs, tarballs, LaTeX build artifacts, caches, venv, OMC state
#   - pass an anonymity grep (no author/institution strings)
#   - carry the validated Croissant 1.0 metadata file
#
# Usage:
#   bash scripts/prepare_submission.sh
#
# Output:
#   build/submission_supplementary.zip
#   build/submission_full.zip
#   build/SHA256SUMS
#   build/staging_supp/        (contents of supplementary ZIP, for inspection)
#   build/staging_full/        (contents of full ZIP, for inspection)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
SUPP="$BUILD/staging_supp"
FULL="$BUILD/staging_full"

echo "=== BCCT-Hub submission prep ==="
echo "Repository root: $ROOT"
echo "Build directory: $BUILD"
echo

# -------------------------------------------------------------------- 1. clean
rm -rf "$BUILD"
mkdir -p "$SUPP" "$FULL"

# -------------------------------------------------- 2. assemble file allowlist
# Top-level docs and metadata
TOP_LEVEL=(
    LICENSE
    README.md
    ARTIFACT_MANIFEST.md
    pyproject.toml
    requirements.txt
    requirements-pinned.txt
    .gitignore
)

# Code + tests + configs
CODE_DIRS=(src tests scripts configs)

# Paper artifacts (only the inputs needed to recompile + the compiled PDF)
PAPER_FILES=(
    paper/main.tex
    paper/main.pdf
    paper/references.bib
    paper/neurips_2026.sty
    paper/neurips2026_style/checklist.tex
    paper/README.md
)
PAPER_DIRS=(paper/figures paper/sections paper/tables)

# Dataset artifacts (lightweight tier A)
DATA_FILES=(
    data/atlas.json
    data/llm_atlas.json
    data/audio_atlas.json
    data/video_atlas.json
    data/croissant.json
    data/meta_analysis.csv
    data/cifar100_test_labels.pt
    data/cifar100_train_labels.pt
    data/bitrate_estimator_robustness.json
    data/audio_bitrate_sweep.json
    data/stl10_vs_cifar100_comparison.json
)
DATA_DIRS=(data/experiments)

# Feature tensors (heavy tier B only)
FEATURE_DIRS=(data/features data/features_train data/features_external data/features_stl10 data/audio_features)

# -------------------------------------------------------- 3. populate stagings
copy_into() {
    local target="$1"; shift
    for f in "$@"; do
        if [ -e "$ROOT/$f" ]; then
            mkdir -p "$target/$(dirname "$f")"
            cp -r "$ROOT/$f" "$target/$f"
        else
            echo "  WARN: $f not found, skipping"
        fi
    done
}

# Tier A (supplementary)
echo "[1/4] Populating supplementary tier..."
copy_into "$SUPP" "${TOP_LEVEL[@]}" "${PAPER_FILES[@]}" "${DATA_FILES[@]}"
for d in "${CODE_DIRS[@]}" "${PAPER_DIRS[@]}" "${DATA_DIRS[@]}"; do
    [ -d "$ROOT/$d" ] && cp -r "$ROOT/$d" "$SUPP/$d" || echo "  WARN: $d not found, skipping"
done

# Tier B (full): start as a copy of A then add features
echo "[2/4] Populating full tier..."
cp -r "$SUPP/." "$FULL/"
for d in "${FEATURE_DIRS[@]}"; do
    [ -d "$ROOT/$d" ] && cp -r "$ROOT/$d" "$FULL/$d" || echo "  WARN: $d not found, skipping"
done

# ---------------------------------------------------- 4. strip junk both tiers
strip_junk() {
    local target="$1"
    # __pycache__, .pyc, egg-info
    find "$target" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find "$target" -type d -name "*.egg-info"  -exec rm -rf {} + 2>/dev/null || true
    find "$target" -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
    find "$target" -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
    find "$target" -type d -name "_archive" -exec rm -rf {} + 2>/dev/null || true
    find "$target" -type f -name "*.pyc" -delete 2>/dev/null || true
    # LaTeX build artifacts
    for ext in aux log out fls fdb_latexmk bbl blg toc synctex.gz; do
        find "$target/paper" -type f -name "*.$ext" -delete 2>/dev/null || true
    done
    find "$target/paper" -type f -name "main.texbak" -delete 2>/dev/null || true
    find "$target/paper" -type f -name "korean.*" -delete 2>/dev/null || true
    find "$target/paper" -type f -name "main_tmlr_full.tex" -delete 2>/dev/null || true
    find "$target/paper" -type f -name "references.bib.backup" -delete 2>/dev/null || true
    find "$target/paper" -type f -name "*.zip" -delete 2>/dev/null || true
    # OS noise
    find "$target" -type f -name ".DS_Store" -delete 2>/dev/null || true
    find "$target" -type f -name "Thumbs.db" -delete 2>/dev/null || true
    # data/ logs and source-dataset bytes
    find "$target/data" -maxdepth 1 -type f -name "*.log" -delete 2>/dev/null || true
    find "$target/data" -maxdepth 1 -type f -name "*.txt"  -delete 2>/dev/null || true
    find "$target/data" -maxdepth 2 -type f -name "*.tar.gz" -delete 2>/dev/null || true
    rm -rf "$target/data/cifar-100-python" "$target/data/imagenet" "$target/data/librispeech" "$target/data/experiments_part2" "$target/data/archive" 2>/dev/null || true
    # internal review/translation cache
    rm -f "$target/.translation_cache_ko.json" 2>/dev/null || true
    # internal scripts that should not ship with the submission
    rm -f "$target/scripts/translate_main_to_korean.py" 2>/dev/null || true
}

echo "[3/4] Stripping junk..."
strip_junk "$SUPP"
strip_junk "$FULL"

# ---------------------------------------- 5. anonymity / hardcoded-path checks
check_anon() {
    local target="$1"
    local label="$2"
    local hits
    hits=$(grep -rEn "Latent Research Group|Yeachan|suanlee|semyung\.ac\.kr|/home/[a-z]|/Users/[a-z]|/mnt/[A-Z]" \
        --binary-files=without-match \
        --include="*.py" --include="*.tex" --include="*.md" --include="*.json" --include="*.toml" \
        --include="*.txt" --include="*.bib" --include="*.cfg" --include="*.yaml" \
        "$target" 2>/dev/null || true)
    if [ -n "$hits" ]; then
        echo
        echo "ANONYMITY/PATH LEAK in $label:"
        printf '%s\n' "$hits" | head -20
        echo
        echo "ABORT: fix leaks before zipping."
        exit 1
    else
        echo "  $label: anonymity & absolute-path scan clean."
    fi
}

echo "[4/4] Anonymity scan..."
check_anon "$SUPP" "supplementary"
check_anon "$FULL" "full"

# -------------------------------------------------------- 6. Croissant validate
echo
if command -v mlcroissant >/dev/null 2>&1; then
    echo "Croissant validation (supplementary):"
    mlcroissant validate --jsonld "$SUPP/data/croissant.json" 2>&1 | tail -3
else
    echo "  mlcroissant CLI not on PATH; skipping validator (run \`pip install mlcroissant\` to enable)."
fi

# ------------------------------------------------------------ 7. zip + hashes
echo
echo "Building ZIPs..."
( cd "$BUILD" && zip -qr submission_supplementary.zip staging_supp/ )
( cd "$BUILD" && zip -qr submission_full.zip          staging_full/ )

(
    cd "$BUILD"
    sha256sum submission_supplementary.zip submission_full.zip > SHA256SUMS
    echo
    echo "=== Output ==="
    ls -lh submission_supplementary.zip submission_full.zip
    echo
    cat SHA256SUMS
)

echo
echo "=== Staging file counts ==="
echo "supplementary: $(find "$SUPP" -type f | wc -l) files, $(du -sh "$SUPP" | cut -f1)"
echo "full:          $(find "$FULL" -type f | wc -l) files, $(du -sh "$FULL" | cut -f1)"
echo
echo "Done. Inspect $BUILD/staging_supp before uploading the supplementary ZIP."
