#!/usr/bin/env bash
# Release helper for tiamat (git-flow style, tag on master).
#
# Usage:
#   ./release.sh start [patch|minor|major]   # default: patch
#   ./release.sh finish [-y]
#
# start   Branches release/vX.Y.Z off origin/develop, runs tests and pre-commit,
#         bumps codemeta.json, pushes the branch and opens a merge request into
#         master (via GitLab push options).
# finish  Run after the release MR has been merged into master. Tags origin/master
#         with the version from codemeta.json, pushes the tag (this triggers the
#         PyPI publish job in CI) and merges master back into develop.
#         Safe to re-run: an existing tag on origin/master is reused.
#
# Environment overrides:
#   REMOTE         git remote to use (default: origin)
#   TEST_CMD       test command (default: "pytest tests/ -q")
#   PRECOMMIT_CMD  lint command (default: "pre-commit run --all-files")

set -euo pipefail

REMOTE="${REMOTE:-origin}"
TEST_CMD="${TEST_CMD:-pytest tests/ -q}"
PRECOMMIT_CMD="${PRECOMMIT_CMD:-pre-commit run --all-files}"
MASTER="master"
DEVELOP="develop"
CODEMETA="codemeta.json"
ARCHIVE_URL="https://jugit.fz-juelich.de/inm-1/bda/software/data_access/tiamat/tiamat/-/archive"
SEMVER_RE='^v[0-9]+\.[0-9]+\.[0-9]+$'

die() {
  echo "❌ $*" >&2
  exit 1
}

usage() {
  sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

require() {
  for cmd in "$@"; do
    command -v "$cmd" >/dev/null 2>&1 || die "Required command not found: $cmd"
  done
}

ensure_clean() {
  [ -z "$(git status --porcelain)" ] || die "Working directory not clean. Commit or stash changes first."
}

fetch() {
  echo "🔄 Fetching ${REMOTE}..."
  git fetch --prune --tags "$REMOTE"
}

# Highest vX.Y.Z tag in the whole repository (not just reachable from HEAD).
latest_tag() {
  git tag --list 'v*' --sort=-v:refname | grep -E "$SEMVER_RE" | head -n1 || true
}

bump() {
  local tag="$1" part="$2" major minor patch
  IFS='.' read -r major minor patch <<<"${tag#v}"
  case "$part" in
  major) echo "v$((major + 1)).0.0" ;;
  minor) echo "v${major}.$((minor + 1)).0" ;;
  patch) echo "v${major}.${minor}.$((patch + 1))" ;;
  *) die "Unknown increment '$part' (expected patch, minor or major)" ;;
  esac
}

cmd_start() {
  local part="${1:-patch}"
  require git jq
  ensure_clean
  fetch

  local last_tag new_tag branch
  last_tag="$(latest_tag)"
  last_tag="${last_tag:-v0.0.0}"
  new_tag="$(bump "$last_tag" "$part")"
  branch="release/${new_tag}"

  # develop must contain the last release, otherwise master was not merged back
  # (run `./release.sh finish`) and the release MR would not be a clean merge.
  if [ "$last_tag" != "v0.0.0" ] && ! git merge-base --is-ancestor "$last_tag" "${REMOTE}/${DEVELOP}"; then
    die "${REMOTE}/${DEVELOP} does not contain ${last_tag}. Run './release.sh finish' first to merge ${MASTER} back into ${DEVELOP}."
  fi
  git rev-parse -q --verify "refs/tags/${new_tag}" >/dev/null && die "Tag ${new_tag} already exists."
  git rev-parse -q --verify "refs/heads/${branch}" >/dev/null && die "Local branch ${branch} already exists."
  git ls-remote --exit-code --heads "$REMOTE" "$branch" >/dev/null && die "Remote branch ${branch} already exists."

  echo "🚀 Preparing ${new_tag} (previous: ${last_tag}, increment: ${part})"

  local start_ref
  start_ref="$(git symbolic-ref -q --short HEAD || git rev-parse HEAD)"
  git checkout -q -b "$branch" "${REMOTE}/${DEVELOP}"

  # Until the branch is pushed, undo everything on failure.
  cleanup() {
    echo "↩️  Aborting: removing local branch ${branch}" >&2
    git reset -q --hard
    git checkout -q "$start_ref"
    git branch -q -D "$branch"
  }
  trap cleanup ERR

  echo "🧪 Running tests: ${TEST_CMD}"
  $TEST_CMD

  echo "🧹 Running pre-commit: ${PRECOMMIT_CMD}"
  $PRECOMMIT_CMD

  echo "📝 Updating ${CODEMETA}"
  local tmp
  tmp="$(mktemp)"
  jq --indent 4 \
    --arg vsn "$new_tag" \
    --arg ymd "$(date '+%Y-%m-%d')" \
    --arg url "${ARCHIVE_URL}/${new_tag}/tiamat-${new_tag}.zip" \
    '.version=$vsn | .dateModified=$ymd | .downloadUrl=$url' \
    "$CODEMETA" >"$tmp"
  mv "$tmp" "$CODEMETA"
  git add "$CODEMETA"
  git commit -q -m "Release ${new_tag}" -m "Update ${CODEMETA} metadata."

  echo "📤 Pushing ${branch} and opening MR into ${MASTER}"
  git push -u "$REMOTE" "$branch" \
    -o merge_request.create \
    -o merge_request.target="$MASTER" \
    -o merge_request.title="Release ${new_tag}" \
    -o merge_request.remove_source_branch
  trap - ERR

  cat <<EOF

✅ ${branch} pushed and merge request into ${MASTER} created.

Next steps:
  1. Wait for the MR pipeline to pass. Commit any fixes to ${branch}.
  2. Merge the MR into ${MASTER}.
  3. Run: ./release.sh finish
EOF
}

cmd_finish() {
  local assume_yes=0
  case "${1:-}" in
  -y | --yes) assume_yes=1 ;;
  "") ;;
  *) usage 1 ;;
  esac
  require git jq
  ensure_clean
  fetch

  local version master_sha
  version="$(git show "${REMOTE}/${MASTER}:${CODEMETA}" | jq -r .version)"
  [[ "$version" =~ $SEMVER_RE ]] || die "Version '${version}' in ${REMOTE}/${MASTER}:${CODEMETA} is not vX.Y.Z."
  master_sha="$(git rev-parse "${REMOTE}/${MASTER}")"

  if git rev-parse -q --verify "refs/tags/${version}" >/dev/null; then
    local tag_sha
    tag_sha="$(git rev-parse "${version}^{commit}")"
    git merge-base --is-ancestor "$tag_sha" "${REMOTE}/${MASTER}" ||
      die "Tag ${version} exists but is not on ${REMOTE}/${MASTER}. Fix the tag manually."
    echo "🔖 Tag ${version} already exists on ${MASTER}, skipping tagging."
  else
    echo "🔖 About to tag ${REMOTE}/${MASTER} as ${version}:"
    git log --oneline -1 "$master_sha"
    echo "   Pushing the tag publishes ${version} to PyPI."
    if [ "$assume_yes" -ne 1 ]; then
      read -r -p "Continue? [y/N] " answer
      [[ "$answer" =~ ^[Yy]$ ]] || die "Aborted."
    fi
    git tag -a "$version" -m "Release ${version}" "$master_sha"
    git push "$REMOTE" "refs/tags/${version}"
    echo "📦 Tag pushed; the publish:pypi pipeline will run on it."
  fi

  echo "🔀 Merging ${MASTER} back into ${DEVELOP}"
  git checkout -q "$DEVELOP"
  git merge -q --ff-only "${REMOTE}/${DEVELOP}" ||
    die "Local ${DEVELOP} has diverged from ${REMOTE}/${DEVELOP}. Reconcile it, then re-run './release.sh finish'."
  if git merge-base --is-ancestor "${REMOTE}/${MASTER}" "${REMOTE}/${DEVELOP}"; then
    echo "   ${REMOTE}/${DEVELOP} already contains ${MASTER}."
  else
    if ! git merge-base --is-ancestor "${REMOTE}/${MASTER}" "$DEVELOP"; then
      git merge --no-ff "${REMOTE}/${MASTER}" -m "Merge ${MASTER} (${version}) into ${DEVELOP}" ||
        die "Merge conflict. Resolve it, commit, and push ${DEVELOP} manually."
    fi
    echo "   Commits to push to ${REMOTE}/${DEVELOP}:"
    git log --oneline --first-parent "${REMOTE}/${DEVELOP}..${DEVELOP}" | sed 's/^/     /'
    if [ "$assume_yes" -ne 1 ]; then
      read -r -p "Push ${DEVELOP}? [y/N] " answer
      [[ "$answer" =~ ^[Yy]$ ]] || die "Aborted. Push ${DEVELOP} manually when ready."
    fi
    git push "$REMOTE" "$DEVELOP"
  fi

  git branch -q -d "release/${version}" 2>/dev/null || true

  echo "🎉 Released ${version}."
}

case "${1:-}" in
start) shift && cmd_start "$@" ;;
finish) shift && cmd_finish "$@" ;;
-h | --help | help) usage 0 ;;
*) usage 1 ;;
esac
