#!/usr/bin/env bash
# Create a new blog post or talk from the templates in _templates/.
#
# Usage:
#   scripts/new.sh post "My new post title"
#   scripts/new.sh talk "My talk title"
#
# Posts are created as posts/YYYY-MM-DD-slug/index.qmd with draft: true.
# Talks are created as talks/YYYY-MM-DD-slug/index.qmd.
# Nothing is rendered or committed; run `quarto preview` next.

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo 'Usage: scripts/new.sh {post|talk} "Title"' >&2
  exit 1
fi

kind="$1"
title="$2"

case "$kind" in
  post) dir="posts" ;;
  talk) dir="talks" ;;
  *) echo "Unknown type '$kind' (expected post or talk)" >&2; exit 1 ;;
esac

repo="$(cd "$(dirname "$0")/.." && pwd)"
template="$repo/_templates/$kind.qmd"

# Slug: lowercase, non-alphanumerics become single hyphens, trimmed.
slug="$(printf '%s' "$title" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-+//; s/-+$//')"
if [[ -z "$slug" ]]; then
  echo "Could not make a slug from '$title'" >&2
  exit 1
fi

folder="$repo/$dir/$(date +%F)-$slug"
if [[ -e "$folder" ]]; then
  echo "Already exists: $folder" >&2
  exit 1
fi

mkdir -p "$folder"
target="$folder/index.qmd"

# Quarto front matter is MM-DD-YYYY. The title goes in through an environment
# variable so no shell or sed escaping is needed; only YAML's \ and " are escaped.
date_str="$(date +%m-%d-%Y)"

TITLE="$title" DATE_STR="$date_str" perl -pe '
  BEGIN {
    ($t = $ENV{TITLE}) =~ s/\\/\\\\/g; $t =~ s/"/\\"/g;
    $d = $ENV{DATE_STR};
  }
  s/^title: "TITLE"$/title: "$t"/;
  s/^date: DATE$/date: $d/;
' "$template" > "$target"

echo "Created $target"
echo "Next: quarto preview   (set draft: false in the front matter when ready)"
