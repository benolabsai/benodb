#!/bin/bash
# Stage symlinked benchmark tables onto the local disk for a benchmark run.
#
# Tables that were moved to the archive disk are represented by a symlink at
# their usual path, e.g.
#   benchmarks/scratch_100m/db -> /home/ralbright/data/benodb/benchmarks/scratch_100m/db
#
# A benchmark should read them from the fast local disk, so before a run call
#   bdb_stage_data_dir <path>
# which copies the archive directory back to <path> (replacing the symlink),
# verifies the copy, and records the archive path in a hidden state file next
# to the table. When the benchmark finishes, the EXIT trap installed by
#   bdb_install_stage_trap
# copies the table back to the archive path and restores the symlink, so the
# NVMe stays free between runs.
#
# This file can also be run directly:
#   ./data_stage.sh stage   <path>...
#   ./data_stage.sh restore <path>...
#   ./data_stage.sh status  <path>...

# Tables staged by this shell (restored by bdb_restore_staged_data).
_BDB_STAGED_PATHS=()

_bdb_norm_path() {
  local p=${1%/}
  [ -n "$p" ] || p=/
  case "$p" in
    /*) ;;
    *) p="$PWD/$p" ;;
  esac
  local d b
  d=$(dirname -- "$p")
  b=$(basename -- "$p")
  d=$(cd -- "$d" 2>/dev/null && pwd -P) || d=$(dirname -- "$p")
  printf '%s/%s\n' "${d%/}" "$b"
}

_bdb_archive_state_file() {
  local p=${1%/} d b
  d=$(dirname -- "$p")
  b=$(basename -- "$p")
  printf '%s/.%s.bdb_archive_target\n' "$d" "$b"
}

_bdb_tree_stats() {
  find "$1" -type f -printf '%s\n' 2>/dev/null \
    | awk '{n++; s+=$1} END {printf "%d %d\n", n, s}'
}

_bdb_in_parent_staged() {
  case ":${BDB_STAGED_BY_PARENT:-}:" in
    *":$1:"*) return 0 ;;
    *) return 1 ;;
  esac
}

_bdb_mark_parent_staged() {
  local p=$1
  if ! _bdb_in_parent_staged "$p"; then
    export BDB_STAGED_BY_PARENT="${BDB_STAGED_BY_PARENT:+$BDB_STAGED_BY_PARENT:}$p"
  fi
}

_bdb_already_recorded() {
  local p=$1 q
  for q in "${_BDB_STAGED_PATHS[@]:-}"; do
    [ "$q" = "$p" ] && return 0
  done
  return 1
}

# Stage a symlinked table directory back to local disk for this run.
# No-op when <path> is already a local directory, does not exist yet, or was
# staged by a parent process (the parent owns the restore).
bdb_stage_data_dir() {
  local path state target dir base tmp need avail stats_src stats_dst
  path=$(_bdb_norm_path "$1")
  state=$(_bdb_archive_state_file "$path")
  dir=$(dirname -- "$path")
  base=$(basename -- "$path")

  if _bdb_in_parent_staged "$path"; then
    return 0
  fi

  if [ -L "$path" ]; then
    target=$(readlink -f -- "$path") || return 1
    if [ ! -d "$target" ]; then
      echo "[data_stage] ERROR: $path -> $target is not a directory" >&2
      return 1
    fi
    need=$(du -sk -- "$target" 2>/dev/null | awk '{print $1}')
    avail=$(df -Pk -- "$dir" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -n "$need" ] && [ -n "$avail" ] && [ "$avail" -lt "$need" ]; then
      echo "[data_stage] ERROR: not enough local space for $path: need ${need}K, have ${avail}K" >&2
      return 1
    fi
    tmp="$dir/.$base.staging.$$"
    rm -rf -- "$tmp"
    echo "[data_stage] staging $path from $target ..." >&2
    if ! cp -a -- "$target" "$tmp"; then
      echo "[data_stage] ERROR: copy failed; leaving $path symlinked" >&2
      rm -rf -- "$tmp"
      return 1
    fi
    stats_src=$(_bdb_tree_stats "$target")
    stats_dst=$(_bdb_tree_stats "$tmp")
    if [ "$stats_src" != "$stats_dst" ]; then
      echo "[data_stage] ERROR: verification failed for $path ($stats_src vs $stats_dst)" >&2
      rm -rf -- "$tmp"
      return 1
    fi
    rm -f -- "$path" || { rm -rf -- "$tmp"; return 1; }
    mv -- "$tmp" "$path" || { ln -s -- "$target" "$path"; rm -rf -- "$tmp"; return 1; }
    printf '%s\n' "$target" > "$state"
    _BDB_STAGED_PATHS+=("$path")
    _bdb_mark_parent_staged "$path"
    rm -rf -- "$target"
    echo "[data_stage] staged $path (archive: $target)" >&2
    return 0
  fi

  if [ -d "$path" ] && [ -f "$state" ]; then
    if ! _bdb_already_recorded "$path"; then
      _BDB_STAGED_PATHS+=("$path")
      _bdb_mark_parent_staged "$path"
      echo "[data_stage] $path already staged (archive: $(cat -- "$state")); will restore on exit" >&2
    fi
    return 0
  fi

  # Local directory (no symlink) or not created yet: nothing to stage.
  return 0
}

# Move a staged table back to its archive path and restore the symlink.
bdb_restore_data_dir() {
  local path state target tmp
  path=$(_bdb_norm_path "$1")
  state=$(_bdb_archive_state_file "$path")
  [ -f "$state" ] || return 0
  target=$(cat -- "$state")
  if [ -L "$path" ]; then
    rm -f -- "$state"
    return 0
  fi
  if [ ! -d "$path" ]; then
    echo "[data_stage] WARNING: $path is gone; dropping archive state for $target" >&2
    rm -f -- "$state"
    return 0
  fi
  mkdir -p -- "$(dirname -- "$target")"
  tmp="$(dirname -- "$target")/.$(basename -- "$target").restoring.$$"
  rm -rf -- "$tmp"
  echo "[data_stage] restoring $path -> $target ..." >&2
  if ! cp -a -- "$path" "$tmp"; then
    echo "[data_stage] ERROR: restore copy failed; $path left staged" >&2
    rm -rf -- "$tmp"
    return 1
  fi
  if [ "$(_bdb_tree_stats "$path")" != "$(_bdb_tree_stats "$tmp")" ]; then
    echo "[data_stage] ERROR: restore verification failed for $path" >&2
    rm -rf -- "$tmp"
    return 1
  fi
  rm -rf -- "$path"
  rm -rf -- "$target"
  mv -- "$tmp" "$target" || return 1
  ln -s -- "$target" "$path" || return 1
  rm -f -- "$state"
  echo "[data_stage] restored $path -> $target" >&2
  return 0
}

# Restore every table this shell staged.
bdb_restore_staged_data() {
  local p
  for p in "${_BDB_STAGED_PATHS[@]:-}"; do
    [ -n "$p" ] && bdb_restore_data_dir "$p"
  done
  _BDB_STAGED_PATHS=()
}

# Restore staged tables when the script exits (including Ctrl-C / TERM).
bdb_install_stage_trap() {
  trap 'bdb_restore_staged_data' EXIT
  trap 'bdb_restore_staged_data; exit 130' INT
  trap 'bdb_restore_staged_data; exit 143' TERM
}

# Stage every symlinked directory directly under <root>.
bdb_stage_symlinks_under() {
  local root=${1%/} entry
  for entry in "$root"/*; do
    if [ -L "$entry" ] && [ -d "$entry" ]; then
      bdb_stage_data_dir "$entry"
    fi
  done
}

bdb_stage_status() {
  local path state target
  path=$(_bdb_norm_path "$1")
  state=$(_bdb_archive_state_file "$path")
  if [ -L "$path" ]; then
    target=$(readlink -f -- "$path")
    if [ -f "$state" ]; then
      echo "$path: symlink -> $target (stale state file)"
    else
      echo "$path: symlink -> $target (archived)"
    fi
  elif [ -d "$path" ] && [ -f "$state" ]; then
    echo "$path: staged locally (archive: $(cat -- "$state"))"
  elif [ -d "$path" ]; then
    echo "$path: local directory"
  else
    echo "$path: missing"
  fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  cmd=${1:-}
  shift || true
  case "$cmd" in
    stage)
      for p in "$@"; do bdb_stage_data_dir "$p" || exit 1; done
      ;;
    restore)
      for p in "$@"; do bdb_restore_data_dir "$p" || exit 1; done
      ;;
    status)
      for p in "$@"; do bdb_stage_status "$p"; done
      ;;
    *)
      echo "usage: $0 {stage|restore|status} <path>..." >&2
      exit 2
      ;;
  esac
fi
