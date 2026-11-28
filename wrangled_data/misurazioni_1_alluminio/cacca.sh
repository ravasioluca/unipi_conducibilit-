#!/usr/bin/env bash
set -euo pipefail

n=0
while true; do
  odd=$((2 * n + 1))
  target_idx=$((n + 1))

  # Cerca un file corrispondente a pin1_<odd> (con o senza estensione)
  matches=( "pin1_${odd}" "pin1_${odd}".* )
  found=0

  for src in "${matches[@]}"; do
    [ -e "$src" ] || continue
    found=1

    if [[ "$src" == "pin1_${odd}" ]]; then
      dst="buco_${target_idx}"
    else
      ext="${src#pin1_${odd}}"
      dst="buco_${target_idx}${ext}"
    fi

    mv -n -- "$src" "$dst"
  done

  [ "$found" -eq 1 ] || break
  n=$((n + 1))
done


#!/usr/bin/env bash
set -euo pipefail

for src in pin0_*; do
  [ -e "$src" ] || continue

  base="${src#pin0_}"
  num="${base%%.*}"

  # Controlla che num sia un intero pari
  [[ "$num" =~ ^[0-9]+$ ]] && (( num % 2 == 0 )) || continue

  n=$(( num / 2 ))
  target_idx=$(( 15 - n ))
  ext="${base#"$num"}"

  mv -n -- "$src" "buco_backwards_${target_idx}${ext}"
done
