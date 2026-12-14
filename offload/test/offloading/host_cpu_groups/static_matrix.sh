#!/bin/bash
# Link matrix for LIBOMPTARGET_HOST_CPU_GROUPS with shared and static libomp.
#
# Usage: static_matrix.sh <clang> <libomp.so dir> <libomp.a dir>
#                         <libomptarget dir> <work dir>
#
# Static links must be refused at startup even if the executable is
# stripped. Shared links must execute the reduction on the group. Pass
# "registration" as the last argument when testing before device roots.
set -euo pipefail
ulimit -c 0
CC=$1 SHARED=$2 STATIC=$3 TARGET=$4 OUT=$5
mkdir -p "$OUT"
triple=$("$CC" -print-target-triple)
cpu=$(awk '/^Cpus_allowed_list/ {split($2, a, "[-,]"); print a[1]}' \
  /proc/self/status)
cat >"$OUT/smoke.c" <<'EOF'
#include <omp.h>
#include <stdio.h>
int main(void) {
  int n = omp_get_num_devices();
  printf("devices %d\n", n);
  for (int i = 0; i < n; ++i)
    printf("uid %d %s\n", i, omp_get_uid_from_device(i));
  if (n > 0) {
    int on_host = 1, sum = 0, number = -1;
#pragma omp target device(0) map(tofrom : on_host, sum, number)
    {
      on_host = omp_is_initial_device();
      number = omp_get_device_num();
#pragma omp parallel for reduction(+ : sum)
      for (int i = 1; i <= 100; ++i)
        sum += i;
    }
    printf("offloaded %d sum %d device %d\n", !on_host, sum, number);
  }
  return 0;
}
EOF
base=(-O1 -fopenmp "-fopenmp-targets=$triple" -L"$TARGET" -Wl,-rpath,"$TARGET"
  -Wl,-rpath,"$SHARED" -Wl,--device-compiler=-fuse-ld=lld)
static=(-L"$STATIC" -static-openmp)
declare -A cases=(
  [shared-bfd]="-fuse-ld=bfd -L$SHARED"
  [shared-lld]="-fuse-ld=lld -L$SHARED"
  [shared-lld-stripped]="-fuse-ld=lld -s -L$SHARED"
  [shared-bfd-stripped]="-fuse-ld=bfd -s -L$SHARED"
  [shared-lld-lto]="-fuse-ld=lld -flto -L$SHARED"
  [static-bfd]="-fuse-ld=bfd ${static[*]}"
  [static-bfd-rdynamic]="-fuse-ld=bfd -rdynamic ${static[*]}"
  [static-bfd-gc]="-fuse-ld=bfd -ffunction-sections -Wl,--gc-sections ${static[*]}"
  [static-bfd-asneeded]="-fuse-ld=bfd -Wl,--as-needed ${static[*]}"
  [static-lld]="-fuse-ld=lld ${static[*]}"
  [static-lld-rdynamic]="-fuse-ld=lld -rdynamic ${static[*]}"
  [static-lld-gc]="-fuse-ld=lld -ffunction-sections -Wl,--gc-sections ${static[*]}"
  [static-lld-asneeded]="-fuse-ld=lld -Wl,--as-needed ${static[*]}"
  [static-lld-lto]="-fuse-ld=lld -flto ${static[*]}"
  [static-bfd-stripped]="-fuse-ld=bfd -s ${static[*]}"
  [static-lld-lto-stripped]="-fuse-ld=lld -s -flto ${static[*]}"
  [static-lld-stripped]="-fuse-ld=lld -s ${static[*]}"
)
bad=0
for name in $(printf '%s\n' "${!cases[@]}" | sort); do
  exe=$OUT/$name
  # shellcheck disable=SC2086
  if ! timeout 120 "$CC" "${base[@]}" ${cases[$name]} "$OUT/smoke.c" -o "$exe" \
      >"$exe.build" 2>&1; then
    echo "$name: BUILD-FAILED"; sed 's/^/  /' "$exe.build"; bad=1; continue
  fi
  # Check the matching unstripped executable for the linked archive.
  own=$(nm "${exe%-stripped}" | awk '/ [TtWw] __kmpc_fork_call$/ {n++} END {print n+0}')
  rc=0
  out=$(LD_LIBRARY_PATH="$SHARED:$TARGET" LIBOMPTARGET_HOST_CPU_GROUPS="g:$cpu" \
    timeout 60 "$exe" 2>&1) || rc=$?
  loaded=$(LD_LIBRARY_PATH="$SHARED:$TARGET" ldd "$exe" | awk '/libomp[.]so/ {n++} END {print n+0}')
  verdict=UNEXPECTED
  if [[ $name == static-* && $own -gt 0 && $loaded == 1 ]]; then
    if [[ $rc == 0 ]] && grep -q 'needs the shared libomp this program uses' <<<"$out" &&
       grep -qx 'devices 0' <<<"$out"; then
      verdict=REFUSED
    elif grep -q '^uid .*cpugroup' <<<"$out"; then
      verdict=MIXED
    fi
  elif [[ $name == shared-* && $rc == 0 && $own == 0 && $loaded == 1 ]] &&
       grep -qx 'devices 1' <<<"$out" && grep -q '^uid 0 .*-cpugroup-g$' <<<"$out" &&
       grep -q '^offloaded 1 sum 5050 device ' <<<"$out"; then
    if [[ ${6:-} == registration ]] || grep -qx 'offloaded 1 sum 5050 device 0' <<<"$out"; then
      verdict=GROUPS
    fi
  fi
  if [[ $verdict != REFUSED && $verdict != GROUPS ]]; then bad=1; fi
  echo "$name: $verdict (program libomp copies $own, libomp.so loaded $loaded, exit $rc)"
  sed 's/^/  /' <<<"$out"
done
exit $bad
